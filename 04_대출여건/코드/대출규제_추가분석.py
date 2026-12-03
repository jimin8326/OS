"""Check the rate estimate with verified borrower-level DSR policy dates."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from mpmath import betainc


RATE = '전월말기준금리(%)'
PRICE = '거래금액'
AREA = '전용면적'
AGE = '건물연령'
FLOOR = '층수'
CITY = '시군'
DATA_NAME = '아파트매매_기준금리_분석용.csv'
FSC = 'https://www.fsc.go.kr/no010101/76740'
FSC_FAQ = 'https://www.fsc.go.kr/po020201/76750'
LTV_SOURCE = 'https://www.fsc.go.kr/no010101/74161'


def read_data(data_path, columns):
    if data_path.suffix.lower() == '.zip':
        with ZipFile(data_path) as z:
            members = [name for name in z.namelist() if name.rsplit('/',1)[-1]==DATA_NAME]
            if len(members)!=1:
                raise ValueError(f'ZIP에 {DATA_NAME} 파일 한 개가 필요합니다.')
            with z.open(members[0]) as f:
                data = pd.read_csv(f,usecols=columns,encoding='utf-8-sig')
    else:
        data = pd.read_csv(data_path,usecols=columns,encoding='utf-8-sig')
    return data


def read_inputs(data_path, workbook):
    data = read_data(data_path, ['연월', RATE, PRICE, AREA, AGE, FLOOR, CITY])
    return data, read_phases(workbook)


def read_phases(workbook):
    policies = pd.read_excel(workbook,sheet_name='연도별 상세',engine='openpyxl')
    phases = policies.loc[policies['차주단위 단계'].isin([1,2,3]),['정책 시점','차주단위 단계','적용 대상']].copy()
    phases['시행일'] = pd.to_datetime(phases['정책 시점'])
    phases = phases.sort_values('차주단위 단계')
    if phases['시행일'].dt.strftime('%Y-%m-%d').tolist()!=['2021-07-01','2022-01-01','2022-07-01']:
        raise ValueError('금융위원회 자료에서 확인한 차주단위 DSR 단계별 시행일과 입력 파일이 일치하지 않습니다.')
    ltv = policies.loc[policies['정책 시점'].eq('2020-03-02'),'LTV (%)'].tolist()
    assert sorted(ltv)==[30,50], '2020년 3월 2일 LTV 항목을 확인하세요.'
    return phases


def build_calendar(data, phases):
    cal = data.groupby('연월',sort=True).agg(거래건수=(PRICE,'size'),연식결측=(AGE,lambda s:s.isna().sum()),
                                            금리수=(RATE,'nunique'),금리=(RATE,'first')).reset_index()
    assert cal['금리수'].eq(1).all()
    cal['회귀건수'] = cal['거래건수']-cal['연식결측']
    month = pd.PeriodIndex(cal['연월'],freq='M')
    assert month.equals(pd.period_range(month[0],month[-1],freq='M'))
    cal['월번호'] = np.arange(len(cal))
    assert len(cal)==65 and cal.iloc[-1]['연월']=='2022-05'
    cal['1단계_시행이후'] = (month>=phases['시행일'].iloc[0].to_period('M')).astype(int)
    cal['2단계_시행이후'] = (month>=phases['시행일'].iloc[1].to_period('M')).astype(int)
    cal['분석구간'] = np.select([cal['2단계_시행이후'].eq(1), cal['1단계_시행이후'].eq(1)],
                             ['2단계 확대 이후','1단계 기간'],default='2021년 7월 개편 이전')
    assert not (month>=phases['시행일'].iloc[2].to_period('M')).any()
    return cal.drop(columns='금리수')


def make_moments(data, cal, extra_columns=(), rate_column=RATE):
    regression_data = data.dropna(subset=['연월',RATE,PRICE,AREA,AGE,FLOOR,CITY])
    assert len(regression_data)==cal['회귀건수'].sum()
    assert regression_data[[PRICE,AREA]].gt(0).all().all()
    cities = sorted(regression_data[CITY].unique())
    city_ref = {name:i for i,name in enumerate(cities)}
    fixed_city = np.eye(len(cities))[:,1:]
    fixed_season = np.eye(12)[:,1:]
    columns = ['상수',rate_column,'로그면적',AGE,FLOOR,'시간추세(년)',*cities[1:],*[f'{m}월' for m in range(2,13)],
               '1단계 이후','2단계 이후','시간추세제곱',*extra_columns]
    gram, cross, sq, total, n = [], [], [], [], []
    indexed = cal.set_index('연월')
    for ym, grp in regression_data.groupby('연월',sort=True):
        cyc = int(ym[-2:])-1
        row = indexed.loc[ym]
        y = np.log(grp[PRICE].to_numpy(float))
        t = (row['월번호']-32)/12
        x = np.column_stack([np.ones(len(y)),grp[rate_column],np.log(grp[AREA]),grp[AGE],grp[FLOOR],np.full(len(y),t),
                             fixed_city[grp[CITY].map(city_ref).to_numpy()],
                             np.tile(fixed_season[cyc],(len(y),1)),
                             np.full(len(y),row['1단계_시행이후']),np.full(len(y),row['2단계_시행이후']),
                             np.full(len(y),t*t),*[grp[column].to_numpy(float) for column in extra_columns]])
        gram.append(x.T@x); cross.append(x.T@y); sq.append(y@y); total.append(y.sum()); n.append(len(y))
    assert len(gram)==len(cal) and np.array_equal(n,cal['회귀건수'])
    return columns,np.array(gram),np.array(cross),np.array(sq),np.array(total),np.array(n)


def t_pvalue(t, df):
    return float(betainc(df/2,.5,0,df/(df+t*t),regularized=True))


def critical_t(df):
    lo,hi=0.,20.
    for _ in range(45):
        x=(lo+hi)/2
        if t_pvalue(x,df)>.05: lo=x
        else: hi=x
    return (lo+hi)/2


def fit(moments, model, keep_months, include, hac, report=(), rate_column=RATE):
    cols, grams, xys, qs, sums, n = moments
    idx = list(range(cols.index('1단계 이후')))+[cols.index(x) for x in include]
    blocks = grams[keep_months][:,idx][:,:,idx]
    crosses = xys[keep_months][:,idx]
    xpx, xy = blocks.sum(axis=0),crosses.sum(axis=0)
    beta = np.linalg.solve(xpx,xy)
    # Aggregate scores by calendar month; apply Bartlett HAC to the monthly scores.
    scores = np.zeros((len(n),len(idx)))
    scores[keep_months] = crosses - np.einsum('ijk,k->ij',blocks,beta)
    assert np.max(np.abs(scores.sum(axis=0)))<.01
    meat = scores.T@scores
    for lag in range(1,hac+1):
        pair=scores[lag:].T@scores[:-lag]
        meat += (1-lag/(hac+1))*(pair+pair.T)
    T=int(keep_months.sum()); N=int(n[keep_months].sum()); k=len(idx)
    iv=np.linalg.inv(xpx)
    covariance=iv@meat@iv*T/(T-1)*(N-1)/(N-k)
    sse=qs[keep_months].sum()-xy@beta
    tss=qs[keep_months].sum()-sums[keep_months].sum()**2/N
    r2=1-sse/tss
    critical=critical_t(T-1)
    out=[]
    for name in [rate_column,*[x for x in include if x.endswith('이후') or x in report]]:
        j=idx.index(cols.index(name)); estimate=beta[j]; se=np.sqrt(covariance[j,j]); lo=estimate-critical*se; hi=estimate+critical*se
        out.append({'모형':model,'변수':name,'거래수':N,'개월수':T,'HAC_지연':hac,'로그계수':estimate,'표준오차':se,
                    'p값':t_pvalue(estimate/se,T-1),'추정가격차(%)':100*np.expm1(estimate),'95%하한(%)':100*np.expm1(lo),
                    '95%상한(%)':100*np.expm1(hi),'R2':r2,'수정R2':1-(1-r2)*(N-1)/(N-k)})
    return out


def run(data_path, workbook, out):
    out.mkdir(parents=True,exist_ok=True)
    data, phases = read_inputs(data_path,workbook)
    cal = build_calendar(data,phases)
    moments = make_moments(data,cal)
    all_months = cal['월번호'].ge(0).to_numpy()
    until_2021 = cal['2단계_시행이후'].eq(0).to_numpy()
    stages=['1단계 이후','2단계 이후']
    cases=[('기존 주모형',all_months,[],3),('1·2단계 시점 추가',all_months,stages,3),
           ('1·2단계 시점 추가 · HAC 12개월',all_months,stages,12),
           ('시점 미포함 · 시간추세 제곱',all_months,['시간추세제곱'],3),
           ('1·2단계 시점 추가 · 시간추세 제곱',all_months,stages+['시간추세제곱'],3),
           ('2021년 말까지 · 시점 미포함',until_2021,[],3),('2021년 말까지 · 1단계 시점 추가',until_2021,['1단계 이후'],3)]
    results=pd.DataFrame([row for case in cases for row in fit(moments,*case)])
    rates=results.loc[results['변수'].eq(RATE)].reset_index(drop=True)
    assert np.isclose(rates.iloc[0]['로그계수'],-.06922385742,rtol=1e-7)
    assert np.isclose(rates.iloc[0]['p값'],.1418185952,rtol=1e-7)
    assert cal[['1단계_시행이후','2단계_시행이후']].sum().tolist()==[11,5]
    for table,name in [(cal,'01_월별_DSR_시행구간.csv'),(results,'02_규제시점_모형별_회귀결과.csv')]:
        table.to_csv(out/name,index=False,encoding='utf-8-sig',float_format='%.10g')
    print(rates[['모형','거래수','개월수','추정가격차(%)','95%하한(%)','95%상한(%)','p값','R2']].round(5).to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('경기도_아파트_기준금리_분석.zip'))
    p.add_argument('--rules',type=Path,default=Path('대출규제이력_입력.xlsx'))
    p.add_argument('--out',type=Path,default=Path('대출규제_추가분석_결과'))
    args=p.parse_args()
    run(args.data,args.rules,args.out)
