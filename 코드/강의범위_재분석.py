"""Run the apartment project from the supplied preprocessed data and public series."""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import stats

from HF_대출구간_분포 import extract, share, summary_rows
from 수업범위_대응표본검정 import build_city_pairs


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "입력"
OUT = ROOT / "결과표"
PRICE = "거래금액"
UNIT = "㎡당금액"
RATE = "전월말기준금리(%)"
MORT = "전월주택담보대출금리(%)"
DSR = "직전분기 BIS 가계 DSR(%)"
LTV = "전월 LTV 65% 초과 금액 비중(%)"
DTI = "전월 DTI 40% 초과 금액 비중(%)"
TIME = "시간 추세(년)"
SQUARE = "시간 추세 제곱"
REGION = "규제지역"
POLICY = ["DSR 1단계 이후", "DSR 2단계 이후"]
KEY = ["원본파일", "원본행"]
MONTHS = pd.period_range("2017-01", "2022-05", freq="M")
DATES = ["2016-06-09","2017-11-30","2018-11-30","2019-07-18","2019-10-16",
         "2020-03-17","2020-05-28","2021-08-26","2021-11-25",
         "2022-01-14","2022-04-14","2022-05-26"]
RATES = [1.25,1.50,1.75,1.50,1.25,.75,.50,.75,1.00,1.25,1.50,1.75]
BANDS = {
    "면적구간": ("전용면적", [-np.inf,60,85,102,np.inf], ["60 이하","60 초과~85 이하","85 초과~102 이하","102 초과"]),
    "연식구간": ("건물연령", [-np.inf,9,19,29,np.inf], ["0~9년","10~19년","20~29년","30년 이상"]),
    "층수구간": ("층수", [-np.inf,0,5,10,20,np.inf], ["0층 이하","1~5층","6~10층","11~20층","21층 이상"]),
}
NEEDED = ["연월", RATE, PRICE, "전용면적", "건물연령", "층수", "시군"]


def save(name, frame):
    frame.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig", float_format="%.12g")


def p_display(probability):
    return "< 1e-300" if probability < 1e-300 else f"{probability:.8g}"


def load_trades():
    fields = ["연도","월","시군","건축년도","단지명","층수","도로명","전용면적",
              PRICE,UNIT,"출처","기본분석포함","건물연령","중복정리대상",
              "이상치후보","민감도분석포함",*KEY]
    source = pd.read_csv(INPUT / "통합_전처리.csv.gz", usecols=fields)
    assert len(source) == 845228 and not source.duplicated(KEY).any()
    assert source["건물연령"].equals(source["연도"] - source["건축년도"])
    periods = pd.PeriodIndex.from_fields(year=source["연도"], month=source["월"], freq="M")
    source["연월"] = periods
    dates = pd.Series(RATES, index=pd.to_datetime(DATES))
    observed = pd.read_csv(INPUT / "한국은행_기준금리_전처리.csv")
    observed.index = pd.PeriodIndex(pd.to_datetime(observed["날짜"]), freq="M")
    calendar = pd.DataFrame(index=MONTHS)
    calendar["당월말기준금리(%)"] = dates.reindex(MONTHS.to_timestamp(how="end"), method="ffill").to_numpy()
    assert observed.index.is_unique and MONTHS.isin(observed.index).all()
    np.testing.assert_allclose(calendar["당월말기준금리(%)"],observed["기준금리"].reindex(MONTHS))
    calendar[RATE] = calendar["당월말기준금리(%)"].shift(fill_value=1.25)
    calendar[TIME] = (np.arange(len(MONTHS))-32)/12
    calendar[SQUARE] = calendar[TIME]**2
    for col, begin in zip(POLICY, ["2021-07", "2022-01"], strict=True):
        calendar[col] = (MONTHS >= pd.Period(begin, "M")).astype(int)
    source = source.join(calendar, on="연월", validate="many_to_one")
    main = source.loc[source["기본분석포함"]].copy()
    assigned = source.loc[source["출처"].eq("원천")].copy()
    assert len(main) == 710386 and len(assigned) == 134842 and main[RATE].notna().all()
    assert np.allclose(main[PRICE] / main["전용면적"], main[UNIT])
    return main, assigned, dates


def fit(x, y):
    """OLS, ordinary coefficient t tests, and the textbook overall F test."""
    a, b = x.T @ x, x.T @ y
    beta = np.linalg.solve(a, b)
    errors = y - x @ beta
    sse = float(errors @ errors)
    centered = y - y.mean()
    sst = float(centered @ centered)
    n, width = x.shape
    df = n - width
    mse = sse / df
    se = np.sqrt(np.diag(np.linalg.inv(a)) * mse)
    tvalue = beta / se
    tcrit = stats.t.ppf(.975, df)
    fvalue = ((sst - sse)/(width-1)) / mse
    coefficients = pd.DataFrame({
        "계수":beta, "표준오차":se, "t":tvalue,
        "양측 p": [p_display(v) for v in 2*stats.t.sf(abs(tvalue),df)],
        "95% 하한":beta - tcrit*se, "95% 상한":beta + tcrit*se,
    })
    model = {"관측수":n, "잔차 자유도":df, "F":fvalue, "F 검정 p":p_display(stats.f.sf(fvalue,width-1,df)),
             "R²":1-sse/sst, "수정 R²":1-mse/(sst/(n-1))}
    return coefficients, model, errors


def fit_trade(frame, predictors, price_col=PRICE, keep_residuals=False):
    y = np.log(frame[price_col].to_numpy())
    numeric = [np.ones(len(y))]
    numeric += [np.log(frame["전용면적"]) if col == "로그면적" else frame[col] for col in predictors]
    by_city = pd.get_dummies(frame["시군"], prefix="시군", drop_first=True, dtype=float)
    by_season = pd.get_dummies(frame["연월"].dt.month, prefix="계절", drop_first=True, dtype=float)
    x = np.column_stack([*numeric, by_city, by_season])
    coeff, model, errors = fit(x, y)
    coeff.insert(0, "변수", ["상수",*predictors,*by_city.columns,*by_season.columns])
    model["개월"] = int(frame["연월"].nunique())
    if keep_residuals:
        return coeff, model, pd.DataFrame({"연월":frame["연월"], "적합값":y-errors, "잔차":errors})
    return coeff, model


def focus_result(label, coeff, model, variable):
    result = coeff.loc[coeff["변수"].eq(variable)].iloc[0].to_dict()
    result["추정 가격차(%)"] = 100*np.expm1(result["계수"])
    return {"모형":label, **model, **result}


def descriptives(main, assigned):
    names = [PRICE,UNIT,"전용면적","건물연령","층수"]
    overall = main[names].agg(["count","mean","std","median","min","max"]).T
    overall.columns = ["건수","평균","표준편차","중앙값","최소","최대"]
    save("01_기술통계",overall.rename_axis("변수").reset_index())
    save("02_시군별_기술통계",main.groupby("시군")[UNIT].agg(["size","mean","std","median","min","max"]).reset_index())
    for label, (variable, edges, labels) in BANDS.items():
        main[label] = pd.cut(main[variable], edges, labels=labels)
    group = main.groupby([RATE,"시군",*BANDS],observed=True)[UNIT]
    save("03_금리_시군_면적_연식_층수",group.agg(["size","mean","std","median","min","max"]).reset_index())
    by_month = main.groupby("연월").agg(거래건수=(UNIT,"size"), 대표가격=(UNIT,"median"),
                                          금리=(RATE,"first"), 평균가격=(UNIT,"mean"))
    save("04_월별_가격과_기준금리",by_month.reset_index())
    overlap = main["연월"].between(pd.Period("2018-01"),pd.Period("2018-10"))
    comparison = pd.concat([main.loc[overlap],assigned],ignore_index=True)
    save("05_지정자료와_상세자료",comparison.groupby(["연월","출처"])[UNIT].agg(["size","median","mean"]).reset_index())
    return by_month, overlap


def monthly_regressions(month):
    price = month["대표가격"].to_numpy()
    rate = month["금리"].to_numpy()
    levels = np.column_stack([np.ones(len(month)),rate])
    season = pd.get_dummies(month.index.month[1:],drop_first=True,dtype=float)
    differences = np.column_stack([np.ones(len(month)-1),np.diff(rate),season])
    rows = []
    for label, values, inputs, names, r in [
        ("월별 수준",np.log(price),levels,["상수",RATE],np.corrcoef(price,rate)[0,1]),
        ("월별 변화",np.diff(np.log(price)),differences,["상수","전월 말 금리의 월간 변화(%p)",*season.columns],
         np.corrcoef(np.diff(np.log(price)),np.diff(rate))[0,1]),
    ]:
        coefficients, model, _ = fit(inputs,values)
        coefficients.insert(0,"변수",names)
        rows.append({**focus_result(label,coefficients,model,names[1]),"Pearson r":r})
    save("06_월별_피어슨과_최소제곱",pd.DataFrame(rows))
    return rows


def anova_and_pairs(main):
    same = main.loc[main[RATE].eq(1.5)]
    area_filter = main["전용면적"].gt(60) & main["전용면적"].le(85)
    age_filter = main["건물연령"].between(10,19)
    cities = main["시군"].isin(["용인시","화성시","수원시"])
    three = main.loc[main[RATE].eq(1.5) & area_filter & age_filter & cities & main["층수"].gt(0)]
    comparisons = [
        ("같은 금리 · 시군",three,"시군"),
        ("같은 금리 · 연식",same.loc[area_filter.loc[same.index]],"연식구간"),
        ("같은 금리 · 층수",three,"층수구간"),
        ("같은 금리 · 면적",same.loc[age_filter.loc[same.index]],"면적구간"),
        ("같은 면적·연식 · 금리",main.loc[area_filter & age_filter],RATE),
        *[(f"전체 · {label}",main,col) for label,col in
          [("시군","시군"),("연식","연식구간"),("층수","층수구간"),("면적","면적구간")]],
    ]
    rows, detail = [], []
    for label, frame, column in comparisons:
        groups = [(key,series.to_numpy()) for key, series in frame.groupby(column,observed=True)[UNIT] if len(series)>=2]
        log_groups = [np.log(group) for _,group in groups]
        combined = np.concatenate(log_groups)
        center = combined.mean()
        ssb = sum(len(group)*(group.mean()-center)**2 for group in log_groups)
        sst = float(np.sum((combined-center)**2))
        test = stats.f_oneway(*log_groups)
        rows.append({"비교":label,"거래수":len(combined),"집단수":len(groups),
                     "집단 간 자유도":len(groups)-1,"집단 내 자유도":len(combined)-len(groups),
                     "집단 간 제곱합":ssb,"총제곱합":sst,
                     "F":test.statistic,"p":p_display(test.pvalue),"η²":ssb/sst})
        detail.extend({"비교":label,"집단":key,"거래수":len(group),
                       "중앙값(만원/㎡)":np.median(group),"평균(만원/㎡)":np.mean(group)}
                      for key,group in groups)
    save("07_일원분산분석과_에타제곱",pd.DataFrame(rows))
    save("08_분산분석_집단별_기술통계",pd.DataFrame(detail))
    pairs, trades = build_city_pairs(main.assign(연월=main["연월"].astype(str)))
    delta = pairs.iloc[:,-1].to_numpy()
    test = stats.ttest_1samp(delta,0)
    ci = test.confidence_interval()
    paired = {"시군수":len(delta),"단지·면적 조합":int(pairs.iloc[:,0].sum()),"대상 거래수":trades,
              "평균 차이(만원/㎡)":float(delta.mean()),"t":float(test.statistic),"p":p_display(test.pvalue),
              "95% 하한":float(ci.low),"95% 상한":float(ci.high)}
    save("09_층수_대응표본_t검정",pd.DataFrame([paired]))
    save("10_층수_시군별_짝",pairs.reset_index())
    return rows, paired


def basic_regressions(main, assigned, overlap):
    variables = [RATE,"로그면적","건물연령","층수",TIME]
    complete = main.dropna(subset=NEEDED)
    coeff, model, residual = fit_trade(complete,variables,keep_residuals=True)
    save("11_기본_다중회귀_전체계수",coeff)
    rows = [focus_result("기본 선형",coeff,model,RATE)]
    flags = ["중복정리대상","이상치후보"]
    swapped = pd.concat([main.loc[~overlap],assigned],ignore_index=True).dropna(subset=NEEDED)
    for name, frame, inputs in [
        ("중복 정리 대상 제외",complete.loc[~complete[flags[0]]],variables),
        ("이상치 후보 제외",complete.loc[~complete[flags[1]]],variables),
        ("중복·이상치 후보 제외",complete.loc[complete["민감도분석포함"]],variables),
        ("지상층만",complete.loc[complete["층수"].gt(0)],variables),
        ("2018년 겹치는 기간 지정 표본으로 교체",swapped,variables),
        ("시간 추세 제외",complete,variables[:-1]),
        ("시간 추세 제곱 추가",complete,[*variables,SQUARE]),
        ("당월 말 금리 적용",complete,["당월말기준금리(%)",*variables[1:]]),
    ]:
        result, meta = fit_trade(frame,inputs)
        rows.append(focus_result(name,result,meta,inputs[0]))
    month = residual.groupby("연월")["잔차"].agg(["mean","std","size"])
    fit_bins = residual.groupby(pd.qcut(residual["적합값"],4,labels=["하위 25%","25~50%","50~75%","상위 25%"]),observed=True)["잔차"]
    save("12_기본_회귀_표본과_추세_비교",pd.DataFrame(rows))
    save("13_잔차_월별",month.reset_index())
    save("14_잔차_적합값구간별",fit_bins.agg(["mean","std","size"]).reset_index())
    return rows, residual, float(month["mean"].corr(month["mean"].shift(1)))


def credit_regressions(main):
    matching = pd.read_csv(INPUT/"규제지역_거래매칭.zip",usecols=[*KEY,REGION,"공통표본"])
    common = main.merge(matching,on=KEY,validate="one_to_one")
    assert len(common)==len(main)
    common = common.loc[common["공통표본"]].copy()
    assert len(common)==660900 and common[REGION].isin([0,1]).all()
    bis = pd.read_csv(INPUT/"BIS_한국_가계부문DSR_2016Q4_2022Q2.csv")
    assert bis["BORROWERS_CTY"].eq("KR").all() and bis["DSR_BORROWERS"].eq("H").all()
    dsr_values = pd.Series(bis["OBS_VALUE"].to_numpy(),index=pd.PeriodIndex(bis["TIME_PERIOD"],freq="Q"))
    common[DSR] = (pd.PeriodIndex(common["연월"]).asfreq("Q")-1).map(dsr_values)
    mort = pd.read_csv(INPUT/"ECOS_주택담보대출금리_201612_202205.csv")
    mortgage = pd.Series(mort.iloc[:,1].to_numpy(),index=pd.PeriodIndex(mort["연월"],freq="M"))
    common[MORT] = (common["연월"]-1).map(mortgage)
    assert common[[DSR,MORT]].notna().all().all()
    base = ["로그면적","건물연령","층수",TIME]
    controls = [*POLICY,REGION]
    rows = []
    for rate in (RATE,MORT):
        for trend, extra in [("선형",[]),("선형 + 제곱항",[SQUARE])]:
            for name, additional in [("기본",[]),("DSR 정책시점",POLICY),("정책시점과 규제지역",controls),
                                     ("정책시점·규제지역·BIS DSR",[*controls,DSR])]:
                coeff, model = fit_trade(common,[rate,*base,*extra,*additional])
                for focus in [rate,*additional]:
                    rows.append({"금리":rate,"시간 추세":trend,**focus_result(name,coeff,model,focus)})
    save("15_기준금리_주담대금리_규제지역_BIS_DSR",pd.DataFrame(rows))

    monthly, annual = extract()
    save("16_HF_LTV_DTI_구간별금액과비중",pd.DataFrame([
        *({"집계":"연간 또는 1~5월",**row} for row in summary_rows(annual)),
        *({"집계":"월별",**row} for row in summary_rows(monthly)),
    ]))
    index = pd.PeriodIndex(list(monthly),freq="M")+1
    share_table = pd.DataFrame({LTV:[share(period["LTV"],[-1]) for period in monthly.values()],
                                DTI:[share(period["DTI"],[-2,-1]) for period in monthly.values()]},index=index)
    short = common.join(share_table,on="연월",how="inner",validate="many_to_one")
    assert len(short)==300497 and short["연월"].nunique()==26
    assert short["연월"].min()==pd.Period("2020-04") and short["연월"].max()==pd.Period("2022-05")
    short_rows = []
    for trend, extra in [("선형",[]),("선형 + 제곱항",[SQUARE])]:
        before = None
        for label, add in [("기준 모형",[]),("LTV 추가",[LTV]),("DTI 추가",[DTI]),("LTV·DTI 추가",[LTV,DTI])]:
            coeff, model = fit_trade(short,[RATE,*base,*extra,*controls,DSR,*add])
            for focus in [RATE,*add]:
                r = focus_result(label,coeff,model,focus)
                if before is None:
                    before = r["추정 가격차(%)"]
                r["기준모형 대비(%p)"] = r["추정 가격차(%)"]-before if focus==RATE else np.nan
                short_rows.append({"시간 추세":trend,**r})
    save("17_LTV_DTI_전월비중_보조회귀",pd.DataFrame(short_rows))
    return rows, short_rows


def event_prices(month, official):
    events = official.diff().dropna()
    detail = []
    for date, change in events.items():
        base = date.to_period("M")
        for h in (1,3,6,12):
            target = base+h
            prior = month.loc[base,"대표가격"]
            subsequent = month["대표가격"].get(target,np.nan)
            detail.append({"변경일":date.date(),"구분":"인상" if change>0 else "인하",
                           "금리변경폭(%p)":change,"기준월":base,"경과개월":h,"비교월":target,
                           "기준가격":prior,"비교가격":subsequent,"가격변화율(%)":100*(subsequent/prior-1)})
    frame = pd.DataFrame(detail)
    save("18_인상_인하_후_1_3_6_12개월_상세",frame)
    def summarize(data):
        return data.groupby(["경과개월","구분"])["가격변화율(%)"].agg(관측수="count",평균="mean",중앙값="median").reset_index()
    all_events = summarize(frame)
    save("19_인상_인하_후_가격_기술통계",all_events)
    save("20_12개월_공통_결정의_가격_기술통계",summarize(frame.loc[frame["기준월"]+12<=month.index.max()]))
    return all_events.to_dict("records")


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    trades, assigned, dates = load_trades()
    month, overlap = descriptives(trades,assigned)
    slope = monthly_regressions(month)
    groups, pairs = anova_and_pairs(trades)
    basic, residual, lag_r = basic_regressions(trades,assigned,overlap)
    credit, short = credit_regressions(trades)
    events = event_prices(month,dates)
    scenario = [
        {"모형":r["모형"],"시간 추세":r.get("시간 추세","선형"),
         "금리 차이(%p)":change,"추정 가격 차이(%)":100*np.expm1(r["계수"]*change)}
        for r in [basic[0],*[x for x in credit if x["금리"]==RATE and x["변수"]==RATE and x["모형"]=="정책시점·규제지역·BIS DSR"]]
        for change in [-1,-.5,-.25,.25,.5,1]
    ]
    save("21_금리차이_0_25_0_5_1pp_가격환산",pd.DataFrame(scenario))
    chart_input = residual.sample(n=5000, random_state=20261203)
    save("22_적합값과_잔차_그래프용_표본",chart_input.reset_index(drop=True))
    summary = {"월별":slope,"ANOVA":groups,"대응":pairs,"기본":basic,"인접월_평균잔차_r":lag_r,
               "대출":credit,"단기":short,"이벤트":events}
    (OUT/"발표용_수치.json").write_text(
        json.dumps(summary,ensure_ascii=False,indent=2,default=lambda n: n.item()),encoding="utf-8")
    print(f"재분석 완료 {len(trades):,}건 · 회귀 {basic[0]['관측수']:,}건 · 단기 {short[0]['관측수']:,}건")


if __name__ == "__main__":
    main()
