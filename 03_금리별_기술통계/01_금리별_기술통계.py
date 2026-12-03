"""Summarize Gyeonggi apartment sales within exact prior-month BOK rate levels."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


RATE = '전월말기준금리(%)'
PRICE = '거래금액'
UNIT = '㎡당금액'
AREA = '면적구간'
AGE = '연식구간'
FLOOR = '층수구간'
CITY = '시군'
COUNT = '거래건수'
MEDIAN = '㎡당_중앙값(만원/㎡)'
AREA_LEVELS = ['60㎡ 이하', '60~85㎡', '85~102㎡', '102㎡ 초과']
AGE_LEVELS = ['0~9년', '10~19년', '20~29년', '30년 이상']
FLOOR_LEVELS = ['0층 이하 표기', '1~5층', '6~10층', '11~20층', '21층 이상']
DATA_NAME = '아파트매매_기준금리_분석용.csv'
ZIP_NAME = '경기도_아파트_기준금리_분석.zip'
MIN_N = 30
FOCUS_RATE = 1.50


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, help=f'이전 분석 ZIP 또는 {DATA_NAME}')
    parser.add_argument('--out', type=Path, default=Path('금리별_기술통계_결과'), help='저장할 폴더')
    return parser.parse_args()


def read_sales(path):
    columns = ['연월', RATE, CITY, '전용면적', '건물연령', '층수', PRICE, UNIT]
    if path.suffix.lower() == '.zip':
        with ZipFile(path) as archive:
            members = [name for name in archive.namelist() if name.rsplit('/', 1)[-1] == DATA_NAME]
            if len(members) != 1:
                raise ValueError(f'ZIP에서 {DATA_NAME} 파일을 하나만 찾을 수 있어야 합니다.')
            with archive.open(members[0]) as member:
                return pd.read_csv(member, usecols=columns, encoding='utf-8-sig')
    return pd.read_csv(path, usecols=columns, encoding='utf-8-sig')


def enrich(sales):
    required = [RATE, CITY, '전용면적', '층수', PRICE, UNIT, '연월']
    if sales[required].isna().any().any():
        raise ValueError('기본 분석에 필요한 변수에 결측이 있습니다.')
    if (sales[['전용면적', PRICE, UNIT]] <= 0).any().any() or sales['건물연령'].lt(0).any():
        raise ValueError('금액, 면적 또는 연식에 범위를 벗어난 값이 있습니다.')
    if sales.groupby('연월')[RATE].nunique().gt(1).any():
        raise ValueError('같은 연월에 서로 다른 전월 말 기준금리가 있습니다.')
    sales[AREA] = pd.cut(sales['전용면적'], [0, 60, 85, 102, np.inf], labels=AREA_LEVELS)
    sales[AGE] = pd.cut(sales['건물연령'], [0, 10, 20, 30, np.inf], labels=AGE_LEVELS, right=False)
    sales[FLOOR] = pd.cut(sales['층수'], [-np.inf, 0, 5, 10, 20, np.inf], labels=FLOOR_LEVELS)
    return sales


def price_summary(sales, keys):
    measures = {COUNT: (PRICE, 'size'), '관측개월수': ('연월', 'nunique')}
    metrics = [('평균', 'mean'), ('표준편차', 'std'), ('중앙값', 'median'), ('최솟값', 'min'), ('최댓값', 'max')]
    for source, label, unit in [(PRICE, '거래금액', '만원'), (UNIT, '㎡당', '만원/㎡')]:
        for display, operation in metrics:
            measures[f'{label}_{display}({unit})'] = (source, operation)
    result = sales.groupby(keys, observed=True).agg(**measures).reset_index()
    result['30건_미만'] = result[COUNT].lt(MIN_N)
    return result


def distribution(sales):
    levels = [.10, .25, .50, .75, .90]
    grouped = sales.groupby(RATE, observed=True)[UNIT]
    result = grouped.quantile(levels).unstack().rename(columns={q: f'P{round(q*100):02}' for q in levels})
    result[COUNT] = grouped.size()
    return result.reset_index()


def all_metrics(sales):
    labels = {PRICE:'만원', UNIT:'만원/㎡', '전용면적':'㎡', '건물연령':'년', '층수':'층'}
    rows = []
    for group, data in [('전체', sales), *sales.groupby(RATE, sort=True)]:
        for variable, unit in labels.items():
            x = data[variable]
            rows.append({'금리구분':group if isinstance(group, str) else f'{group:.2f}%', '변수':variable, '단위':unit,
                         '유효건수':x.count(), '결측건수':x.isna().sum(), '평균':x.mean(), '표준편차':x.std(),
                         '중앙값':x.median(), '최솟값':x.min(), '최댓값':x.max()})
    return pd.DataFrame(rows)


def export_csv(frame, path):
    frame.to_csv(path, index=False, encoding='utf-8-sig', float_format='%.9g')


def generate_stats(source, out):
    sales = enrich(read_sales(source))
    tables = out / '표'
    tables.mkdir(parents=True, exist_ok=True)
    rate_summary = price_summary(sales, [RATE])
    rate_months = sales.groupby([RATE, '연월'], observed=True).size().rename(COUNT).reset_index()
    area_age = price_summary(sales, [RATE, AREA, AGE])
    comparable = sales.loc[sales[AREA].eq(AREA_LEVELS[1]) & sales[AGE].eq(AGE_LEVELS[1])]
    city_floor = price_summary(comparable, [RATE, CITY, FLOOR])
    city_rate = price_summary(comparable, [RATE, CITY])
    full = price_summary(sales, [RATE, CITY, AREA, AGE, FLOOR])
    outputs = [
        (rate_summary, '01_금리별_거래가격.csv'),
        (all_metrics(sales), '02_전체와_금리별_기술통계.csv'),
        (rate_months, '03_금리별_관측연월과_거래건수.csv'),
        (distribution(sales), '04_금리별_단위가격_분위수.csv'),
        (area_age, '05_금리별_면적과_건물연식.csv'),
        (city_floor, '06_동일면적연식의_금리별_시군과_층수.csv'),
        (city_rate, '07_동일면적연식의_금리별_시군.csv'),
        (full, '08_금리_시군_면적_연식_층수_교차표.csv'),
    ]
    for frame, name in outputs:
        export_csv(frame, tables/name)

    focus = sales.loc[sales[RATE].eq(FOCUS_RATE)]
    focus_typical = comparable.loc[comparable[RATE].eq(FOCUS_RATE)]
    month_series = rate_months.loc[rate_months[RATE].eq(FOCUS_RATE), '연월']
    top_three = focus_typical[CITY].value_counts().head(3).index.to_list()
    size_age_focus = area_age.loc[area_age[RATE].eq(FOCUS_RATE) & area_age[COUNT].ge(MIN_N)].set_index([AREA,AGE])
    focus_cells = []
    for a in AGE_LEVELS:
        cell = size_age_focus.loc[(AREA_LEVELS[1],a)] if (AREA_LEVELS[1],a) in size_age_focus.index else None
        if cell is not None:
            focus_cells.append(f'  - {a} {cell[MEDIAN]:,.1f}만 원/㎡ (n={int(cell[COUNT]):,})')
    focus_text = '\n'.join(focus_cells)
    rate_rows = '\n'.join(f'{r[RATE]:.2f}% | {int(r["관측개월수"])}개월 | {int(r[COUNT]):,}건 | {r[MEDIAN]:,.1f}만 원/㎡'
                          for r in rate_summary.to_dict('records'))
    summary = f'''PPT용 | 같은 기준금리에서 본 경기도 아파트 거래가격

분석 기준
- 2017년 1월~2022년 5월 경기도 아파트 거래 {len(sales):,}건. 기준금리는 각 거래월의 전월 말 값이다.
- 금리의 실제 6개 수준을 각각 묶었다. ㎡당 가격은 거래금액(만원) ÷ 전용면적(㎡)이며, 그래프는 주로 중앙값이다.
- 면적은 60 이하 / 60 초과~85 이하 / 85 초과~102 이하 / 102 초과㎡로 구분했다. 연식은 0~9 / 10~19 / 20~29 / 30년 이상이다.
- 0층 이하 표기는 표에서 별도 범주다. 연식이 없는 {sales['건물연령'].isna().sum():,}건은 연식으로 나누는 표에서만 제외했다.
- 가격의 표준편차는 표본표준편차다. 교차표는 작은 집단도 남기고 표시하며, 그래프 02~04는 30건 이상인 집단을 비교한다.

금리별 가격 분포 (그래프 01)
금리 | 관측월 수 | 거래건수 | ㎡당 가격 중앙값
{rate_rows}
상자는 가운데 50%, 가로선은 중앙값, 수염은 10~90백분위수다. 금리마다 관측된 달과 거래 구성이 다르다.

금리·면적·연식을 함께 비교 (그래프 02)
1.50%에 해당하는 자료는 {len(focus):,}건, {len(month_series)}개월이다. 같은 1.50%에서 60㎡ 초과~85㎡ 이하로 맞추면 연식별 중앙값은 다음과 같다.
{focus_text}
이 표에는 시군이나 단지의 입지 구성 차이도 반영된다.

지역과 층수를 함께 비교 (그래프 03)
전월 말 금리 1.50%, 면적 60㎡ 초과~85㎡ 이하, 연식 10~19년으로 유지했다. 이 조건을 충족하는 거래는 {len(focus_typical):,}건이다. 그중 거래가 많은 {', '.join(top_three)}의 지상층 층수 구간별 ㎡당 가격 중앙값을 비교했다.

같은 면적·연식에서 지역과 금리 수준 비교 (그래프 04)
면적과 연식 조건을 그래프 03과 같이 둔 상태에서 거래 건수 상위 시군의 금리별 중앙값을 표시했다. 금리가 낮거나 높았던 시기의 지역·거래 구성과 시장 상황이 함께 반영된 기술통계다.

해석
금리 수준이 같은 집단 안에서 조건별 가격을 비교할 수 있다. 여러 연월에 같은 금리가 반복되므로 정책과 경기 상황은 달라질 수 있고, 다른 금리 수준 사이의 가격 차이에는 시기 차이가 섞인다. 집계 결과는 유형별 거래 분포를 보여준다.
'''
    (out/'PPT용_기술통계_해석.txt').write_text(summary, encoding='utf-8-sig')
    print(rate_summary[[RATE, '관측개월수', COUNT, MEDIAN]].round(2).to_string(index=False))
    print(f'기술통계 표 {len(outputs)}개와 발표용 해석 저장: {out}')


def main():
    args = parse_args()
    source = args.input
    if source is None:
        source = Path(DATA_NAME) if Path(DATA_NAME).exists() else Path(ZIP_NAME)
    if not source.is_file():
        raise SystemExit(f'입력 파일을 찾을 수 없습니다. --input으로 기존 분석 ZIP 또는 {DATA_NAME}을 지정하세요.')
    generate_stats(source, args.out)


if __name__ == '__main__':
    main()
