"""Compare BOK policy rates and ECOS mortgage rates on the same apartment transactions."""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

from 대출규제_추가분석 import (
    AGE, AREA, CITY, FLOOR, PRICE, RATE, build_calendar, fit, make_moments, read_data, read_phases,
)


MORTGAGE = '전월주택담보대출금리(%)'
CURRENT_MORTGAGE = '당월주택담보대출금리(%)'
RATE_VALUE = '주택담보대출금리(%)'
REGION = '규제지역'
START_MONTH = '2016-12'
END_MONTH = '2022-05'
STAT_CODE = '121Y006'
ITEM_CODE = 'BECBLA0302'
KEYS = ['원본파일', '원본행']
TRANSACTION_FIELDS = ['연월', RATE, PRICE, AREA, AGE, FLOOR, CITY]
REGION_NAME = '01_거래별_규제지역_매칭.csv'
ECOS_ENDPOINT = 'https://ecos.bok.or.kr/api/StatisticSearch/sample/json/kr'


def fetch_rates():
    """Read the public ECOS series using the sample API's 10-row pages."""
    months = pd.period_range(START_MONTH, END_MONTH, freq='M')
    start, end = months[0].strftime('%Y%m'), months[-1].strftime('%Y%m')
    rows = []
    for first in range(1, len(months) + 1, 10):
        last = min(first + 9, len(months))
        url = f'{ECOS_ENDPOINT}/{first}/{last}/{STAT_CODE}/M/{start}/{end}/{ITEM_CODE}'
        with urlopen(url, timeout=12) as response:
            table = json.load(response)['StatisticSearch']
        page = table['row']
        if int(table['list_total_count']) != len(months) or len(page) != last - first + 1:
            raise ValueError(f'ECOS에서 예상과 다른 건수를 반환했습니다. 조회 행 {first}~{last}')
        rows.extend(page)
    for row in rows:
        if (row['STAT_CODE'], row['ITEM_CODE1'], row['ITEM_NAME1'], row['UNIT_NAME']) != (
            STAT_CODE, ITEM_CODE, '주택담보대출', '연리%'
        ):
            raise ValueError('ECOS 통계표·항목·단위가 예상과 다릅니다.')
    return pd.DataFrame({'연월': [f'{row["TIME"][:4]}-{row["TIME"][4:]}' for row in rows],
                         RATE_VALUE: [float(row['DATA_VALUE']) for row in rows]})


def validate_rates(series):
    expected = pd.period_range(START_MONTH, END_MONTH, freq='M').astype(str)
    if series['연월'].tolist() != expected.tolist():
        raise ValueError('ECOS 금리의 월이 빠졌거나 순서가 다릅니다.')
    if not np.isfinite(series[RATE_VALUE]).all() or not series[RATE_VALUE].gt(0).all():
        raise ValueError('ECOS 금리에 결측 또는 0 이하의 비율이 있습니다.')
    assert np.isclose(series.set_index('연월').at['2022-04', RATE_VALUE], 3.90)


def read_common_sample(data_path, geography_path):
    transaction_data = read_data(data_path, [*TRANSACTION_FIELDS, *KEYS])
    columns = [*KEYS, '연월', CITY, REGION, '공통표본']
    with ZipFile(geography_path) as archive:
        with archive.open(REGION_NAME) as member:
            geography = pd.read_csv(member, usecols=columns, encoding='utf-8-sig', low_memory=False)
    joined = transaction_data.merge(geography, on=KEYS, how='outer', suffixes=('', '_분류'),
                                    validate='one_to_one', indicator=True)
    assert len(joined) == 710386 and joined['_merge'].eq('both').all()
    for name in ('연월', CITY):
        assert joined[name].eq(joined[f'{name}_분류']).all()
    selected = joined['공통표본']
    assert selected.eq(joined[TRANSACTION_FIELDS].notna().all(axis=1) & joined[REGION].isin([0, 1])).all()
    common = joined.loc[selected, [*TRANSACTION_FIELDS, REGION]].copy()
    assert len(common) == 660900
    return common


def join_mortgage_rates(common, source):
    by_month = source.set_index('연월')[RATE_VALUE]
    months = pd.PeriodIndex(common['연월'], freq='M')
    common[MORTGAGE] = (months - 1).astype(str).map(by_month)
    common[CURRENT_MORTGAGE] = months.astype(str).map(by_month)
    assert common[[MORTGAGE, CURRENT_MORTGAGE]].notna().all().all()
    assert common.groupby('연월')[[MORTGAGE, CURRENT_MORTGAGE]].nunique().eq(1).all().all()
    assert common.loc[common['연월'].eq('2022-05'), MORTGAGE].eq(3.9).all()
    monthly = (common.groupby('연월', sort=True, as_index=False)
               .agg(거래수=(PRICE, 'size'), 규제지역거래수=(REGION, 'sum'),
                    **{column: (column, 'first') for column in (RATE, MORTGAGE, CURRENT_MORTGAGE)}))
    assert len(monthly) == 65 and monthly['거래수'].sum() == len(common)
    return monthly


def compare_models(common, calendar):
    periods = np.ones(len(calendar), dtype=bool)
    stages = ['1단계 이후', '2단계 이후']
    trend_cases = [('선형', []), ('선형+제곱항', ['시간추세제곱'])]
    policy_cases = [('기존', []), ('DSR 시점', stages), ('DSR 시점+규제지역', [*stages, REGION])]
    rows = []
    for rate_column in (RATE, MORTGAGE):
        moments = make_moments(common, calendar, extra_columns=(REGION,), rate_column=rate_column)
        for trend_name, trend in trend_cases:
            for policy_name, policies in policy_cases:
                variables = trend + policies
                name = f'{trend_name} · {policy_name}'
                results = fit(moments, name, periods, variables, 3, rate_column=rate_column)
                rate_row = results[0]
                assert rate_row['변수'] == rate_column
                rate_row.update({'시간추세': trend_name, '정책통제': policy_name})
                rows.append(rate_row)
    output = pd.DataFrame(rows)
    assert len(output) == 12 and output['거래수'].eq(len(common)).all() and output['개월수'].eq(65).all()
    replay = output.loc[output['변수'].eq(RATE) & output['정책통제'].eq('DSR 시점+규제지역')].reset_index(drop=True)
    np.testing.assert_allclose(replay['추정가격차(%)'], [-11.5860757, -2.6498147], atol=1e-5)
    np.testing.assert_allclose(replay['p값'], [3.977176e-07, .4933646], rtol=1e-6)
    return output[['모형', '시간추세', '정책통제', *[column for column in output.columns
                                                     if column not in ('모형', '시간추세', '정책통제')]]]


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    if args.refresh:
        series = fetch_rates()
        validate_rates(series)
        series.to_csv(args.ecos, index=False, encoding='utf-8-sig', float_format='%.2f')
    else:
        series = pd.read_csv(args.ecos, encoding='utf-8-sig', dtype={'연월': str})
        validate_rates(series)
    common = read_common_sample(args.data, args.geography)
    monthly = join_mortgage_rates(common, series)
    calendar = build_calendar(common, read_phases(args.dsr))
    results = compare_models(common, calendar)
    monthly.to_csv(args.out/'01_월별_기준금리와_주택담보대출금리.csv', index=False,
                   encoding='utf-8-sig', float_format='%.2f')
    results.to_csv(args.out/'02_금리별_회귀비교.csv', index=False, encoding='utf-8-sig', float_format='%.10g')
    print(monthly[[RATE, MORTGAGE]].corr().to_string())
    print(results[['변수', '모형', '추정가격차(%)', '95%하한(%)', '95%상한(%)', 'p값', 'R2']].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('경기도_아파트_기준금리_분석.zip'))
    parser.add_argument('--geography', type=Path, default=Path('경기도_아파트_규제지역_추가분석.zip'))
    parser.add_argument('--dsr', type=Path, default=Path('대출규제이력_입력.xlsx'))
    parser.add_argument('--ecos', type=Path, default=Path('ECOS_주택담보대출금리_201612_202205.csv'))
    parser.add_argument('--out', type=Path, default=Path('주택담보대출금리_추가분석_결과'))
    parser.add_argument('--refresh', action='store_true', help='공개 ECOS API에서 금리 원자료 다시 받기')
    run(parser.parse_args())
