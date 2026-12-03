"""Compare rate estimates with and without the BIS household-sector DSR."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from 대출규제_추가분석 import RATE, build_calendar, fit, make_moments, read_phases
from 주택담보대출금리_추가분석 import (
    MORTGAGE, REGION, join_mortgage_rates, read_common_sample, validate_rates,
)


DSR = '직전분기_BIS한국가계부문DSR(%)'
POLICY_CONTROLS = ['1단계 이후', '2단계 이후', REGION]


def attach_dsr(data, monthly, source):
    dsr = pd.read_csv(source, encoding='utf-8-sig')
    if not dsr['FREQ'].eq('Q').all() or not dsr['BORROWERS_CTY'].eq('KR').all() or not dsr['DSR_BORROWERS'].eq('H').all():
        raise ValueError('BIS 한국 가계 부문 분기 데이터(Q.KR.H)가 필요합니다.')
    if not dsr['UNIT_MEASURE'].eq(367).all() or not dsr['UNIT_MULT'].eq(0).all():
        raise ValueError('BIS 금리 단위가 퍼센트가 아닙니다.')
    quarters = pd.PeriodIndex(dsr['TIME_PERIOD'], freq='Q-DEC')
    assert quarters.is_unique and quarters.is_monotonic_increasing
    values = pd.Series(dsr['OBS_VALUE'].to_numpy(float), index=quarters)
    assert np.isfinite(values).all() and values.gt(0).all()

    for frame in (data, monthly):
        previous = pd.PeriodIndex(frame['연월'], freq='M').asfreq('Q-DEC') - 1
        frame['DSR_기준분기'] = previous.astype(str)
        frame[DSR] = previous.map(values)
        assert frame[DSR].notna().all()
    assert monthly['DSR_기준분기'].nunique() == 22
    assert monthly.at[0, DSR] == 10.3 and monthly.at[len(monthly)-1, DSR] == 12


def aggregate_quarters(moments, months):
    """Aggregate month blocks before calculating HAC scores in calendar quarters."""
    quarters = pd.PeriodIndex(months, freq='M').asfreq('Q-DEC').to_numpy()
    offsets = np.flatnonzero(np.r_[True, quarters[1:] != quarters[:-1]])
    assert len(offsets) == 22
    columns, *stats = moments
    quarter_stats = [np.add.reduceat(stat, offsets, axis=0) for stat in stats]
    assert quarter_stats[-1].sum() == stats[-1].sum()
    return columns, *quarter_stats


def compare(common, calendar):
    rows = []
    for rate in (RATE, MORTGAGE):
        monthly_moments = make_moments(common, calendar, extra_columns=(REGION, DSR), rate_column=rate)
        quarter_moments = aggregate_quarters(monthly_moments, calendar['연월'])
        for name, trend in [('선형', []), ('선형+제곱항', ['시간추세제곱'])]:
            for include_dsr in (False, True):
                features = [*POLICY_CONTROLS, *trend]
                if include_dsr:
                    features.append(DSR)
                suffix = 'BIS DSR 포함' if include_dsr else 'BIS DSR 미포함'
                for unit, moments, lag in [('월', monthly_moments, 3), ('분기', quarter_moments, 1)]:
                    keep = np.ones(len(moments[-1]), dtype=bool)
                    result = fit(moments, f'{name} · {suffix}', keep, features, lag, report=(DSR,),
                                 rate_column=rate)
                    for row in result:
                        period_count = row.pop('개월수')
                        rows.append({'금리모형': rate, '시간추세': name, 'BIS_DSR포함': include_dsr,
                                     '추론단위': unit, '추론시점수': period_count, '거래개월수': len(calendar), **row})
    coefficients = pd.DataFrame(rows)
    assert coefficients['거래수'].eq(len(common)).all() and coefficients['거래개월수'].eq(65).all()
    before = coefficients.loc[~coefficients['BIS_DSR포함'] & coefficients['추론단위'].eq('월')
                              & coefficients['변수'].eq(coefficients['금리모형'])]
    np.testing.assert_allclose(before['추정가격차(%)'], [-11.586076, -2.649815, 5.034489, 8.823657], atol=1e-5)
    np.testing.assert_allclose(before['p값'], [3.977176e-07, .4933646, .2672320, .0008240871], rtol=1e-6)
    return coefficients


def summarize_hf(ltv_path, dti_path):
    profiles = (
        ('LTV 65% 초과', ltv_path, ['65 초과대출금액']),
        ('DTI 40% 초과', dti_path, ['40%초과 50%이하대출금액', '50%초과 대출금액']),
    )
    rows = []
    for name, path, high_fields in profiles:
        data = pd.read_csv(path, encoding='cp949')
        amount_fields = [column for column in data if '대출금액' in column]
        assert data[amount_fields].notna().all().all() and data[amount_fields].ge(0).all().all()
        assert '월' not in data.columns or data['월'].isna().all()
        for year in (2017, 2018, 2019):
            group = data.loc[data['연도'].eq(year), amount_fields]
            assert len(group) == 12
            total = group.sum().sum()
            high = group[high_fields].sum().sum()
            rows.append({'연도': year, '구간': name, '원자료행수': len(group),
                         '전체대출금액(원자료단위)': total, '해당구간대출금액(원자료단위)': high,
                         '해당구간_금액비중(%)': 100 * high / total})
    return pd.DataFrame(rows)


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    mortgage = pd.read_csv(args.ecos, encoding='utf-8-sig', dtype={'연월': str})
    validate_rates(mortgage)
    common = read_common_sample(args.data, args.geography)
    monthly = join_mortgage_rates(common, mortgage)
    attach_dsr(common, monthly, args.bis)
    calendar = build_calendar(common, read_phases(args.dsr))
    results = compare(common, calendar)
    monthly.to_csv(args.out/'01_월별_가계DSR_금리_연결.csv', index=False,
                   encoding='utf-8-sig', float_format='%.2f')
    results.to_csv(args.out/'02_가계DSR_포함전후_회귀.csv', index=False,
                   encoding='utf-8-sig', float_format='%.10g')
    hf = summarize_hf(args.hf_ltv, args.hf_dti)
    hf.to_csv(args.out/'03_HF_연도별_LTV_DTI_금액비중.csv', index=False,
              encoding='utf-8-sig', float_format='%.8f')
    print(results.loc[results['변수'].eq(results['금리모형']),
                      ['금리모형', '시간추세', 'BIS_DSR포함', '추론단위',
                       '추정가격차(%)', '95%하한(%)', '95%상한(%)', 'p값']].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('경기도_아파트_기준금리_분석.zip'))
    parser.add_argument('--geography', type=Path, default=Path('경기도_아파트_규제지역_추가분석.zip'))
    parser.add_argument('--dsr', type=Path, default=Path('대출규제이력_입력.xlsx'))
    parser.add_argument('--ecos', type=Path, default=Path('ECOS_주택담보대출금리_201612_202205.csv'))
    parser.add_argument('--bis', type=Path, default=Path('BIS_한국_가계부문DSR_2016Q4_2022Q2.csv'))
    parser.add_argument('--hf-ltv', type=Path, default=Path('HF_LTV_구간별_원자료.csv'))
    parser.add_argument('--hf-dti', type=Path, default=Path('HF_DTI_구간별_원자료.csv'))
    parser.add_argument('--out', type=Path, default=Path('가계DSR_민감도분석_결과'))
    run(parser.parse_args())
