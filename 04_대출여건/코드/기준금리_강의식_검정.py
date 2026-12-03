from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
from scipy.stats import f, t

from 가계DSR_민감도분석 import DSR, POLICY_CONTROLS, attach_dsr
from 주택담보대출금리_추가분석 import REGION, read_common_sample
from 대출규제_추가분석 import AREA, AGE, CITY, FLOOR, PRICE, RATE, build_calendar, make_moments, read_data, read_phases


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "02_전체분석/아파트매매_기준금리_분석용.csv"
GEOGRAPHY = ROOT / "04_대출여건/입력/규제지역_거래매칭.zip"
POLICY = ROOT / "04_대출여건/입력/대출규제이력_입력.xlsx"
BIS = ROOT / "04_대출여건/입력/BIS_한국_가계부문DSR_2016Q4_2022Q2.csv"
OUT = ROOT / "04_대출여건/결과/기준금리_강의식_검정.json"


def textbook_fit(name, bis_label, moments, added=()):
    names, gram_month, xy_month, y2_month, y_month, count_month = moments
    columns = list(range(names.index("1단계 이후"))) + [names.index(label) for label in added]
    gram_month = gram_month[:, columns][:, :, columns]
    xy_month = xy_month[:, columns]
    gram, xy = gram_month.sum(axis=0), xy_month.sum(axis=0)
    assert np.linalg.matrix_rank(gram) == len(columns)
    n = int(count_month.sum())
    k = len(columns)
    df = n-k
    rate_index = columns.index(names.index(RATE))
    beta = np.linalg.solve(gram, xy)
    sse = y2_month.sum() - xy @ beta
    tss = y2_month.sum() - y_month.sum() ** 2 / n
    sigma2 = sse / df
    standard_error = float(np.sqrt(sigma2 * np.linalg.inv(gram)[rate_index, rate_index]))
    rate = float(beta[rate_index])
    statistic = rate / standard_error
    p = float(2 * t.sf(abs(statistic), df))
    restricted = [j for j in range(k) if j != rate_index]
    xy0 = xy[restricted]
    sse0 = y2_month.sum() - xy0 @ np.linalg.solve(gram[np.ix_(restricted, restricted)], xy0)
    partial_f = (sse0 - sse) / sigma2
    np.testing.assert_allclose(partial_f, statistic ** 2, rtol=2e-8)
    np.testing.assert_allclose(f.sf(partial_f, 1, df), p, rtol=2e-6, atol=1e-90)
    monthly_residuals = (y_month - gram_month[:, 0, :] @ beta) / count_month
    lag_r = np.corrcoef(monthly_residuals[:-1], monthly_residuals[1:])[0, 1]
    return dict(name=name, bis=bis_label, n=n, months=len(count_month), df=df,
                b=rate, se=standard_error, t=statistic, f=partial_f, p=p or None,
                price_pct=100 * math.expm1(rate), r2=1 - sse/tss,
                adj_r2=1 - (sse / df)/(tss / (n-1)), lag_r=lag_r)


def main():
    phases = read_phases(POLICY)
    base = read_data(INPUT, ["연월", RATE, PRICE, AREA, AGE, FLOOR, CITY])
    base_months = build_calendar(base, phases)
    results = [textbook_fit("기본 (선형)", "미포함", make_moments(base, base_months))]
    common = read_common_sample(INPUT, GEOGRAPHY)
    common_months = build_calendar(common, phases)
    attach_dsr(common, common_months, BIS)
    moments = make_moments(common, common_months, extra_columns=(REGION, DSR))
    for name, trend in [("선형", []), ("선형 + 제곱항", ["시간추세제곱"])]:
        for bis, label in [(False, "미포함"), (True, "포함")]:
            added = [*POLICY_CONTROLS, *trend, *([DSR] if bis else [])]
            results.append(textbook_fit(name, label, moments, added))
    assert [x["n"] for x in results] == [710381]+[660900]*4
    np.testing.assert_allclose([x["b"] for x in results],
        [-0.06922385742, -0.1231407187, -0.2079421153, -0.02685555091, -0.1323150331],
        atol=1e-9)
    np.testing.assert_allclose([x["adj_r2"] for x in results],
        [0.7545858162, 0.7769765311, 0.7793711779, 0.7782973407, 0.7798912262],
        atol=1e-9)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()

