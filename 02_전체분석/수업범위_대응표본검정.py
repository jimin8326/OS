from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import t


DATA = Path(__file__).resolve().with_name("아파트매매_기준금리_분석용.csv")
OUT = DATA.parent / "표"
MONTH = "2018-01"
PAIR_KEY = ["시군", "단지명", "도로명", "건축년도", "전용면적"]


def build_city_pairs(data):
    selected = data.loc[
        data["연월"].eq(MONTH)
        & data["전월말기준금리(%)"].eq(1.5)
        & data["전용면적"].gt(60) & data["전용면적"].le(85)
        & data["건물연령"].between(10, 19)
        & data["층수"].between(1, 10)
        & ~data["중복정리대상"]
    ].dropna(subset=PAIR_KEY + ["㎡당금액"]).copy()
    selected["층_구분"] = np.where(selected["층수"].le(5), "1~5층", "6~10층")
    matched = selected.groupby(PAIR_KEY + ["층_구분"])["㎡당금액"].median().unstack()
    matched = matched[["1~5층", "6~10층"]].dropna()
    cities = matched.groupby("시군").agg(
        **{
            "짝지은_단지면적_수": ("1~5층", "size"),
            "1~5층_중앙값의_평균(만원/㎡)": ("1~5층", "mean"),
            "6~10층_중앙값의_평균(만원/㎡)": ("6~10층", "mean"),
        }
    )
    cities["차이_6~10층_빼기_1~5층(만원/㎡)"] = (
        cities["6~10층_중앙값의_평균(만원/㎡)"] - cities["1~5층_중앙값의_평균(만원/㎡)"]
    )
    return cities, len(selected)


def main():
    columns = PAIR_KEY + ["연월", "층수", "건물연령", "전월말기준금리(%)", "㎡당금액", "중복정리대상"]
    data = pd.read_csv(DATA, usecols=columns, encoding="utf-8-sig")
    cities, n_trades = build_city_pairs(data)
    diff = cities["차이_6~10층_빼기_1~5층(만원/㎡)"]
    n = len(diff)
    avg = diff.mean()
    se = diff.std(ddof=1) / np.sqrt(n)
    stat = avg / se
    tcrit = t.ppf(0.975, n - 1)
    result = {
        "cities": n,
        "matched_groups": int(cities["짝지은_단지면적_수"].sum()),
        "eligible_trades": n_trades,
        "low": cities["1~5층_중앙값의_평균(만원/㎡)"].mean(),
        "high": cities["6~10층_중앙값의_평균(만원/㎡)"].mean(),
        "average_difference": avg,
        "sd": diff.std(ddof=1),
        "se": se,
        "t": stat,
        "df": n - 1,
        "p": 2 * t.sf(abs(stat), n - 1),
        "ci": [avg - tcrit * se, avg + tcrit * se],
        "positive": int(diff.gt(0).sum()),
        "negative": int(diff.lt(0).sum()),
    }
    assert np.isclose(result["high"] - result["low"], avg)
    cities.to_csv(
        OUT / "수업범위_층수_대응표본_t검정.csv", encoding="utf-8-sig", float_format="%.10f"
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
