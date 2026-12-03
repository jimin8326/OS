import numpy as np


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
