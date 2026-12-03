from pathlib import Path
import json
import re

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
WORK = BASE/"입력/HF_간행물표"
OUT = BASE/"분포"
BANDS = {
    "LTV": ["35% 이하","35~40%","40~45%","45~50%","50~55%","55~60%","60~65%","65% 초과"],
    "DTI": ["10% 이하","10~20%","20~30%","30~40%","40~50%","50% 초과"],
}
FILE_CONFIG = {
    "2022a": ("통권 제26호", "2022-03", 103, "503051", "87551"),
    "2022b": ("통권 제28호", "2022-09", 91, "590076", "90036"),
    "2023a": ("통권 제31호", "2023-06", 89, "591854", "90542"),
}
MONTH_LETTERS = "JFMAMJJASOND"
NUM = re.compile(r"\d[\d,]*\Z")


def data_lines(page):
    return [line.strip().split() for line in page.splitlines() if line.strip()]


def amounts(fields):
    return [int(v.replace(",", "")) for v in fields]


def read_table(file_label, indicator):
    issue, vintage, first_page, article, attachment = FILE_CONFIG[file_label]
    start = first_page + (2 if indicator == "DTI" else 0)
    pages = Path(WORK/f"hf_{file_label}_tables.txt").read_text(encoding="utf-8").split("===== PDF ")
    pages = {int(block.split(" =====\n", 1)[0]): block.split(" =====\n",1)[1] for block in pages[1:]}
    front_count = 8 if indicator == "LTV" else 6
    right_count = 10 if indicator == "LTV" else 8
    indexed, monthly, year = [], False, None
    for row in data_lines(pages[start]):
        if len(row) not in (front_count + 1, front_count + 2) or not all(NUM.fullmatch(x) for x in row):
            continue
        index, raw = row[:-front_count], row[-front_count:]
        if len(index) == 2:
            year, month = map(int, index)
            monthly = True
        elif int(index[0]) > 2000:
            assert not monthly, (file_label, indicator, row)
            year, month = int(index[0]), None
        else:
            assert monthly and year is not None
            month = int(index[0])
        indexed.append((year, month, amounts(raw)))
    tails = []
    for row in data_lines(pages[start+1]):
        if len(row) not in (right_count+1, right_count+2) or not all(NUM.fullmatch(x) for x in row[:right_count]):
            continue
        suffix = row[right_count:]
        if suffix[0] in ("Total", "합계"):
            continue
        tails.append((suffix, amounts(row[:right_count])))
    assert len(indexed) == len(tails), (file_label, indicator, len(indexed), len(tails))
    url = f"https://researcher.hf.go.kr/researcher/sub04/sub04.do?articleNo={article}&attachNo={attachment}&mode=download#page={start}"
    results = {}
    for (year, month, left), (suffix, right) in zip(indexed, tails):
        if month:
            assert suffix[0] == MONTH_LETTERS[month-1] and (len(suffix)==1 or suffix[1]==str(year))
        else:
            assert suffix == [str(year)]
        key = f"{year}-{month:02d}" if month else str(year)
        origination = (left+right)[0::2]
        total,*bins = origination
        assert len(bins)==len(BANDS[indicator]) and abs(total-sum(bins))<=5, (key,total,bins)
        assert key not in results
        results[key] = {
            "total":total,"bins":bins,"issue":issue,"vintage":vintage,"pages":f"{start}–{start+1}","url":url
        }
    return results


def share(values, indices):
    return 100 * sum(values["bins"][i] for i in indices) / values["total"]


def merge_period(lookups, period, label):
    row = {i:lookups[i][label][period] for i in BANDS}
    assert row["LTV"]["total"] == row["DTI"]["total"]
    return row


def extract():
    lookups={i:{label:read_table(label,i) for label in FILE_CONFIG} for i in BANDS}
    # Older issues use a different DTI definition in the note below the table.
    periods = pd.period_range("2020-03","2022-05",freq="M")
    monthly = {}
    for t in periods:
        key = str(t)
        if t.year == 2020:
            label = "2022a"
        elif t.year == 2021:
            label = "2022b"
        else:
            label = "2023a"
        monthly[key] = merge_period(lookups,key,label)
    annual = {str(year):merge_period(lookups,str(year), label)
              for year,label in [(2020,"2022a"),(2021,"2022b")]}
    for year in (2021,2022):
        short = [monthly[f"{year}-{month:02d}"] for month in range(1,6)]
        annual[f"{year}년 1~5월"] = {}
        for i in BANDS:
            rows = [x[i] for x in short]
            merged = {**rows[0], "total":sum(x["total"] for x in rows),
                      "bins":np.sum([x["bins"] for x in rows],axis=0).tolist()}
            annual[f"{year}년 1~5월"][i]=merged
    # Check independent source readings on the published annual and monthly tables.
    assert annual["2020"]["LTV"]["total"] == 383688
    assert annual["2021"]["LTV"]["bins"][-1] == 116316
    assert monthly["2022-05"]["DTI"]["bins"][-2:] == [1629,723]
    assert monthly["2022-05"]["LTV"]["total"] == 12673
    return monthly, annual


def summary_rows(data):
    for name, values in data.items():
        yield {
            "기간":name, "취급금액_합계(억원)":values["LTV"]["total"],
            "LTV_65%초과_비중(%)": share(values["LTV"],[-1]),
            "DTI_40%초과_비중(%)": share(values["DTI"],[-2,-1]),
            "간행물":values["LTV"]["issue"],"양수_자료_기준월":values["LTV"]["vintage"],
            "LTV_출처":values["LTV"]["url"], "DTI_출처":values["DTI"]["url"],
            **{f"{i}_{name}_금액(억원)":amt for i in BANDS
               for name,amt in zip(BANDS[i],values[i]["bins"])},
            **{f"{i}_{name}_비중(%)": share(values[i],[idx]) for i in BANDS
               for idx,name in enumerate(BANDS[i])},
        }


def main():
    monthly, annual = extract()
    export = pd.DataFrame([{"집계":"연간 또는 1~5월",**r} for r in summary_rows(annual)]
        + [{"집계":"월별",**r} for r in summary_rows(monthly)])
    export.to_csv(OUT/"HF_LTV_DTI_대출금액_구간별분포.csv",index=False,encoding="utf-8-sig",float_format="%.8f")
    preview = [{"period":key, "total":x["LTV"]["total"],
                "ltv_high":share(x["LTV"],[-1]),"dti_high":share(x["DTI"],[-2,-1]),
                "ltv_grouped":[share(x["LTV"],idx) for idx in (range(4),range(4,6),[6],[7])],
                "dti_grouped":[share(x["DTI"],idx) for idx in ([0,1],[2],[3],[4,5])]}
               for key,x in annual.items()]
    (OUT/"distribution.json").write_text(json.dumps({"periods":preview,"total_months":len(monthly)},ensure_ascii=False,indent=2),encoding="utf-8")
    print(pd.DataFrame(preview).to_string(index=False))


if __name__=="__main__":
    main()

