# 경기도 아파트 실거래가격과 기준금리

응용통계 팀 프로젝트입니다. 2017년 1월부터 2022년 5월까지 경기도 아파트 매매를 대상으로, 기준금리와 실거래가격의 관계를 살펴봤습니다. 금리가 같은 거래끼리도 시·군, 전용면적, 건물연식, 층수에 따라 ㎡당 가격이 어떻게 다른지 비교했습니다.

## 먼저 볼 자료

| 폴더 | 내용 |
| --- | --- |
| [01 보고서·발표](01_보고서_발표/) | LTV·DTI 분포를 보완한 보고서, 발표 PDF 14쪽, 수치 종합 엑셀 |
| [02 전체분석](02_전체분석/) | 전처리 입력, 전체분석 노트북, 상관·가설검정·회귀·잔차 진단, 금리 변경 후 1·3·6·12개월 거래가격 |
| [03 금리별 기술통계](03_금리별_기술통계/) | 같은 금리에서 면적·연식·층수·시군을 비교한 Python 코드, 통계표와 그래프 |
| [04 대출 여건](04_대출여건/) | 규제지역, 주담대 금리, BIS 가계 DSR 회귀와 HF LTV·DTI 구간별 분포의 입력·코드·결과 |
| [05 팀원 기존 결과표](05_팀원_기존결과표/) | 팀원이 공유한 가설검정·상관·회귀 결과 CSV. 같은 금리 조건의 일원분산분석 효과크기 포함 |

초기 분석 노트북과 현재 보고서는 회귀의 표준오차와 p값을 다른 방식으로 제시합니다. 발표용 표의 p값과 잔차 진단은 최신 보고서 6~7절의 설명을 함께 참고하세요. 04 폴더의 HF 월별 분포는 공사가 양수한 정책대출의 취급금액 비중입니다.

## 분석 재실행

Python 3.12에서 아래 패키지를 설치합니다. 한글 그래프에는 맑은 고딕 또는 Noto Sans CJK KR 글꼴이 필요합니다.

```sh
python -m pip install -r requirements.txt
```

1. `02_전체분석` 폴더를 작업 폴더로 열고, Jupyter에서 `기준금리_분석_최종.ipynb`의 모든 셀을 순서대로 실행합니다. 포함된 `입력/통합_전처리.csv.gz`에서 시작해 분석용 거래 CSV와 표·그래프를 생성합니다.
2. 저장소 루트로 돌아와 다음 명령을 실행합니다.

```sh
python "02_전체분석/수업범위_대응표본검정.py"
python "04_대출여건/코드/기준금리_강의식_검정.py"
python "04_대출여건/코드/HF_대출구간_분포.py"
```

3. 금리별 기술통계와 시각화 코드는 `03_금리별_기술통계` 폴더에서 실행합니다.

```sh
python "01_금리별_기술통계.py" --input "../02_전체분석/아파트매매_기준금리_분석용.csv"
python "02_금리별_시각화.py"
```

대출 여건 분석의 개별 스크립트는 `04_대출여건/코드`에 있습니다. 입력 파일 옵션은 각 스크립트에서 `--help`로 확인할 수 있습니다. 거래별 분석용 CSV는 149.9MB이며 노트북 실행으로 생성됩니다. `제공_원천자료_통합코드.ipynb`는 최초 전처리 과정의 참고본이며, 재실행하려면 전처리 이전 원천 파일이 별도로 필요합니다.

## 자료 출처

- 경기도 [과제 지정 아파트 매매 실거래 자료](https://www.data.go.kr/data/15129339/fileData.do) 및 [장기 상세자료](https://data.gg.go.kr/portal/data/service/selectServicePage.do?infId=GDJLQPFFEO8ZDSBGLHUH23174624&infSeq=1)
- 한국은행 [기준금리 추이](https://www.bok.or.kr/portal/singl/baseRate/list.do?dataSeCd=01&menuNo=200643) 및 [ECOS](https://ecos.bok.or.kr/)
- BIS [한국 가계 부문 DSR](https://data.bis.org/topics/DSR/BIS,WS_DSR,1.0/Q.KR.H)
- 한국주택금융공사 주택금융리서치 [제26호](https://researcher.hf.go.kr/researcher/sub04/sub04.do?articleNo=503051&attachNo=87551&mode=download#page=103), [제28호](https://researcher.hf.go.kr/researcher/sub04/sub04.do?articleNo=590076&attachNo=90036&mode=download#page=91), [제31호](https://researcher.hf.go.kr/researcher/sub04/sub04.do?articleNo=591854&attachNo=90542&mode=download#page=89)
