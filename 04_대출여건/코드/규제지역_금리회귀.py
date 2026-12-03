"""Match dated Gyeonggi housing restrictions and rerun the policy-rate regression."""
import argparse
from calendar import monthrange
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from zipfile import ZipFile
import re
import unicodedata

import numpy as np
import pandas as pd

from 대출규제_추가분석 import (
    AGE, AREA, CITY, FLOOR, PRICE, RATE, build_calendar, fit, make_moments, read_data, read_phases,
)


SOURCE_KEYS = ['원본파일', '원본행']
BASE_FIELDS = ['연월', RATE, PRICE, AREA, AGE, FLOOR, CITY]
ADJ = '조정대상지역'
SPEC = '투기과열지구'
REGULATED = '규제지역'
POLICY_FIELDS = [ADJ, SPEC, REGULATED]
GEO = ['구', '법정읍면동', '법정리']
KEYS = [CITY, '단지키', '도로키', '건축년도']
RAW_MEMBER = '통합_전처리.csv.gz'


def load_transaction_days(data_path):
    columns = [*SOURCE_KEYS, '연도', '월', '원본일']
    with ZipFile(data_path) as bundle:
        members = [entry for entry in bundle.namelist() if entry.rsplit('/', 1)[-1] == RAW_MEMBER]
        if len(members) != 1:
            raise ValueError(f'분석 ZIP에 {RAW_MEMBER} 한 개가 필요합니다.')
        with bundle.open(members[0]) as stream:
            return pd.read_csv(stream, compression='gzip', usecols=columns, low_memory=False)


def normal_name(value):
    return re.sub(r'[^가-힣a-z0-9]', '', unicodedata.normalize('NFKC', str(value)).casefold())


def extract_location(address, city_names):
    fields = address.split()
    if len(fields) < 3 or fields[0] != '경기도':
        return ('', '', '', '')
    city_token, *local = fields[1:]
    district = ''
    city = city_names.get(city_token, '')
    if not city:
        compact = re.fullmatch(r'(수원|성남|안양|안산|고양|용인|부천|화성)(?:시)?([가-힣]+구)', city_token)
        if not compact:
            return ('', '', '', '')
        city, district = compact[1] + '시', compact[2]
    elif local[0].endswith('구'):
        district, *local = local
    if not local or not re.fullmatch(r'[가-힣0-9]+(?:읍|면|동|가)', local[0]):
        return ('', '', '', '')
    village = local[1] if len(local) > 1 and re.fullmatch(r'[가-힣0-9]+리', local[1]) else ''
    return city, district, local[0], village


def link_geography(data, reference):
    ref = pd.read_csv(reference, dtype=str, encoding='utf-8-sig').fillna('')
    assert ref['단지종류'].eq('1').all()
    names = {city: city for city in data[CITY].unique()}
    locations = pd.DataFrame([extract_location(address, names) for address in ref['주소']],
                             columns=[CITY, *GEO], index=ref.index)
    ref = pd.concat([ref, locations], axis=1)
    ref['도로키'] = ref['도로명주소'].str.extract(r'^(.+?)\s+\d+(?:-\d+)?(?:\s.*)?$')[0].fillna('').map(normal_name)
    ref['건축년도'] = pd.to_numeric(ref['사용승인일'].str.slice(0, 4), errors='coerce')
    name_fields = ['단지명_공시가격', '단지명_건축물대장', '단지명_도로명주소']
    aliases = ref.melt(id_vars=[CITY, '도로키', '건축년도', *GEO], value_vars=name_fields, value_name='단지키')
    aliases['단지키'] = aliases['단지키'].map(normal_name)
    aliases = aliases.loc[aliases[CITY].ne('') & aliases['단지키'].ne('') & aliases['도로키'].ne('')
                          & aliases['건축년도'].notna(), [*KEYS, *GEO]].drop_duplicates()
    unique_location = aliases.drop_duplicates(KEYS, keep=False)
    data['단지키'] = data['단지명'].fillna('').map(normal_name)
    data['도로키'] = data['도로명'].fillna('').map(normal_name)
    linked = data.merge(unique_location, how='left', on=KEYS, validate='many_to_one')
    linked[GEO] = linked[GEO].fillna('')
    linked['법정동_단지매칭'] = linked['법정읍면동'].ne('')
    return linked.drop(columns=['단지키', '도로키'])


@dataclass(frozen=True)
class Rule:
    kind: str
    start: int
    end: int
    scope: str
    predicate: re.Pattern | None
    district_level: bool
    village_sensitive: tuple[str, ...]

    def status(self, district, locality, village):
        if self.scope == '전역':
            return 1
        if not (district if self.district_level else locality):
            return -1
        if locality in self.village_sensitive and not village:
            return -1
        if not self.predicate:
            return -1
        match = bool(self.predicate.search(f'{district} {locality} {village}'))
        if self.scope == '제외':
            return int(not match)
        if self.scope == '택지' and match:
            return -1
        return int(match)


def load_rules(path, city_names):
    history = pd.read_csv(path, dtype=str, encoding='utf-8-sig').fillna('')
    rules = {city: [] for city in city_names}
    for _, row in history.iterrows():
        scope, _, zones = row['주소규칙'].partition(':')
        if scope not in {'전역', '포함', '제외', '택지'} or (scope == '전역') != (zones == ''):
            raise ValueError(f'잘못된 정책 범위 {row["주소규칙"]}')
        predicate = None if zones in ('', '*') else re.compile(r'(?<!\S)(?:' + zones + r')(?!\S)')
        district_level = bool(zones) and all(zone.endswith('구') for zone in zones.split('|'))
        village_sensitive = ('원삼면',) if row[CITY] == '용인시' and '가재월리' in zones else ()
        if row[CITY] == '안성시' and '죽산면 (' in zones:
            village_sensitive = ('죽산면', '삼죽면')
        rule = Rule(row['유형'], date.fromisoformat(row['시행일']).toordinal(),
                    date.fromisoformat(row['종료일']).toordinal() if row['종료일'] else date.max.toordinal(),
                    scope, predicate, district_level, village_sensitive)
        for city in row[CITY].split('|'):
            rules[city].append(rule)
    return rules


def combine_status(values):
    if 1 in values:
        return 1
    if -1 in values:
        return -1
    return 0


def status_on_day(city_rules, ordinal, district, locality, village):
    adj, spec = [], []
    for rule in city_rules:
        if rule.start <= ordinal < rule.end:
            target = adj if rule.kind == ADJ else spec
            target.append(rule.status(district, locality, village))
    separate = combine_status(adj), combine_status(spec)
    return separate[0], separate[1], combine_status(separate)


def month_status(city_rules, month_start, month_end, district, locality, village):
    breakpoints = {month_start}
    for rule in city_rules:
        breakpoints.update(day for day in (rule.start, rule.end) if month_start < day <= month_end)
    daily = [status_on_day(city_rules, day, district, locality, village) for day in breakpoints]
    return tuple(column[0] if len(set(column)) == 1 else -1 for column in zip(*daily))


def label_transactions(data, rules):
    keys = [CITY, *GEO, '연월', '확인계약일']
    cases = data[keys].drop_duplicates().copy()
    labels = []
    for city, district, locality, village, ym, day in cases.itertuples(index=False, name=None):
        if day:
            value = status_on_day(rules[city], date.fromisoformat(day).toordinal(), district, locality, village)
        else:
            year, month = map(int, ym.split('-'))
            start = date(year, month, 1).toordinal()
            value = month_status(rules[city], start, start + monthrange(year, month)[1] - 1, district, locality, village)
        labels.append(value)
    cases[POLICY_FIELDS] = pd.DataFrame(labels, index=cases.index, dtype='int8')
    return data.merge(cases, on=keys, how='left', validate='many_to_one')


def run_analysis(data_path, rules_path, references_path, workbook_path, out):
    out.mkdir(parents=True, exist_ok=True)
    data = read_data(data_path, [*BASE_FIELDS, *SOURCE_KEYS, '단지명', '도로명', '건축년도'])
    n = len(data)
    days = load_transaction_days(data_path)
    data = data.merge(days, on=SOURCE_KEYS, how='left', validate='one_to_one', indicator=True)
    assert len(data) == n == 710386 and data['_merge'].eq('both').all()
    assert data['연월'].eq(data['연도'].astype(str) + '-' + data['월'].astype(str).str.zfill(2)).all()
    date_candidate = pd.to_datetime(dict(year=data['연도'], month=data['월'], day=data['원본일']), errors='coerce')
    # The older source stores only 1, 11 and 31, even in months without 31 days.
    exact_day = data['연월'].ge('2019-05') & date_candidate.notna()
    data['확인계약일'] = date_candidate.dt.strftime('%Y-%m-%d').where(exact_day, '').fillna('')
    data = link_geography(data, references_path)
    rules = load_rules(rules_path, data[CITY].unique())
    data = label_transactions(data, rules)
    assert len(data) == n and data[POLICY_FIELDS].isin([-1, 0, 1]).all().all()
    assert (data[REGULATED].eq(1) == (data[[ADJ, SPEC]].eq(1).any(axis=1))).all()
    assert (data[REGULATED].eq(0) == (data[[ADJ, SPEC]].eq(0).all(axis=1))).all()

    data['기초회귀포함'] = data[BASE_FIELDS].notna().all(axis=1)
    data['공통표본'] = data['기초회귀포함'] & data[REGULATED].ge(0)
    data['계약일확인'] = data['확인계약일'].ne('')
    counts = (data.assign(규제=data[REGULATED].eq(1), 비규제=data[REGULATED].eq(0),
                          미분류=data[REGULATED].eq(-1), 원자료거래=1)
              .groupby(['연월', CITY], as_index=False)
              [['원자료거래', '규제', '비규제', '미분류', '법정동_단지매칭', '계약일확인', '기초회귀포함', '공통표본']].sum())
    counts.to_csv(out/'02_월별_시군별_분류건수.csv', index=False, encoding='utf-8-sig')
    mapping_fields = [*SOURCE_KEYS, '연월', CITY, '원본일', '확인계약일', *GEO, '법정동_단지매칭',
                      *POLICY_FIELDS, '공통표본']
    mapping = data[mapping_fields].copy()
    mapping[POLICY_FIELDS] = mapping[POLICY_FIELDS].mask(mapping[POLICY_FIELDS].eq(-1)).astype('Int8')
    mapping.to_csv(out/'01_거래별_규제지역_매칭.csv.gz', index=False, encoding='utf-8-sig',
                   compression={'method': 'gzip', 'compresslevel': 5, 'mtime': 1})

    phases = read_phases(workbook_path)
    all_calendar = build_calendar(data, phases)
    all_moments = make_moments(data, all_calendar)
    stage_fields = ['1단계 이후', '2단계 이후']
    full_base = fit(all_moments, '전체 표본 · 선형 · 기존 주모형',
                    np.ones(len(all_calendar), dtype=bool), [], 3)
    assert np.isclose(full_base[0]['p값'], 0.1418185952, rtol=1e-7)
    subset = data.loc[data['공통표본']].copy()
    calendar = build_calendar(subset, phases)
    moments = make_moments(subset, calendar, extra_columns=(REGULATED,))
    keep = np.ones(len(calendar), dtype=bool)
    results = []
    for prefix, trend in [('선형', []), ('시간추세 제곱항 포함', ['시간추세제곱'])]:
        for name, extra in [('기존', []), ('DSR 시점', stage_fields),
                            ('DSR 시점과 규제지역', [*stage_fields, REGULATED])]:
            results.extend(fit(moments, f'{prefix} · {name}', keep, trend + extra, 3, report=(REGULATED,)))
    results = pd.DataFrame(results)
    assert results['거래수'].eq(sum(data['공통표본'])).all()
    results.to_csv(out/'03_공통표본_회귀비교.csv', index=False, encoding='utf-8-sig', float_format='%.10g')
    print(counts.drop(columns=['연월', CITY]).sum().to_string())
    print(results.loc[results['변수'].eq(RATE),
          ['모형', '거래수', '개월수', '추정가격차(%)', '95%하한(%)', '95%상한(%)', 'p값', 'R2']].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('경기도_아파트_기준금리_분석.zip'))
    parser.add_argument('--rules', type=Path, default=Path('경기도_규제지역_이력.csv'))
    parser.add_argument('--reference', type=Path, default=Path('한국부동산원_경기도_아파트단지.csv'))
    parser.add_argument('--dsr', type=Path, default=Path('대출규제이력_입력.xlsx'))
    parser.add_argument('--out', type=Path, default=Path('규제지역_금리회귀_결과'))
    args = parser.parse_args()
    run_analysis(args.data, args.rules, args.reference, args.dsr, args.out)
