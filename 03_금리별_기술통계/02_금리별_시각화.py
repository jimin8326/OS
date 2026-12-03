"""Render slide-ready charts from the CSV tables produced by 01_금리별_기술통계.py."""
import argparse
from functools import lru_cache
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


RATE, CITY, AREA, AGE, FLOOR = '전월말기준금리(%)', '시군', '면적구간', '연식구간', '층수구간'
COUNT, MEDIAN = '거래건수', '㎡당_중앙값(만원/㎡)'
AREA_LEVELS = ['60㎡ 이하', '60~85㎡', '85~102㎡', '102㎡ 초과']
AGE_LEVELS = ['0~9년', '10~19년', '20~29년', '30년 이상']
FLOOR_LEVELS = ['1~5층', '6~10층', '11~20층', '21층 이상']
MIN_N, FOCUS_RATE = 30, 1.50
WIDTH = 1320
PAPER, PANEL, INK, MUTED, GRID = '#F8FAFD', '#FFFFFF', '#162943', '#52647B', '#D9E3EE'
BLUE, TEAL, GOLD = '#284FBE', '#087B75', '#A85510'
COLORS = ['#087B75','#B32F45','#A85510','#6F45B5','#284FBE','#536D24']
SCOPE = '경기도 아파트 매매  |  2017년 1월~2022년 5월'


@lru_cache(maxsize=None)
def font(size, bold=False):
    windows = Path(os.environ.get('WINDIR', 'C:/Windows'))/'Fonts'
    candidates = [os.environ.get('KOREAN_FONT'), str(windows/('malgunbd.ttf' if bold else 'malgun.ttf')),
                  'NotoSansCJK-Regular.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
                  '/System/Library/Fonts/AppleSDGothicNeo.ttc', 'NanumGothic.ttf']
    for path in filter(None, candidates):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    raise OSError('한글 글꼴을 찾을 수 없습니다. 맑은 고딕 또는 Noto Sans CJK KR을 설치하거나 KOREAN_FONT에 글꼴 파일 경로를 지정하세요.')


def text(draw, point, label, size=22, color=INK, anchor='la', bold=False):
    draw.text(point, str(label), font=font(size, bold), fill=color, anchor=anchor)


def new_chart(title, subtitle, height=765):
    canvas = Image.new('RGB', (WIDTH, height), PAPER)
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((58, 45, 144, 54), radius=4, fill=TEAL)
    text(draw, (58, 73), title, size=43, bold=True)
    text(draw, (59, 142), subtitle, size=23, color=MUTED)
    return canvas, draw


def save(canvas, folder, filename):
    canvas.save(folder/filename, dpi=(160,160), optimize=True)


def nice_limit(top, ticks=6):
    step = max(50, int(np.ceil(top/ticks/50))*50)
    return step, int(np.ceil(top/step))*step


def vertical_axes(draw, rect, top, step, xlabel):
    left, upper, right, bottom = rect
    def y_at(y):
        return bottom-(bottom-upper)*y/top
    for y in range(0, top+1, step):
        height = y_at(y)
        draw.line((left, height, right, height), fill=GRID, width=2 if y==0 else 1)
        text(draw, (left-14, height), f'{y:,}', size=19, color=MUTED, anchor='rm')
    text(draw, (left, upper-39), xlabel, size=20, color=MUTED)
    return y_at


def legend_swatch(draw, x, y, label, color, *, dot=False):
    if dot:
        draw.ellipse((x,y-7,x+14,y+7),fill=color)
    else:
        draw.rounded_rectangle((x,y-8,x+17,y+8),radius=3,fill=color)
    text(draw,(x+26,y),label,size=20,anchor='lm',color=INK)


def plot_rate_boxes(data, months, folder):
    image, draw = new_chart('같은 기준금리끼리 본 거래가격 분포', SCOPE)
    left, top, right, bottom = 130, 240, 1240, 585
    step, ymax = nice_limit(data['P90'].max())
    y = vertical_axes(draw, (left,top,right,bottom), ymax, step, '㎡당 실거래금액 (만 원/㎡)')
    width = (right-left)/len(data)
    month_counts = months.groupby(RATE).size()
    for i, row in enumerate(data.to_dict('records')):
        x = left+(i+.5)*width
        rate = row[RATE]
        hue = TEAL if np.isclose(rate,FOCUS_RATE) else BLUE
        draw.line((x,y(row['P90']),x,y(row['P10'])),fill=hue,width=3)
        for percentile in ['P10','P90']:
            draw.line((x-19,y(row[percentile]),x+19,y(row[percentile])),fill=hue,width=3)
        draw.rounded_rectangle((x-36,y(row['P75']),x+36,y(row['P25'])),radius=4,fill='#C8E8E3' if hue==TEAL else '#CFDBFA',outline=hue,width=2)
        draw.line((x-37,y(row['P50']),x+37,y(row['P50'])),fill=hue,width=4)
        text(draw,(x+45,y(row['P50'])),f"{row['P50']:.0f}",size=18,color=hue,anchor='lm',bold=True)
        text(draw,(x,610),f'{rate:.2f}%',size=22,anchor='mt',bold=True)
        text(draw,(x,646),f'{int(row[COUNT]):,}건 · {int(month_counts[rate])}개월',size=17,color=MUTED,anchor='mt')
    text(draw,(58,716),'가로선: 중앙값  ·  상자: 25~75백분위수  ·  수염: 10~90백분위수  ·  금리: 전월 말 기준',size=19,color=MUTED)
    save(image,folder,'01_금리별_가격분포_상자그림.png')


def heat_color(value, low, high):
    amount = np.clip((value-low)/(high-low),0,1)
    start, end = np.array([232,245,244]), np.array([5,107,106])
    color = tuple(np.rint(start+(end-start)*amount).astype(int))
    return color, '#FFFFFF' if amount>.57 else INK


def plot_area_age(data, folder):
    image, draw = new_chart('금리가 같아도 면적·연식에 따라 가격이 다르다',
                           '전월 말 기준금리별  |  각 칸은 ㎡당 실거래금액 중앙값 (만 원/㎡)', 905)
    displayed = data.loc[data[COUNT].ge(MIN_N), MEDIAN]
    heat_low = np.floor(displayed.min()/100)*100
    heat_high = np.ceil(displayed.max()/100)*100
    rates = sorted(data[RATE].unique())
    for panel, rate in enumerate(rates):
        x0, y0 = 56+(panel%3)*407, 203+(panel//3)*279
        card_border = TEAL if np.isclose(rate,FOCUS_RATE) else GRID
        draw.rounded_rectangle((x0,y0,x0+389,y0+258),radius=12,fill=PANEL,outline=card_border,width=2)
        text(draw,(x0+17,y0+13),f'기준금리 {rate:.2f}%',size=23,bold=True)
        sub = data.loc[data[RATE].eq(rate)].set_index([AREA,AGE])
        for ri, age in enumerate(AGE_LEVELS):
            y = y0+57+ri*41
            text(draw,(x0+86,y+18),age,size=16,anchor='rm',color=MUTED)
            for ci, area in enumerate(AREA_LEVELS):
                x = x0+96+ci*69
                group = sub.loc[(area,age)] if (area,age) in sub.index else None
                if group is not None and group[COUNT] >= MIN_N:
                    bg, fg = heat_color(group[MEDIAN], heat_low, heat_high)
                    value = f'{group[MEDIAN]:,.0f}'
                else:
                    bg, fg, value = '#E8EDF3', MUTED, '—'
                draw.rounded_rectangle((x,y,x+65,y+37),radius=3,fill=bg)
                text(draw,(x+32,y+19),value,size=18,color=fg,anchor='mm',bold=True)
        for ci, label in enumerate(['≤60','60~85','85~102','>102']):
            text(draw,(x0+128+ci*69,y0+228),label,size=15,color=MUTED,anchor='mt')
    for i in range(350):
        bg,_ = heat_color(heat_low+(heat_high-heat_low)*i/349,heat_low,heat_high)
        draw.line((527+i,795,527+i,813),fill=bg,width=1)
    text(draw,(511,805),f'{heat_low:,.0f}',size=18,anchor='rm',color=MUTED)
    text(draw,(891,805),f'{heat_high:,.0f}만 원/㎡',size=18,anchor='lm',color=MUTED)
    text(draw,(58,848),'가로: 면적(㎡), 세로: 연식  ·  60~85는 60 초과~85 이하  ·  — 는 30건 미만',size=19,color=MUTED)
    save(image,folder,'02_금리별_면적과_연식_히트맵.png')


def plot_floor_city(data, folder):
    subset = data.loc[data[RATE].eq(FOCUS_RATE)]
    cities = subset.groupby(CITY)[COUNT].sum().nlargest(3).index.to_list()
    image, draw = new_chart('금리 1.50%에서 층수·시군별 거래가격 비교',
                           '면적 60㎡ 초과~85㎡ 이하, 건물연식 10~19년으로 맞춰 비교')
    chart_data = subset.loc[subset[CITY].isin(cities)&subset[FLOOR].isin(FLOOR_LEVELS)&subset[COUNT].ge(MIN_N)].set_index([CITY,FLOOR])
    left, top, right, bottom = 132, 248, 1240, 606
    step, ymax = nice_limit(chart_data[MEDIAN].max()*1.11)
    y = vertical_axes(draw,(left,top,right,bottom),ymax,step,'㎡당 실거래금액 중앙값 (만 원/㎡)')
    palette = [BLUE,TEAL,GOLD]
    for idx, city in enumerate(cities):
        legend_swatch(draw,835+125*idx,189,city,palette[idx])
    span = (right-left)/len(FLOOR_LEVELS)
    for i, level in enumerate(FLOOR_LEVELS):
        center = left+(i+.5)*span
        for j, city in enumerate(cities):
            x = center+(j-1)*51
            if (city,level) not in chart_data.index:
                text(draw,(x,bottom-19),'—',size=18,color=MUTED,anchor='mm')
                continue
            value = chart_data.loc[(city,level),MEDIAN]
            color = palette[j]
            draw.rounded_rectangle((x-22,y(value),x+22,bottom),radius=4,fill=color)
            text(draw,(x,y(value)-8),f'{value:.0f}',size=18,color=color,anchor='ms',bold=True)
        text(draw,(center,bottom+24),level,anchor='mt',size=22)
    text(draw,(58,707),'같은 조건의 거래 건수 상위 3개 시군  ·  30건 이상을 표시  ·  0층 이하 표기는 교차표에 별도 수록',size=19,color=MUTED)
    save(image,folder,'03_금리_1.50퍼센트_층수와_시군.png')


def plot_city_rate(data, folder):
    cities = data.groupby(CITY)[COUNT].sum().nlargest(6).index.to_list()
    rates = sorted(data[RATE].unique())
    displayed = data.loc[data[CITY].isin(cities)&data[COUNT].ge(MIN_N)].set_index([CITY,RATE])
    left, top, right, bottom = 177, 273, 1230, 650
    low = np.floor((displayed[MEDIAN].min()-15)/100)*100
    high = np.ceil((displayed[MEDIAN].max()+15)/100)*100
    def x_at(value):
        return left+(right-left)*(value-low)/(high-low)
    image, draw = new_chart('같은 면적·연식에서 금리별 지역 가격 비교',
                           '면적 60㎡ 초과~85㎡ 이하  |  건물연식 10~19년  |  거래 건수 상위 6개 시군', 805)
    for i, rate in enumerate(rates):
        legend_swatch(draw,562+110*i,209,f'{rate:.2f}%',COLORS[i],dot=True)
    for price in np.arange(low,high+.1,100):
        x = x_at(price)
        draw.line((x,top,x,bottom),fill=GRID,width=1)
        text(draw,(x,bottom+20),f'{price:,.0f}',size=19,color=MUTED,anchor='mt')
    row_height = (bottom-top)/len(cities)
    for i, city in enumerate(cities):
        ypos = top+(i+.5)*row_height
        draw.line((left,ypos+row_height/2,right,ypos+row_height/2),fill=GRID,width=1)
        text(draw,(left-18,ypos),city,size=23,anchor='rm')
        for j, rate in enumerate(rates):
            if (city,rate) in displayed.index:
                x = x_at(displayed.loc[(city,rate),MEDIAN]); y = ypos+(j-(len(rates)-1)/2)*8
                draw.ellipse((x-7,y-7,x+7,y+7),fill=COLORS[j],outline=PAPER,width=1)
    text(draw,((left+right)/2,709),'㎡당 실거래금액 중앙값 (만 원/㎡)',size=23,anchor='mt')
    text(draw,(58,754),'점은 30건 이상인 시군·금리 집단  ·  금리 수준마다 해당하는 거래 시기가 다름',size=19,color=MUTED)
    save(image,folder,'04_동일면적연식의_금리별_시군_점그래프.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('금리별_기술통계_결과'), help='기술통계 결과 폴더')
    args = parser.parse_args()
    tables = args.out/'표'
    charts = args.out/'그래프'
    charts.mkdir(parents=True,exist_ok=True)

    def read(name):
        return pd.read_csv(tables/name,encoding='utf-8-sig')

    plot_rate_boxes(read('04_금리별_단위가격_분위수.csv'),read('03_금리별_관측연월과_거래건수.csv'),charts)
    plot_area_age(read('05_금리별_면적과_건물연식.csv'),charts)
    plot_floor_city(read('06_동일면적연식의_금리별_시군과_층수.csv'),charts)
    plot_city_rate(read('07_동일면적연식의_금리별_시군.csv'),charts)
    print(f'발표용 그래프 4개 저장: {charts}')


if __name__ == '__main__':
    main()
