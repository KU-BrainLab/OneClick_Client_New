# -*- coding:utf-8 -*-
"""영역별 기능적 연결성(FC): 고른 엽의 Alpha·Beta FC 가 Baseline 에서 몇 % 변했는지.

brain_connectivity.py 가 phase·밴드마다 계산해 둔 PLV·wPLI 행렬을 그대로 쓴다. FC 를 다시
계산하지 않는다.

결과 (eeg payload 의 'regional_fc'):
  images  {키: base64 JPEG} — psd_spectrogram 의 {채널: base64} 와 같은 방식
            'brain_{region}'                    고른 엽에 윤곽선을 두른 뇌 그림 (3장)
            '{region}_{method}_{scope}_{band}'  phase 별 변화율 선그래프 (24장)
  data    {그래프 키: 그래프의 숫자} — 툴팁용. regional_change() 참고
  areas   {region: [[x, y], ...]} — 뇌 그림에서 클릭할 영역(다각형)

  region: frontal | parietal | temporal        method: plv | wpli
  scope:  within(두 채널 다 엽 안) | all(한 채널이라도 엽 안)        band: alpha | beta
  x, y 는 그림 크기에 대한 비율이다. 왼쪽 위가 (0, 0), 오른쪽 아래가 (1, 1).
"""
import base64
import itertools
import os

import cv2
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import rgb_to_hsv, to_rgb
from matplotlib.ticker import FuncFormatter, MaxNLocator

from utils.phase_defs import PHASE_SHORT, PHASE_TITLES, phase_names

REGIONS = {
    'frontal':  ('Fp1', 'Fp2', 'F3', 'F4', 'F7', 'F8'),
    'parietal': ('P3', 'P4'),
    'temporal': ('T3', 'T4'),
}
EXCLUDED_CHANNELS = ('Cz',)            # 어떤 쌍에도 넣지 않는다 (평균 기준을 낼 때는 들어간다)
METHODS = {'plv': 'PLV', 'wpli': 'wPLI'}
SCOPES = ('within', 'all')
BANDS = ('alpha', 'beta')

# 저장소 루트의 뇌 그림. 엽마다 아래 색으로 칠해져 있고, 윤곽선과 클릭 영역은 그 색을 찾아 만든다.
BRAIN_IMAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           '..', '..', '..', 'brain_lobes.png')
REGION_COLORS = {'frontal': '#F2AB9F', 'parietal': '#F9DE75', 'temporal': '#AFDBE9'}

INK, INK_SOFT, GRID, LINE = '#191919', '#666666', '#e7e7e7', '#6a4ce2'
# 다른 모듈이 켜 둔 전역 스타일(seaborn, constrained_layout)에 그림이 흔들리지 않게 한다.
STYLE = ['default', {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans']}]
# 축 자리를 고정한다. 눈금 글자 폭에 따라 축이 밀리면 위아래로 놓은 Alpha·Beta 의 phase 가 어긋난다.
CHART_SIZE = (10, 3.6)                 # 인치. 100 dpi 로 저장해 1000 x 360 px
CHART_AXES = (0.075, 0.2, 0.825, 0.66)


def region_pairs(ch_names, region, scope):
    """고른 채널 쌍의 (행, 열) 목록. 한 쌍은 한 번만 나온다.

    FC 행렬은 대각선 아래만 채워져 있어 늘 행 > 열 로 읽어야 한다. 뒤집어 읽으면 오류 없이
    0 이 나온다.
    """
    members = REGIONS[region]
    needed = 2 if scope == 'within' else 1
    return [(row, col) for row, col in zip(*np.tril_indices(len(ch_names), -1))
            if ch_names[row] not in EXCLUDED_CHANNELS and ch_names[col] not in EXCLUDED_CHANNELS
            and (ch_names[row] in members) + (ch_names[col] in members) >= needed]


def regional_change(fc, ch_names, phases, region, scope, band):
    """고른 쌍의 평균 FC 와 Baseline 대비 변화율(%). fc 는 {phase: {band: 행렬}}.

    쌍별 변화율을 평균하지 않고, 평균 FC 를 먼저 낸 뒤 변화율을 구한다.
    쌍이 하나라도 비면(에폭 없는 phase, 죽은 전극의 NaN) 그 phase 는 값 없이(None) 둔다.
    남은 쌍만으로 평균하면 phase 마다 다른 쌍을 비교하게 된다.
    """
    rows, cols = np.array(region_pairs(ch_names, region, scope)).T
    no_data = np.full((len(ch_names), len(ch_names)), np.nan)
    points = []
    for phase in phases:
        values = fc.get(phase, {}).get(band, no_data)[rows, cols]
        missing = ~np.isfinite(values)
        points.append({
            'phase': phase,
            'mean_fc': None if missing.any() else float(values.mean()),
            'change_percent': None,
            'missing_pairs': ['{}-{}'.format(ch_names[c], ch_names[r])
                              for r, c in zip(rows[missing], cols[missing])],
        })

    baseline, n_missing = points[0]['mean_fc'], len(points[0]['missing_pairs'])
    reason = None
    if n_missing == len(rows):
        reason = 'No Baseline FC data'
    elif n_missing:
        reason = 'Baseline FC is missing for {} of {} pairs'.format(n_missing, len(rows))
    elif baseline == 0:
        reason = 'Baseline mean FC is zero'
    else:
        for point in points:
            if point['mean_fc'] is not None:
                point['change_percent'] = 100 * (point['mean_fc'] - baseline) / baseline
    return {'pair_count': len(rows), 'baseline_mean_fc': baseline,
            'unavailable_reason': reason, 'points': points}


def _shared_ylim(series_list):
    """Alpha·Beta 가 같이 쓰는 세로 범위. 작은 흔들림이 커 보이지 않게 ±5% 는 늘 보여 준다."""
    values = [p['change_percent'] for series in series_list for p in series['points']
              if p['change_percent'] is not None]
    low, high = min(values + [-5]), max(values + [5])
    margin = 0.18 * (high - low)
    return low - margin, high + margin


def _signed(value):
    """부호를 붙여 적는다(+25, +2.5, 0). 소수 첫째 자리는 10 미만에서만 쓴다."""
    value = round(value, 1)
    text = '{:+.0f}' if abs(value) >= 10 or value == int(value) else '{:+.1f}'
    return text.format(value).replace('-', '\u2212') if value else '0'      # 하이픈 대신 빼기 기호


def _draw_chart(series, band, method, ylim):
    """phase 별 변화율 선그래프. 각 점의 그림 안 위치 x, y 를 series['points'] 에 채운다."""
    points = series['points']
    xs = np.arange(len(points))
    ys = np.array([np.nan if p['change_percent'] is None else p['change_percent'] for p in points])

    fig = plt.figure(figsize=CHART_SIZE)
    ax = fig.add_axes(CHART_AXES)
    ax.set_xlim(-0.5, len(points) - 0.5)       # phase 길이와 상관없이 같은 간격
    ax.set_ylim(*ylim)
    ax.set_title('{} — change in mean {} from Baseline (%)'.format(band.capitalize(), METHODS[method]),
                 loc='left', fontsize=13, fontweight='bold', color=INK, pad=10)
    ax.set_xlabel('Phase', fontsize=11, color=INK_SOFT)
    ax.set_ylabel('Change from Baseline (%)', fontsize=11, color=INK_SOFT)
    ax.yaxis.set_label_coords(-0.06, 0.5)
    labels = PHASE_SHORT if len(points) >= 7 else PHASE_TITLES      # 스펙트로그램과 같은 기준
    ax.set_xticks(xs, [labels[p['phase']] for p in points])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: _signed(value)))
    ax.tick_params(length=0, labelsize=11, labelcolor=INK_SOFT, pad=6)
    ax.spines[:].set_visible(False)

    if series['unavailable_reason']:
        ax.set_yticks([])
        ax.text(0.5, 0.56, 'Percentage change unavailable', transform=ax.transAxes,
                ha='center', fontsize=14, color=INK)
        ax.text(0.5, 0.42, series['unavailable_reason'], transform=ax.transAxes,
                ha='center', fontsize=11, color=INK_SOFT)
    else:
        ax.grid(axis='y', color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.axhline(0, color=INK_SOFT, linewidth=1.2, linestyle=(0, (6, 4)), zorder=2)
        ax.text(1.01, 0, 'Baseline 0%', transform=ax.get_yaxis_transform(),
                va='center', fontsize=10, color=INK_SOFT)
        # NaN 에서 선이 끊긴다. 빈 phase 를 건너 이으면 없는 값을 있는 것처럼 보이게 한다.
        ax.plot(xs, ys, color=LINE, linewidth=2, marker='o', markersize=9,
                markeredgecolor='white', markeredgewidth=1.5, zorder=3, clip_on=False)
        halo = [pe.withStroke(linewidth=3, foreground='white')]
        for x in xs[np.isnan(ys)]:
            ax.annotate('No data', (x, 0), xytext=(0, 5), textcoords='offset points', ha='center',
                        fontsize=10, color=INK_SOFT, path_effects=halo)
        # 숫자는 마지막 phase 와 변화가 가장 큰 phase 에만 적는다. 나머지는 축과 툴팁이 맡는다.
        valid = np.flatnonzero(~np.isnan(ys))
        for i in {valid[-1], valid[np.argmax(np.abs(ys[valid]))]} - {0}:
            around = [ys[j] for j in (i - 1, i + 1) if j < len(ys) and not np.isnan(ys[j])]
            above = not around or ys[i] >= np.mean(around)
            ax.annotate(_signed(ys[i]) + '%', (i, ys[i]),
                        xytext=(0, 9 if above else -9), textcoords='offset points', ha='center',
                        va='bottom' if above else 'top', fontsize=11, fontweight='bold',
                        color=INK, path_effects=halo, zorder=4)

    to_fraction = ax.transData + fig.transFigure.inverted()
    for x, y, point in zip(xs, ys, points):
        left, bottom = to_fraction.transform((x, np.nan_to_num(y)))     # NaN 을 넣으면 x 도 NaN 이 된다
        point['x'] = float(left)
        point['y'] = None if np.isnan(y) else float(1 - bottom)
    return fig


def _lobe_areas(brain):
    """뇌 그림의 색으로 엽마다 윤곽 다각형(픽셀 좌표)을 찾는다."""
    rgb = brain[..., :3]
    hue = rgb_to_hsv(rgb)[..., 0]
    colored = (np.ptp(rgb, axis=2) > 0.1) & (brain[..., 3] > 0.5)
    areas = {}
    for region, color in REGION_COLORS.items():
        distance = np.abs(hue - rgb_to_hsv(to_rgb(color))[0])
        mask = (colored & (np.minimum(distance, 1 - distance) < 0.05)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))    # 주름선 메우기
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))     # 잔점 지우기
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        areas[region] = cv2.approxPolyDP(max(contours, key=cv2.contourArea), 0.7, True)[:, 0]
    return areas


def _draw_brain(brain, areas, selected):
    """세 엽을 모두 칠한 뇌 그림. 고른 엽에 윤곽선을 두르고 이름을 굵게 쓴다."""
    height, width = brain.shape[:2]
    fig = plt.figure(figsize=(width / 100, height / 100))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(brain)
    ax.axis('off')
    ax.add_patch(plt.Polygon(areas[selected], fill=False, edgecolor=INK, linewidth=3, joinstyle='round',
                             path_effects=[pe.withStroke(linewidth=6, foreground='white')]))
    for region, area in areas.items():
        m = cv2.moments(area)
        ax.text(m['m10'] / m['m00'], m['m01'] / m['m00'], region.capitalize(), ha='center', va='center',
                fontsize=14, fontweight='bold' if region == selected else 'normal', color=INK,
                path_effects=[pe.withStroke(linewidth=4, foreground='white')])
    return fig


def _save(fig, uuid, key):
    """image/regional_fc/{uuid}_{key}.jpg 로 저장하고 base64 로 돌려준다."""
    path = os.path.abspath(os.path.join('image', 'regional_fc', '{}_{}.jpg'.format(uuid, key)))
    fig.savefig(path, dpi=100)
    plt.close(fig)
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf8')


def get_regional_fc(fc, ch_names, uuid, trigger):
    """fc 는 {'plv': {phase: {band: 행렬}}, 'wpli': ...}. 결과 구조는 파일 맨 위 설명 참고."""
    print('Plotting regional FC...')
    os.makedirs(os.path.join('image', 'regional_fc'), exist_ok=True)
    phases = phase_names(len(trigger) - 1)
    brain = plt.imread(BRAIN_IMAGE)
    height, width = brain.shape[:2]
    areas = _lobe_areas(brain)

    images, data = {}, {}
    with plt.style.context(STYLE):
        for region in REGIONS:
            key = 'brain_' + region
            images[key] = _save(_draw_brain(brain, areas, region), uuid, key)
        for region, method, scope in itertools.product(REGIONS, METHODS, SCOPES):
            series = {band: regional_change(fc[method], ch_names, phases, region, scope, band)
                      for band in BANDS}
            ylim = _shared_ylim(series.values())
            for band in BANDS:
                key = '_'.join((region, method, scope, band))
                images[key] = _save(_draw_chart(series[band], band, method, ylim), uuid, key)
                data[key] = series[band]
    return {
        'images': images,
        'data': data,
        'areas': {region: ((area + 0.5) / (width, height)).round(4).tolist()
                  for region, area in areas.items()},
    }
