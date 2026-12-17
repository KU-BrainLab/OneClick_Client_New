# -*- coding: utf-8 -*-
"""R-peak 시각 다듬기, 박동 보정, RMSSD 시간 경과 - NNI 그림의 잡음과 RMSSD 곡선의 계단을 줄인다.

무엇이 문제였나 (로컬 녹화 17개를 파형 단위로 따져 본 결과)
    * NNI 값이 모두 8 ms 의 배수였다. 125 Hz 로 샘플링한 R-peak 위치를 표본 단위로만 잡았기 때문이다.
      그림이 띠처럼 보이고, 연속 차의 제곱 평균에 늘 32 ms^2 가 얹혀 RMSSD 가 낮은 사람일수록 크게
      부풀었다(RMSSD 13 ms 에서 +9%).
    * RMSSD 곡선(5분 창, 10초 간격)의 큰 계단은 전부 보정 단계가 만든 것이었다: 잡음 구간에서 있지도
      않은 박동을 끼워 넣거나(실제로 긴 간격 하나를 똑같은 둘로 쪼갠다), 제외한 간격을 건너뛰고 그 앞뒤
      간격의 차를 구한 것(이웃이 아닌 두 간격을 빼서 수백 ms 의 연속 차가 생긴다).
    * 나머지 계단은 실제로 있었던 큰 연속 차(150~270 ms) 하나가 네모난 5분 창에 들어오고 나갈 때
      생긴다. 박동은 진짜지만, 창의 경계가 칼같아서 곡선이 10초 만에 뛴다.
    R-peak 검출 자체(biosppy)는 깨끗한 구간에서 틀린 것이 없었다(5만 6천 박동 중 12 ms 넘게 어긋난 것 0).

무엇을 하나
    1) refine_rpeaks      R-peak 을 꼭짓점 포물선으로 표본 사이까지 다듬는다(8 ms 격자 -> 1 ms 이하).
    2) correct_beats      지금까지의 보정(놓친 박동 삽입, 가짜 박동 삭제, 짧고-긴 쌍 재배치)을 그대로 하되,
                          고친 결과가 그 사람의 박동 간 흩어짐 안에 들 때만 고친다(전에는 250 ms 안이면 모두
                          받아들였다). 못 고치는 간격은 지어내지 않고 제외한다. 고친 것이 몰려 있는 구간은
                          통째로 제외한다. 끼워 넣거나 옮긴 박동에는 표시를 남긴다. 박동을 연달아 놓쳐
                          두 배짜리 간격이 이어지는 곳(국소 중앙값이 속는 곳)은 넓은 기준으로 가려낸다.
                          반대로, 국소 중앙값에서 크게 벗어났어도 앞뒤 간격과 매끄럽게 이어지는 간격(깊고
                          느린 호흡, 심박이 갑자기 바뀌는 순간)은 아티팩트로 보지 않는다.
    3) difference_stats   RMSSD·SDSD·pNN50 은 '실제로 검출된, 정말 이웃한 세 박동'의 연속 차만으로 구한다.
    4) sliding_rmssd      같은 5분 창·10초 간격이되 창의 양 끝 60초를 완만하게(코사인) 낮춘다. 큰 차가
                          60초에 걸쳐 들어오고 나간다. phase 별 숫자에는 쓰지 않는다(곡선 전용).
       rmssd_curve        화면에 보내는 곡선: 같은 창을 녹화 처음부터 끝까지(가운데 0초 ~ 끝) 놓고, 양 끝
                          2.5분은 녹화 안에 든 부분만 쓴다. 점마다 [시각(초), 값] 으로 보낸다.

숫자가 달라진다
    phase 별 RMSSD 는 대체로 조금 내려간다(17개 녹화 79개 phase 중앙값 -3%; 격자 잡음이 빠지는
    HRV 낮은 사람은 -5~-9%, 잡음 구간이나 조기박동 꼴이 있던 phase 는 그보다 크게). 예전 숫자와
    맞춰야 하면 환경변수 ONECLICK_HRV_LEGACY=1 로 이전 계산을 그대로 쓸 수 있다.

못 하는 것
    * 20~60 ms 만큼 위치가 어긋난 R-peak 은 실제 변동과 구분하지 못한다(HRV 가 낮을수록 RMSSD 를 올린다).
      로컬 녹화의 깨끗한 구간에서는 그런 검출이 없었다.
    * 조기박동 꼴(짧은 간격 바로 뒤 긴 간격, 합은 정상 두 박자)은 그 사람의 흩어짐의 4배(최소 60 ms)를
      넘으면 정상 박동이 아닌 것으로 보고 연속 차에서 뺀다. 실제 동성 부정맥이 그런 꼴이면 함께 빠진다.
    * 한 박자 만에 250 ms 넘게 길어지거나 짧아진 외톨이 간격(실제 휴지나 이른 박동일 수 있다)은 전과 같이
      제외한다.
    * 간격이 평소의 두 배·세 배(+-20%)인 구간은 박동을 놓친 것으로 본다. 심박이 실제로 절반이 된 것(2:1
      방실차단 등)과는 구분하지 못한다. 반대로, 잡음의 흔적 없이 박동을 놓쳐 간격이 어중간하게(1.6~1.8배)
      늘어난 곳과, 놓친 박동이 45박동 넘게(구간의 양 끝에서는 22박동 넘게) 이어지는 곳은 걸러내지 못한다.
    * 새 계산이 값을 내지 못하는 구간(잡음뿐이라 쓸 박동이 남지 않는 등)은 이전 계산으로 구한다
      (feature_extraction.py). 그런 구간의 숫자는 전과 같이 믿을 수 없다.
    * 곡선 양 끝 2.5분의 점은 녹화 안에 든 부분만 쓴 짧은 창(맨 처음·맨 끝은 2.5분)이라 가운데 점보다
      흔들림이 크다.
"""
import os

import numpy as np
from scipy.ndimage import median_filter

ENV_LEGACY = 'ONECLICK_HRV_LEGACY'

# ── 보정 ──
DEV_MS = 250.0            # 국소 중앙값에서 이만큼 벗어난 간격은 아티팩트로 본다(지금까지와 같다)
LOCAL_WINDOW = 11         # 국소 중앙값을 구하는 박동 수
MAX_INSERT = 2            # 놓친 박동은 한 번에 이만큼까지만 끼워 넣는다
NNI_MIN, NNI_MAX = 300.0, 2000.0
K_SCALE = 4.0             # 고친 결과가 들어야 하는 폭: 그 사람의 박동 간 흩어짐(강건 표준편차)의 이 배
TOL_FLOOR = 60.0          # ... 다만 60 ms 보다 좁히지 않고, DEV_MS 보다 넓히지 않는다
SCALE_WINDOW = 91         # 흩어짐을 재는 박동 수
SMOOTH_MS = 150.0         # 앞뒤 간격의 평균에서 이 안이면 '매끄럽게 이어진다'(아티팩트가 아니다)
WIDE_WINDOW = 91          # 넓은 기준(약 1분)을 구하는 박동 수
GROSS_RATIO = 1.6         # 넓은 기준의 이 배를 넘는 간격은 박동을 놓친 것일 수 있다. 그렇게 보는 것은 ...
MULTIPLE_TOL = 0.2        # ... 그 비가 정수(2배, 3배)에서 이 안이거나(1.8~2.2배, 2.8~3.2배),
NEAR_S = 10.0             # ... 이 시간 안에 '잡음으로 지운 검출'이 있을 때다(신호가 나빴다는 증거)
RUN_COUNT, RUN_WINDOW = 3, 15     # 간격 15개 안에 고치거나 제외한 것이 3번 이상이면 그 구간은 통째로 제외

# ── 곡선 ──
WIN_S, STEP_S = 300.0, 10.0       # 5분 창, 10초 간격(지금까지와 같다)
TAPER_S = 60.0                    # 창 양 끝에서 완만하게 낮추는 길이
MIN_DIFFS = 30                    # 창 안에 쓸 수 있는 연속 차가 이보다 적으면 그 점은 이웃 값으로 메운다


def legacy():
    """ONECLICK_HRV_LEGACY=1 이면 이전 계산(8 ms 격자, 250 ms 허용, 네모 창)을 그대로 쓴다."""
    return os.environ.get(ENV_LEGACY, '0').strip().lower() in ('1', 'true', 'yes', 'on')


def refine_rpeaks(signal, rpeaks):
    """R-peak 위치를 표본 사이까지 다듬는다 -> 실수 표본 위치(길이·순서 그대로).

    검출기가 고른 표본과 그 양옆, 세 점을 지나는 포물선의 꼭짓점이다. 고른 표본이 실제 극대가 아니면
    (양옆보다 낮으면) 그대로 둔다. 옮기는 폭은 반 표본을 넘지 않는다.
    """
    sig = np.asarray(signal, dtype=float)
    pos = np.asarray(rpeaks, dtype=float)
    if len(sig) < 3 or len(pos) == 0:
        return pos.copy()
    p = np.clip(np.round(pos).astype(int), 1, len(sig) - 2)
    y0, y1, y2 = sig[p - 1], sig[p], sig[p + 1]
    bend = y0 - 2.0 * y1 + y2
    peak = (bend < 0) & (y1 >= y0) & (y1 >= y2)
    shift = np.zeros(len(p))
    shift[peak] = 0.5 * (y0[peak] - y2[peak]) / bend[peak]
    return p + np.clip(shift, -0.5, 0.5)


def _local(rr, inserted=None, noisy=None, final=False):
    """간격마다: 국소 중앙값, 거기서 벗어난 정도, 고친 결과가 들어야 하는 폭, 박동을 놓친 간격인지, 아티팩트인지.

    아티팩트 = 국소 중앙값에서 DEV_MS 넘게 벗어났고 앞뒤 간격과 매끄럽게 이어지지도 않는 간격, 또는 박동을
    놓친 간격. 벗어난 정도만 보면 깊고 느린 호흡에서 속는다: 숨 한 번에 간격이 300 ms 넘게 오르내리면
    (숨 한 번이 8~10박동) 11박동 중앙값은 그 한가운데에 머물러, 마루와 골의 멀쩡한 박동이 모두 250 ms 넘게
    벗어난 것으로 보인다. 심박이 서너 박자 만에 바뀌어 그대로 이어질 때도 같다. 그런 간격은 앞뒤 간격의
    평균에서 SMOOTH_MS 안에 있다(진폭 300 ms, 숨 한 번 8박동이면 90 ms). 놓치거나 더 잡은 박동은 그렇지 않다.
    앞뒤 간격은 실제로 검출된 박동 사이의 것을 쓴다(inserted: 끼워 넣은 박동 - 없는 셈 친다. 그러지 않으면
    한 번 끼워 넣은 것이 옆의 멀쩡한 긴 간격을 '매끄럽지 않게' 만들어 줄줄이 끼워 넣게 된다).
    final=True(고치기를 다 마친 뒤 정상 간격을 가를 때만)에는 놓친 박동을 제대로 채운 것이 분명한 박동을 실제
    박동으로 친다: 그 박동을 품은 실제 간격이 국소 중앙값의 정수배(조각 수)에서 MULTIPLE_TOL 안이고, 쪼갠 조각이
    바로 옆 실제 간격(의 조각)과 SMOOTH_MS 안일 때. 그것까지 없는 셈 치면 그 옆의 이상한 간격이 '두 배짜리
    이웃'과 비교되어 매끄러워 보인다(실측 세션 하나, 첫 마커 뒤 21.2분: 작은 박동을 놓친 1430 ms 간격이 이웃
    910 과 1810(국소 중앙값 937 의 1.93배, 박동 하나를 끼운 간격)의 평균 1360 에 가까워 정상으로 남았고,
    +520 ms 연속 차가 RMSSD 를 5분 동안 올렸다). 고치는 동안(final=False)에는 쓰지 않는다: 쪼갠 조각이 국소
    중앙값을 끌어내려 깊은 호흡의 긴 간격을 잘못 쪼갠 것까지 '정수배'로 보이게 하고, 그러면 옆의 긴 간격이
    줄줄이 쪼개진다. 마지막 판정에서만 쓰면 이 규칙 때문에 끼워 넣는 일은 생기지 않는다.

    국소 중앙값(11박동)만 쓰면 박동을 연달아 놓친 곳에서 속는다: 두 배짜리 간격이 여섯 개 넘게 이어지면
    중앙값 자체가 두 배가 되어 그 간격들이 정상으로 보인다(잡음으로 시작하는 phase 의 첫 15초에서 있던 일).
    그래서 넓은 기준(91박동 중앙값)의 GROSS_RATIO 배를 넘는 간격을 먼저 가려내고, 국소 중앙값과 흩어짐은
    그 자리를 이웃 값으로 이어 놓고 구한다. 로컬 녹화의 깨끗한 박동 5만 6천 개에서 넓은 기준 대비 비는
    0.54~1.36 이었고, 박동을 놓친 간격은 1.8 이상이었다(그 사이에는 하나도 없었다).
    다만 길다는 것만으로는 부족하다 - 심박이 한동안 실제로 1.6배 넘게 느려질 수도 있다. 박동을 놓쳤다고 보는
    것은 (1) 간격이 넓은 기준의 정수배에 가깝거나(박동 하나를 놓치면 두 배, 둘이면 세 배), (2) 신호가 나빴다는
    증거가 있을 때다(noisy: 가까이에 잡음으로 지운 검출이 있는 간격; 그때는 1.5배, 2.6배 같은 어중간한 길이도 나온다).
    """
    wide = median_filter(rr, size=WIDE_WINDOW, mode='reflect')
    ratio = rr / np.maximum(wide, 1.0)
    suspect = np.abs(ratio - np.round(ratio)) <= MULTIPLE_TOL
    if noisy is not None:
        suspect = suspect | noisy
    gross = (ratio > GROSS_RATIO) & suspect
    ref = rr
    if gross.any() and not gross.all():
        idx = np.arange(len(rr))
        ref = rr.copy()
        ref[gross] = np.interp(idx[gross], idx[~gross], rr[~gross])
    med = median_filter(ref, size=LOCAL_WINDOW, mode='nearest')
    dev = rr - med
    # (양 끝: 'nearest' 로 끝 값을 되풀이하면 흩어짐이 끝 간격 하나에 좌우된다 - 거울처럼 접어 실제 이웃을 쓴다)
    scale = 1.4826 * median_filter(np.abs(ref - med), size=SCALE_WINDOW, mode='reflect')
    if inserted is not None and inserted.any():
        # 끼운 박동 j 는 간격 j-1 과 j 사이에 있다(둘은 같은 실제 간격의 조각). final 이면, 그 실제 간격이 조각 수
        # x 국소 중앙값에 가깝고(+-MULTIPLE_TOL) 조각이 바로 옆 실제 간격의 조각과 SMOOTH_MS 안일 때 그 박동은
        # 실제 박동으로 친다 - 없는 셈 치는 것은 나머지뿐이다.
        group = np.cumsum(~inserted)[:-1] - 1
        parts = np.bincount(group)
        total = np.bincount(group, weights=rr)
        whole = total / np.maximum(np.bincount(group, weights=med) / parts, 1.0)
        piece = total / parts
        near = np.zeros(len(parts), dtype=bool)
        near[1:] |= np.abs(piece[1:] - piece[:-1]) <= SMOOTH_MS
        near[:-1] |= np.abs(piece[:-1] - piece[1:]) <= SMOOTH_MS
        filled = (np.abs(whole - parts) <= MULTIPLE_TOL) & near & final
        ignore = inserted.copy()
        j = np.where(inserted[1:-1])[0] + 1
        ignore[j] = ~filled[group[j - 1]]
        owner = np.cumsum(~ignore)[:-1] - 1            # 간격마다: 실제 박동 사이의 몇 번째 간격에 속하는가
        real = np.bincount(owner, weights=rr)
    else:
        owner, real = None, rr
    around = real.copy()                                 # 앞뒤 간격의 평균(양 끝은 하나뿐인 이웃)
    if len(real) >= 3:
        around[1:-1] = (real[:-2] + real[2:]) / 2.0
        around[0], around[-1] = real[1], real[-2]
    rough = np.abs(real - around) > SMOOTH_MS
    if owner is not None:
        rough = rough[owner]
    bad = ((np.abs(dev) > DEV_MS) & rough) | gross
    return med, dev, np.clip(K_SCALE * scale, TOL_FLOOR, DEV_MS), gross, bad


def successive_differences(t_ms, valid, synthetic=None):
    """연속 차 d[i] = rr[i+1] - rr[i] 와, 그중 쓸 수 있는 것의 표시(둘 다 길이 = 박동 수 - 2).

    쓸 수 있는 연속 차: 두 간격이 모두 유효하고(그 사이에 빠진 것이 없으니 정말 이웃한 간격이다),
    세 박동이 모두 실제로 검출된 것(끼워 넣거나 옮긴 것이 아님).
    """
    rr = np.diff(np.asarray(t_ms, dtype=float))
    valid = np.asarray(valid, dtype=bool)
    ok = valid[1:] & valid[:-1]
    if synthetic is not None:
        s = np.asarray(synthetic, dtype=bool)
        ok = ok & ~(s[:-2] | s[1:-1] | s[2:])
    return np.diff(rr), ok


def correct_beats(rpeaks, sfreq, removed=None):
    """R-peak 아티팩트 보정. rpeaks 는 표본 위치(실수 가능).

    removed: 검출됐지만 잡음으로 보고 지운 피크의 표본 위치(feature_extraction.remove_noise_beats 가 버린 것).
    그 근처(NEAR_S 초 안)의 긴 간격은 길이가 어중간해도 박동을 놓친 것으로 본다(_local).

    1단계 (큰 오류): 국소 중앙값에서 DEV_MS 넘게 벗어난 간격(지금까지와 같다), 그리고 넓은 기준의
        GROSS_RATIO 배를 넘는 간격(_local).
        가짜 박동 -> 삭제, 놓친 박동 -> 삽입(MAX_INSERT 개까지), 짧고-긴 쌍 -> 가운데 박동 재배치.
        삽입·삭제는 고친 간격이 국소 중앙값에서 '그 사람의 흩어짐' 안에 들 때만 한다. 그렇지 않으면
        그 간격을 제외한다 - 실제로 긴 간격을 둘로 쪼개 없는 박동을 만들지 않는다.
    2단계 (쌍): 이웃한 두 간격이 서로 반대 방향으로 흩어짐보다 크게 벗어나고 그 합이 정상 두 박자면
        (조기박동 + 보상성 휴지, 위치가 어긋난 박동) 가운데 박동을 중간으로 옮긴다.
    3단계 (몰림): 끼워 넣거나 옮긴 박동, 제외한 간격을 각각 하나로 세어 RUN_WINDOW 간격 안에 RUN_COUNT 개
        이상이면 그 구간을 제외한다. 잡음 구간에서는 하나하나 그럴듯하게 고쳐져도 전체가 믿을 수 없다.

    Returns
    -------
    t_ms : (n,) 보정된 R-peak 시각(ms)
    valid : (n-1,) 쓸 수 있는 NN 간격
    n_fixed : 고친 횟수
    info : {'synthetic': (n,) 끼워 넣거나 옮긴 박동, 'diff_ok': (n-2,) 쓸 수 있는 연속 차,
            'n_inserted', 'n_deleted', 'n_moved', 'n_run_excluded'}
    """
    t = np.asarray(rpeaks, dtype=float) / float(sfreq) * 1000.0
    gone = np.sort(np.asarray([] if removed is None else removed, dtype=float)) / float(sfreq) * 1000.0

    def noisy(times):
        """간격마다: 그 간격에서 NEAR_S 초 안에 잡음으로 지운 검출이 있는가."""
        return (np.searchsorted(gone, times[1:] + NEAR_S * 1000.0) > np.searchsorted(gone, times[:-1] - NEAR_S * 1000.0))

    synth = np.zeros(len(t), dtype=bool)              # 끼워 넣거나 옮긴 박동
    ins = np.zeros(len(t), dtype=bool)                # 그중 끼워 넣은 박동
    info = {'n_inserted': 0, 'n_deleted': 0, 'n_moved': 0, 'n_run_excluded': 0}
    if len(t) < LOCAL_WINDOW:
        rr = np.diff(t)
        valid = (rr >= NNI_MIN) & (rr <= NNI_MAX)
        info.update(synthetic=synth, diff_ok=successive_differences(t, valid, synth)[1])
        return t, valid, 0, info

    banned = []                       # 고칠 수 없어 제외하기로 한 간격의 시작 시각(ms)
    n_fixed = 0
    for _ in range(2 * len(t)):
        rr = np.diff(t)
        med, dev, tol, gross, bad = _local(rr, ins, noisy(t))
        if banned:                                   # 제외하기로 한 간격(시작 시각으로 기억한다)은 다시 보지 않는다
            start = np.asarray(banned)
            j = np.searchsorted(t, start)
            same = j < len(bad)
            same[same] = np.abs(t[j[same]] - start[same]) < 1e-6
            bad[j[same]] = False
        if not bad.any():
            break
        i = int(np.argmax(np.where(bad, np.abs(dev) + 1.0, 0.0)))     # 가장 심한 것부터
        fixed = False
        if dev[i] < 0 and not gross[i]:
            # 가짜 박동이 정상 간격을 둘로 쪼갠 경우 -> 합친다
            if i + 1 < len(rr) and abs(rr[i] + rr[i + 1] - med[i]) <= tol[i]:
                t, synth, ins = np.delete(t, i + 1), np.delete(synth, i + 1), np.delete(ins, i + 1)
                info['n_deleted'] += 1
                fixed = True
            elif i >= 1 and abs(rr[i - 1] + rr[i] - med[i]) <= tol[i]:
                t, synth, ins = np.delete(t, i), np.delete(synth, i), np.delete(ins, i)
                info['n_deleted'] += 1
                fixed = True
        else:
            # 박동을 놓쳐 간격이 k배가 된 경우 -> 끼워 넣는다(표시를 남긴다)
            k = int(round(rr[i] / max(med[i], 1.0)))
            if 2 <= k <= MAX_INSERT + 1 and abs(rr[i] / k - med[i]) <= tol[i]:
                t = np.insert(t, i + 1, t[i] + np.arange(1, k) * rr[i] / k)
                synth = np.insert(synth, i + 1, np.ones(k - 1, dtype=bool))
                ins = np.insert(ins, i + 1, np.ones(k - 1, dtype=bool))
                info['n_inserted'] += k - 1
                fixed = True
        if not fixed:
            # 반대 방향으로 벗어난 쌍만 재배치한다(호흡에 따른 변화는 같은 방향으로 천천히 변한다)
            for a, b2 in ((i, i + 1), (i - 1, i)):
                if 0 <= a and b2 < len(rr) and dev[a] * dev[b2] < 0:
                    pair_sum = rr[a] + rr[b2]
                    if abs(pair_sum - (med[a] + med[b2])) <= DEV_MS:
                        t[a + 1] = t[a] + pair_sum / 2.0
                        synth[a + 1] = True
                        info['n_moved'] += 1
                        fixed = True
                        break
        if fixed:
            n_fixed += 1
        else:
            banned.append(t[i])

    for _ in range(len(t)):
        rr = np.diff(t)
        med, dev, tol, _gross, _bad = _local(rr, ins, noisy(t))
        cand = np.where((dev[:-1] * dev[1:] < 0) & (np.abs(dev[:-1]) > tol[:-1]) & (np.abs(dev[1:]) > tol[1:]))[0]
        cand = [i for i in cand if abs(rr[i] + rr[i + 1] - (med[i] + med[i + 1])) <= DEV_MS]
        if not cand:
            break
        i = max(cand, key=lambda j: abs(dev[j]) + abs(dev[j + 1]))
        t[i + 1] = t[i] + (rr[i] + rr[i + 1]) / 2.0
        synth[i + 1] = True
        info['n_moved'] += 1
        n_fixed += 1

    rr = np.diff(t)
    med, dev, _tol, gross, bad = _local(rr, ins, noisy(t), final=True)
    valid = ~bad & (rr >= NNI_MIN) & (rr <= NNI_MAX)

    # 몰려 있는 곳. 사건 하나 = 제외된 간격 하나(그 간격), 또는 끼워 넣거나 옮긴 박동 하나(그 박동에 닿은 두 간격).
    # 이어 붙은 것도 따로 센다: 박동 셋을 연달아 끼워 넣은 곳은 사건 셋이다.
    bad_i = np.where(~valid)[0]
    syn_j = np.where(synth)[0]
    first = np.r_[bad_i, np.maximum(syn_j - 1, 0)]
    last = np.r_[bad_i, np.minimum(syn_j, len(valid) - 1)]
    order = np.argsort(first, kind='stable')
    first, last = first[order], last[order]
    drop = np.zeros(len(valid), dtype=bool)
    for a in range(len(first) - RUN_COUNT + 1):
        b = a + RUN_COUNT - 1
        end = int(last[a:b + 1].max())
        if end - first[a] < RUN_WINDOW:
            drop[max(int(first[a]) - 1, 0):min(end + 2, len(valid))] = True
    info['n_run_excluded'] = int((valid & drop).sum())
    valid &= ~drop

    info['synthetic'] = synth
    info['diff_ok'] = successive_differences(t, valid, synth)[1]
    return t, valid, n_fixed, info


def difference_stats(diffs):
    """연속 차(ms)들에서 RMSSD, SDSD, NN50, pNN50. 정의는 pyhrv 와 같다.

    (pyhrv 의 SDSD 는 연속 차의 '절댓값'의 표준편차다. 지금까지 보고해 온 값과 이어지도록 그대로 따른다.)
    """
    d = np.abs(np.asarray(diffs, dtype=float))
    if d.size < 2:
        raise ValueError('연속 차가 %d개뿐이라 RMSSD 를 구할 수 없습니다' % d.size)
    nn50 = int(np.sum(d > 50.0))
    return {'rmssd': float(np.sqrt(np.mean(d ** 2))), 'sdsd': float(np.std(d, ddof=1)),
            'nn50': nn50, 'pnn50': float(nn50 / d.size * 100.0)}


def _curve_values(t_ms, diff_ok, sfreq, starts, win, edge):
    """창마다(시작 표본 starts, 길이 win) 쓸 수 있는 연속 차의 가중 RMSSD -> 배열, 또는 None(값이 하나도 없음).

    연속 차는 각각 가운데 박동의 시각에 놓고 센다. 가중치는 창의 양 끝에서 잰다: 끝에서 edge 안은 코사인으로
    완만하게 낮추고(끝에서 0) 나머지는 1. 창이 녹화 밖으로 나가도(시작이 0 보다 작거나 끝이 녹화 끝을 넘어도)
    된다 - 연속 차는 녹화 안에만 있으니 녹화 밖 부분은 저절로 빠지고, 가중치는 원래 창의 끝에서 잰다.
    쓸 수 있는 연속 차가 MIN_DIFFS 보다 적은 창은 가까운 창의 값으로 메운다(값이 빈 점은 서버가 받지 못한다).
    """
    t = np.asarray(t_ms, dtype=float)
    d, ok = np.diff(np.diff(t)), np.asarray(diff_ok, dtype=bool)
    pos = (t * sfreq / 1000.0)[1:-1][ok]            # 연속 차마다 가운데 박동의 위치(표본)
    d2 = d[ok] ** 2
    out = np.full(len(starts), np.nan)
    for k, start in enumerate(starts):
        a, b = np.searchsorted(pos, start, side='left'), np.searchsorted(pos, start + win, side='left')
        if b - a >= MIN_DIFFS:
            x = pos[a:b] - start
            near = np.minimum(x, win - x)
            w = np.where(near < edge, 0.5 - 0.5 * np.cos(np.pi * near / edge), 1.0)
            if w.sum() > 0:
                out[k] = float(np.sqrt(np.sum(w * d2[a:b]) / w.sum()))
    known = np.isfinite(out)
    if not known.any():
        return None
    if not known.all():
        idx = np.arange(out.size)
        nearest = idx[known][np.argmin(np.abs(idx[:, None] - idx[known][None, :]), axis=1)]
        out = out[nearest]
    return out


def sliding_rmssd(t_ms, valid, diff_ok, n_samples, sfreq):
    """RMSSD 시간 경과, 녹화 안에 다 들어가는 5분 창만(0초부터 10초 간격). 값만 돌려준다.

    창의 양 끝 TAPER_S 는 코사인으로 완만하게 낮춘 가중치를 준다: 가운데 3분은 그대로 1, 끝으로 갈수록 0.
    네모난 창에서는 큰 연속 차 하나가 들어오는 10초에 곡선이 뛰고 5분 뒤에 도로 떨어진다(계단). 가중치를
    주면 60초에 걸쳐 들어오고 나간다. 쓸 수 있는 연속 차가 모자란 창은 가까운 창의 값으로 메우고, 그런
    창뿐이면 빈 목록을 돌려준다 - 5분이 안 되는 녹화와 같다. 예외는 내지 않는다.
    화면에 보내는 곡선은 녹화 처음부터 끝까지인 rmssd_curve 다(가운데는 이 함수와 같은 창이라 자료가 있는 창은
    같은 값이다. 자료가 모자라 메우는 창은 더 가까운 끝 창의 값으로 메울 수 있다).
    """
    win, step, edge = int(sfreq * WIN_S), int(sfreq * STEP_S), float(sfreq * TAPER_S)
    out = _curve_values(t_ms, diff_ok, sfreq, range(0, n_samples - win + 1, step), win, edge)
    return [] if out is None else out.tolist()


def rmssd_curve(t_ms, valid, diff_ok, n_samples, sfreq):
    """RMSSD 시간 경과를 녹화 처음부터 끝까지 -> [[창 가운데 시각(초), RMSSD(ms)], ...]. 0초 = 첫 마커.

    가운데 시각은 0초부터 10초 간격, 녹화 끝까지. 창은 그 시각을 가운데로 둔 5분이되 녹화 밖은 잘라 낸다:
    5분 창이 다 들어가는 곳(2.5분 ~ 끝 2.5분 전)은 sliding_rmssd 와 같은 창이고(자료가 있는 창은 같은 값,
    모자라 메우는 창은 더 가까운 끝 창에서 메울 수 있다), 양 끝 2.5분은 녹화 안에 든 부분만 쓴다(맨 처음·
    맨 끝 점은 2.5분 자료). 가중치는 원래 5분 창의 끝에서 재므로, 녹화 끝에 닿은 쪽은 낮추지 않고(녹화 밖에서
    박동이 들어오고 나가는 일이 없다) 가운데 창으로 넘어가는 곳에서도 값이 끊기지 않는다. 끝 창도 쓸 연속
    차가 MIN_DIFFS 보다 적으면 가까운 창의 값으로 메운다. 5분이 안 되는 녹화, 쓸 수 있는 연속 차가 없는
    녹화는 빈 목록(지금까지와 같다).
    시각을 점마다 붙여 보내므로 화면은 값만 있는 옛 목록(첫 점 = 2.5분)과 구분할 수 있다.
    """
    win, step, edge = int(sfreq * WIN_S), int(sfreq * STEP_S), float(sfreq * TAPER_S)
    if n_samples < win:
        return []
    half = win // 2                              # 2.5분 = 10초 간격의 15칸: 가운데 창이 sliding_rmssd 의 창과 겹친다
    centers = range(0, n_samples + 1, step)
    out = _curve_values(t_ms, diff_ok, sfreq, [c - half for c in centers], win, edge)
    if out is None:
        return []
    return [[round(c / sfreq, 3), float(v)] for c, v in zip(centers, out)]
