# -*- coding: utf-8 -*-
"""좁은 선 잡음 제거 — 자극기 고조파와 장비 고유 선.

무엇을 지우나
    OneClick 녹화(125 Hz)에는 뇌파가 아닌 좁은 선이 실려 있다.
      * 자극기 전기 잡음: 자극 주파수의 배수 묶음. 자극 블록에만 있고, 블록·세션마다
        주파수가 다르다(약 40·20·10·5 Hz 계열). 62.5 Hz 위 고조파는 접혀 들어와
        25.7·35.6·45.6 Hz 같은 자리에도 선다. 주변보다 10~40 dB 세다.
      * 장비 선: 정확히 31.25 Hz(표본율의 1/4). 자극과 무관하게 수시로 나온다.
    지우지 않으면 Raw PSD 에 뾰족한 봉우리가 서고, 자극 구간의 beta·gamma 파워와
    지형도·연결성이 뇌파가 아니라 자극 전류를 재게 된다.

어떻게 구분하나
    알파·방추파도 스펙트럼에서는 봉우리라, '좁아 보이는가'로는 가를 수 없다(이 기준은
    후보를 추리는 데만 쓴다). 가르는 것은 위상이다. 뇌파 리듬은 몇 초면 위상이 흐트러지고,
    선은 수십 초가 지나도 그대로다. 한 구간을 선으로 확정하려면 세 가지를 모두 넘어야 한다.
      1) 8초 뒤의 자기 자신과 위상이 맞는다(시차 결합도 0.40 이상, 3분 이상 이어짐).
      2) 같은 구간·같은 채널에서 0.35~1.15 Hz 옆 16곳을 똑같이 쟀을 때보다 5 표준편차
         이상 높다. '선이 없을 때의 값'은 채널끼리 얼마나 닮았는지에 따라 달라 공식으로는
         믿을 수 없어서, 그 녹화의 그 자리에서 직접 잰다.
      3) 16 Hz 아래(알파·방추파 대역)에서는 24초 뒤에도 위상이 맞는다. 실측에서 아주
         안정적인 알파파는 8초 뒤 0.45 → 24초 뒤 0.19 로 무너졌고, 선은 0.46~0.79 로 남았다.
    자극 고조파는 따로 확인한다. 고조파는 모두 자극기의 한 시계에 묶여 있어, 가장 또렷한
    선의 위상을 k 배 한 것과 블록 내내 같은 위상차를 유지한다. 접혀 들어온 높은 고조파는
    주파수 흔들림이 k 배라 제 힘으로는 1)을 넘지 못하지만 이 방법으로는 또렷이 잡히고,
    알파파는 자극기 시계를 따르지 않으므로 자극 기본 주파수(약 10 Hz)와 겹쳐도 섞이지 않는다.

어떻게 지우나
    선마다 그 주파수로 복조해(lock-in) 천천히 변하는 진폭·위상을 구하고, 다시 세운
    사인파를 뺀다. 빼는 방식이라 선이 없는 구간·채널과 선이 없는 녹화는 한 비트도
    바뀌지 않는다. 진폭·위상은 될 수 있는 한 길게(수십 초) 다듬어 구하고, 그래서 선이
    남을 때만 줄인다. 선과 함께 빠지는 그 자리(폭 0.02~0.1 Hz)의 뇌파는 0.3 Hz 옆의
    뇌파를 같은 폭으로 떠서 메운다 — 메우지 않으면 PSD 에 홈이 패이고, 이 프로그램의
    대역 비율은 스펙트럼의 최솟값을 기준으로 삼기 때문에 홈 하나가 모든 대역 값을 흔든다.
    센 선을 걷어 내야 밑의 약한 선이 드러나므로 새로 빠지는 것이 없을 때까지 되풀이한다.
    2~50 Hz 만 다룬다. 60 Hz 전원은 뒤의 100 Hz 재표본화가 지우므로 두어서, 선이 없는
    녹화의 결과가 이전 버전과 똑같게 한다.

어디서 부르나
    auto_crop_csv 가 크롭 '전에' 부른다(strip_line_noise_rows). 크롭은 잡음 구간을
    잘라 이어 붙이므로(녹화당 이음매 8~89개) 그 뒤에는 선의 위상이 이음매마다 끊긴다.
    main_analysis 도 대역통과 뒤에 한 번 부른다(strip_line_noise_raw) — 크롭을 끈 경로용이고,
    이미 지운 신호에서는 찾을 것이 없어 그대로 통과한다.

끄기
    환경변수 ONECLICK_LINE_REMOVAL=0
"""
import os

import numpy as np

ENV_SWITCH = 'ONECLICK_LINE_REMOVAL'

FMIN, FMAX = 2.0, 50.0        # 이 밖은 건드리지 않는다
MIN_SECONDS = 96.0            # 이보다 짧은 자료는 판정할 수 없어 그대로 둔다

# ── 후보 추리기: 32초 창 단시간 스펙트럼에서 좁게 튀는 bin ──
WIN_S, HOP_S = 32.0, 16.0
INNER_HZ, OUTER_HZ = 0.125, 0.5      # 기준선은 0.125~0.5 Hz 떨어진 bin 들의 평균(로그 파워)
POOL_DB = 5.0                        # 채널 평균이 이만큼 높거나
STRONG_DB, STRONG_CH = 9.0, 2        # 두 채널 이상에서 이만큼 높거나
SOLO_DB = 16.0                       # 한 채널에서라도 이만큼 높으면 그 창은 '튐'
PERSIST = (3, 6)                     # 연속 6개 창 중 3개 이상 튀어야 후보
CHANNEL_DB = 4.0                     # 후보 판정에 쓸 채널: 튄 창들의 평균이 이 이상
MAX_CANDIDATES = 60

# ── 판정: 시차 결합도. 복조 신호는 1초 간격으로 줄여서 본다 ──
BLOCK_S = 1.0                        # 줄인 뒤의 표본 간격
DEMOD_BLOCKS = 4                     # 줄일 때 쓰는 Hann 창 길이(묶음). 60 Hz 가 새어 들지 않게 길게
VALID_BOX = 5                        # 다듬는 상자 길이(세 번 겹쳐 표준편차 2.5초)
LAG = 8                              # 8초 뒤와 비교 (리듬은 1~2초면 위상이 흐트러진다)
COH_WIN, COH_HOP = 64, 16
COH_ON, COH_KEEP = 0.45, 0.30        # 창 단위: 켜짐 판정, 이어 붙일 때의 하한
COH_MIN = 0.40                       # 구간 결합도가 이 아래면 선으로 확정하지 않는다
COH_STRONG = 0.70                    # 이만큼 또렷하면 MIN_SURE_S 보다 짧아도 확정할 수 있다
MIN_SURE_S = 180.0                   # 그렇지 않으면 이만큼은 이어져야 확정한다(짧은 우연을 거른다)
NULL_CENTRE = 0.75                   # 옆 주파수는 양쪽으로 이만큼 떨어진 곳을 한 번씩 더 복조해서
NULL_STEPS = (-0.4, -0.3, -0.2, -0.1, 0.1, 0.2, 0.3, 0.4)   # 그 둘레를 0.1 Hz 간격으로 본다 (0.35~1.15 Hz 옆, 16곳)
LAG_FAR = 24                         # 리듬과 가르는 두 번째 시차
F_STRICT, PLATEAU = 16.0, 0.6        # 이 주파수 아래(알파·방추파 대역)는 LAG_FAR 뒤에도 결합도가 이 비율은 남아야 한다
Z_SURE = 5.0                         # 옆 주파수들의 결합도보다 이만큼(표준편차) 높아야 확정
Z_SD_FLOOR = 0.02
COH_DEVICE, Z_DEVICE = 0.30, 4.0     # 장비 선이 이 녹화에서 확정됐을 때, 그 선에만 쓰는 낮은 기준
SAME_HZ = 0.03
EDGE_POWER = 0.3                     # 구간 가장자리 창은 위상이 맞는 파워가 중앙값의 이 배는 돼야 남긴다
CHANNEL_COH = 0.30                   # 채널별로 이 이상인 채널에서만 뺀다
GAP_S = 48.0

# ── 제거 ──
TRACK_BOXES = (31, 15, 7, 3)         # 진폭·위상을 다듬는 길이 후보(긴 것부터; 표준편차 15.5~1.5초)
RESID_OK = 1.5                       # 뺀 뒤 선 자리의 파워가 옆의 이 배 이하면 그 길이로 정한다
FM_LAG = 2
FM_SMOOTH = 30
PAD = 24                             # 켜지고 꺼지는 때를 보려고 구간 앞뒤로 더 보는 길이(묶음)
ENV_STRONG, ENV_ON = 6.0, 0.3        # 선이 바닥의 6배 이상 세면, 세기의 0.3배 이상인 곳에서만 뺀다
FILL_HZ = 0.3                        # 뺀 자리를 메울 뇌파를 떠 오는 거리(양옆)

# ── 같은 자극의 고조파 묶음 ──
REF_COH, REF_MIN = 0.50, 120         # 이만큼 또렷하고(결합도) 길게(초) 켜진 선을 기준으로 삼는다
FAMILY_DEN, FAMILY_NUM = 8, 64       # 기준 선이 k_ref 번째(<=8), 찾는 선이 k 번째(<=64) 고조파라고 보고 맞춰 본다
FAMILY_HZ = 0.04                     # 예상 주파수와 후보 주파수의 허용 차
LOCK_MIN = 0.35                      # 기준 위상에 묶인 정도(0~1)가 이 이상이고 옆 주파수보다 Z_SURE 만큼 높아야 고조파로 본다
MAX_PASSES = 3                       # 지우고 다시 찾기를 되풀이하는 횟수 상한


def enabled():
    return os.environ.get(ENV_SWITCH, '1').strip().lower() not in ('0', 'false', 'no', 'off')


# ══════════════════════════════════════════════════════════════════════════
#  작은 도구
# ══════════════════════════════════════════════════════════════════════════
def _box(x, length):
    """가운데 맞춘 이동 합(같은 길이, 가장자리는 있는 만큼만). 마지막 축."""
    n = x.shape[-1]
    half = max(int(length) // 2, 0)
    c = np.concatenate([np.zeros(x.shape[:-1] + (1,), dtype=x.dtype), np.cumsum(x, axis=-1)], axis=-1)
    idx = np.arange(n)
    return c[..., np.minimum(idx + half + 1, n)] - c[..., np.maximum(idx - half, 0)]


def _smooth(x, length, w=None, passes=3):
    """상자를 세 번 겹친(거의 가우스) 평균. w 가 있으면 가중 평균이고, 가중치가 닿지 않는 곳은 0."""
    den = np.ones(x.shape[-1]) if w is None else np.asarray(w, dtype=float)
    num = x if w is None else x * den
    for _ in range(passes):
        num, den = _box(num, length), _box(den, length)
    out = np.zeros_like(num)
    ok = den > 1e-9
    out[..., ok] = num[..., ok] / den[ok]
    return out


def _demod(x, phase, block):
    """exp(-i*phase) 를 곱한 뒤 1묶음 간격으로 줄인다 -> (n_ch, n_blocks - DEMOD_BLOCKS + 1).

    줄이기 전에 길이 DEMOD_BLOCKS 묶음의 Hann 창으로 평균한다. 단순 평균으로 줄이면
    60 Hz 전원(주변보다 40~69 dB 셈)이 -30 dB 만 눌린 채 접혀 들어와, 없는 선을 만들어 낸다.
    z[m] 의 가운데 시각은 (m + DEMOD_BLOCKS/2) 묶음이다.
    """
    q = DEMOD_BLOCKS
    nb = x.shape[1] // block
    if nb < q:
        return np.zeros((x.shape[0], 0), dtype=complex)
    p = (x[:, :nb * block] * np.exp(-1j * phase[:nb * block])).reshape(x.shape[0], nb, block)
    w = np.hanning(q * block + 1)[:-1].reshape(q, block)
    w = w / w.sum()
    out = np.zeros((x.shape[0], nb - q + 1), dtype=complex)
    for i in range(q):
        out += (p @ w[i])[:, i:nb - q + 1 + i]
    return out


def _screen(x, fs):
    """단시간 스펙트럼에서 좁게 튀는 bin 을 찾아 후보 [(주파수, 최대 dB, 쓸 채널)] 를 돌려준다."""
    n_ch, n = x.shape
    nwin, hop = int(WIN_S * fs), int(HOP_S * fs)
    n_frames = 1 + (n - nwin) // hop
    if n_frames < PERSIST[1]:
        return []
    freqs = np.fft.rfftfreq(nwin, 1.0 / fs)
    df = freqs[1] - freqs[0]
    inner, outer = int(round(INNER_HZ / df)), int(round(OUTER_HZ / df))
    lo = max(int(np.ceil(FMIN / df)), outer)
    hi = min(int(np.floor(FMAX / df)), len(freqs) - 1 - outer)
    if hi <= lo:
        return []
    ks = np.arange(lo, hi + 1)
    window = np.hanning(nwin)
    starts = np.arange(n_frames) * hop

    prom = np.zeros((n_ch, n_frames, ks.size), dtype=np.float32)
    live = np.zeros(n_ch, dtype=bool)
    for c in range(n_ch):
        if not np.any(x[c]):
            continue
        frames = np.stack([x[c, s:s + nwin] for s in starts])
        frames = frames - frames.mean(axis=1, keepdims=True)
        logp = 10 * np.log10(np.abs(np.fft.rfft(frames * window, axis=1)) ** 2 + 1e-300)
        cs = np.concatenate([np.zeros((n_frames, 1)), np.cumsum(logp, axis=1)], axis=1)
        base = (cs[:, ks - inner + 1] - cs[:, ks - outer]                 # k-outer .. k-inner
                + cs[:, ks + outer + 1] - cs[:, ks + inner]) / (2.0 * (outer - inner + 1))
        prom[c] = logp[:, ks] - base
        live[c] = True
    if not live.any():
        return []
    p = prom[live]
    pooled = p.mean(axis=0)
    solo = p.max(axis=0)
    hit = (pooled >= POOL_DB) | ((p >= STRONG_DB).sum(axis=0) >= min(STRONG_CH, p.shape[0])) | (solo >= SOLO_DB)
    need, span = PERSIST
    csum = np.vstack([np.zeros((1, ks.size), dtype=np.int32), np.cumsum(hit, axis=0, dtype=np.int32)])
    run = csum[span:] - csum[:-span]
    idx = np.where((run >= need).any(axis=0))[0]
    if idx.size == 0:
        return []
    score = np.where(hit, np.maximum(pooled, 0) + 0.25 * solo, 0).sum(axis=0)
    live_idx = np.where(live)[0]
    cands = []
    for g in np.split(idx, np.where(np.diff(idx) > 2)[0] + 1):
        j = g[np.argmax(score[g])]
        frames_hit = hit[:, j]
        per_ch = p[:, frames_hit, j].mean(axis=1) if frames_hit.any() else np.zeros(p.shape[0])
        chans = live_idx[per_ch >= CHANNEL_DB]
        if chans.size == 0:
            chans = live_idx[[int(np.argmax(per_ch))]]
        cands.append((float(score[j]), float(freqs[ks[j]]), float(solo[:, j].max()), chans))
    cands.sort(key=lambda c: -c[0])
    return [(f, mx, ch) for _, f, mx, ch in cands[:MAX_CANDIDATES]]


def _lag_terms(z):
    """시차 곱과 그 크기 기준(채널별). z(n_ch, m) -> (prod, pw), 길이 m - LAG."""
    prod = z[:, LAG:] * np.conj(z[:, :-LAG])
    pw = 0.5 * (np.abs(z[:, LAG:]) ** 2 + np.abs(z[:, :-LAG]) ** 2)
    return prod, pw


def _coherence(z, with_power=False):
    """복조 신호 z(n_ch, m) 의 시차 결합도를 창마다(채널을 합쳐서).

    with_power 면 (결합도, 창마다의 '위상이 맞는 파워')를 돌려준다.
    """
    m = z.shape[1]
    if m < COH_WIN:
        return (np.zeros(0), np.zeros(0)) if with_power else np.zeros(0)
    prod, pw = _lag_terms(z)
    cp = np.concatenate([[0], np.cumsum(prod.sum(axis=0))])
    cw = np.concatenate([[0], np.cumsum(pw.sum(axis=0))])
    n_win = 1 + (m - COH_WIN) // COH_HOP
    a = np.arange(n_win) * COH_HOP
    b = np.minimum(a + COH_WIN - LAG, prod.shape[1])
    den = cw[b] - cw[a]
    num = np.abs(cp[b] - cp[a])
    coh = np.where(den > 0, num / np.maximum(den, 1e-300), 0.0)
    return (coh, num) if with_power else coh


def _tentative(coh, power, m):
    """창 단위 결합도 -> 선이 있어 보이는 구간 [(a, b, 평균 결합도)] (복조 신호의 index).

    결합도는 파워로 가중한 값이라, 센 선에 10초만 걸친 창도 높게 나온다. 그대로 두면 구간이
    실제보다 앞뒤로 1분씩 넓어지므로, 가장자리에서 '위상이 맞는 파워'가 구간 중앙값의
    EDGE_POWER 배에 못 미치는 창은 잘라 낸다.
    """
    if coh.size == 0:
        return []
    keep = coh >= COH_ON
    for step in (1, -1):                      # 켜진 창에 붙은 조금 약한 창까지 잇는다
        order = range(1, coh.size) if step == 1 else range(coh.size - 2, -1, -1)
        for i in order:
            if not keep[i] and keep[i - step] and coh[i] >= COH_KEEP:
                keep[i] = True
    runs, i = [], 0
    while i < coh.size:
        if not keep[i]:
            i += 1
            continue
        e = i
        while e + 1 < coh.size and keep[e + 1]:
            e += 1
        runs.append([i, e])
        i = e + 1
    merged = []
    for a, b in runs:
        if merged and (a - merged[-1][1]) * COH_HOP <= GAP_S / BLOCK_S:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    out = []
    for a, b in merged:
        floor = EDGE_POWER * float(np.percentile(power[a:b + 1], 20))
        while a < b and power[a] < floor:
            a += 1
        while b > a and power[b] < floor:
            b -= 1
        out.append((a * COH_HOP, min(m, b * COH_HOP + COH_WIN), float(np.mean(coh[a:b + 1]))))
    return out


def _locked(z):
    """복조 신호 z(n_ch, m) 가 구간 내내 한 위상에 머무는 정도(0~1). 채널을 합쳐서 본다."""
    num = float(np.sum(np.abs(z.mean(axis=1)) ** 2))
    den = float(np.sum(np.mean(np.abs(z) ** 2, axis=1)))
    return float(np.sqrt(num / max(den, 1e-300)))


def _excess(resid):
    """뺀 뒤의 복조 신호에서, 선 자리(±0.05 Hz) 파워가 그 옆(0.08~0.35 Hz)의 몇 배인지."""
    m = resid.shape[1]
    if m < 64:
        return 0.0
    spec = np.abs(np.fft.fft(resid * np.hanning(m), axis=1)) ** 2
    f = np.abs(np.fft.fftfreq(m, BLOCK_S))
    centre = spec[:, f <= 0.05].mean(axis=1)
    side = np.median(spec[:, (f >= 0.08) & (f <= 0.35)], axis=1) / 0.693
    ok = side > 0
    return float(np.median(centre[ok] / side[ok])) if ok.any() else 0.0


def _track(zb, chans, w):
    """진폭·위상 궤적. 가장 길게 다듬은 것부터 보아, 선이 남지 않는 가장 긴 것을 고른다."""
    on = int(w.sum())
    choice = None
    for length in TRACK_BOXES:
        if 2 * length > on and length != TRACK_BOXES[-1]:
            continue
        z2 = _smooth(zb, length, w) * w
        choice = (z2, length)
        if _excess((zb[chans] - z2[chans]) * w) <= RESID_OK:
            break
    return choice


def _gate(zb, use, a, b):
    """선이 실제로 켜져 있는 곳(묶음 단위 0/1). a, b 는 판정이 가리킨 구간(zb 안의 index).

    선이 바닥보다 뚜렷이 세면 포락선으로 켜짐·꺼짐을 따라가고(판정 구간 밖으로 조금 넘친 것도 잡는다),
    약하면 판정 구간을 그대로 쓴다.
    """
    m = zb.shape[1]
    w = np.zeros(m)
    w[a:b] = 1.0
    env = np.sum(np.abs(_smooth(zb[use], 3)) ** 2, axis=0)
    outside = np.r_[env[:a], env[b:]]
    if outside.size < 8:
        return w
    level, floor = np.median(env[a:b]), np.median(outside)
    if not level > ENV_STRONG * floor:
        return w
    on = env >= ENV_ON * level
    w = np.zeros(m)
    i = 0
    while i < m:                               # 판정 구간과 겹치는 켜진 덩어리만 남긴다
        if not on[i]:
            i += 1
            continue
        e = i
        while e + 1 < m and on[e + 1]:
            e += 1
        if e >= a and i < b:
            w[i:e + 1] = 1.0
        i = e + 1
    return w if w.any() else np.where((np.arange(m) >= a) & (np.arange(m) < b), 1.0, 0.0)


def _ratios(f_ref, f_c, fs):
    """f_c 가 f_ref 와 같은 자극에서 나온 고조파일 수 있는 비(k/k_ref) 목록. 접힘을 감안한다."""
    out = set()
    for den in range(1, FAMILY_DEN + 1):
        f0 = f_ref / den
        if f0 < 0.5:
            break
        for num in range(1, FAMILY_NUM + 1):
            if num == den:
                continue
            f = (num * f0) % fs
            if f > fs / 2:
                f = fs - f
            if abs(f - f_c) <= FAMILY_HZ:
                out.add(num / float(den))
    return sorted(out)


def remove_lines(data, sfreq, verbose=False):
    """좁은 선 잡음을 뺀 신호와, 무엇을 뺐는지를 돌려준다.

    data : (n_channels, n_samples) float, 단위 V, 0.5~60 Hz 대역통과를 거친 연속 신호.
    반환 : (cleaned, info). 선이 없으면 cleaned 는 data 와 값이 완전히 같다.
           info['lines'] = [{'freq', 't_start', 't_end', 'n_channels', 'max_db', 'coherence', 'z',
                             'rms_uv', 'track_s', 'harmonic_of'}, ...]
    """
    data = np.asarray(data)
    fs = float(sfreq)
    info = {'lines': [], 'candidates': 0, 'rejected': 0, 'passes': 0}
    if data.ndim != 2 or data.shape[1] < MIN_SECONDS * fs or not np.isfinite(data).all():
        return data.copy(), info
    n_ch, n = data.shape
    work = data - data.mean(axis=1, keepdims=True)
    block = int(round(BLOCK_S * fs))
    q = DEMOD_BLOCKS
    t = np.arange(n) / fs
    total = np.zeros_like(work)
    # _demod 의 Hann 창은 FILL_HZ 떨어진 성분을 이만큼 줄여서 내준다. 메울 때 되돌린다.
    hann = np.hanning(q * block + 1)[:-1]
    fill_gain = hann.sum() / abs(np.sum(hann * np.exp(-2j * np.pi * FILL_HZ * np.arange(hann.size) / fs)))

    def pair(z):
        """복조 신호 z 의 시차 결합도 두 가지: (구간 통째로, 창 평균)."""
        prod, pw = _lag_terms(z)
        whole = float(abs(prod.sum()) / max(float(pw.sum()), 1e-300))
        coh = _coherence(z)
        return whole, (float(np.mean(coh)) if coh.size else whole)

    def judge(chans, s0, s1, phase, freq, short_ok):
        """[s0, s1) 구간이 위상 phase 를 따르는 선인지: 'sure'(확정) / 'device'(장비 선으로는 받아들일 만함) / None.

        세 가지를 본다.
          1) LAG 초 뒤의 자기 자신과 위상이 맞는가 (결합도 >= COH_MIN, 충분히 길게).
          2) 16 Hz 아래에서는 LAG_FAR 초 뒤에도 맞는가. 아주 안정적인 알파파는 8초 뒤까지는
             위상이 꽤 맞지만(실측 0.45) 24초 뒤에는 무너진다(0.19). 선은 남는다(0.46~0.79).
          3) 바로 옆 주파수들보다 두드러지는가. '선이 없을 때의 결합도'는 채널끼리 얼마나 닮았는지,
             그 대역에 리듬이 얼마나 있는지에 따라 달라 공식으로는 믿을 수 없다. 같은 구간·같은
             채널에서 0.35~1.15 Hz 옆 16곳을 똑같이 재어 그 분포를 기준으로 삼는다.
        """
        zb = _demod(work[chans, s0:s1], phase, block)
        if zb.shape[1] < LAG_FAR + 8:
            return None, (0.0, 0.0), 0.0
        z = _smooth(zb, VALID_BOX)
        line = pair(z)
        dur = (s1 - s0) / fs
        is_dev = abs(freq - fs / 4.0) <= SAME_HZ
        strong = min(line) >= COH_MIN and (dur >= short_ok or min(line) >= COH_STRONG)
        if strong and freq < F_STRICT:
            far = z[:, LAG_FAR:] * np.conj(z[:, :-LAG_FAR])
            den = 0.5 * float(np.sum(np.abs(z[:, LAG_FAR:]) ** 2 + np.abs(z[:, :-LAG_FAR]) ** 2))
            strong = abs(far.sum()) / max(den, 1e-300) >= PLATEAU * line[0]
        if not (strong or (is_dev and max(line) >= COH_DEVICE)):
            return None, line, 0.0
        ts = t[s0:s1]
        tm = np.arange(zb.shape[1]) * BLOCK_S
        null = []
        for side in (-NULL_CENTRE, NULL_CENTRE):
            zn = _demod(work[chans, s0:s1], phase + 2 * np.pi * side * ts, block)
            null += [pair(_smooth(zn * np.exp(-2j * np.pi * d * tm), VALID_BOX)) for d in NULL_STEPS]
        null = np.array(null)
        med = np.median(null, axis=0)
        sd = np.maximum(1.4826 * np.median(np.abs(null - med), axis=0), Z_SD_FLOOR)
        zs = (np.asarray(line) - med) / sd
        if strong and float(zs.min()) >= Z_SURE:
            return 'sure', line, float(zs.min())
        if is_dev and max(line) >= COH_DEVICE and float(zs.max()) >= Z_DEVICE:
            return 'device', line, float(zs.max())
        return None, line, float(zs.min())

    def subtract(phase, s0, s1, ia, ib, w_fixed=None):
        """위상 phase(표본 단위, [s0, s1) 구간)를 반송파로 하는 선을 뺀다. 판정 구간은 zb 의 [ia, ib)."""
        zb = _demod(work[:, s0:s1], phase, block)
        ib = min(ib, zb.shape[1])
        if ib - ia < LAG + 8:
            return None
        prod, pw = _lag_terms(_smooth(zb[:, ia:ib], VALID_BOX))       # 선이 실제로 있는 채널에서만 뺀다
        ch_coh = np.abs(prod.sum(axis=1)) / np.maximum(pw.sum(axis=1), 1e-300)
        use = np.where(ch_coh >= CHANNEL_COH)[0]
        if use.size == 0:
            return None
        w = _gate(zb, use, ia, ib) if w_fixed is None else w_fixed[:zb.shape[1]]
        if w.sum() < LAG + 8:
            return None
        z2, length = _track(zb, use, w)
        # 선과 함께 그 자리(폭 0.02~0.1 Hz)의 뇌파도 빠지므로, 그대로 두면 PSD 에 홈이 패인다.
        # 바로 옆(±FILL_HZ)의 뇌파를 같은 폭으로 떠서 그 자리에 옮겨 메운다. 양옆의 세기가 크게
        # 다르면(한쪽에 다른 선이 있으면) 약한 쪽만 쓴다.
        tm = np.arange(zb.shape[1]) * BLOCK_S
        side = [_smooth(zb[use] * np.exp(-2j * np.pi * d * tm), length, w) * w * fill_gain
                for d in (-FILL_HZ, FILL_HZ)]
        p_lo, p_hi = (float(np.sum(np.abs(s) ** 2)) for s in side)
        if p_lo > 3 * p_hi:
            fill = side[1]
        elif p_hi > 3 * p_lo:
            fill = side[0]
        else:
            fill = (side[0] + side[1]) / np.sqrt(2.0)
        tzs = t[s0] + (np.arange(zb.shape[1]) + q / 2.0) * block / fs     # zb 의 가운데 시각
        ts = t[s0:s1]
        carrier = np.exp(1j * phase)
        gate = np.interp(ts, tzs, w, left=w[0], right=w[-1])            # 켜진 곳 밖은 0
        est = np.zeros((n_ch, s1 - s0))
        line_only = np.zeros((n_ch, s1 - s0))
        for i, c in enumerate(use):
            amp = np.interp(ts, tzs, z2[c].real) + 1j * np.interp(ts, tzs, z2[c].imag)
            line_only[c] = 2.0 * np.real(amp * carrier) * gate
            amp = amp - (np.interp(ts, tzs, fill[i].real) + 1j * np.interp(ts, tzs, fill[i].imag))
            est[c] = 2.0 * np.real(amp * carrier) * gate
        work[:, s0:s1] -= est
        total[:, s0:s1] += est
        on = np.where(w > 0)[0]
        live = gate > 0.5
        rms = np.sqrt(np.mean(line_only[:, live] ** 2, axis=1)) if live.any() else np.zeros(n_ch)
        return {'zb': zb, 'use': use, 'w': w, 'tzs': tzs, 'length': length, 'rms_uv': float(rms.max() * 1e6),
                't_start': float(tzs[on[0]]), 't_end': float(tzs[on[-1]])}

    def note(res, freq, max_db, coh, z, parent=None):
        info['lines'].append({
            'freq': float(freq), 't_start': res['t_start'], 't_end': res['t_end'],
            'n_channels': int(res['use'].size), 'max_db': float(max_db), 'coherence': float(coh), 'z': float(z),
            'rms_uv': res['rms_uv'], 'track_s': res['length'] / 2.0 * BLOCK_S,
            'harmonic_of': None if parent is None else float(parent)})

    def family(cands, f_ref, ref_phase, s0, s1, w):
        """f_ref 와 같은 자극에서 나온 다른 고조파를, f_ref 의 위상 궤적을 빌려 찾아 뺀다.

        고조파는 모두 자극기의 한 시계에 묶여 있어, 주파수가 흔들리면 k 번째 고조파는 k 배로 흔들린다.
        높은 고조파(접혀 들어온 25.7·35.6·45.6 Hz 등)는 그래서 제 힘으로는 위상이 맞아 보이지 않지만,
        뚜렷한 선의 위상을 k 배 해서 대 보면 블록 내내 같은 위상차로 묶여 있다. 뇌파 리듬은 그렇지
        않다 — 몇십 초면 위상차가 돌아가 버려 블록 전체로 평균하면 사라진다. 그래서 자극 기본
        주파수가 알파 대역(약 10 Hz)에 있어도 알파파와 섞이지 않는다.
        """
        on = np.where(w > 0)[0]
        if on.size < REF_MIN:
            return
        i0, i1 = int(on[0]), int(on[-1]) + 1
        for f_c, max_db, chans in cands:
            if abs(f_c - f_ref) < 2 * FAMILY_HZ:
                continue
            best = (0.0, None)
            for r in _ratios(f_ref, f_c, fs):
                zc = _smooth(_demod(work[chans, s0:s1], r * ref_phase, block), VALID_BOX)
                if zc.shape[1] < i1:
                    continue
                d = _locked(zc[:, i0:i1])
                if d > best[0]:
                    best = (d, r)
            lock, r = best
            if r is None or lock < LOCK_MIN:
                continue
            # 옆 주파수(같은 위상 모형에 0.35~1.15 Hz 를 더한 것)도 그만큼 묶여 보이는지 견준다
            ts = t[s0:s1]
            tm = np.arange(i1) * BLOCK_S
            null = []
            for side in (-NULL_CENTRE, NULL_CENTRE):
                zn = _demod(work[chans, s0:s1], r * ref_phase + 2 * np.pi * side * ts, block)[:, :i1]
                null += [_locked(_smooth(zn * np.exp(-2j * np.pi * d * tm), VALID_BOX)[:, i0:i1]) for d in NULL_STEPS]
            null = np.array(null)
            med = float(np.median(null))
            zval = (lock - med) / max(1.4826 * float(np.median(np.abs(null - med))), Z_SD_FLOOR)
            if zval < Z_SURE:
                continue
            res = subtract(r * ref_phase, s0, s1, i0, i1, w_fixed=w)
            if res is not None:
                f = (r * f_ref) % fs
                note(res, fs - f if f > fs / 2 else f, max_db, lock, zval, parent=f_ref)

    # 센 선을 걷어 내야 그 밑의 약한 선이 후보로 올라온다. 새로 빠지는 것이 없을 때까지(최대 MAX_PASSES) 되풀이한다.
    for _ in range(MAX_PASSES):
        cands = _screen(work, fs)
        info['candidates'] += len(cands)
        info['passes'] += 1
        if not cands:
            break
        before = len(info['lines'])

        # 1) 후보마다 선이 있어 보이는 구간을 찾고, 그 구간이 정말 선인지 판정한다. 아직 아무것도 빼지 않는다.
        sure, maybe, seen = [], [], 0
        for freq, max_db, chans in cands:
            z1 = _smooth(_demod(work[chans], 2 * np.pi * freq * t, block), VALID_BOX)
            for a, b, _coh in _tentative(*_coherence(z1, with_power=True), z1.shape[1]):
                seen += 1
                s0, s1 = a * block, min(n, (b + q - 1) * block)
                verdict, line, z = judge(chans, s0, s1, 2 * np.pi * freq * t[s0:s1], freq, MIN_SURE_S)
                item = (freq, max_db, chans, a, b, min(line), z)
                if verdict == 'sure':
                    sure.append(item)
                elif verdict == 'device':
                    maybe.append(item)
        # 장비 선(표본율의 1/4)은 꺼졌다 켜졌다 하며 짧고 약하게도 나온다. 이 녹화에 그 선이 있다는
        # 것이 한 구간에서라도 확정됐을 때만, 조금 모자란 구간도 같은 선으로 받아들인다.
        # 자극 고조파에는 이 완화를 쓰지 않는다 — 약한 고조파는 family() 가 또렷한 선의 위상으로
        # 확인해서 뺀다(자극 기본 주파수가 알파 대역이라 느슨하게 받으면 알파를 깎는다).
        has_device = (any(abs(s[0] - fs / 4.0) <= SAME_HZ for s in sure)
                      or any(abs(d['freq'] - fs / 4.0) <= SAME_HZ for d in info['lines']))
        accepted = sure + (maybe if has_device else [])
        info['rejected'] += seen - len(accepted)

        # 2) 뺀다. 가장 또렷한 선부터 — 그 위상으로 같은 자극의 다른 고조파를 먼저 걷어 낸다.
        accepted.sort(key=lambda f: (not (f[5] >= REF_COH and f[4] - f[3] >= REF_MIN), -f[5]))
        for freq, max_db, chans, a, b, coh, zval in accepted:
            base_phase = 2 * np.pi * freq * t
            z1 = _smooth(_demod(work[chans], base_phase, block), VALID_BOX)
            m = z1.shape[1]
            seg = z1[:, a:min(b, m)]
            if seg.shape[1] < LAG + 8:
                continue
            prod, pw = _lag_terms(seg)
            if abs(prod.sum()) / max(float(pw.sum()), 1e-300) < COH_KEEP:
                continue                              # 다른 선의 고조파로 이미 빠졌다
            a2, b2 = max(0, a - PAD), min(m, b + PAD)
            # 후보 주파수는 0.03 Hz 격자라 조금 어긋나 있고, 선이 천천히 움직이기도 한다.
            # 구간 전체의 어긋남을 먼저 잡고, 선이 뚜렷한 곳에서만 그때그때의 움직임을 따라간다.
            g = np.sum(z1[:, a2 + FM_LAG:b2] * np.conj(z1[:, a2:b2 - FM_LAG]), axis=0)
            g = np.concatenate([np.full(FM_LAG, g[0]), g])
            w0 = np.angle(g[a - a2:b - a2].sum()) / (FM_LAG * BLOCK_S)
            gs = _smooth(g * np.exp(-1j * w0 * FM_LAG * BLOCK_S), FM_SMOOTH)
            rel = np.abs(gs) / np.maximum(_smooth(np.abs(g), FM_SMOOTH), 1e-300)
            trust = np.clip((rel - 0.6) / 0.3, 0.0, 1.0)
            dphi = w0 + trust * np.angle(gs) / (FM_LAG * BLOCK_S)              # rad/s
            s0, s1 = a2 * block, min(n, (b2 + q - 1) * block)
            tz = t[s0] + (np.arange(b2 - a2) + q / 2.0) * block / fs
            phase = base_phase[s0:s1] + np.interp(t[s0:s1], tz, np.cumsum(dphi) * BLOCK_S)
            res = subtract(phase, s0, s1, a - a2, b - a2)
            if res is None:
                continue
            f_est = freq + float(np.mean(dphi[a - a2:b - a2])) / (2 * np.pi)
            note(res, f_est, max_db, coh, zval)
            if coh >= REF_COH and res['w'].sum() >= REF_MIN:
                # 이 선의 순간 위상(1초 단위)까지 얹어 기준 위상을 만든다
                w = res['w']
                zs = _smooth(res['zb'][res['use']], 3, w) * w
                mean = zs.sum(axis=1)
                pooled = np.sum(zs * np.conj(mean / np.maximum(np.abs(mean), 1e-300))[:, None], axis=0)
                step = np.zeros(pooled.size)
                both = (w[1:] > 0) & (w[:-1] > 0)
                step[1:][both] = np.angle(pooled[1:] * np.conj(pooled[:-1]))[both]
                ref_phase = phase + np.interp(t[s0:s1], res['tzs'], np.cumsum(step))
                family(cands, f_est, ref_phase, s0, s1, w)
        if len(info['lines']) == before:
            break
    if not info['lines']:
        return data.copy(), info
    info['lines'].sort(key=lambda d: (d['t_start'], d['freq']))
    cleaned = data - total
    if verbose:
        print(describe(info))
    return cleaned, info


# ══════════════════════════════════════════════════════════════════════════
#  파이프라인에서 부르는 곳
# ══════════════════════════════════════════════════════════════════════════
def describe(info, limit=8):
    """로그 한 줄: 무엇을 얼마나 지웠나."""
    lines = info.get('lines', [])
    if not lines:
        return '[LINE] 좁은 선 잡음 없음'
    top = sorted(lines, key=lambda d: -d.get('rms_uv', 0.0))[:limit]
    parts = ['%.2f Hz(%.1f~%.1f분, %d채널, %.2f uV)' % (
        d['freq'], d['t_start'] / 60, d['t_end'] / 60, d['n_channels'], d.get('rms_uv', 0.0)) for d in top]
    more = ' 외 %d개' % (len(lines) - len(top)) if len(lines) > len(top) else ''
    return '[LINE] 좁은 선 잡음 %d개 제거 — %s%s' % (len(lines), ', '.join(parts), more)


def strip_line_noise_rows(arr, eeg_cols, fs, log=print):
    """BrainFlow csv 행 배열(행=표본, 단위 uV)의 EEG 열에서 선 잡음을 뺀 사본을 돌려준다.

    지울 것이 없거나, 꺼져 있거나, 무슨 이유로든 실패하면 arr 를 그대로(같은 객체로) 돌려준다 —
    이 단계 때문에 분석이 죽는 일은 없어야 한다. 판정은 0.5~60 Hz 대역통과본으로 하고,
    찾은 선만 원신호에서 빼므로 DC 와 다른 열은 그대로다.
    """
    if not enabled():
        return arr
    try:
        import mne
        eeg = np.ascontiguousarray(arr[:, eeg_cols].T, dtype=np.float64) * 1e-6
        if eeg.shape[1] < MIN_SECONDS * fs or not np.isfinite(eeg).all():
            return arr
        band = mne.filter.filter_data(eeg, float(fs), 0.5, 60., verbose=False)
        cleaned, info = remove_lines(band, float(fs))
        if not info['lines']:
            return arr
        removed = (band - cleaned).T * 1e6
        if not np.isfinite(removed).all():
            return arr
        out = arr.copy()
        out[:, eeg_cols] -= removed
        log(describe(info))
        return out
    except Exception as e:  # noqa: BLE001 — 어떤 실패든 원신호로 계속한다
        log('[LINE] 선 잡음 제거 실패 — 원신호로 계속합니다: %s: %s' % (type(e).__name__, e))
        return arr


def strip_line_noise_raw(raw, log=print):
    """대역통과를 거친 mne Raw 를 제자리에서 고친다. 지울 것이 없으면 손대지 않는다."""
    if not enabled():
        return raw
    try:
        data = raw.get_data()
        cleaned, info = remove_lines(data, float(raw.info['sfreq']))
        if info['lines'] and np.isfinite(cleaned).all():
            raw._data[:] = cleaned
            log(describe(info))
    except Exception as e:  # noqa: BLE001
        log('[LINE] 선 잡음 제거 실패 — 원신호로 계속합니다: %s: %s' % (type(e).__name__, e))
    return raw
