# -*- coding: utf-8 -*-
"""좁은 선 잡음 제거 - 자극기 고조파와 장비 고유 선.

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
    선은 수십 초가 지나도 그대로다. 한 구간을 선으로 확정하려면 아래를 모두 넘어야 한다.
      1) 8초 뒤의 자기 자신과 위상이 맞는다(시차 결합도 0.40 이상, 3분 이상 이어짐).
         주파수가 천천히 움직이는 선은 구간 전체로는 이 값이 깎이므로, 64초 창마다 잰
         값의 평균이 0.60 이상이면 같은 것으로 본다.
      2) 같은 구간·같은 채널에서 0.35~1.15 Hz 옆 16곳을 똑같이 쟀을 때보다 5 표준편차
         이상 높다. '선이 없을 때의 값'은 채널끼리 얼마나 닮았는지에 따라 달라 공식으로는
         믿을 수 없어서, 그 녹화의 그 자리에서 직접 잰다.
      3) 혼자 선 선(같은 때에 고조파 관계의 다른 선이 없는 선)은 더 또렷해야 한다
         (결합도 0.50 에 7 표준편차, 또는 결합도 0.60). 후보 수십 개를 30분 동안 훑으면
         순수한 잡음에서도 1)·2)를 간신히 넘는 구간이 우연히 생기기 때문이다.
      4) 16 Hz 아래(알파·방추파 대역)는 더 엄격하다. 24초·48초 뒤에도 위상이 맞아야 하고
         (실측에서 가장 안정적이던 알파파는 8초 뒤 0.45 -> 24초 뒤 0.19 로 무너졌고, 선은
         0.46~0.79 로 남았다), 같은 때 16 Hz 위에서 확정된 선과 한 자극의 고조파 관계일
         때만 지운다. 자극기는 펄스열이라 고조파가 20·30·40 Hz 에 반드시 함께 서고,
         자극이 없는 녹화의 알파파는 아무리 안정적이어도 이 조건을 넘을 수 없다.
    자극 고조파는 따로 확인한다. 고조파는 모두 자극기의 한 시계에 묶여 있어, 가장 또렷한
    선의 위상을 k 배 한 것과 블록 내내 같은 위상차를 유지한다. 접혀 들어온 높은 고조파는
    주파수 흔들림이 k 배라 제 힘으로는 1)을 넘지 못하지만 이 방법으로는 또렷이 잡힌다.
    뇌파 리듬은 자극기 시계를 따르지 않는다 - 0.015~0.04 Hz 어긋난 주파수로 재도 비슷한
    값이 나오면 리듬이 우연히 맞은 것이므로, 정확한 자리에서만 3배 넘게 솟을 때 받아들인다.
    16 Hz 아래에서는 묶인 정도 자체도 더 높아야 한다(0.65; 그 위는 0.35).

어떻게 지우나
    선마다 그 주파수로 복조해(lock-in) 천천히 변하는 진폭·위상을 구하고, 다시 세운
    사인파를 뺀다. 빼는 방식이라 선이 없는 녹화와 선이 없는 채널은 한 비트도 바뀌지
    않는다. 선이 있는 채널에서는 그 선이 켜진 구간만 바뀐다 - 다만 약한 선은 켜지고
    꺼진 때를 64초 창 단위로밖에 알 수 없어, 앞뒤 수십 초까지 그 자리의 뇌파가 옆의
    뇌파로 바뀔 수 있다(파워는 같다). 진폭·위상은 될 수 있는 한 길게(수십 초) 다듬어
    구하고, 그래서 선이 남을 때만 줄인다. 선과 함께 빠지는 그 자리(폭 0.03~0.3 Hz)의
    뇌파는 0.3 Hz 옆의 뇌파를 떠서 같은 파워로 메운다 - 메우지 않으면 PSD 에 홈이 패이고,
    이 프로그램의 대역 비율은 스펙트럼의 최솟값을 기준으로 삼기 때문에 홈 하나가 모든
    대역 값을 흔든다. 옆의 것이 뇌파가 아니라 그 선의 옆띠(선의 세기가 호흡 따위로 흔들려
    생긴 것)면 쓰지 않고, 알파 봉우리 위의 선은 봉우리의 굽은 정도만큼 더 채운다.
    센 선을 걷어 내야 밑의 약한 선이 드러나므로 새로 빠지는 것이 없을 때까지 되풀이한다.
    뒤에서 잘려 나갈 잡음 구간(bad)은 판정과 진폭 추정에서 뺀다 - 큰 잡음이 끼면 선이
    가려지고 추정이 끌려간다.
    2~50 Hz 만 다룬다. 60 Hz 전원은 뒤의 100 Hz 재표본화가 지우므로 두어서, 선이 없는
    녹화의 결과가 이전 버전과 똑같게 한다.

어디서 부르나
    auto_crop_csv 가 크롭 '전에' 부른다(strip_line_noise_rows). 크롭은 잡음 구간을
    잘라 이어 붙이므로(녹화당 이음매 8~96개) 그 뒤에는 선의 위상이 이음매마다 끊긴다.
    무엇을 자를지는 예전대로 원신호로 정하므로 크롭 구간과 phase 경계는 바뀌지 않는다.
    크롭을 끈 경로(CROP_MODE=False)는 예전 그대로다(선을 지우지 않는다).

못 하는 것 (시험으로 확인한 한계)
    * 16 Hz 아래에 혼자 선 선은 지우지 않는다(위의 4). 자극 속도가 4 Hz 아래면 그 고조파 중
      16 Hz 아래 것은 남는다.
    * 16 Hz 위에서 폭이 0.1 Hz 이하인 리듬은 선으로 본다(40번에 5번). 뇌파에는 그런 리듬이
      없지만, 자극 주파수에 정확히 동기된 뇌 반응이 있다면 전기 잡음과 구분하지 못하고 함께 뺀다.
    * 분당 0.1 Hz 넘게 움직이는 선, 20초보다 짧게 켜졌다 꺼지는 선, 정확히 1/16 Hz 떨어진
      세기가 같은 두 선, 자극기 위상이 빠르게 흩어지는 구형 세션의 선은 못 지우거나 3~5 dB 남는다.
    * 2~3분짜리 블록의 0.2 uV 이하 선은 남을 수 있다. 49.9 Hz 위는 손대지 않는다.

끄기
    환경변수 ONECLICK_LINE_REMOVAL=0
"""
import os

import numpy as np

ENV_SWITCH = 'ONECLICK_LINE_REMOVAL'

FMIN, FMAX = 2.0, 50.0        # 이 밖은 건드리지 않는다
MIN_SECONDS = 112.0           # 후보를 추리려면 32초 창 6개(16초 간격)가 필요하다. 더 짧으면 그대로 둔다

# ── 후보 추리기: 32초 창 단시간 스펙트럼에서 좁게 튀는 bin ──
WIN_S, HOP_S = 32.0, 16.0
INNER_HZ, OUTER_HZ = 0.125, 0.5      # 기준선은 0.125~0.5 Hz 떨어진 bin 들의 평균(로그 파워)
POOL_DB = 5.0                        # 채널 평균이 이만큼 높거나
STRONG_DB, STRONG_CH = 9.0, 2        # 두 채널 이상에서 이만큼 높거나
SOLO_DB = 16.0                       # 한 채널에서라도 이만큼 높으면 그 창은 '튐'
PERSIST = (3, 6)                     # 연속 6개 창 중 3개 이상 튀어야 후보
CHANNEL_DB = 4.0                     # 후보 판정에 쓸 채널: 튄 창들의 평균이 이 이상
MAX_CANDIDATES = 60
EDGE_HZ = 0.1                        # FMAX 에서 이만큼 안쪽까지만 후보로 본다(50 Hz 이상은 건드리지 않는다)

# ── 판정: 시차 결합도. 복조 신호는 1초 간격으로 줄여서 본다 ──
# 아래의 LAG·COH_WIN·VALID_BOX·TRACK_BOXES·FM_*·PAD·REF_MIN 은 '묶음 수'이고, 한 묶음이 1초
# (BLOCK_S)라는 전제에 묶여 있다. 옆 주파수(NULL_*, NEAR_*, FILL_HZ)도 1초 묶음의 0.5 Hz 한계 안이어야 한다.
BLOCK_S = 1.0                        # 줄인 뒤의 표본 간격
DEMOD_BLOCKS = 4                     # 줄일 때 쓰는 Hann 창 길이(묶음). 60 Hz 가 새어 들지 않게 길게
VALID_BOX = 5                        # 다듬는 상자 길이(세 번 겹쳐 표준편차 2.5초)
LAG = 8                              # 8초 뒤와 비교 (리듬은 1~2초면 위상이 흐트러진다)
COH_WIN, COH_HOP = 64, 16
COH_ON, COH_KEEP = 0.45, 0.30        # 창 단위: 켜짐 판정, 이어 붙일 때의 하한
COH_MIN = 0.40                       # 구간 통째로 본 결합도가 이 이상이거나
COH_DRIFT = 0.60                     # (16 Hz 위) 창마다 잰 값의 평균이 이 이상이어야 한다 - 주파수가 움직이는 선
COH_STRONG = 0.70                    # (16 Hz 위) 두 값이 모두 이만큼 또렷하면 MIN_SURE_S 보다 짧아도 확정할 수 있다
MIN_SURE_S = 180.0                   # 그렇지 않으면 이만큼은 이어져야 확정한다(짧은 우연을 거른다)
NULL_CENTRE = 0.75                   # 옆 주파수는 양쪽으로 이만큼 떨어진 곳을 한 번씩 더 복조해서
NULL_STEPS = (-0.4, -0.3, -0.2, -0.1, 0.1, 0.2, 0.3, 0.4)   # 그 둘레를 0.1 Hz 간격으로 본다 (0.35~1.15 Hz 옆, 16곳)
Z_SURE = 5.0                         # 옆 주파수들의 결합도보다 이만큼(표준편차) 높아야 확정
Z_SD_FLOOR = 0.02
COH_ALONE, Z_ALONE = 0.50, 7.0       # 고조파 관계의 다른 선 없이 혼자 선 선은 이만큼 또렷해야 한다
COH_FIRM = 0.60                      # 결합도가 이만큼이면 Z_ALONE 에 못 미쳐도 된다: 수십 초마다 켜졌다 꺼지는 선은
#                                      옆띠가 옆 주파수에 실려 표준편차 수가 낮게 나온다(실제 결합도는 0.67~0.88)
F_STRICT = 16.0                      # 이 주파수 아래는 알파·방추파가 사는 곳이라 더 엄격하게 본다
LAGS_FAR, PLATEAU = (24, 48), 0.6    # 그 대역에서는 24초·48초 뒤의 결합도도 8초 값의 이 비율은 남아야 한다
COH_DEVICE, Z_DEVICE = 0.30, 4.0     # 장비 선이 이 녹화에서 확정됐을 때, 그 선에만 쓰는 낮은 기준
SAME_HZ = 0.03
EDGE_POWER = 0.3                     # 구간 가장자리 창은 위상이 맞는 파워가 구간 하위 20% 값의 이 배는 돼야 남긴다
CHANNEL_COH = 0.30                   # 채널별로 이 이상인 채널에서만 뺀다
GAP_S = 48.0

# ── 제거 ──
TRACK_BOXES = (31, 15, 7, 3)         # 진폭·위상을 다듬는 길이 후보(긴 것부터; 표준편차 15.5~1.5초)
FILL_BOXES = (19, 9, 5, 1)           # 그 자리를 메울 뇌파는 이 길이로 다듬는다(짧게 = 폭을 넓혀서: 빠진 파워만큼 채워진다)
RESID_OK = 1.5                       # 뺀 뒤 선 자리의 파워가 옆의 이 배 이하면 그 길이로 정한다
FM_LAG = 2
FM_SMOOTH = 30
PAD = 24                             # 켜지고 꺼지는 때를 보려고 구간 앞뒤로 더 보는 길이(묶음)
ENV_STRONG, ENV_ON = 6.0, 0.3        # 선이 바닥의 6배 이상 세면, 세기의 0.3배 이상인 곳에서만 뺀다
FILL_HZ = 0.3                        # 뺀 자리를 메울 뇌파를 떠 오는 거리(양옆). 그 두 배 거리도 함께 본다
FILL_ODD = 4.0                       # 한쪽이 반대쪽과 제 바깥쪽보다 모두 이 배 넘게 세면 거기 다른 선이 있는 것이다
FILL_LOW_HZ = 0.15                   # 16 Hz 아래에서는 더 가까이서 뜬다: 알파 봉우리는 0.3 Hz 만 벗어나도 높이가 다르다
FILL_PAIRED = 0.5                    # 위아래 옆띠가 이만큼 짝을 이루면 뇌파가 아니라 그 선의 옆띠다 -> 메우는 데 쓰지 않는다
FILL_BEND = (-0.2, 0.5)              # 16 Hz 아래: 스펙트럼의 굽은 정도로 메울 세기를 고치는 폭(로그 파워; -0.9 ~ +2.2 dB)

# ── 같은 자극의 고조파 묶음 ──
REF_COH, REF_MIN = 0.50, 120         # 이만큼 또렷하고(결합도) 길게(묶음=초) 켜진 선을 기준으로 삼는다
FAMILY_DEN = 8                       # 기준 선이 기본 주파수의 몇 번째 고조파인지: 1~8 을 따져 본다
F0_MIN = 4.0                         # 자극 기본 주파수는 이보다 낮지 않다고 본다(낮게 잡을수록 아무 주파수나 고조파가 된다)
F_HARM_MAX = 130.0                   # 고조파는 이 주파수까지만 찾는다(한 번 접혀 들어오는 범위)
FAMILY_HZ = 0.04                     # 예상 주파수와 실제 주파수의 허용 차(고조파 차수가 높으면 그만큼 넓힌다)
LOCK_MIN = 0.35                      # 기준 위상에 묶인 정도(0~1)가 이 이상이고 옆 주파수보다 Z_SURE 만큼 높아야 고조파로 본다
LOCK_LOW = 0.65                      # 16 Hz 아래의 고조파는 이만큼 묶여 있어야 한다. 실측의 자극 기본 주파수(약 10 Hz)는
#                                      0.76~0.94 였고, 고조파 자리에 우연히 놓인 좁은 알파 리듬은 100번에 8번 0.39~0.62 가 나왔다
NEAR_STEPS = (-0.04, -0.03, -0.02, -0.015, 0.015, 0.02, 0.03, 0.04)   # 살짝 어긋난 주파수(Hz)에서도 재 본다
NEAR_RATIO = 3.0                     # 정확한 자리의 값이 어긋난 자리들(중앙값)의 이 배는 돼야 한다
MAX_PASSES = 5                       # 지우고 다시 찾기를 되풀이하는 횟수 상한(실측에서는 많아야 4번)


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


def _smooth(x, length, w=None):
    """상자를 세 번 겹친(거의 가우스) 평균. w 가 있으면 가중 평균이고, 가중치가 닿지 않는 곳은 0."""
    den = np.ones(x.shape[-1]) if w is None else np.asarray(w, dtype=float)
    num = x if w is None else x * den
    for _ in range(3):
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


def _fill_table(fs, block):
    """다듬는 길이마다 (메울 때 쓸 길이, 세기 보정)을 돌려준다.

    길이 L 로 다듬은 궤적을 빼면 선 자리의 뇌파가 응답 G(f) 만큼 함께 빠진다(남는 것은 (1-G)^2).
    옆에서 떠 온 뇌파를 응답 Gf 로 다듬어 넣으면 Gf^2 이 더해진다. 평평한 스펙트럼에서 빠진 파워와
    채운 파워가 같으려면 sum(2G - G^2) = g^2 * sum(Gf^2) 이어야 하고, Gf 를 G 보다 넓게(짧게 다듬어)
    잡아야 가운데만 솟고 양옆이 패이는 일이 없다. G 에는 복조의 Hann 창과, 1초 간격 값을 직선으로
    잇는 효과가 들어 있다.
    """
    d = np.linspace(-0.5, 0.5, 801) / BLOCK_S
    hann = np.hanning(DEMOD_BLOCKS * block + 1)[:-1]
    common = np.abs(np.exp(-2j * np.pi * np.outer(d, np.arange(hann.size)) / fs) @ hann) / hann.sum()
    common = common * np.sinc(d * BLOCK_S) ** 2
    x = np.pi * d * BLOCK_S

    def response(length):
        m = 2 * (int(length) // 2) + 1
        with np.errstate(divide='ignore', invalid='ignore'):
            box = np.where(np.abs(x) < 1e-9, 1.0, np.sin(m * x) / (m * np.sin(x)))
        return common * box ** 3

    table = {}
    for length, fill in zip(TRACK_BOXES, FILL_BOXES):
        g, gf = response(length), response(fill)
        table[length] = (fill, float(np.sqrt(np.sum(2 * g - g * g) / np.sum(gf * gf))))
    return table


def _alias(f, fs):
    """표본화로 접혀 들어온 주파수."""
    f = f % fs
    return fs - f if f > fs / 2 else f


def _on_comb(f, f0, fs, k_ref=1):
    """f 가 f0 의 정수배(접혀 들어온 것 포함)인가. f0 은 어떤 선을 k_ref 로 나눠 얻은 값이다."""
    return any(abs(_alias(k * f0, fs) - f) <= FAMILY_HZ * max(1.0, 0.4 * k / k_ref)
               for k in range(1, int(F_HARM_MAX // f0) + 1))


def _combs(f_ref, others, fs):
    """고조파를 찾아볼 묶음 [(f0, k_ref)]: 자극의 기본 주파수와 그 절반. 설명이 안 되면 빈 목록.

    기본 주파수는 f_ref 를 k_ref(1~8)로 나눈 것 가운데, others(같은 때 확정된 다른 선들)가 모두 그
    정수배가 되는 가장 큰 것이다. 그 절반까지 보는 것은 짝수 고조파만 확정된 경우 때문이다(10 Hz 자극인데
    20·40 Hz 만 또렷할 때). 더 잘게(1/3, 1/4 ...) 나누지는 않는다 - 나눌수록 아무 주파수나 '고조파
    자리'가 되어, 거기 우연히 놓인 좁은 알파 리듬이 고조파로 오인된다(40 Hz 선 하나에 1/8 까지 허용한
    실험에서 60번에 1번).
    """
    for k_ref in range(1, FAMILY_DEN + 1):
        f0 = f_ref / k_ref
        if f0 < F0_MIN:
            break
        if all(_on_comb(f, f0, fs, k_ref) for f in others):
            return [(f0, k_ref)] + ([(f0 / 2, 2 * k_ref)] if f0 / 2 >= F0_MIN else [])
    return []


def _related(f1, f2, fs):
    """두 선이 한 자극의 고조파일 수 있는가: 한쪽을 1~8 로 나눈 주파수의 정수배에 다른 쪽이 있다."""
    for fa, fb in ((f1, f2), (f2, f1)):
        for k_ref in range(1, FAMILY_DEN + 1):
            if fa / k_ref < F0_MIN:
                break
            if _on_comb(fb, fa / k_ref, fs, k_ref):
                return True
    return False


def _tied(f_low, near, fs):
    """16 Hz 아래의 선 f_low 가, 같은 때 16 Hz 위에서 확정된 선들(near)과 한 자극의 고조파인가.

    위의 선들로 기본 주파수를 정하고, f_low 가 그 정수배이거나 그 절반의 정수배일 때만 그렇다고 본다.
    위의 선들이 한 묶음으로 설명되지 않으면(서로 다른 원인이 섞였으면) 하나씩 따로 견준다.
    """
    near = sorted(near, key=lambda o: (-o['coh'], o['f']))
    combs = _combs(near[0]['f'], [o['f'] for o in near[1:]], fs)
    if not combs:
        combs = [c for o in near for c in _combs(o['f'], [], fs)]
    return any(_on_comb(f_low, f0, fs, k_ref) for f0, k_ref in combs)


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
    hi = min(int(np.floor((FMAX - EDGE_HZ) / df)), len(freqs) - 1 - outer)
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
    cands.sort(key=lambda c: (-c[0], c[1]))
    return [(f, mx, ch) for _, f, mx, ch in cands[:MAX_CANDIDATES]]


def _lag_terms(z, lag=LAG):
    """시차 곱과 그 크기 기준(채널별). z(n_ch, m) -> (prod, pw), 길이 m - lag."""
    prod = z[:, lag:] * np.conj(z[:, :-lag])
    pw = 0.5 * (np.abs(z[:, lag:]) ** 2 + np.abs(z[:, :-lag]) ** 2)
    return prod, pw


def _lag_coherence(z, lag):
    """구간 통째로 본 시차 결합도(채널을 합쳐서)."""
    if z.shape[1] <= lag + 8:
        return 0.0
    prod, pw = _lag_terms(z, lag)
    return float(abs(prod.sum()) / max(float(pw.sum()), 1e-300))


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
    실제보다 앞뒤로 1분씩 넓어지므로, 가장자리에서 '위상이 맞는 파워'가 구간 하위 20% 값의
    EDGE_POWER 배에 못 미치는 창은 잘라 낸다(중앙값이 아니라 하위 20%: 세기가 도중에 두 배로
    바뀌는 선의 약한 앞부분까지 잘라 내지 않으려고).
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
        # 마지막 창까지 이어진 구간은 녹화 끝까지로 본다. 창이 16 묶음 간격이라, 그러지 않으면
        # 끝의 (m - COH_WIN) % COH_HOP 묶음은 어느 창에도 들지 않아 선이 그대로 남는다.
        end = m if b == coh.size - 1 else min(m, b * COH_HOP + COH_WIN)
        out.append((a * COH_HOP, end, float(np.mean(coh[a:b + 1]))))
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


def _track(zb, chans, w, boxes=TRACK_BOXES):
    """진폭·위상 궤적. 가장 길게 다듬은 것부터 보아, 선이 남지 않는 가장 긴 것을 고른다."""
    on = int(w.sum())
    choice = None
    for length in boxes:
        if 2 * length > on and length != boxes[-1]:
            continue
        z2 = _smooth(zb, length, w)
        choice = (z2, length)
        if _excess((zb[chans] - z2[chans]) * w) <= RESID_OK:
            break
    return choice


def _gate(zb, use, a, b, ok):
    """선이 실제로 켜져 있는 곳(묶음 단위 0/1). a, b 는 판정이 가리킨 구간(zb 안의 index).

    선이 바닥보다 뚜렷이 세면 포락선으로 켜짐·꺼짐을 따라가고(판정 구간 밖으로 조금 넘친 것도 잡는다),
    약하면 판정 구간을 그대로 쓴다. ok 는 쓸 수 있는 묶음(잘려 나갈 잡음 구간이 아닌 곳)이다.
    """
    m = zb.shape[1]
    inside = (np.arange(m) >= a) & (np.arange(m) < b)
    good = ok > 0
    if not (good & inside).any():
        return inside.astype(float)
    env = np.sum(np.abs(_smooth(zb[use], 3, ok)) ** 2, axis=0)
    level = np.median(env[good & inside])
    if (good & ~inside).sum() >= 8:
        floor = np.median(env[good & ~inside])
    else:
        # 판정 구간이 녹화의 거의 전부라 구간 밖에서 바닥을 잴 수 없다. 구간 안에서 9초쯤 다듬은 세기의
        # 최솟값을 쓴다: 선이 내내 켜져 있으면 세기와 비슷해서 아래에서 '약함'으로 떨어지고(구간 그대로),
        # 머리나 꼬리 몇십 초에 선이 없으면 거기가 바닥이 된다.
        floor = _smooth(env, 9, ok)[good & inside].min()
    if not level > ENV_STRONG * floor:
        return inside.astype(float)
    on = good & (env >= ENV_ON * level)
    i = 0
    while i < m:                               # 잡음 구간은 양옆이 켜져 있을 때만 켜진 것으로 잇는다
        if good[i]:
            i += 1
            continue
        e = i
        while e + 1 < m and not good[e + 1]:
            e += 1
        sides = ([on[i - 1]] if i > 0 else []) + ([on[e + 1]] if e + 1 < m else [])
        if sides and all(sides):
            on[i:e + 1] = True
        i = e + 1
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
    return w if w.any() else inside.astype(float)


def remove_lines(data, sfreq, bad=None, verbose=False):
    """좁은 선 잡음을 뺀 신호와, 무엇을 뺐는지를 돌려준다.

    data : (n_channels, n_samples) float, 단위 V, 0.5~60 Hz 대역통과를 거친 연속 신호.
    bad  : (n_samples,) bool, 뒤에서 잘려 나갈 잡음 표본. 판정과 진폭 추정에서 뺀다(없으면 전부 쓴다).
    반환 : (cleaned, info). 선이 없으면 cleaned 는 data 와 값이 완전히 같다.
           info['lines'] = [{'freq', 't_start', 't_end', 'n_channels', 'max_db', 'coherence', 'z',
                             'rms_uv', 'track_s', 'harmonic_of'}, ...]
           coherence 는 제 힘으로 확정된 선이면 시차 결합도, 고조파로 확정된 선이면 기준 위상에 묶인 정도.
           track_s 는 진폭·위상을 다듬은 길이(표준편차, 초). 시각은 넘겨받은 신호의 처음부터 잰 초.
           info['capped'] 는 닿은 상한의 이름. 'candidates' 는 흔하다(우연한 후보만으로도 60개가 찬다).
           'passes' 는 마지막 반복에서도 선이 나왔다는 뜻이라, 아직 남은 선이 있을 수 있다.
    """
    data = np.asarray(data)
    fs = float(sfreq)
    info = {'lines': [], 'candidates': 0, 'rejected': 0, 'passes': 0, 'skipped': '', 'capped': []}
    if data.ndim != 2 or data.shape[1] < MIN_SECONDS * fs:
        info['skipped'] = 'too short'
        return data.copy(), info
    if not np.isfinite(data).all():
        info['skipped'] = 'non-finite value'
        return data.copy(), info
    n_ch, n = data.shape
    block = int(round(BLOCK_S * fs))
    q = DEMOD_BLOCKS
    good = np.ones(n) if bad is None else (~np.asarray(bad, dtype=bool)).astype(float)
    if good.shape != (n,):
        raise ValueError('bad must have one value per sample')
    mean = (data * good).sum(axis=1, keepdims=True) / max(float(good.sum()), 1.0)
    work = data - mean                    # 실제 신호: 빼기는 여기에 한다
    est_in = work * good                  # 판정·추정용: 잘려 나갈 구간은 0
    t = np.arange(n) / fs
    total = np.zeros_like(work)
    m_all = n // block - q + 1
    valid = _demod(good[None, :], np.zeros(n), block)[0].real      # 묶음마다 쓸 수 있는 표본의 비율(Hann 가중)
    fills = _fill_table(fs, block)
    prior = []                            # 앞선 반복에서 뺀 16 Hz 위의 선(장비 선 제외): {'f', 'a', 'b', 'coh'}

    def device(freq):
        return abs(freq - fs / 4.0) <= SAME_HZ

    def demod(rows, s0, s1, phase, x=None):
        """est_in[rows, s0:s1] (또는 x)을 복조한다(s0 은 묶음 경계). 잡음 구간이 절반 넘게 낀 묶음은 0 으로
        두고, 쓸 수 있는 묶음의 표시(ok)를 같이 돌려준다."""
        z = _demod(est_in[rows, s0:s1] if x is None else x, phase, block)
        v = valid[s0 // block:s0 // block + z.shape[1]]
        ok = v >= 0.5
        return np.where(ok, z / np.maximum(v, 0.5), 0.0), ok.astype(float)

    def pair(z):
        """복조 신호 z 의 시차 결합도 두 가지: (구간 통째로, 창 평균)."""
        whole = _lag_coherence(z, LAG)
        coh = _coherence(z)
        return whole, (float(np.mean(coh)) if coh.size else whole)

    def judge(chans, s0, s1, phase, freq):
        """[s0, s1) 구간이 위상 phase 를 따르는 선인지 본다. 규칙은 모듈 머리말의 1)~4).

        돌려주는 것: {'verdict': 'sure'(확정) | 'device'(장비 선으로는 받아들일 만함) | None,
                      'coh', 'z', 'f'(다듬은 주파수), 'firm'(혼자서도 설 만큼 또렷한가)}
        """
        out = {'verdict': None, 'coh': 0.0, 'z': 0.0, 'f': freq, 'firm': False}
        zb, ok = demod(chans, s0, s1, phase)
        if zb.shape[1] < COH_WIN:
            return out
        z = _smooth(zb, VALID_BOX, ok)
        whole, wmean = line = pair(z)
        out['f'] = freq + float(np.angle(np.sum(z[:, FM_LAG:] * np.conj(z[:, :-FM_LAG])))) / (2 * np.pi * FM_LAG * BLOCK_S)
        long_enough = (s1 - s0) / fs >= MIN_SURE_S
        is_dev = device(freq)
        if freq < F_STRICT:
            use = (0, 1)
            strong = min(line) >= COH_MIN and long_enough
            strong = strong and all(_lag_coherence(z, lag) >= PLATEAU * whole for lag in LAGS_FAR)
        elif long_enough and whole >= COH_MIN:
            use, strong = (0,), True
        elif long_enough and wmean >= COH_DRIFT:
            use, strong = (1,), True
        else:
            use, strong = (0, 1), min(line) >= COH_STRONG
        out['coh'] = min(line[i] for i in use)
        if not (strong or (is_dev and max(line) >= COH_DEVICE)):
            return out
        ts = t[s0:s1]
        tm = np.arange(zb.shape[1]) * BLOCK_S
        null = []
        for side in (-NULL_CENTRE, NULL_CENTRE):
            zn, okn = demod(chans, s0, s1, phase + 2 * np.pi * side * ts)
            null += [pair(_smooth(zn * np.exp(-2j * np.pi * d * tm), VALID_BOX, okn)) for d in NULL_STEPS]
        null = np.array(null)
        med = np.median(null, axis=0)
        sd = np.maximum(1.4826 * np.median(np.abs(null - med), axis=0), Z_SD_FLOOR)
        zs = (np.asarray(line) - med) / sd
        out['z'] = float(min(zs[i] for i in use))
        if strong and out['z'] >= Z_SURE:
            out['verdict'] = 'sure'
            out['firm'] = out['coh'] >= COH_FIRM or (out['coh'] >= COH_ALONE and out['z'] >= Z_ALONE)
        elif is_dev and max(line) >= COH_DEVICE and float(zs.max()) >= Z_DEVICE:
            out['verdict'], out['z'] = 'device', float(zs.max())
        return out

    def subtract(phase, s0, s1, ia, ib, w_fixed=None, low=False):
        """위상 phase(표본 단위, [s0, s1) 구간)를 반송파로 하는 선을 뺀다. 판정 구간은 zb 의 [ia, ib).

        low: 16 Hz 아래의 선. 알파 봉우리 위에 있을 수 있으므로 궤적을 7.5초보다 짧게 다듬지 않고
        (짧을수록 함께 빠지는 뇌파의 폭이 넓다), 메울 세기에 스펙트럼의 굽은 정도를 넣는다.
        """
        zb, ok = demod(slice(None), s0, s1, phase)
        ib = min(ib, zb.shape[1])
        if ib - ia < LAG + 8:
            return None
        prod, pw = _lag_terms(_smooth(zb[:, ia:ib], VALID_BOX, ok[ia:ib]))   # 선이 실제로 있는 채널에서만 뺀다
        ch_coh = np.abs(prod.sum(axis=1)) / np.maximum(pw.sum(axis=1), 1e-300)
        use = np.where(ch_coh >= CHANNEL_COH)[0]
        if use.size == 0:
            return None
        w = _gate(zb, use, ia, ib, ok) if w_fixed is None else w_fixed[:zb.shape[1]]
        w_est = w * ok                                     # 진폭은 쓸 수 있는 묶음만으로 구한다
        if w_est.sum() < LAG + 8:
            return None
        z2, length = _track(zb, use, w_est, TRACK_BOXES[:2] if low else TRACK_BOXES)
        tzs = t[s0] + (np.arange(zb.shape[1]) + q / 2.0) * block / fs     # zb 의 가운데 시각
        ts = t[s0:s1]
        carrier = np.exp(1j * phase)
        gate = np.interp(ts, tzs, w, left=w[0], right=w[-1])            # 켜진 곳 밖은 0

        def wave(z):
            """1초 간격의 복소 진폭 -> 표본 단위 파형."""
            amp = np.interp(ts, tzs, z.real) + 1j * np.interp(ts, tzs, z.imag)
            return 2.0 * np.real(amp * carrier) * gate

        line_only = np.stack([wave(z2[c]) for c in use])
        # 선과 함께 그 자리의 뇌파도 빠지므로, 그대로 두면 PSD 에 홈이 패인다. 선을 뺀 나머지에서
        # 바로 옆(±FILL_HZ; 16 Hz 아래는 ±FILL_LOW_HZ)의 뇌파를 떠서 그 자리에 옮겨 메운다. 세기는 양옆의
        # 로그 평균에 맞춘다(알파 봉우리의 비탈처럼 양옆이 크게 달라도 맞다). 한쪽만 유난히 세면 거기 다른
        # 선이 있는 것이므로 반대쪽만 쓰고, 세기는 반대쪽과 그 선 너머(두 배 거리)를 이어서 정한다.
        resid = est_in[use, s0:s1] - line_only * good[s0:s1]
        lf, gain = fills[length]
        step = FILL_LOW_HZ if low else FILL_HZ
        sides = [_smooth(demod(None, s0, s1, phase + 2 * np.pi * d * ts, x=resid)[0], lf, w_est)
                 for d in (-2 * step, -step, step, 2 * step)]
        lo2, lo, hi, hi2 = (np.sum(np.abs(s) ** 2 * w_est, axis=1) + 1e-300 for s in sides)
        turn = np.conj((z2[use] / np.maximum(np.abs(z2[use]), 1e-300)) ** 2)

        def paired(below, above, p_below, p_above):
            """위아래 옆띠가 짝을 이루는 정도(0~1). 선의 세기나 위상이 흔들리면(호흡에 따른 접촉 변화,
            자극기 흔들림) 선 양옆에 옆띠가 생기는데, 위쪽과 아래쪽이 선의 위상을 사이에 두고 거울처럼
            맞물린다. 뇌파는 위아래가 서로 무관해서 0 에 가깝다."""
            return float(abs(np.sum(below * above * turn * w_est)) / max(float(np.sum(np.sqrt(p_below * p_above))), 1e-300))

        near, far = paired(sides[1], sides[2], lo, hi), paired(sides[0], sides[3], lo2, hi2)
        if near < FILL_PAIRED:
            a_lo = np.sqrt(np.sqrt(lo * hi) / (lo + hi))
            a_hi = a_lo.copy()
            odd_lo = (lo > FILL_ODD * hi) & (lo > FILL_ODD * lo2)
            odd_hi = (hi > FILL_ODD * lo) & (hi > FILL_ODD * hi2)
            a_lo[odd_lo], a_hi[odd_lo] = 0.0, np.sqrt(np.cbrt(hi * hi * lo2) / hi)[odd_lo]
            a_hi[odd_hi], a_lo[odd_hi] = 0.0, np.sqrt(np.cbrt(lo * lo * hi2) / lo)[odd_hi]
            lift = 1.0
            if low and far < FILL_PAIRED and not (odd_lo.any() or odd_hi.any()):
                # 선이 스펙트럼 봉우리(알파) 위에 있으면 양옆은 가운데보다 낮다. 봉우리를 로그 눈금의 포물선으로
                # 보면 가운데 = 안쪽 평균 + (안쪽 평균 - 바깥쪽 평균)/3 이다. 채널마다 따로 재면 흔들리므로
                # 채널들의 중앙값을 쓰고, 고치는 폭에 한계를 둔다(꼭대기가 평평한 봉우리에서는 과하게 채우게 된다).
                bend = float(np.median(np.log(lo * hi) - np.log(lo2 * hi2))) / 6.0
                lift = float(np.exp(0.5 * np.clip(bend, FILL_BEND[0], FILL_BEND[1])))
            fill = gain * lift * (a_lo[:, None] * sides[1] + a_hi[:, None] * sides[2])
        elif far < FILL_PAIRED:
            # 바로 옆에 있는 것은 뇌파가 아니라 이 선의 옆띠다. 그것을 옮겨 오면 선을 도로 그려 넣게 되므로
            # 한 칸 더 먼 곳(두 배 거리)에서 뜬다.
            a_far = np.sqrt(np.sqrt(lo2 * hi2) / (lo2 + hi2))
            fill = gain * a_far[:, None] * (sides[0] + sides[3])
        else:
            fill = np.zeros_like(sides[1])            # 먼 곳도 옆띠다: 메우지 않는다(선을 도로 넣는 것보다 낫다)
        est = line_only - np.stack([wave(f) for f in fill])
        work[use, s0:s1] -= est
        est_in[use, s0:s1] = work[use, s0:s1] * good[s0:s1]
        total[use, s0:s1] += est
        on = np.where(w > 0)[0]
        live = gate > 0.5
        rms = np.sqrt(np.mean(line_only[:, live] ** 2, axis=1)) if live.any() else np.zeros(use.size)
        return {'zb': zb, 'ok': ok, 'use': use, 'w': w, 'tzs': tzs, 'length': length,
                'rms_uv': float(rms.max() * 1e6),
                't_start': float(tzs[on[0]]), 't_end': float(min(tzs[on[-1]] + 0.5 * q * BLOCK_S, n / fs))}

    def note(res, freq, max_db, coh, z, parent=None):
        info['lines'].append({
            'freq': float(freq), 't_start': res['t_start'], 't_end': res['t_end'],
            'n_channels': int(res['use'].size), 'max_db': float(max_db), 'coherence': float(coh), 'z': float(z),
            'rms_uv': res['rms_uv'], 'track_s': res['length'] / 2.0 * BLOCK_S,
            'harmonic_of': None if parent is None else float(parent)})
        if freq >= F_STRICT and not device(freq):
            prior.append({'f': float(freq), 'a': res['t_start'] / BLOCK_S, 'b': res['t_end'] / BLOCK_S,
                          'coh': float(coh)})

    def family(cands, f_ref, combs, ref_phase, s0, s1, w):
        """f_ref 와 같은 자극에서 나온 다른 고조파를, f_ref 의 위상 궤적을 빌려 찾아 뺀다.

        고조파는 모두 자극기의 한 시계에 묶여 있어, 주파수가 흔들리면 k 번째 고조파는 k 배로 흔들린다.
        높은 고조파(접혀 들어온 25.7·35.6·45.6 Hz 등)는 그래서 제 힘으로는 위상이 맞아 보이지 않지만,
        뚜렷한 선의 위상을 k 배 해서 대 보면 블록 내내 같은 위상차로 묶여 있다. 뇌파 리듬은 그렇지
        않다 - 몇십 초면 위상차가 돌아가 버려 블록 전체로 평균하면 사라진다. 다만 좁고 안정적인 리듬은
        우연히 꽤 큰 값이 남기도 하는데, 그때는 0.015~0.04 Hz 어긋난 주파수로 재도 비슷한 값이 나온다.
        진짜 고조파는 정확한 자리에서만 솟는다.
        찾는 것은 기본 주파수와 그 절반(combs)의 정수배뿐이고, 후보로 추려진 주파수와 맞을 때만 본다.
        """
        on = np.where(w > 0)[0]
        if on.size < REF_MIN:
            return
        i0, i1 = int(on[0]), int(on[-1]) + 1
        ts = t[s0:s1]
        tm = np.arange(i1) * BLOCK_S
        tried = {1.0}
        for r in [k / float(k_ref) for f0, k_ref in combs for k in range(1, int(F_HARM_MAX // f0) + 1)]:
            if round(r, 6) in tried:
                continue
            tried.add(round(r, 6))
            f = _alias(r * f_ref, fs)
            if not FMIN <= f <= FMAX - EDGE_HZ or device(f):
                continue
            match = [c for c in cands if abs(c[0] - f) <= FAMILY_HZ * max(1.0, 0.4 * r)]
            if not match:
                continue
            max_db, chans = match[0][1], match[0][2]
            zc, ok = demod(chans, s0, s1, r * ref_phase)
            if zc.shape[1] < i1:
                continue
            zc, ok = zc[:, :i1], ok[:i1]

            def lock(d):
                """기준 위상의 r 배에서 d Hz 어긋난 자리에 묶인 정도."""
                return _locked(_smooth(zc * np.exp(-2j * np.pi * d * tm), VALID_BOX, ok)[:, i0:i1])

            here = lock(0.0)
            if here < (LOCK_LOW if f < F_STRICT else LOCK_MIN):
                continue
            if here < NEAR_RATIO * float(np.median([lock(d) for d in NEAR_STEPS])):
                continue
            # 멀리 떨어진 옆 주파수(같은 위상 모형에 0.35~1.15 Hz 를 더한 것)도 그만큼 묶여 보이는지 견준다
            null = []
            for side in (-NULL_CENTRE, NULL_CENTRE):
                zn, okn = demod(chans, s0, s1, r * ref_phase + 2 * np.pi * side * ts)
                zn, okn = zn[:, :i1], okn[:i1]
                null += [_locked(_smooth(zn * np.exp(-2j * np.pi * d * tm), VALID_BOX, okn)[:, i0:i1])
                         for d in NULL_STEPS]
            null = np.array(null)
            med = float(np.median(null))
            zval = (here - med) / max(1.4826 * float(np.median(np.abs(null - med))), Z_SD_FLOOR)
            if zval < Z_SURE:
                continue
            res = subtract(r * ref_phase, s0, s1, i0, i1, w_fixed=w, low=f < F_STRICT)
            if res is not None:
                note(res, f, max_db, here, zval, parent=f_ref)

    def overlap(x, y):
        return min(x['b'], y['b']) - max(x['a'], y['a'])

    # 센 선을 걷어 내야 그 밑의 약한 선이 후보로 올라온다. 새로 빠지는 것이 없을 때까지(최대 MAX_PASSES) 되풀이한다.
    for sweep in range(MAX_PASSES):
        cands = _screen(est_in, fs)
        info['candidates'] += len(cands)
        info['passes'] += 1
        if not cands:
            break
        if len(cands) == MAX_CANDIDATES and 'candidates' not in info['capped']:
            info['capped'].append('candidates')
        before = len(info['lines'])

        # 1) 후보마다 선이 있어 보이는 구간을 찾고, 그 구간이 정말 선인지 판정한다. 아직 아무것도 빼지 않는다.
        found, seen = [], 0
        for freq, max_db, chans in cands:
            zb, ok = demod(chans, 0, n, 2 * np.pi * freq * t)
            z1 = _smooth(zb, VALID_BOX, ok)
            for a, b, _coh in _tentative(*_coherence(z1, with_power=True), z1.shape[1]):
                seen += 1
                s0 = a * block
                s1 = n if b == m_all else min(n, (b + q - 1) * block)
                item = judge(chans, s0, s1, 2 * np.pi * freq * t[s0:s1], freq)
                if item['verdict']:
                    item.update(freq=freq, max_db=max_db, chans=chans, a=a, b=b)
                    found.append(item)

        # 2) 무엇을 받아들일지 정한다.
        sure = [it for it in found if it['verdict'] == 'sure']
        # 16 Hz 위: 혼자서도 또렷하거나, 같은 때에 고조파 관계인 다른 선이 있어야 한다.
        high = [it for it in sure if it['freq'] >= F_STRICT and not device(it['freq'])]
        kept = []
        for it in high:
            mates = [o for o in high + prior if o is not it and abs(o['f'] - it['f']) > 2 * FAMILY_HZ
                     and overlap(it, o) >= 0.5 * min(it['b'] - it['a'], o['b'] - o['a'])]
            if it['firm'] or any(_related(it['f'], o['f'], fs) for o in mates):
                kept.append(it)
        # 16 Hz 아래: 같은 때 16 Hz 위에서 받아들인 선과 한 자극의 고조파일 때만.
        above = kept + prior
        for it in sure:
            if it['freq'] < F_STRICT:
                near = [o for o in above if overlap(it, o) >= 0.5 * (it['b'] - it['a'])]
                if near and _tied(it['f'], near, fs):
                    kept.append(it)
        # 장비 선(표본율의 1/4)은 꺼졌다 켜졌다 하며 짧고 약하게도 나온다. 이 녹화에 그 선이 있다는
        # 것이 한 구간에서라도 확정됐을 때만, 조금 모자란 구간도 같은 선으로 받아들인다.
        # 자극 고조파에는 이 완화를 쓰지 않는다 - 약한 고조파는 family() 가 또렷한 선의 위상으로
        # 확인해서 뺀다(자극 기본 주파수가 알파 대역이라 느슨하게 받으면 알파를 깎는다).
        dev = [it for it in sure if device(it['freq'])]
        if dev or any(device(d['freq']) for d in info['lines']):
            dev += [it for it in found if it['verdict'] == 'device']
        accepted = kept + dev
        info['rejected'] += seen - len(accepted)

        # 3) 뺀다. 가장 또렷한 선부터 - 그 위상으로 같은 자극의 다른 고조파를 먼저 걷어 낸다.
        accepted.sort(key=lambda it: (not (it['coh'] >= REF_COH and it['b'] - it['a'] >= REF_MIN),
                                      -it['coh'], it['freq'], it['a']))
        for it in accepted:
            freq, chans, a, b = it['freq'], it['chans'], it['a'], it['b']
            a2, b2 = max(0, a - PAD), min(m_all, b + PAD)
            s0 = a2 * block
            s1 = n if b2 == m_all else min(n, (b2 + q - 1) * block)   # 끝에 닿으면 1초가 안 되는 나머지까지
            base_phase = 2 * np.pi * freq * t[s0:s1]
            zb, ok = demod(chans, s0, s1, base_phase)
            z1 = _smooth(zb, VALID_BOX, ok)
            la, lb = a - a2, min(b - a2, z1.shape[1])
            if lb - la < LAG + 8 or max(pair(z1[:, la:lb])) < COH_KEEP:
                continue                              # 너무 짧거나, 다른 선의 고조파로 이미 빠졌다
            # 후보 주파수는 0.03 Hz 격자라 조금 어긋나 있고, 선이 천천히 움직이기도 한다.
            # 구간 전체의 어긋남을 먼저 잡고, 선이 뚜렷한 곳에서만 그때그때의 움직임을 따라간다.
            g = np.sum(z1[:, FM_LAG:] * np.conj(z1[:, :-FM_LAG]), axis=0)
            g = np.concatenate([np.full(FM_LAG, g[0]), g])
            w0 = np.angle(g[la:lb].sum()) / (FM_LAG * BLOCK_S)
            gs = _smooth(g * np.exp(-1j * w0 * FM_LAG * BLOCK_S), FM_SMOOTH)
            rel = np.abs(gs) / np.maximum(_smooth(np.abs(g), FM_SMOOTH), 1e-300)
            trust = np.clip((rel - 0.6) / 0.3, 0.0, 1.0)
            dphi = w0 + trust * np.angle(gs) / (FM_LAG * BLOCK_S)              # rad/s
            f_est = freq + float(np.mean(dphi[la:lb])) / (2 * np.pi)
            if not FMIN <= f_est < FMAX:
                continue
            tz = t[s0] + (np.arange(z1.shape[1]) + q / 2.0) * block / fs
            span_t = t[s0:s1]
            drift = np.interp(span_t, tz, np.cumsum(dphi) * BLOCK_S)
            # 첫 묶음의 가운데 앞과 마지막 묶음의 가운데 뒤(각 2초 남짓)에서도 같은 기울기로 이어 간다.
            # 끝값에 멈춰 두면 후보 주파수와 실제 주파수의 차만큼 위상이 벌어져 선이 5% 쯤 남는다.
            drift += np.where(span_t < tz[0], (span_t - tz[0]) * dphi[0], 0.0)
            drift += np.where(span_t > tz[-1], (span_t - tz[-1]) * dphi[-1], 0.0)
            phase = base_phase + drift
            res = subtract(phase, s0, s1, la, lb, low=freq < F_STRICT)
            if res is None:
                continue
            note(res, f_est, it['max_db'], it['coh'], it['z'])
            if it['coh'] >= REF_COH and res['w'].sum() >= REF_MIN and not device(freq):
                # 이 선의 순간 위상(1초 단위)까지 얹어 기준 위상을 만든다
                w = res['w']
                w_est = w * res['ok']
                zs = _smooth(res['zb'][res['use']], 3, w_est)
                mean_z = (zs * w_est).sum(axis=1)
                pooled = np.sum(zs * np.conj(mean_z / np.maximum(np.abs(mean_z), 1e-300))[:, None], axis=0)
                step = np.zeros(pooled.size)
                both = (w_est[1:] > 0) & (w_est[:-1] > 0)
                step[1:][both] = np.angle(pooled[1:] * np.conj(pooled[:-1]))[both]
                ref_phase = phase + np.interp(t[s0:s1], res['tzs'], np.cumsum(step))
                # 같은 때 받아들인 다른 선들로 기본 주파수를 정한다(설명되지 않으면 이 선의 정수배만 본다)
                span = {'a': res['t_start'] / BLOCK_S, 'b': res['t_end'] / BLOCK_S}
                others = [o['f'] for o in kept + prior
                          if abs(o['f'] - f_est) > 2 * FAMILY_HZ
                          and overlap(span, o) >= 0.5 * min(span['b'] - span['a'], o['b'] - o['a'])]
                family(cands, f_est, _combs(f_est, others, fs) or [(f_est, 1)], ref_phase, s0, s1, w)
        if len(info['lines']) == before:
            break
    else:
        info['capped'].append('passes')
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
    """로그 한 줄: 무엇을 얼마나 지웠나. (cp949 로 쓸 수 있는 글자만 쓴다)"""
    lines = info.get('lines', [])
    tail = ' [반복 상한에 닿음 - 남은 선이 있을 수 있음]' if 'passes' in (info.get('capped') or []) else ''
    if not lines:
        why = info.get('skipped')
        return '[LINE] 좁은 선 잡음 없음' + (' (판정하지 않음: %s)' % why if why else '') + tail
    top = sorted(lines, key=lambda d: -d.get('rms_uv', 0.0))[:limit]
    parts = ['%.2f Hz(%.1f~%.1f분, %d채널, %.2f uV)' % (
        d['freq'], d['t_start'] / 60, d['t_end'] / 60, d['n_channels'], d.get('rms_uv', 0.0)) for d in top]
    more = ' 외 %d개' % (len(lines) - len(top)) if len(lines) > len(top) else ''
    return '[LINE] 좁은 선 잡음 %d개 제거 (원본 파일 기준 시각): %s%s%s' % (len(lines), ', '.join(parts), more, tail)


def _say(log, msg):
    """로그를 남기되, 로그가 실패해도(쓸 수 없는 글자, 닫힌 파이프) 분석은 계속한다."""
    try:
        log(msg)
    except Exception:  # noqa: BLE001
        try:
            log(msg.encode('ascii', 'backslashreplace').decode('ascii'))
        except Exception:  # noqa: BLE001
            pass


def strip_line_noise_rows(arr, eeg_cols, fs, log=print, bad=None):
    """BrainFlow csv 행 배열(행=표본, 단위 uV)의 EEG 열에서 선 잡음을 뺀 사본을 돌려준다.

    bad 는 뒤에서 잘려 나갈 행(bool, 행마다 하나). 그 구간은 판정·추정에 쓰지 않는다.
    지울 것이 없거나, 꺼져 있거나, 무슨 이유로든 실패하면 arr 를 그대로(같은 객체로) 돌려준다 -
    이 단계 때문에 분석이 죽는 일은 없어야 한다. 판정은 0.5~60 Hz 대역통과본으로 하고,
    찾은 선만 원신호에서 빼므로 DC 와 다른 열은 그대로다.
    """
    if not enabled():
        _say(log, '[LINE] 선 잡음 제거 꺼짐 (%s)' % ENV_SWITCH)
        return arr
    try:
        import mne
        eeg = np.ascontiguousarray(arr[:, eeg_cols].T, dtype=np.float64) * 1e-6
        if not np.isfinite(eeg).all():
            _say(log, '[LINE] 선 잡음 제거 건너뜀: 숫자가 아닌 값이 있음')
            return arr
        if eeg.shape[1] < MIN_SECONDS * fs:
            _say(log, '[LINE] 선 잡음 제거 건너뜀: %d초보다 짧은 녹화' % MIN_SECONDS)
            return arr
        est = eeg
        if bad is not None and np.any(bad):
            # 큰 잡음은 대역통과 필터를 거치며 앞뒤 몇 초로 번진다. 판정용 사본에서는 잘려 나갈
            # 구간을 양 끝값을 잇는 직선으로 바꿔 놓고 거른다(원신호와 빼는 양은 그대로다).
            bad = np.array(bad, dtype=bool)
            # 잡음 구간 안에 낀 1초 미만의 조각(트리거를 지키려고 남긴 행)도 잡음으로 친다. 그 값이 증폭기
            # 끝값이면 직선으로 이을 때 닻이 되어 앞뒤 수십 초의 추정을 망친다.
            cuts = np.flatnonzero(np.diff(np.r_[0, (~bad).astype(np.int8), 0]))
            for a0, b0 in zip(cuts[::2], cuts[1::2]):
                if b0 - a0 < fs and a0 > 0 and b0 < bad.size:
                    bad[a0:b0] = True
            idx = np.arange(eeg.shape[1])
            if (~bad).sum() >= 2:
                est = eeg.copy()
                for c in range(est.shape[0]):
                    est[c, bad] = np.interp(idx[bad], idx[~bad], eeg[c, ~bad])
        band = mne.filter.filter_data(est, float(fs), 0.5, 60., verbose=False)
        cleaned, info = remove_lines(band, float(fs), bad=bad)
        if not info['lines']:
            _say(log, describe(info))
            return arr
        removed = (band - cleaned).T * 1e6
        if not np.isfinite(removed).all():
            _say(log, '[LINE] 선 잡음 제거 건너뜀: 계산 결과에 숫자가 아닌 값')
            return arr
        out = arr.copy()
        out[:, eeg_cols] -= removed
        msg = describe(info)
    except Exception as e:  # noqa: BLE001 - 어떤 실패든 원신호로 계속한다
        _say(log, '[LINE] 선 잡음 제거 실패, 원신호로 계속합니다: %s: %s' % (type(e).__name__, e))
        return arr
    _say(log, msg)
    return out
