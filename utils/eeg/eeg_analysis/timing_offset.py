# -*- coding:utf-8 -*-
"""왼쪽·오른쪽 전극의 4 ms 시각 차이 보정 (OpenBCI Cyton + Daisy).

125 Hz 무선 스트림에서는 두 보드가 번갈아 패킷을 보낸다. BrainFlow 는 Daisy 패킷(장치 채널 9~16,
오른쪽 전극)과 그다음 Cyton 패킷(1~8, 왼쪽 전극)을 CSV 한 행으로 묶고 시각은 보정하지 않는다.
그래서 같은 행의 오른쪽 값은 왼쪽보다 4 ms(반 표본) 전의 값이다. 양쪽에 함께 실린 신호가 일정한
위상차(10 Hz 에서 14.4도)를 갖게 되고, wPLI 는 이것을 연결성으로 읽는다.

여기서는 Daisy 채널을 4 ms 뒤의 값으로 바꿔 같은 순간으로 맞춘다. ICA 나 재참조처럼 채널을 섞는
단계보다 먼저 해야 한다. 섞은 뒤에는 되돌릴 수 없다.

녹화마다 지연을 재서 맞추지 않고 4 ms 로 고정한다. 패킷 순서에서 나오는 값이라 모든 녹화에서 같고,
재서 맞추면 실제 뇌 신호의 지연까지 지워진다.
"""
import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq

STREAM_SFREQ = 125      # 이 차이는 125 Hz 무선 스트림에만 있다. 보드 SD 카드의 250 Hz 원본에는 없다.
DAISY_LAG = 0.004       # 초
PAD_SECONDS = 10


def read_later(x, seconds, sfreq):
    """x (채널, 시간) 의 각 표본을 seconds 뒤의 값으로 바꾼 사본. 길이와 주파수별 크기는 그대로다.

    주파수마다 위상만 360 * f * seconds 도 돌린다. FFT 는 신호의 끝과 처음을 이어진 것으로 보므로,
    그 이음매가 데이터에 번지지 않게 양끝을 뒤집어 덧대고 0 으로 줄인 뒤 계산하고 잘라 낸다.
    """
    n = x.shape[-1]
    pad = min(int(PAD_SECONDS * sfreq), n - 1)
    padded = np.pad(x, ((0, 0), (pad, pad)), mode='reflect', reflect_type='odd')
    ramp = np.sin(np.linspace(0, np.pi / 2, pad)) ** 2
    padded[:, :pad] *= ramp
    padded[:, pad + n:] *= ramp[::-1]

    n_fft = next_fast_len(padded.shape[-1], real=True)
    turn = np.exp(2j * np.pi * rfftfreq(n_fft, 1 / sfreq) * seconds)
    return irfft(rfft(padded, n_fft) * turn, n_fft)[:, pad:pad + n]


def correct_timing_offset_raw(raw, daisy_channels):
    """mne Raw 의 daisy_channels 를 4 ms 뒤의 값으로 제자리에서 바꾼다. 나머지 채널은 건드리지 않는다.

    0.5 Hz 하이패스를 거친 데이터를 넣는다. 전극의 큰 DC 오프셋이 남아 있으면 양끝이 틀어진다.
    """
    sfreq = raw.info['sfreq']
    if sfreq != STREAM_SFREQ:
        print(f'[TIMING] {sfreq:g} Hz 데이터는 {STREAM_SFREQ} Hz 무선 스트림이 아니므로 시각 보정을 건너뜁니다.')
        return raw
    raw.apply_function(read_later, picks=daisy_channels, channel_wise=False,
                       seconds=DAISY_LAG, sfreq=sfreq)
    print(f"[TIMING] Daisy 채널 {DAISY_LAG * 1000:g} ms 보정: {', '.join(daisy_channels)}")
    return raw
