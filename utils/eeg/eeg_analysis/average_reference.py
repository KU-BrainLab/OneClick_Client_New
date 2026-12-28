# -*- coding:utf-8 -*-
"""PLV·wPLI 를 계산할 신호: 모든 전극에서 그 순간의 전극 평균을 뺀다(평균 기준).

전극의 값은 기준 전극과의 차이라서, 기준 전극에 실린 잡음은 모든 전극에 똑같이 들어간다. PLV 는 이것을
연결성으로 읽는다. 잡음이 심했던 한 녹화에서는 이 잡음이 세션 내내 커져 alpha PLV 가 0.69 에서 0.95 로 올랐다.
평균을 빼면 0.72 에서 0.74 다. 두 보드에 반대 부호로 실린 잡음은 평균에서 상쇄되므로 남는다(이 녹화의 gamma).

뺀 평균은 모든 전극에 퍼진다. 망가진 전극이 평균에 들어가면 모든 쌍의 값이 틀어지므로 그런 전극은 뺀다.
녹화 45개(2026년 8~12월)에서 아래 두 기준에 걸린 전극은 녹화 3개에만 있었다.
"""
import numpy as np

NO_SIGNAL = 0.5e-6      # V. 신호가 보통 이보다 작으면 끊긴 전극이다. 녹화 45개에서 살아 있는 전극은 1.6 uV 이상이었다.
TOO_STRONG = 5          # 배. 보통 전극보다 이만큼 센 신호가 전체 시간의 10% 이상이면 망가진 전극이다. 정상 녹화는 4 이하였다.


def average_reference(raw):
    """raw 의 평균 기준 사본을 돌려준다. raw 는 바꾸지 않는다.

    끊긴 전극은 평균도 빼지 않고 그대로 둔다. 빼면 나머지 전극의 평균이 그 전극의 신호가 되어 모든 전극과 강하게
    연결된 것처럼 나오고, regional_fc 가 죽은 전극을 알아보지 못한다.
    """
    x = raw.get_data()
    alive = np.median(np.abs(x), axis=1) > NO_SIGNAL
    if not alive.any():
        return raw.copy()

    own = np.abs(x - np.median(x[alive], axis=0))       # 모든 전극에 함께 실린 신호를 뺀, 그 전극만의 신호
    strength = np.percentile(own, 90, axis=1)
    noisy = alive & (strength > TOO_STRONG * np.median(strength[alive]))
    used = alive & ~noisy
    x[alive] -= x[used].mean(axis=0)

    left_out = [f'{ch} ({why})' for why, group in (('신호 없음', ~alive), ('잡음', noisy))
                for ch, member in zip(raw.ch_names, group) if member]
    print(f"[REFERENCE] PLV·wPLI 용 신호: 전극 {used.sum()}개의 평균을 뺐습니다."
          + (f" 평균에 넣지 않은 전극: {', '.join(left_out)}" if left_out else ''))
    return raw.copy().apply_function(lambda _: x, picks='all', channel_wise=False)
