# -*- coding:utf-8 -*-
"""PLV·wPLI 를 계산할 구간: 녹화의 처음 30초는 뺀다.

녹화를 시작하고 몇 초 동안은 앰프가 안정되지 않아 전극마다 크기가 다른 수 mV 의 신호가 실린다.
이 신호가 첫 에폭에 들어가 Baseline 의 wPLI 를 가짜로 올렸고, Baseline 과 비교하는 그림이 모두 함께
틀어졌다. 녹화 340개에서 이 신호는 대부분 3초 안에, 늦어도 30초 안에 끝났다.

에폭을 지우지 않고 계산할 범위만 좁힌다. 지우면 뒤 phase 의 에폭 번호가 모두 하나씩 밀린다.
"""
EPOCH_SECONDS = 30          # analysis.epoching 의 에폭 길이
SKIP_SECONDS = 30           # 녹화 처음에서 뺄 길이. 에폭 길이의 배수여야 한다.
MIN_EPOCHS = 2              # 에폭 하나로 계산한 PLV·wPLI 는 신호와 상관없이 항상 1 이다


def fc_epochs(trigger, i):
    """i 번째 phase 에서 PLV·wPLI 계산에 쓸 에폭 범위 (start, end). trigger 는 phase 경계(분)다.

    첫 phase 가 1분이면 빼고 나서 에폭이 하나만 남는다. 그때는 빼지 않는다.
    """
    start, end = (int(minute * 60 // EPOCH_SECONDS) for minute in (trigger[i], trigger[i + 1]))
    first = max(start, SKIP_SECONDS // EPOCH_SECONDS)
    return (first if end - first >= MIN_EPOCHS else start), end
