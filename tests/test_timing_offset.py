# -*- coding: utf-8 -*-
"""왼쪽·오른쪽 전극의 4 ms 시각 차이 보정(utils/eeg/eeg_analysis/timing_offset.py) 단위 테스트.

측정 파일 없이, Cyton + Daisy 무선 스트림이 CSV 행을 만드는 방식을 그대로 흉내 낸다(stream).
같은 신호를 두 보드에 넣었으므로 보정이 맞으면 양쪽 값이 같아져야 한다.

    python -m unittest tests.test_timing_offset -v
"""
import contextlib
import io
import os
import sys
import unittest
from unittest import mock

import mne
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.eeg.eeg_analysis import timing_offset as T    # noqa: E402

BOARD_FS, ROW_FS = 250, 125
LEFT = ['Fp1', 'F7', 'F3', 'T3', 'C3', 'Cz', 'P3']       # 장치 채널 1~7 (Cyton)
RIGHT = ['Fp2', 'F4', 'F8', 'C4', 'T4', 'P4']            # 장치 채널 9~14 (Daisy)


def stream(signal):
    """두 보드가 같은 신호(250 Hz)를 쟀을 때 CSV 각 행의 (Cyton 값, Daisy 값).

    펌웨어: 패킷 번호 p 는 원 표본 p-1 과 p 의 평균이다. 짝수는 Daisy, 홀수는 Cyton.
    BrainFlow: 짝수 패킷과 그다음 홀수 패킷을 한 행으로 묶는다.
    """
    packet = np.r_[np.nan, (signal[:-1] + signal[1:]) / 2]
    even = np.arange(2, len(signal) - 1, 2)
    return packet[even + 1], packet[even]


def brain_like(seconds, seed=0):
    """0.5~55 Hz 의 1/f 신호, 250 Hz, 표준편차 1."""
    n = int(seconds * BOARD_FS)
    spectrum = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / BOARD_FS)
    spectrum[(f < 0.5) | (f > 55)] = 0
    spectrum[1:] /= np.sqrt(f[1:])
    x = np.fft.irfft(spectrum, n)
    return x / x.std()


def fixed(daisy):
    return T.read_later(daisy[None], T.DAISY_LAG, ROW_FS)[0]


class ShiftTests(unittest.TestCase):
    def test_phase_difference_goes_from_the_documented_value_to_zero(self):
        # 보정 전 값은 조사 문서의 표와 같다: 360 * f * 0.004 도
        table = {2: 2.88, 6: 8.64, 10: 14.4, 20: 28.8, 30: 43.2, 40: 57.6, 50: 72.0, 60: 86.4}
        t = np.arange(0, 60, 1 / BOARD_FS)
        for f, degrees in table.items():
            cyton, daisy = stream(np.sin(2 * np.pi * f * t + 0.3))
            middle = slice(10 * ROW_FS, 50 * ROW_FS)                    # 40 초: 정수 주기
            wave = np.exp(-2j * np.pi * f * np.arange(len(cyton)) / ROW_FS)
            c, before, after = ((x * wave)[middle].sum() for x in (cyton, daisy, fixed(daisy)))
            self.assertAlmostEqual(np.degrees(np.angle(c / before)), degrees, delta=0.01, msg=f)
            self.assertAlmostEqual(np.degrees(np.angle(c / after)), 0, delta=0.01, msg=f)
            self.assertAlmostEqual(abs(after / c), 1, delta=0.001, msg=f)    # 크기는 그대로

    def test_shared_signal_becomes_equal_on_both_boards(self):
        cyton, daisy = stream(brain_like(120))
        middle = slice(ROW_FS, -ROW_FS)
        self.assertGreater(np.abs(daisy - cyton)[middle].max(), 0.5)
        self.assertLess(np.abs(fixed(daisy) - cyton)[middle].max(), 0.01)

    def test_a_surge_at_the_start_stays_there(self):
        # 실제 녹화는 앞 3초쯤 신호가 100배 이상 크다. 그것이 뒤로도, 녹화 끝으로도 번지면 안 된다.
        x = brain_like(120)
        x += 200 * np.exp(-np.arange(len(x)) / BOARD_FS / 0.8)
        cyton, daisy = stream(x)
        error = np.abs(fixed(daisy) - cyton)
        self.assertLess(error[ROW_FS:-ROW_FS].max(), 0.01)

    def test_input_is_not_modified(self):
        x = np.random.default_rng(0).standard_normal((2, 5000))
        before = x.copy()
        self.assertEqual(T.read_later(x, T.DAISY_LAG, ROW_FS).shape, x.shape)
        np.testing.assert_array_equal(x, before)


class RawTests(unittest.TestCase):
    @staticmethod
    def raw(sfreq=ROW_FS):
        data = np.random.default_rng(0).standard_normal((13, 60 * ROW_FS)) * 1e-5
        data[8] = 0                                                     # F4: 신호가 없는 전극
        info = mne.create_info(LEFT + RIGHT, sfreq, 'eeg')
        return mne.io.RawArray(data, info, verbose='ERROR'), data.copy()

    def correct(self, raw):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            T.correct_timing_offset_raw(raw, RIGHT)
        return raw.get_data(), out.getvalue()

    def test_only_the_daisy_channels_change(self):
        raw, original = self.raw()
        data, log = self.correct(raw)
        np.testing.assert_array_equal(data[:7], original[:7])
        np.testing.assert_allclose(data[7:], T.read_later(original[7:], 0.004, ROW_FS))
        self.assertGreater(np.abs(data[7] - original[7]).max(), 1e-6)
        self.assertIn('4 ms', log)

    def test_an_electrode_without_signal_stays_exactly_zero(self):
        # regional_fc 는 정확히 0 인 전극의 NaN 으로 죽은 전극을 가려낸다
        data, _ = self.correct(self.raw()[0])
        self.assertFalse(data[8].any())

    def test_other_sampling_rates_are_left_alone(self):
        # 보드 SD 카드의 250 Hz 원본에는 이 차이가 없다. 보정하면 오히려 차이가 생긴다.
        raw, original = self.raw(sfreq=250)
        data, log = self.correct(raw)
        np.testing.assert_array_equal(data, original)
        self.assertIn('250 Hz', log)


class PipelineTests(unittest.TestCase):
    MIDDLE = slice(500, -500)                                           # 100 Hz 에서 양끝 5초(필터 가장자리) 제외

    def analysed(self, cyton, daisy):
        """장치 채널 1~8 과 9~16 의 값(uV)을 CSV 로 넣었을 때 분석 함수들이 받는 신호 {전극: uV, 100 Hz}."""
        import utils.eeg.analysis as A

        rows = np.zeros((32, cyton.shape[-1]))                          # BrainFlow 의 32행 형식
        rows[1:9], rows[9:17] = cyton, daisy
        seen = {}

        class Stop(Exception):
            pass

        def first_analysis(epochs, *args):
            seen.update(zip(epochs.ch_names, 1e6 * np.hstack(epochs.get_data())))
            raise Stop

        with mock.patch.object(A.DataFilter, 'read_file', return_value=rows), \
                mock.patch.object(A, 'get_psd_topography', first_analysis), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(Stop):
            A.main_analysis('x.csv', [0])
        self.assertEqual(sorted(seen), sorted(LEFT + RIGHT))
        return seen

    def test_both_sides_agree(self):
        """main_analysis 가 CSV 의 장치 채널 번호대로 오른쪽 전극을 맞추는지."""
        cyton, daisy = stream(brain_like(180))
        seen = self.analysed(20 * cyton, 20 * daisy)
        for ch, x in seen.items():
            error = np.abs(x - seen['Fp1'])[self.MIDDLE].max() / seen['Fp1'].std()
            self.assertLess(error, 0.02, ch)

    def test_no_part_of_the_signal_is_deleted(self):
        # 전극마다 다른 뇌파에 스펙트럼이 완만한 공통 신호를 더한다. 예전의 ICA 단계는 이런 신호를
        # 근전도로 보고 뇌파와 함께 지웠다. 어느 전극이든 들어간 세기 그대로 분석에 넘어가야 한다.
        shared = np.diff(brain_like(180, seed=99), prepend=0)
        shared *= 0.5 / shared.std()
        rows = np.array([stream(brain_like(180, seed=k) + shared) for k in range(16)])
        cyton, daisy = 20 * rows[:8, 0], 20 * rows[8:, 1]
        seen = self.analysed(cyton, daisy)
        for ch, x in zip(LEFT + RIGHT, np.r_[cyton[:7], daisy[:6]]):
            self.assertAlmostEqual(seen[ch][self.MIDDLE].std() / x.std(), 1, delta=0.05, msg=ch)


if __name__ == '__main__':
    unittest.main()
