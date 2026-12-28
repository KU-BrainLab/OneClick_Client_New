# -*- coding: utf-8 -*-
"""PLV·wPLI 용 평균 기준(utils/eeg/eeg_analysis/average_reference.py) 단위 테스트 — 측정 파일·네트워크 없이.

평균이 맞게 빠지는지, 망가진 전극이 나머지 전극에 번지지 않는지, main_analysis 가 이 신호를 PLV·wPLI
계산에만 넘기는지 본다.

    python -m unittest tests.test_average_reference -v
"""
import contextlib
import io
import os
import sys
import unittest
import warnings
from unittest import mock

import mne
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.eeg.eeg_analysis.average_reference import average_reference    # noqa: E402

CHS = ['Fp1', 'F7', 'F3', 'T3', 'C3', 'Cz', 'P3', 'Fp2', 'F4', 'F8', 'C4', 'T4', 'P4']   # main_analysis 의 순서
SECONDS = 120


def noise(seed, seconds=SECONDS, sfreq=100):
    """전극마다 서로 다른 10 uV 신호 (13, 시간), 단위 V."""
    return 10e-6 * np.random.default_rng(seed).standard_normal((13, seconds * sfreq))


def reference(x):
    """(평균 기준 신호, 출력한 글)"""
    raw = mne.io.RawArray(x, mne.create_info(CHS, 100, 'eeg'), verbose='ERROR')
    with contextlib.redirect_stdout(io.StringIO()) as out:
        result = average_reference(raw).get_data()
    np.testing.assert_array_equal(raw.get_data(), x)                      # 다른 분석이 쓰는 원래 신호는 그대로다
    return result, out.getvalue()


class ReferenceTests(unittest.TestCase):
    def test_the_mean_of_all_electrodes_is_subtracted(self):
        x = noise(0)
        result, log = reference(x)
        np.testing.assert_allclose(result, x - x.mean(axis=0), atol=1e-15)
        self.assertIn('전극 13개의 평균', log)
        self.assertNotIn('넣지 않은', log)

    def test_noise_shared_by_all_electrodes_disappears(self):
        x = noise(0)
        shared = 50 * noise(1)[0]
        np.testing.assert_allclose(reference(x + shared)[0], reference(x)[0], atol=1e-12)

    def test_strong_but_working_electrodes_stay_in_the_average(self):
        # 눈 깜박임이 큰 이마 전극처럼 보통 전극의 3배인 신호
        x = noise(0)
        x[[0, 7]] *= 3
        np.testing.assert_allclose(reference(x)[0], x - x.mean(axis=0), atol=1e-15)


class FailedElectrodeTests(unittest.TestCase):
    P4, F3 = CHS.index('P4'), CHS.index('F3')

    def test_a_noisy_electrode_does_not_reach_the_others(self):
        # 처음부터 망가진 전극과, 녹화의 마지막 1/5 에서 떨어진 전극
        for start in (0, SECONDS * 80):
            x = noise(0)
            x[self.P4, start:] *= 40
            result, log = reference(x)
            others = np.delete(np.arange(13), self.P4)
            np.testing.assert_allclose(result, x - x[others].mean(axis=0), atol=1e-15)
            self.assertIn('전극 12개의 평균', log)
            self.assertIn('P4 (잡음)', log)

    def test_noise_on_all_electrodes_does_not_hide_a_noisy_one(self):
        # 원래 신호로 비교하면 모든 전극이 똑같이 세 보여서 망가진 전극을 놓친다
        x = noise(0)
        x[self.P4] *= 40
        self.assertIn('P4 (잡음)', reference(x + 100 * noise(1)[0])[1])

    def test_an_electrode_without_signal_stays_without_signal(self):
        # 값이 0 인 전극과, 앰프의 한계값에 걸려 필터를 지나면 0.06 uV 만 남는 전극(실제 녹화에서 본 F3 사례)
        for left in (np.zeros(SECONDS * 100), 0.006 * noise(2)[0]):
            x = noise(0)
            x[self.F3] = left
            result, log = reference(x)
            others = np.delete(np.arange(13), self.F3)
            np.testing.assert_array_equal(result[self.F3], left)
            np.testing.assert_allclose(result[others], x[others] - x[others].mean(axis=0), atol=1e-15)
            self.assertIn('F3 (신호 없음)', log)

    def test_a_recording_without_any_signal(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            self.assertFalse(reference(np.zeros((13, 6000)))[0].any())


class PipelineTests(unittest.TestCase):
    FC = {'get_brain_connectivity', 'get_diff_brain_connectivity', 'get_fronto_limbic_analysis'}
    OTHERS = {'get_psd_topography', 'get_psd_analysis', 'get_sleep_staging', 'get_psd_diff_analysis',
              'get_frontal_alpha_asymmetry', 'get_brain_spectrogram', 'get_brain_delta_power_topo',
              'get_brain_delta_connectivity', 'get_spindle_coupling_per_phase'}

    def test_only_plv_and_wpli_use_the_average_reference(self):
        import utils.eeg.analysis as A

        rows = np.zeros((32, SECONDS * 125))                              # BrainFlow 의 32행 형식, uV
        x = 1e6 * noise(0, sfreq=125) + 1e6 * 5 * noise(1, sfreq=125)[0]  # 모든 전극에 실린 큰 신호를 더한다
        rows[1:8], rows[9:15] = x[:7], x[7:]
        shared = {}                                                       # 분석 함수마다: 전극 평균의 세기 (uV)
        results = {'get_brain_connectivity': ({}, {}),
                   'get_sleep_staging': dict.fromkeys(('sleep_stage', 'sleep_stage_prob', 'sleep_summary'), {})}

        def record(name):
            def analysis(data, *args, **kwargs):
                signal = data.get_data()
                shared.setdefault(name, []).append(1e6 * signal.mean(axis=-2).std())
                self.assertGreater(1e6 * signal.std(), 5)
                return results.get(name, {})
            return analysis

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(A.DataFilter, 'read_file', return_value=rows))
            stack.enter_context(mock.patch.object(A, 'get_regional_fc', return_value={}))
            for name in self.FC | self.OTHERS:
                stack.enter_context(mock.patch.object(A, name, record(name)))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            A.main_analysis('x.csv', [0])

        self.assertEqual(set(shared), self.FC | self.OTHERS)
        self.assertEqual({name: len(shared[name]) for name in self.FC},
                         {'get_brain_connectivity': 2, 'get_diff_brain_connectivity': 2, 'get_fronto_limbic_analysis': 1})
        for name, strengths in shared.items():
            for strength in strengths:
                if name in self.FC:
                    self.assertLess(strength, 1e-6, name)
                else:
                    self.assertGreater(strength, 20, name)


if __name__ == '__main__':
    unittest.main()
