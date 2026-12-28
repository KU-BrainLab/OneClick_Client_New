# -*- coding: utf-8 -*-
"""PLV·wPLI 계산에서 녹화의 처음 30초가 빠지는지(fc_window.py) — 측정 파일·네트워크 없이.

어느 에폭이 계산에 들어가는지를 원 그림·차이 그림에서 직접 보고, 앰프가 안정되기 전의 큰 신호를 처음
30초에 넣어도 결과가 그대로인지 본다. 뒤 phase 의 구간이 밀리지 않는지도 함께 본다.

    python -m unittest tests.test_fc_window -v
"""
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import matplotlib
matplotlib.use('Agg')
import mne
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.eeg.eeg_analysis import brain_connectivity as C         # noqa: E402
from utils.eeg.eeg_analysis import brain_connectivity_diff as D    # noqa: E402
from utils.eeg.eeg_analysis import fc_window as W                  # noqa: E402
from utils.eeg.eeg_analysis import fronto_limbic as F              # noqa: E402

CHS = ['Fp1', 'F7', 'F3', 'T3', 'C3', 'Cz', 'P3', 'Fp2', 'F4', 'F8', 'C4', 'T4', 'P4']   # main_analysis 의 순서
INFO = mne.create_info(CHS, 100, 'eeg')


def ranges(trigger):
    return [W.fc_epochs(trigger, i) for i in range(len(trigger) - 1)]


class RangeTests(unittest.TestCase):
    def test_only_the_first_30_seconds_are_left_out(self):
        self.assertEqual(ranges([0, 10, 25, 30]), [(1, 20), (20, 50), (50, 60)])
        self.assertEqual(ranges([0, 60]), [(1, 120)])                     # phase 마커가 없는 녹화

    def test_an_empty_first_phase_stays_empty(self):
        (start, end), second = ranges([0, 0, 5])
        self.assertEqual(start, end)
        self.assertEqual(second, (1, 10))                                 # 그때는 다음 phase 가 녹화의 처음이다

    def test_a_one_minute_first_phase_keeps_all_its_data(self):
        # 에폭 하나만 남으면 PLV 와 wPLI 가 어떤 신호에서도 1 이 된다
        self.assertEqual(ranges([0, 1, 5]), [(0, 2), (2, 10)])
        self.assertEqual(ranges([0, 2, 5]), [(1, 4), (4, 10)])


class InTempDir(unittest.TestCase):
    """그림은 실행 폴더의 image/ 에 저장된다. 저장소의 image/ 를 건드리지 않게 임시 폴더에서 돌린다."""

    def setUp(self):
        self.addCleanup(mne.set_log_level, mne.set_log_level('ERROR', return_old_level=True))
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(folder)
        for name in ('connectivity', 'connectivity2', 'connectivity_diff', 'connectivity_diff2', 'fronto_limbic'):
            os.makedirs(os.path.join('image', name))


class UsedEpochTests(InTempDir):
    TRIGGER = [0, 2, 3, 5]
    PHASES = [[1, 2, 3], [4, 5], [6, 7, 8, 9]]                            # 에폭 0 이 녹화의 처음 30초

    def used(self, module, function, method):
        """계산마다 들어간 에폭 번호들. 에폭의 값이 곧 그 번호다."""
        calls = []

        def fake(data, **kwargs):
            calls.append(data.get_data()[:, 0, 0].astype(int).tolist())
            return mock.Mock(get_data=lambda output: np.zeros((13, 13, 1)))

        x = np.arange(10)[:, None, None] * np.ones((1, 13, 100))
        with mock.patch.object(module, 'spectral_connectivity_epochs', fake), \
                mock.patch.object(module, 'plot_connectivity_circle'):
            function(mne.EpochsArray(x, INFO), 'uid', method, self.TRIGGER)
        return calls

    def test_circles_and_regional_charts(self):
        # 영역별 그래프는 원 그림의 행렬을 그대로 쓴다
        for method in ('plv', 'wpli'):
            self.assertEqual(self.used(C, C.get_brain_connectivity, method), [p for p in self.PHASES for _ in range(6)])

    def test_change_figures(self):
        first, second, third = self.PHASES
        for method in ('plv', 'wpli'):
            self.assertEqual(self.used(D, D.get_diff_brain_connectivity, method),
                             [first, second] * 6 + [second, third] * 6)


class StartUpSignalTests(InTempDir):
    @staticmethod
    def signal(seconds, start_up):
        """전극마다 조금씩 다른 뇌파 대신의 잡음(V). start_up 이면 처음 몇 초에 전극마다 크기가 다른 큰 신호를 얹는다."""
        rng = np.random.default_rng(0)
        x = rng.standard_normal((13, seconds * 100)) + rng.standard_normal(seconds * 100)
        if start_up:
            t = np.arange(seconds * 100) / 100
            lag = np.linspace(0, 0.3, 13)[:, None]
            x += np.linspace(50, 500, 13)[:, None] * np.exp(-t) * np.cos(2 * np.pi * (t - lag)) * (t < 30)
        return x * 1e-5

    def matrices(self, start_up):
        epochs = mne.EpochsArray(self.signal(120, start_up).reshape(13, 4, 3000).swapaxes(0, 1), INFO)
        return C.get_brain_connectivity(epochs, 'uid', 'wpli', [0, 2])[1]['baseline']

    def test_wpli_does_not_see_the_start_up_signal(self):
        clean, disturbed = self.matrices(False), self.matrices(True)
        for band in clean:
            np.testing.assert_array_equal(disturbed[band], clean[band], band)
        with mock.patch.object(W, 'SKIP_SECONDS', 0):                     # 빼지 않으면 달라지는 신호가 맞는지
            self.assertGreater(np.abs(self.matrices(True)['theta'] - self.matrices(False)['theta']).max(), 0.1)

    def test_fronto_limbic_plv_does_not_see_the_start_up_signal(self):
        def used(start_up):
            with mock.patch.object(F, 'compute_plv', return_value=np.zeros((8, 8))) as plv:
                F.get_fronto_limbic_analysis(mne.io.RawArray(self.signal(90, start_up), INFO), 'uid')
            return [call.args[0] for call in plv.call_args_list]

        for clean, disturbed in zip(used(False), used(True)):
            self.assertEqual(clean.shape, (8, 6000))                      # 90초에서 60초가 남는다
            np.testing.assert_array_equal(disturbed, clean)


if __name__ == '__main__':
    unittest.main()
