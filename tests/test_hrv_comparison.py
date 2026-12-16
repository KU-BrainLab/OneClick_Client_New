# -*- coding: utf-8 -*-
"""HRV 비교 그림(radar chart)과, 비교할 구간이 없는 세션 - 측정 파일 없이, 만든 ECG 로.

마커가 하나뿐인 세션은 Baseline 이 녹화 전체라 Baseline 의 비교 대상('Rest' = Baseline 뒤 전부)이 비어
있다. 예전에는 radar chart 가 빈 목록에서 예외를 냈고, main.py 는 HRV 를 통째로 건너뛰었다(EEG 도 그
세션의 trigger 를 받지 못했다). 이제는 비교할 NN 간격이 MIN_COMPARE_NNI 개보다 적으면 기준만 그린다.

    python -m unittest tests.test_hrv_comparison -v
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402

matplotlib.use('Agg')

from tests.test_hrv_beats import FS, beat_times, ecg_from  # noqa: E402
from utils.ecg import beats as B  # noqa: E402
import utils.ecg.charts.radar_chart as RC  # noqa: E402

PARAMS = ['sdnn', 'rmssd', 'sdsd', 'fft_ratio', 'pnn50']


def legend_of(**kw):
    """radar_chart 를 그려 범례 글자와 그린 선의 개수를 돌려준다(파일은 쓰지 않는다)."""
    shown = {}

    def grab(path):
        fig = RC.plt.gcf()
        shown['texts'] = [t.get_text().strip() for ax in fig.axes if ax.get_legend() is not None
                          for t in ax.get_legend().get_texts()]
        shown['lines'] = sum(len(ax.get_lines()) for ax in fig.axes)

    with mock.patch.object(RC.plt, 'savefig', grab), contextlib.redirect_stdout(io.StringIO()):
        RC.radar_chart(parameters=list(PARAMS), legend=True, save_path='unused.png', **kw)
    return shown


class RadarTest(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(5)
        self.nni = 850 + 30 * np.sin(np.arange(400) / 3.0) + rng.normal(0, 10, 400)

    def test_nothing_to_compare_draws_the_reference_alone(self):
        for empty in (np.array([]), []):
            shown = legend_of(nni=self.nni, comparison_nni=empty, reference_label='Baseline', comparison_label='Rest')
            self.assertIn('Rest: no data', shown['texts'])
            self.assertFalse(any('vs.' in t for t in shown['texts']))
            self.assertEqual(shown['texts'].count('-'), len(PARAMS))       # 차이 열은 '-'
            self.assertEqual(shown['lines'], 1)                           # 기준의 다각형 하나
        rmssd = float(np.sqrt(np.mean(np.diff(self.nni) ** 2)))
        self.assertIn('%.2fms' % rmssd, shown['texts'])                   # 기준의 값은 그대로 적는다

    def test_too_few_intervals_are_not_compared(self):
        # 30개(약 30초)부터 비교한다
        few = legend_of(nni=self.nni, comparison_nni=self.nni[:29])
        enough = legend_of(nni=self.nni, comparison_nni=self.nni[:30])
        self.assertIn('Comparison: too short', few['texts'])
        self.assertTrue(any('vs.' in t for t in enough['texts']))
        self.assertEqual(enough['lines'], 2)

    def test_given_values_are_used_only_when_there_is_something_to_compare(self):
        shown = legend_of(nni=self.nni, comparison_nni=[], reference_values={'rmssd': 12.34},
                          comparison_values={'rmssd': 56.78})
        self.assertIn('12.34ms', shown['texts'])
        self.assertFalse(any('56.78' in t for t in shown['texts']))
        shown = legend_of(nni=self.nni, comparison_nni=self.nni[::-1], reference_values={'rmssd': 12.34},
                          comparison_values={'rmssd': 56.78})
        self.assertIn('12.34ms vs. 56.78ms', shown['texts'])

    def test_a_normal_comparison_is_unchanged(self):
        shown = legend_of(nni=self.nni, comparison_nni=self.nni[::-1] * 0.95, reference_label='Baseline',
                          comparison_label='Rest')
        self.assertIn('Rest', shown['texts'])
        self.assertEqual(sum('vs.' in t for t in shown['texts']), len(PARAMS))
        self.assertIn('-5.00$\\%$', shown['texts'])                     # SDNN 이 5% 작다
        self.assertEqual(shown['lines'], 2)

    def test_the_reference_is_still_required(self):
        with self.assertRaises(TypeError):
            RC.radar_chart(nni=None, comparison_nni=self.nni, parameters=list(PARAMS))


class SessionTest(unittest.TestCase):
    """ECGFeatureExtractor.extract() 전체 - 마커가 하나뿐인 세션, 마지막 phase 가 아주 짧은 세션."""

    @classmethod
    def setUpClass(cls):
        import pandas as pd
        import utils.ecg.feature_extraction as FE
        cls.FE = FE
        truth = beat_times(n=430, rsa_ms=25.0, noise_ms=6.0, seed=81, start_ms=1500.0)     # 약 6분
        n = int(truth[-1] * FS / 1000) + 2 * FS
        cls.sig = pd.Series(ecg_from(truth, n) + np.random.default_rng(82).normal(0, 0.01, n))

    def extract(self, markers, legacy):
        ext = object.__new__(self.FE.ECGFeatureExtractor)          # __init__ 은 CSV 를 읽는다 - 건너뛴다
        log = io.StringIO()
        with tempfile.TemporaryDirectory() as d:
            ext.data_path, ext.save_path, ext.sfreq, ext.age, ext.sex = None, d, FS, 18, 'male'
            ext.ecg, ext.rows, ext.filtered_trigger = self.sig, len(self.sig), np.asarray(markers)
            with mock.patch.dict(os.environ, {B.ENV_LEGACY: '1' if legacy else '0'}), contextlib.redirect_stdout(log):
                sample, trigger = ext.extract()
        return sample, trigger, log.getvalue()

    def check_payload(self, sample):
        json.dumps(sample, cls=NpEncoder, allow_nan=False)              # 서버가 받는 꼴
        for key, value in sample['baseline'].items():
            if key in ('heart_rate', 'comparison'):
                self.assertGreater(len(value), 1000, key)                 # 그림(base64 PNG)이 있다
            elif key != 'psd':
                self.assertTrue(np.isfinite(value), key)

    def test_a_session_with_one_marker(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                sample, trigger, log = self.extract([0], legacy)
                self.assertEqual(trigger, [0])
                self.check_payload(sample)
                self.assertEqual([k for k, v in sample.items() if isinstance(v, dict) and v], ['baseline'])
                self.assertGreater(len(sample['nni']), 400)
                self.assertNotIn('[Rest]', log)                           # 비교할 것이 없다는 것은 오류가 아니다

    def test_a_last_phase_too_short_to_compare_with(self):
        # 두 번째 마커가 녹화 끝 10초 전: Baseline 의 비교 대상('Rest')이 열 박동 남짓이다.
        # (5초보다 짧은 마지막 phase 는 이 수정 전후 모두 예외다 - 그 phase 자체를 검출기가 다루지 못한다.)
        last = len(self.sig) - 10 * FS
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                sample, trigger, log = self.extract([0, last], legacy)
                self.check_payload(sample)
                self.assertTrue(sample['stimulation1'])


class NpEncoder(json.JSONEncoder):
    """main.py 의 NpEncoder 와 같은 일(numpy 값 -> 파이썬 값)."""

    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


if __name__ == '__main__':
    unittest.main()
