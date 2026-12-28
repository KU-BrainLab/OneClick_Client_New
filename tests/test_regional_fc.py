# -*- coding: utf-8 -*-
"""영역별 FC 변화(utils/eeg/eeg_analysis/regional_fc.py) 단위 테스트 — 측정 파일·네트워크 없이.

프론트 명세(Regional functional connectivity)의 검수 항목 중 클라이언트 몫을 본다: 채널 쌍의
개수와 구성, 평균 먼저 내는 계산, 비거나 0 인 Baseline, 빈 phase, 위아래 그래프의 phase 정렬.
그리고 main.py 와 gui.py 가 같은 eeg payload 를 보내는지.

    python -m unittest tests.test_regional_fc -v
"""
import base64
import contextlib
import io
import json
import os
import queue
import runpy
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import matplotlib
matplotlib.use('Agg')
import mne
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.eeg.eeg_analysis import regional_fc as R                                # noqa: E402
from utils.eeg.eeg_analysis.brain_connectivity import get_brain_connectivity       # noqa: E402

CHS = ['Fp1', 'F7', 'F3', 'T3', 'C3', 'Cz', 'P3', 'Fp2', 'F4', 'F8', 'C4', 'T4', 'P4']
PHASES = ['baseline', 'stimulation1', 'recovery1']


def matrix(value, **pairs):
    """실제 FC 행렬처럼 대각선 아래만 채운다. pairs 는 Fp1_F3=0.2 처럼 쌍 하나를 바꾼다."""
    m = np.zeros((13, 13))
    m[np.tril_indices(13, -1)] = value
    for name, v in pairs.items():
        a, b = (CHS.index(ch) for ch in name.split('_'))
        m[max(a, b), min(a, b)] = v
    return m


def names(pairs, chs=CHS):
    return [frozenset((chs[r], chs[c])) for r, c in pairs]


def change(fc, region='frontal', scope='within', band='alpha', phases=PHASES):
    return R.regional_change(fc, CHS, phases, region, scope, band)


def percents(series):
    return [p['change_percent'] for p in series['points']]


class PairTests(unittest.TestCase):
    def test_pair_counts(self):
        for region, within, everything in (('frontal', 15, 51), ('parietal', 1, 21), ('temporal', 1, 21)):
            self.assertEqual(len(R.region_pairs(CHS, region, 'within')), within, region)
            self.assertEqual(len(R.region_pairs(CHS, region, 'all')), everything, region)

    def test_frontal_membership(self):
        within, everything = (names(R.region_pairs(CHS, 'frontal', s)) for s in ('within', 'all'))
        self.assertEqual((within.count({'Fp1', 'F3'}), everything.count({'Fp1', 'F3'})), (1, 1))
        for pair in ({'Fp1', 'C3'}, {'F4', 'C4'}):
            self.assertEqual((within.count(pair), everything.count(pair)), (0, 1), pair)
        for pair in ({'Fp1', 'Cz'}, {'P3', 'T3'}, {'C3', 'C4'}):
            self.assertEqual((within.count(pair), everything.count(pair)), (0, 0), pair)

    def test_pairs_follow_names_not_positions(self):
        shuffled = CHS[::-1]
        for region in R.REGIONS:
            for scope in R.SCOPES:
                self.assertEqual(set(names(R.region_pairs(shuffled, region, scope), shuffled)),
                                 set(names(R.region_pairs(CHS, region, scope))))


class ChangeTests(unittest.TestCase):
    def test_reads_the_filled_triangle(self):
        # 뒤집어 읽으면(위 삼각형) 0 이 나온다.
        fc = {p: {'alpha': matrix(0.9, P3_P4=0.37)} for p in PHASES}
        self.assertAlmostEqual(change(fc, 'parietal')['baseline_mean_fc'], 0.37)

    def test_spec_example(self):
        alpha, beta = (.40, .50, .36), (.20, .18, .24)
        fc = {p: {'alpha': matrix(a), 'beta': matrix(b)} for p, a, b in zip(PHASES, alpha, beta)}
        np.testing.assert_allclose(percents(change(fc)), [0, 25, -10], atol=1e-9)
        np.testing.assert_allclose(percents(change(fc, band='beta')), [0, -10, 20], atol=1e-9)
        self.assertEqual(change(fc)['pair_count'], 15)

    def test_averages_fc_before_percentage(self):
        # 5쌍 0.20->0.40, 10쌍 0.50->0.55: 평균 0.40->0.50 이므로 +25%. 쌍별 변화율의 평균은 +40%.
        five = ['Fp1_F7', 'Fp1_F3', 'Fp1_Fp2', 'Fp1_F4', 'Fp1_F8']
        fc = {'baseline': {'alpha': matrix(.50, **dict.fromkeys(five, .20))},
              'stimulation1': {'alpha': matrix(.55, **dict.fromkeys(five, .40))}}
        np.testing.assert_allclose(percents(change(fc, phases=PHASES[:2])), [0, 25], atol=1e-9)

    def test_zero_baseline_blocks_only_that_band(self):
        fc = {p: {'alpha': matrix(a), 'beta': matrix(b)}
              for p, a, b in zip(PHASES, (0, .2, .3), (.30, .33, .27))}
        self.assertEqual(change(fc)['unavailable_reason'], 'Baseline mean FC is zero')
        self.assertEqual(percents(change(fc)), [None] * 3)
        self.assertIsNone(change(fc, band='beta')['unavailable_reason'])
        np.testing.assert_allclose(percents(change(fc, band='beta')), [0, 10, -10], atol=1e-9)

    def test_one_missing_pair_leaves_a_gap_and_is_named(self):
        fc = {p: {'alpha': matrix(v)} for p, v in zip(PHASES, (.4, .5, .5))}
        fc['stimulation1']['alpha'] = matrix(.5, F3_F8=np.nan)
        series = change(fc)
        self.assertEqual(series['points'][1]['missing_pairs'], ['F3-F8'])
        self.assertIsNone(series['points'][1]['mean_fc'])       # 남은 14쌍으로 평균하지 않는다
        self.assertEqual([p is None for p in percents(series)], [False, True, False])
        self.assertAlmostEqual(percents(series)[2], 25)

    def test_phase_without_epochs(self):
        # 실측에 있다: 첫 마커가 1분 안에 두 번 찍히면 Baseline 이 0분이 된다.
        fc = {'baseline': {}, 'stimulation1': {'alpha': matrix(.4)}}
        series = change(fc, phases=PHASES[:2])
        self.assertEqual(series['unavailable_reason'], 'No Baseline FC data')
        self.assertEqual(len(series['points'][0]['missing_pairs']), 15)
        fc = {'baseline': {'alpha': matrix(.4)}, 'stimulation1': {}}
        self.assertEqual(percents(change(fc, phases=PHASES[:2])), [0, None])


class InTempDir(unittest.TestCase):
    """그림은 작업 폴더 기준 image/ 에 저장된다. 저장소의 image/ 를 건드리지 않게 옮겨서 돈다."""
    @classmethod
    def setUpClass(cls):
        cls.old_cwd, cls.tmp = os.getcwd(), tempfile.mkdtemp(prefix='oneclick_test_')
        os.chdir(cls.tmp)

    @classmethod
    def tearDownClass(cls):
        os.chdir(cls.old_cwd)
        shutil.rmtree(cls.tmp, ignore_errors=True)


class OutputTests(InTempDir):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        fc = {'baseline': {'alpha': matrix(.40), 'beta': matrix(.20)},
              'stimulation1': {'alpha': matrix(.50), 'beta': matrix(.25)},
              'recovery1': {},                                        # 빈 phase
              'stimulation2': {'alpha': matrix(.36), 'beta': matrix(.24)}}
        with contextlib.redirect_stdout(io.StringIO()):
            cls.result = R.get_regional_fc({'plv': fc, 'wpli': fc}, CHS, 'uid', [0, 10, 25, 25, 40])

    def test_every_selection_has_an_image_saved_like_the_other_features(self):
        charts = ['_'.join((r, m, s, b)) for r in ('frontal', 'parietal', 'temporal')
                  for m in ('plv', 'wpli') for s in ('within', 'all') for b in ('alpha', 'beta')]
        brains = ['brain_frontal', 'brain_parietal', 'brain_temporal']
        images = self.result['images']
        self.assertEqual(sorted(images), sorted(charts + brains))
        self.assertEqual(sorted(self.result['data']), sorted(charts))
        self.assertEqual(sorted(os.listdir('image/regional_fc')), sorted('uid_%s.jpg' % k for k in images))
        for key, encoded in images.items():
            with open('image/regional_fc/uid_%s.jpg' % key, 'rb') as f:
                self.assertEqual(base64.b64decode(encoded), f.read(), key)
            self.assertTrue(base64.b64decode(encoded).startswith(b'\xff\xd8'), key)      # JPEG

    def test_payload_is_strict_json(self):
        # NaN 이 하나라도 섞이면 브라우저가 eeg 전체를 못 읽는다.
        json.dumps(self.result, allow_nan=False)

    def test_alpha_and_beta_share_phase_positions_and_scale(self):
        alpha, beta = (self.result['data']['frontal_plv_within_' + b]['points'] for b in ('alpha', 'beta'))
        xs = [p['x'] for p in alpha]
        self.assertEqual(xs, [p['x'] for p in beta])
        np.testing.assert_allclose(np.diff(xs), np.diff(xs)[0])       # 10분·15분·0분이어도 같은 간격
        self.assertAlmostEqual(alpha[1]['change_percent'], beta[1]['change_percent'])
        self.assertAlmostEqual(alpha[1]['y'], beta[1]['y'])           # 같은 % 는 같은 높이
        self.assertEqual((alpha[2]['y'], alpha[2]['change_percent']), (None, None))

    def test_point_positions_land_on_the_drawn_markers(self):
        # 프론트는 이 위치에 툴팁을 띄운다. 저장된 JPEG 의 그 자리가 실제로 선 색이어야 한다.
        line = np.array([int(R.LINE[i:i + 2], 16) for i in (1, 3, 5)])
        for key, series in self.result['data'].items():
            jpeg = np.frombuffer(base64.b64decode(self.result['images'][key]), np.uint8)
            rgb = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)[..., ::-1].astype(int)
            for point in series['points']:
                if point['y'] is not None:
                    row, col = int(point['y'] * rgb.shape[0]), int(point['x'] * rgb.shape[1])
                    self.assertLess(np.abs(rgb[row, col] - line).max(), 40, (key, point['phase']))

    def test_click_areas_match_the_picture(self):
        spots = {'frontal': (.25, .30), 'parietal': (.65, .22), 'temporal': (.50, .55), None: (.70, .78)}
        for expected, spot in spots.items():
            hit = [r for r, area in self.result['areas'].items()
                   if cv2.pointPolygonTest(np.float32(area), spot, False) > 0]
            self.assertEqual(hit, [expected] if expected else [], spot)


class ConnectivityMatrixTests(InTempDir):
    def test_returns_the_matrices_it_draws(self):
        os.makedirs('image/connectivity2')
        rng = np.random.default_rng(0)
        x = rng.standard_normal((4, 13, 3000)) + rng.standard_normal((4, 1, 3000))
        epochs = mne.EpochsArray(x * 1e-6, mne.create_info(CHS, 100, 'eeg'), verbose=False)
        with contextlib.redirect_stdout(io.StringIO()):
            files, conmats = get_brain_connectivity(epochs, 'uid', 'plv', [0, 1, 1, 2])
        self.assertEqual(list(files), PHASES)                         # 그림 쪽 계약은 그대로
        self.assertEqual(conmats['stimulation1'], {})                 # 0분 phase
        for phase in ('baseline', 'recovery1'):
            self.assertTrue(files[phase]['alpha'])
            alpha = conmats[phase]['alpha']
            self.assertTrue((alpha[np.tril_indices(13, -1)] > 0).all())
            self.assertTrue((alpha[np.triu_indices(13)] == 0).all())  # region_pairs 가 기대하는 모양


class PayloadTests(InTempDir):
    RESULTS = {
        'psd_result': {}, 'sleep_stage': {}, 'frontal_limbic': {}, 'topography': {}, 'faa': {},
        'psd_spectrogram': {}, 'spindle_coupling': {}, 'regional_fc': {'images': {'brain_frontal': 'abc'}},
        'sleep_report': dict(dict.fromkeys(['tib', 'tst', 'twt', 'waso', 'sleep_latency', 'rem_latency',
                                            'sleep_eff'], 0), sleep_tst=[0] * 5, sleep_min=[0] * 5),
    }

    def sent_eeg(self, run):
        """run() 이 서버로 보내려던 eeg payload. requests.post 를 바꿔치기해 실제로는 보내지 않는다."""
        with mock.patch('requests.post') as post, \
                mock.patch('utils.ai_report.request_ai_report'), \
                mock.patch('utils.ecg.clean_up.CleanUpECG', return_value=mock.Mock(isValid=False)), \
                mock.patch('utils.eeg.analysis.main_analysis', return_value=self.RESULTS), \
                contextlib.redirect_stdout(io.StringIO()):
            run()
        post.assert_called_once()
        return json.loads(json.loads(post.call_args.kwargs['data'])['eeg'])

    def run_main(self):
        with mock.patch.object(sys, 'argv', ['main.py', '--FILE_NAME', 'x.csv', '--CROP_MODE', '']):
            runpy.run_path(os.path.join(ROOT, 'main.py'), run_name='__main__')

    def run_gui(self):
        import gui
        import main
        with mock.patch.object(main, 'eeg_analysis', return_value=self.RESULTS):
            gui.run_analysis(dict(FILE_NAME='x.csv', NAME='t', AGE=1, MEASUREMENT_DATE='', BIRTH='', SEX='male',
                                  DEBUG_MODE=False, CROP_MODE=False), queue.Queue())

    def test_main_and_gui_send_the_same_eeg_keys(self):
        os.makedirs('data')
        with open('data/x.csv', 'w') as f:
            f.write('0\n')
        from_main, from_gui = self.sent_eeg(self.run_main), self.sent_eeg(self.run_gui)
        self.assertEqual(sorted(from_main), sorted(from_gui))
        self.assertEqual(from_main['regional_fc'], self.RESULTS['regional_fc'])


if __name__ == '__main__':
    unittest.main()
