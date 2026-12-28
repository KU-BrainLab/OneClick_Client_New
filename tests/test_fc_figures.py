# -*- coding: utf-8 -*-
"""FC 그림 두 가지가 값을 제대로 보여 주는지 — 측정 파일·네트워크 없이.

전두-변연 그림(fronto_limbic.py): 선마다 그 선이 잇는 두 전극의 PLV 가 그려지는지.
phase 차이 그림(brain_connectivity_diff.py): 감소도 증가만큼 보이는지, 같은 색이 어느 그림에서나
같은 변화량인지.

    python -m unittest tests.test_fc_figures -v
"""
import base64
import os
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
from scipy.signal import hilbert

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.eeg.eeg_analysis import brain_connectivity_diff as D    # noqa: E402
from utils.eeg.eeg_analysis import fronto_limbic as F              # noqa: E402

CHS = ['Fp1', 'F7', 'F3', 'T3', 'C3', 'Cz', 'P3', 'Fp2', 'F4', 'F8', 'C4', 'T4', 'P4']   # main_analysis 의 순서


class InTempDir(unittest.TestCase):
    """그림은 실행 폴더의 image/ 에 저장된다. 저장소의 image/ 를 건드리지 않게 임시 폴더에서 돌린다."""

    def setUp(self):
        self.addCleanup(mne.set_log_level, mne.set_log_level('ERROR', return_old_level=True))
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(folder)
        for name in ('fronto_limbic', 'connectivity_diff', 'connectivity_diff2'):
            os.makedirs(os.path.join('image', name))
        layout = matplotlib.rc_context({'figure.constrained_layout.use': True})    # analysis.py 가 켜 두는 설정
        layout.__enter__()
        self.addCleanup(layout.__exit__, None, None, None)


class FrontoLimbicTests(InTempDir):
    LIMBIC = ['F3', 'F4', 'F7', 'F8', 'Fp1', 'Fp2', 'T3', 'T4']

    def setUp(self):
        super().setUp()
        # 공통 신호가 섞인 정도가 채널마다 달라서 쌍마다 PLV 가 다르다. 전극이 바뀌면 값도 바뀐다.
        rng = np.random.default_rng(0)
        x = rng.standard_normal((13, 6000)) + np.linspace(0.2, 2, 13)[:, None] * rng.standard_normal(6000)
        self.signal = dict(zip(CHS, x * 1e-6))

    def raw(self, chs=CHS):
        return mne.io.RawArray(np.array([self.signal[ch] for ch in chs]), mne.create_info(list(chs), 100, 'eeg'))

    def drawn(self, raw, band='alpha'):
        """({두 전극: 선의 값}, {전극: 그려진 위치})"""
        with mock.patch.object(F.nx, 'draw', wraps=F.nx.draw) as draw:
            result = F.get_fronto_limbic_analysis(raw, 'uid')
        call = draw.call_args_list[list(result).index(band)]
        graph, pos = call.args
        return dict(zip(map(frozenset, graph.edges), call.kwargs['edge_color'])), pos

    def test_each_line_is_the_plv_of_the_two_electrodes_it_connects(self):
        lines, _ = self.drawn(self.raw())
        filtered = self.raw().crop(tmin=30).filter(8, 12)                 # 처음 30초는 계산에서 빠진다
        phase = {ch: np.angle(hilbert(filtered.get_data(picks=[ch])[0])) for ch in self.LIMBIC}
        self.assertEqual(len(lines), 28)                                  # 전극 8개의 모든 쌍
        for pair, value in lines.items():
            a, b = pair
            self.assertAlmostEqual(value, abs(np.exp(1j * (phase[a] - phase[b])).mean()), places=9, msg=sorted(pair))

    def test_channel_order_does_not_matter(self):
        lines, _ = self.drawn(self.raw())
        shuffled, _ = self.drawn(self.raw(sorted(CHS)))
        for pair, value in lines.items():
            self.assertAlmostEqual(shuffled[pair], value, places=9, msg=sorted(pair))

    def test_electrodes_are_drawn_where_they_sit(self):
        # 그림에는 전극 이름이 없어 위치로만 읽는다
        _, pos = self.drawn(self.raw())
        for left, right in (('Fp1', 'Fp2'), ('F3', 'F4'), ('F7', 'F8'), ('T3', 'T4')):
            self.assertLess(pos[left][0], 0)
            self.assertGreater(pos[right][0], 0)
        self.assertGreater(pos['Fp1'][1], pos['F3'][1])                   # 앞쪽이 위
        self.assertGreater(pos['F3'][1], pos['T3'][1])


class DifferenceFigureTests(InTempDir):
    def figures(self, *phases, method='wpli', band='alpha'):
        """phase 마다 {쌍: FC} 를 주면(나머지 쌍은 0.5) 이웃한 phase 의 차이 그림들을 BGR 배열로 돌려준다."""
        matrices = []
        for fc in phases:
            m = np.zeros((13, 13))
            m[np.tril_indices(13, -1)] = 0.5                              # 실제 행렬처럼 대각선 아래만 채운다
            for name, value in fc.items():
                a, b = (CHS.index(ch) for ch in name.split('_'))
                m[max(a, b), min(a, b)] = value
            matrices.append(m)

        def fake(data, **kwargs):                                         # 데이터 값이 곧 phase 번호
            m = matrices[int(data.get_data()[0, 0, 0])]
            return mock.Mock(get_data=lambda output: m[:, :, None])

        x = np.repeat(np.arange(len(phases)), 2)[:, None, None] * np.ones((1, 13, 100))
        epochs = mne.EpochsArray(x, mne.create_info(CHS, 100, 'eeg'))
        with mock.patch.object(D, 'spectral_connectivity_epochs', fake):
            self.files = D.get_diff_brain_connectivity(epochs, 'uid', method, list(range(len(phases) + 1)))
        return [cv2.imdecode(np.frombuffer(base64.b64decode(self.files['diff%d' % (i + 1)][band]), np.uint8),
                             cv2.IMREAD_COLOR) for i in range(len(phases) - 1)]

    @staticmethod
    def redness(image, inside_ring=True):
        """픽셀마다 빨강 - 파랑. 양수면 붉고 음수면 푸르다. 전극 띠 안쪽(선만 있는 곳)만 본다."""
        value = image[..., 2].astype(int) - image[..., 0]
        y, x = np.ogrid[:image.shape[0], :image.shape[1]]
        return value[(x - 185) ** 2 + (y - 185) ** 2 < 130 ** 2] if inside_ring else value

    def test_a_decrease_is_as_visible_as_the_same_increase(self):
        fell, rose = map(self.redness, self.figures({}, {'Fp1_C3': 0.2}, {}))
        self.assertGreater((fell < -60).sum(), 100)                       # 감소: 파란 선
        self.assertEqual((fell > 60).sum(), 0)
        self.assertGreater((rose > 60).sum(), 100)                        # 같은 크기의 증가: 빨간 선
        self.assertEqual((rose < -60).sum(), 0)
        self.assertAlmostEqual((fell < -60).sum(), (rose > 60).sum(), delta=0.2 * (rose > 60).sum())

    def test_a_line_has_the_colour_the_key_gives_its_change(self):
        # 그림마다 색을 다시 맞추면(자동 범위) 작은 변화도 진하게 나오고, JPEG 저장에서 색이 바래면 옅어진다
        changes = (-0.3, 0.3, -0.15, 0.15, -0.05, 0.05)
        images = self.figures({}, {'Fp1_C3': 0.2}, {}, {'Fp1_C3': 0.35}, {}, {'Fp1_C3': 0.45}, {})
        for change, image in zip(changes, images):
            sign = np.sign(change)
            line = sign * np.median(np.sort(sign * self.redness(image))[-200:])     # 색이 가장 진한 픽셀 200개
            red, _, blue, _ = D.DIFF_COLORS(0.5 + change / (2 * D.DIFF_LIMIT))
            self.assertAlmostEqual(line, 255 * (red - blue), delta=10, msg=change)

    def test_without_a_change_only_the_key_is_coloured(self):
        image, = self.figures({}, {})
        image[320:365, 5:110] = 255                                       # 색 범례 자리
        self.assertLess(np.abs(self.redness(image, inside_ring=False)).max(), 15)

    def test_the_key_and_the_size(self):
        for method in ('wpli', 'plv'):
            image, = self.figures({}, {}, method=method)
            self.assertEqual(image.shape, (370, 370, 3))                  # 예전 그림과 같은 크기
            bar = self.redness(image, inside_ring=False)[320:365, 5:110]  # 색 범례: 왼쪽이 파랑, 오른쪽이 빨강
            self.assertGreater((bar[:, :49] < -60).sum(), 50)
            self.assertGreater((bar[:, 49:] > 60).sum(), 50)
        self.assertEqual(self.files['diff2'], dict.fromkeys(self.files['diff1'], ''))    # 쌍이 없는 슬롯


if __name__ == '__main__':
    unittest.main()
