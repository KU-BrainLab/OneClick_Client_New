# -*- coding: utf-8 -*-
"""박동 처리(utils/ecg/beats.py) 단위 테스트 - 측정 파일 없이, 만든 박동 열로.

지키려는 것:
  1) R-peak 을 표본 사이까지 다듬어 8 ms 격자가 만드는 RMSSD 부풀림을 없앤다.
  2) 고칠 수 없는 것은 지어내지 않는다: 실제로 긴 간격을 둘로 쪼개지 않는다.
  3) RMSSD·pNN50 은 실제로 검출된, 정말 이웃한 박동의 연속 차만 쓴다(제외한 간격을 건너뛰지 않는다).
  4) 고친 것이 몰려 있는 구간(잡음)은 통째로 제외한다.
  5) RMSSD 시간 경과에서 큰 연속 차 하나가 계단을 만들지 않는다. 빈 값이 없다. 화면에 보내는 곡선(rmssd_curve)은
     녹화 처음부터 끝까지 [시각, 값] 이고, 5분 창이 다 들어가는 가운데는 이전 자리·같은 창(sliding_rmssd)이라
     자료가 있는 창은 값도 그대로, 양 끝 2.5분은 녹화 안에 든 부분만 쓴 실제 값이다.
  6) 값의 정의는 pyhrv 와 같다. 깨끗한 박동 열은 건드리지 않는다.
  7) 이전 계산에 없던 예외를 내지 않는다(HRV 가 예외로 빠지면 main.py 에서 EEG 의 phase 구분까지 잃는다).
     비교 그림(radar)은 표와 같은 값을 쓴다. ONECLICK_HRV_LEGACY=1 이면 이전 계산 그대로다.

    python -m unittest tests.test_hrv_beats -v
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

from utils.ecg import beats as B    # noqa: E402

FS = 125


def beat_times(n=900, mean_ms=850.0, rsa_ms=35.0, noise_ms=8.0, seed=0, start_ms=1000.0):
    """호흡성 변동이 있는 깨끗한 박동 시각(ms). 간격 = 평균 + 호흡(0.25 Hz) + 느린 흐름 + 박동마다의 흩어짐."""
    rng = np.random.default_rng(seed)
    t = [start_ms]
    drift = 0.0
    for _ in range(n - 1):
        drift = 0.98 * drift + rng.normal(0, 3.0)
        rr = mean_ms + rsa_ms * np.sin(2 * np.pi * 0.25 * t[-1] / 1000.0) + drift + rng.normal(0, noise_ms)
        t.append(t[-1] + max(rr, 400.0))
    return np.asarray(t)


def to_samples(t_ms):
    return np.asarray(t_ms) * FS / 1000.0


def rmssd_of(t_ms):
    return float(np.sqrt(np.mean(np.diff(np.diff(t_ms)) ** 2)))


def ecg_from(t_ms, n_samples, width_ms=25.0):
    """R 파를 좁은 종 모양으로 그린 신호(125 Hz). 꼭짓점은 표본 사이 아무 데나 온다."""
    x = np.arange(n_samples) / FS * 1000.0
    sig = np.zeros(n_samples)
    for t in t_ms:
        a, b = int((t - 150) * FS / 1000), int((t + 150) * FS / 1000) + 1
        a, b = max(a, 0), min(b, n_samples)
        sig[a:b] += np.exp(-0.5 * ((x[a:b] - t) / width_ms) ** 2)
    return sig


class RefineTest(unittest.TestCase):

    def test_peaks_are_placed_between_samples(self):
        t = beat_times(n=400, seed=1)
        sig = ecg_from(t, int(t[-1] * FS / 1000) + 200)
        picked = np.array([int(round(v)) for v in to_samples(t)])
        picked = np.array([p - 1 + int(np.argmax(sig[p - 1:p + 2])) for p in picked])      # 검출기가 고른 표본(극대)
        on_grid = picked / FS * 1000.0
        refined = B.refine_rpeaks(sig, picked) / FS * 1000.0
        self.assertGreater(np.std(on_grid - t), 1.8)                 # 격자: 균등 +-4 ms 의 표준편차 2.3 ms
        self.assertLess(np.std(refined - t), 0.5)
        self.assertLess(np.max(np.abs(refined - on_grid)), 4.0 + 1e-9)      # 반 표본을 넘겨 옮기지 않는다

    def test_grid_inflation_of_rmssd_is_removed(self):
        t = beat_times(n=600, rsa_ms=8.0, noise_ms=4.0, seed=2)             # RMSSD 가 낮은 사람
        sig = ecg_from(t, int(t[-1] * FS / 1000) + 200)
        picked = np.array([int(round(v)) for v in to_samples(t)])
        picked = np.array([p - 1 + int(np.argmax(sig[p - 1:p + 2])) for p in picked])
        true = rmssd_of(t)
        on_grid = rmssd_of(picked / FS * 1000.0)
        refined = rmssd_of(B.refine_rpeaks(sig, picked) / FS * 1000.0)
        self.assertGreater(on_grid / true, 1.10)
        self.assertLess(abs(refined / true - 1), 0.02)

    def test_a_sample_that_is_not_a_maximum_is_left_alone(self):
        sig = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        self.assertTrue(np.array_equal(B.refine_rpeaks(sig, [3]), [3.0]))
        bend = np.array([0.0, 3.0, 5.0, 6.0, 6.5, 6.8, 6.9, 5.0])     # 오르는 중인 휜 비탈: 3번 표본은 꼭짓점이 아니다
        self.assertTrue(np.array_equal(B.refine_rpeaks(bend, [3]), [3.0]))
        self.assertNotEqual(B.refine_rpeaks(bend, [6])[0], 6.0)       # 6번은 꼭짓점: 다듬는다
        self.assertEqual(len(B.refine_rpeaks(sig, [])), 0)


class CorrectTest(unittest.TestCase):

    def setUp(self):
        self.t = beat_times(n=900, seed=3)

    def test_a_clean_series_is_not_touched(self):
        t_ms, valid, n_fixed, info = B.correct_beats(to_samples(self.t), FS)
        self.assertEqual(n_fixed, 0)
        self.assertTrue(np.allclose(t_ms, self.t))
        self.assertTrue(valid.all())
        self.assertTrue(info['diff_ok'].all())
        self.assertFalse(info['synthetic'].any())

    def test_a_missed_beat_is_inserted_but_never_used_for_differences(self):
        t = np.delete(self.t, 400)
        t_ms, valid, n_fixed, info = B.correct_beats(to_samples(t), FS)
        self.assertEqual((n_fixed, info['n_inserted']), (1, 1))
        self.assertEqual(len(t_ms), len(self.t))
        self.assertTrue(info['synthetic'][400])
        self.assertTrue(valid.all())
        self.assertEqual(int((~info['diff_ok']).sum()), 3)            # 끼워 넣은 박동이 낀 연속 차 셋
        d, ok = B.successive_differences(t_ms, valid, info['synthetic'])
        truth = np.diff(np.diff(self.t))
        self.assertTrue(np.allclose(d[ok], truth[ok]))                # 쓰는 것은 모두 실제 값이다

    def test_an_extra_peak_is_deleted(self):
        t = np.insert(self.t, 300, self.t[299] + 0.45 * (self.t[300] - self.t[299]))
        t_ms, valid, n_fixed, info = B.correct_beats(to_samples(t), FS)
        self.assertEqual((n_fixed, info['n_deleted']), (1, 1))
        self.assertTrue(np.allclose(t_ms, self.t))
        self.assertTrue(valid.all() and info['diff_ok'].all())

    def test_a_premature_beat_with_pause_is_set_aside(self):
        t = self.t.copy()
        t[500] -= 200.0                                               # 일찍 뛴 박동 + 보상성 휴지
        t_ms, valid, n_fixed, info = B.correct_beats(to_samples(t), FS)
        self.assertEqual(info['n_moved'], 1)
        self.assertTrue(info['synthetic'][500])
        self.assertFalse(info['diff_ok'][498:501].any())
        d, ok = B.successive_differences(t_ms, valid, info['synthetic'])
        self.assertLess(abs(np.sqrt(np.mean(d[ok] ** 2)) / rmssd_of(self.t) - 1), 0.01)

    def test_a_real_long_pause_is_not_split_into_invented_beats(self):
        # 긴 간격 하나(1350 ms; 앞뒤는 900 ms 남짓)를 675 + 675 로 쪼개면(이전 규칙: 250 ms 안이면 허용)
        # 없는 박동이 생기고 RMSSD 곡선에 11 ms 짜리 계단이 선다. 고친 값이 그 사람의 흩어짐 밖이면 제외만 한다.
        t = self.t.copy()
        t[450:] += 1350.0 - (t[450] - t[449])
        t_ms, valid, n_fixed, info = B.correct_beats(to_samples(t), FS)
        self.assertEqual(info['n_inserted'], 0)
        self.assertEqual(len(t_ms), len(t))
        self.assertFalse(valid[449])
        self.assertEqual(int((~valid).sum()), 1)

    def test_differences_are_not_taken_across_an_excluded_interval(self):
        t = self.t.copy()
        t[450:] += 600.0                                              # 고칠 수 없는 긴 간격 하나
        t[450:] += 120.0 * 0                                          # (뒤쪽 박동 열은 그대로)
        t_ms, valid, n_fixed, info = B.correct_beats(to_samples(t), FS)
        self.assertFalse(valid[449])
        d, ok = B.successive_differences(t_ms, valid, info['synthetic'])
        self.assertFalse(ok[448] or ok[449])                          # 제외된 간격이 낀 연속 차 둘
        across = np.diff(np.diff(t_ms)[valid])                        # 이전 방식: 유효 간격 목록의 이웃끼리
        self.assertEqual(len(across), len(d[ok]) + 1)
        self.assertTrue(np.allclose(d[ok], np.diff(np.diff(self.t))[ok]))

    def test_a_stretch_where_repairs_pile_up_is_excluded_whole(self):
        t = list(self.t)
        for k in (606, 603, 600):                                     # 열 박동 안에 놓친 박동 셋(잡음 구간)
            del t[k]
        t_ms, valid, n_fixed, info = B.correct_beats(to_samples(np.asarray(t)), FS)
        self.assertGreater(info['n_run_excluded'], 0)
        gone = np.where(~valid)[0]
        self.assertLessEqual(gone.min(), 599)
        self.assertGreaterEqual(gone.max(), 606)
        self.assertTrue(valid[:590].all() and valid[620:].all())
        one = list(self.t)
        del one[600]                                                  # 하나뿐이면 고치고 계속 쓴다
        self.assertEqual(B.correct_beats(to_samples(np.asarray(one)), FS)[3]['n_run_excluded'], 0)
        apart = np.delete(self.t, [300, 360, 420])                    # 셋이어도 60박동씩 떨어져 있으면 몰린 것이 아니다
        t_ms, valid, n_fixed, info = B.correct_beats(to_samples(apart), FS)
        self.assertEqual((info['n_inserted'], info['n_run_excluded']), (3, 0))
        self.assertTrue(valid.all())

    def test_repairs_next_to_each_other_are_counted_one_by_one(self):
        # 가운데에서 박동 넷을 하나 걸러 놓쳤다: 두 배짜리 간격 넷. 하나씩 끼워 넣으면 모두 그럴듯하지만
        # 넷이 이어 붙어 있으면 잡음 구간이다. (이어 붙은 것을 한 덩어리로 세면 통과시켜 버린다.)
        t = np.delete(self.t, [501, 503, 505, 507])
        t_ms, valid, n_fixed, info = B.correct_beats(to_samples(t), FS)
        self.assertEqual(info['n_inserted'], 4)
        self.assertGreater(info['n_run_excluded'], 0)
        rr = np.diff(t_ms)
        self.assertFalse(valid[(t_ms[:-1] >= self.t[500] - 1) & (t_ms[1:] <= self.t[508] + 1)].any())
        self.assertTrue(valid[:480].all() and valid[530:].all())
        self.assertLess(rr[valid].max(), 1.3 * np.median(rr))

    def test_missed_beats_in_a_row_do_not_pass_as_normal(self):
        # 잡음으로 시작하는 phase 에서 있던 일: 처음 열두 박동을 하나 걸러 놓쳐 두 배짜리 간격이 이어진다.
        # 국소 중앙값(11박동)도 두 배가 되어 그 간격들이 정상으로 남았고, SDNN 이 크게 부풀었다.
        # 두 배(정수배)에 가까운 간격은 잡음의 흔적이 없어도 박동을 놓친 것으로 본다.
        drop = np.arange(1, 25, 2)
        for where, name in ((drop, 'at the start'), (drop + 400, 'in the middle'), (len(self.t) - 1 - drop, 'at the end')):
            with self.subTest(where=name):
                t = np.delete(self.t, where)
                t_ms, valid, _, info = B.correct_beats(to_samples(t), FS)
                rr = np.diff(t_ms)
                self.assertLess(rr[valid].max(), 1.3 * np.median(rr), '두 배짜리 간격이 NN 목록에 남았다')
                self.assertGreater(valid.mean(), 0.93)                # 멀쩡한 나머지는 그대로 쓴다

    def test_a_slow_episode_in_a_clean_signal_is_kept(self):
        # 신호가 깨끗한데(잡음으로 지운 검출이 없다) 심박이 열두 박동 동안 1.7배 느려졌다가 돌아온다.
        # 실제로 있었던 일이다: 느린 구간의 안쪽은 그대로 쓰고, 들어가고 나오는 간격 둘만 뺀다.
        base = beat_times(n=600, rsa_ms=10.0, noise_ms=5.0, seed=61)

        def episode(factor):
            rr = np.diff(base)
            rr[300:312] *= factor
            return np.r_[base[0], base[0] + np.cumsum(rr)]

        t = episode(1.7)
        t_ms, valid, n_fixed, info = B.correct_beats(to_samples(t), FS)
        self.assertEqual((info['n_inserted'], info['n_run_excluded']), (0, 0))
        self.assertTrue(valid[301:311].all())
        self.assertLessEqual(int((~valid).sum()), 2)
        # 같은 길이라도 가까이(10초 안)에서 검출이 잡음으로 지워졌다면 박동을 놓친 것이다: 여기서는 느린 구간이
        # 시작되기 4초 전에 하나. 그 10초 안에 드는 처음 몇 간격이 빠진다.
        near = to_samples([t[295] + 400.0])
        t_ms, valid, n_fixed, info = B.correct_beats(to_samples(t), FS, removed=near)
        self.assertFalse(valid[300:304].any())
        # 잡음의 흔적이 있어도 1.4배는 놓친 박동이 아니다(깨끗한 실측 박동은 1.36배까지 있었다)
        slow = episode(1.4)
        t_ms, valid, n_fixed, info = B.correct_beats(to_samples(slow), FS, removed=to_samples([slow[295] + 400.0]))
        self.assertTrue(valid[301:311].all())

    def test_a_real_change_of_heart_rate_is_not_taken_for_missed_beats(self):
        # 심박이 세 박자 만에 40% 느려진다(간격 700 -> 980 ms): 그대로 이어지는 경우, 스무 박자 뒤 돌아오는 경우.
        # 놓친 박동이 아니다(놓치면 1.8배 이상이 된다).
        rng = np.random.default_rng(11)
        up, down = [770.0, 850.0, 930.0], [930.0, 850.0, 770.0]
        cases = {'stays slow': np.r_[np.full(300, 700.0), up, np.full(300, 980.0)],
                 'twenty beats': np.r_[np.full(300, 700.0), up, np.full(20, 980.0), down, np.full(300, 700.0)]}
        for name, rr in cases.items():
            with self.subTest(case=name):
                t = np.r_[1000.0, 1000.0 + np.cumsum(rr + rng.normal(0, 12, len(rr)))]
                t_ms, valid, n_fixed, info = B.correct_beats(to_samples(t), FS)
                self.assertEqual(n_fixed, 0)
                self.assertTrue(valid.all())
                self.assertTrue(info['diff_ok'].all())

    @staticmethod
    def breathing(amp_ms, beats_per_breath=9.0, n=400, mean_ms=1000.0, noise_ms=4.0, seed=51):
        """깊고 느린 호흡: 간격이 숨 한 번(beats_per_breath 박동)마다 +-amp_ms 만큼 오르내린다."""
        k = np.arange(n)
        return mean_ms + amp_ms * np.sin(2 * np.pi * k / beats_per_breath) + np.random.default_rng(seed).normal(0, noise_ms, n)

    def test_deep_slow_breathing_is_not_taken_for_artifacts(self):
        # 숨 한 번에 간격이 +-220 ms 오르내린다(분당 55~77회 사이를 오가는 심박; 느린 복식 호흡에서 실제로 있다).
        # 11박동 중앙값은 한가운데에 머물러 마루와 골의 박동이 250 ms 넘게 벗어난 것으로 보이지만, 앞뒤 간격과
        # 매끄럽게 이어지므로 아티팩트가 아니다. (벗어난 정도만 보면 이 리듬의 절반 넘게를 버린다.)
        for amp in (150.0, 220.0, 280.0):
            with self.subTest(amplitude=amp):
                rr = self.breathing(amp)
                t = np.r_[1000.0, 1000.0 + np.cumsum(rr)]
                t_ms, valid, n_fixed, info = B.correct_beats(to_samples(t), FS)
                self.assertEqual(n_fixed, 0)
                self.assertTrue(valid.all())
                d, ok = B.successive_differences(t_ms, valid, info['synthetic'])
                self.assertTrue(ok.all())
                self.assertLess(abs(np.sqrt(np.mean(d ** 2)) / rmssd_of(t) - 1), 1e-9)

    def test_artifacts_are_still_caught_during_deep_breathing(self):
        rr = self.breathing(220.0)
        t = np.r_[1000.0, 1000.0 + np.cumsum(rr)]
        missed = np.delete(t, 203)                                     # 놓친 박동(간격이 두 배)
        extra = np.insert(t, 150, t[149] + 0.35 * (t[150] - t[149]))   # 더 잡은 박동
        for name, series in (('missed', missed), ('extra', extra)):
            with self.subTest(case=name):
                t_ms, valid, n_fixed, info = B.correct_beats(to_samples(series), FS)
                d, ok = B.successive_differences(t_ms, valid, info['synthetic'])
                self.assertGreaterEqual(n_fixed + int((~valid).sum()), 1)
                self.assertEqual(info['n_run_excluded'], 0)
                self.assertGreater(ok.mean(), 0.97)                    # 그 박동 둘레만 뺀다
                self.assertLess(abs(np.sqrt(np.mean(d[ok] ** 2)) / rmssd_of(t) - 1), 0.03)

    def test_one_repair_does_not_set_off_its_neighbours(self):
        # 숨이 유난히 깊었던 한 번(마루에서 간격 1.46초)의 박동 하나가 60 ms 어긋나 있다. 그 간격은 둘로 쪼개져도
        # (틀린 수리다) 표시가 남아 연속 차에서 빠질 뿐인데, 그 옆의 멀쩡한 긴 간격들까지 '끼워 넣은 박동 옆이라
        # 매끄럽지 않다'고 보면 줄줄이 옮기고 끼워 넣다가 구간 전체를 버리게 된다. 이웃은 실제 박동의 간격으로 본다.
        # 호흡이 더 깊거나(250·280 ms), 그 한 번이 더 깊거나(520·600 ms), 숨이 더 빠르고 더 어긋나도 같다(쪼갠 조각이
        # 국소 중앙값을 끌어내려 그 쪼갬이 '정수배'로 보이게 되는 경우 - 고치는 동안에는 끼운 박동을 실제로 치지 않는다).
        cases = ((200.0, 460.0, 9.0, 60.0), (250.0, 460.0, 9.0, 60.0), (280.0, 460.0, 9.0, 60.0), (200.0, 520.0, 9.0, 60.0),
                 (200.0, 600.0, 9.0, 60.0), (200.0, 460.0, 8.0, 100.0), (250.0, 500.0, 9.0, 60.0))
        for base, deep, bpb, delta in cases:
            with self.subTest(base=base, deep=deep, bpb=bpb, delta=delta):
                rr = self.breathing(base, beats_per_breath=bpb, noise_ms=0.0)
                peak = 200 + int(np.argmax(rr[200:209]))
                rr[peak - 2:peak + 3] = 1000.0 + deep * np.sin(2 * np.pi * np.arange(peak - 2, peak + 3) / bpb)
                rr[peak] += delta
                rr[peak + 1] -= delta
                t = np.r_[1000.0, 1000.0 + np.cumsum(rr)]
                t_ms, valid, n_fixed, info = B.correct_beats(to_samples(t), FS)
                self.assertLessEqual(n_fixed, 1)
                self.assertEqual(info['n_moved'], 0)
                self.assertEqual(info['n_run_excluded'], 0)
                self.assertGreater(info['diff_ok'].mean(), 0.98)

    def test_an_odd_interval_next_to_a_filled_missed_beat_is_not_taken_as_smooth(self):
        # 실측 세션 하나, 첫 마커 뒤 21.2분: 작은(이소성으로 보이는) 박동을 검출이 놓쳐 1430 ms(700 + 730)가 된 간격 바로 뒤에,
        # 박동을 하나 더 놓쳐 1810 ms(905 + 905)인 간격이 있었다. 두 배짜리에는 박동을 제대로 끼웠는데, 이웃을 볼
        # 때 그 박동을 없는 셈 치니 1430 의 이웃이 910·1810(평균 1360)으로 보여 '매끄럽다'고 정상으로 남았고,
        # +520 ms 연속 차가 RMSSD 를 5분 동안 올렸다. 넓은 기준(91박동)으로도 두 배인 경우, 그 자리만 박동이 빨라
        # 넓은 기준으로는 1.77배(국소 중앙값으로는 두 배 - 실측 세션이 이랬다)인 경우, 국소 중앙값의 1.84배로 채운
        # 경우(흩어짐이 조금 커서 끼울 수 있다; 이전 규칙이면 셋 다 1430 이 정상으로 남는다).
        cases = (('넓은 기준으로도 두 배', 930.0, 15.0, 1810.0, 43),
                 ('넓은 기준으로는 1.77배', 1040.0, 15.0, 1810.0, 43),
                 ('1.84배로 채움', 930.0, 25.0, 1.84 * 930.0, 44))
        for label, base_ms, rsa_ms, long_ms, seed in cases:
            with self.subTest(label):
                t = beat_times(n=700, mean_ms=base_ms, rsa_ms=rsa_ms, noise_ms=5.0, seed=seed)
                rr = np.diff(t).copy()
                k = 350
                rr[k - 6:k + 8] *= 930.0 / base_ms                       # 그 자리는 930 ms 안팎(국소 중앙값)
                rr[k], rr[k + 1] = 1430.0, long_ms
                t2 = np.r_[t[0], t[0] + np.cumsum(rr)]
                t_ms, valid, _, info = B.correct_beats(to_samples(t2), FS)
                j = int(np.argmin(np.abs(t_ms - t2[k])))
                self.assertAlmostEqual(np.diff(t_ms)[j], 1430.0, delta=1.0)   # 전제: 그 간격은 고치지 못한 채 남았다
                self.assertTrue(info['synthetic'][j + 2])                     # 전제: 긴 간격에는 박동을 끼웠다
                self.assertFalse(valid[j])                                    # 1430 은 정상 간격이 아니다
                d = np.diff(np.diff(t_ms))[info['diff_ok']]
                self.assertLess(np.abs(d).max(), 300.0)                       # 큰 연속 차가 RMSSD 에 들어가지 않는다

    def test_an_extra_detection_in_deep_breathing_does_not_set_off_insertions(self):
        # 깊은 호흡(평균 800 ms, +-250 ms, 숨 한 번 7박동)에서 T 파를 한 번 더 잡아 간격 하나가 0.35 : 0.65 로 쪼개졌다.
        # 위의 '채운 박동은 실제로 친다' 규칙을 고치는 동안에도 쓰면, 쪼갠 조각이 국소 중앙값을 끌어내려 옆의 긴
        # 간격이 줄줄이 쪼개지고 구간이 통째로 빠졌다(끼움 3, 제외 10). 그 규칙은 마지막 판정에서만 쓴다.
        rng = np.random.default_rng([800, 250, 7, 30, 1, 7])
        phase = rng.uniform(0, 2 * np.pi)
        k = np.arange(400)
        rr = list(800.0 + 250.0 * np.sin(2 * np.pi * k / 7.0 + phase) + rng.normal(0, 3.0, 400))
        rr[132:133] = [0.35 * rr[132], 0.65 * rr[132]]
        t = np.r_[1000.0, 1000.0 + np.cumsum(rr)]
        t_ms, valid, n_fixed, info = B.correct_beats(to_samples(t), FS)
        self.assertLessEqual(info['n_inserted'], 1)
        self.assertEqual(info['n_run_excluded'], 0)

    def test_a_very_early_real_beat_is_not_merged_into_an_invented_interval(self):
        # 850 -> [350, 700] -> 850: 아주 이른 박동. 합치면 1050 ms(국소 중앙값 +200)짜리 없는 간격이 생기는데,
        # 예전 규칙(250 ms 안이면 합침)은 그것을 정상 간격으로 남겼다. 그 사람의 흩어짐 밖이면 지우지 않고 제외한다.
        rr = np.diff(self.t).copy()
        rr[400], rr[401] = 350.0, 700.0
        t = np.r_[self.t[0], self.t[0] + np.cumsum(rr)]
        t_ms, valid, n_fixed, info = B.correct_beats(to_samples(t), FS)
        self.assertEqual(info['n_deleted'], 0)
        self.assertEqual(len(t_ms), len(t))
        self.assertFalse(valid[400])
        self.assertLess(np.diff(t_ms)[valid].max(), 1000.0)

    def test_a_long_gap_is_not_filled_with_invented_beats(self):
        t = np.delete(self.t, np.arange(500, 505))                    # 박동 다섯을 놓쳤다: 여섯 배짜리 간격
        t_ms, valid, n_fixed, info = B.correct_beats(to_samples(t), FS)
        self.assertEqual(info['n_inserted'], 0)
        self.assertEqual(len(t_ms), len(t))
        self.assertFalse(valid[499])
        self.assertEqual(int((~valid).sum()), 1)
        t = np.delete(self.t, [500, 501])                             # 둘까지는 끼워 넣는다(표시는 남는다)
        t_ms, valid, n_fixed, info = B.correct_beats(to_samples(t), FS)
        self.assertEqual(info['n_inserted'], 2)
        self.assertTrue(info['synthetic'][500:502].all())

    def test_an_interval_that_cannot_be_repaired_does_not_block_the_others(self):
        t = np.delete(self.t, np.arange(500, 505))                    # 고칠 수 없는 긴 빈틈(가장 심한 것)
        t = np.delete(t, 200)                                         # 그리고 놓친 박동 하나
        t_ms, valid, n_fixed, info = B.correct_beats(to_samples(t), FS)
        self.assertEqual(info['n_inserted'], 1)
        self.assertEqual(int((~valid).sum()), 1)

    def test_a_badly_misplaced_beat_is_set_aside(self):
        t = self.t.copy()
        t[400] += 300.0                                               # 300 ms 어긋난 박동: 긴 간격 + 짧은 간격
        t_ms, valid, n_fixed, info = B.correct_beats(to_samples(t), FS)
        self.assertEqual(info['n_moved'], 1)
        self.assertTrue(info['synthetic'][400])
        self.assertFalse(info['diff_ok'][398:401].any())
        d, ok = B.successive_differences(t_ms, valid, info['synthetic'])
        self.assertLess(abs(np.sqrt(np.mean(d[ok] ** 2)) / rmssd_of(self.t) - 1), 0.01)

    def test_what_counts_as_an_early_beat_depends_on_the_person(self):
        # 70 ms 일찍 뛴 박동(뒤 간격은 그만큼 길다). 박동 간 흩어짐이 5 ms 남짓인 사람에게는 정상 박동이 아니고
        # (폭은 60 ms 까지 좁힌다), 흩어짐이 25 ms 인 사람에게는 흔한 변동이다(폭 = 흩어짐의 4배).
        for kw, set_aside in ((dict(rsa_ms=8.0, noise_ms=4.0), True), (dict(rsa_ms=35.0, noise_ms=8.0), False)):
            hits = 0
            for seed in range(10):
                t = beat_times(n=600, seed=2000 + seed, **kw)
                t[300] -= 70.0
                hits += int(B.correct_beats(to_samples(t), FS)[3]['synthetic'][300])
            self.assertTrue(hits >= 7 if set_aside else hits == 0, (kw, hits))

    def test_what_counts_as_piling_up(self):
        def excluded(missing):
            return B.correct_beats(to_samples(np.delete(self.t, missing)), FS)[3]['n_run_excluded']

        self.assertEqual(excluded([300, 306]), 0)                     # 둘은 몰린 것이 아니다
        self.assertGreater(excluded([300, 306, 312]), 0)              # 간격 15개 안에 셋
        self.assertEqual(excluded([300, 310, 320]), 0)                # 셋이지만 간격 15개를 넘겨 퍼져 있다
        t_ms, valid, _, info = B.correct_beats(to_samples(np.delete(self.t, [300, 306, 312])), FS)
        gone = np.where(~valid)[0]                                    # 첫 사건 앞 간격부터 마지막 사건 뒤 간격까지
        self.assertEqual((int(gone.min()), int(gone.max()), len(gone)), (298, 313, 16))
        rr = np.diff(self.t).copy()                                   # 고치지 못해 제외한 간격도 사건으로 센다
        rr[[300, 305, 310]] += 400.0
        t_ms, valid, _, info = B.correct_beats(to_samples(np.r_[self.t[0], self.t[0] + np.cumsum(rr)]), FS)
        self.assertEqual((info['n_inserted'], info['n_moved']), (0, 0))
        self.assertFalse(valid[299:312].any())

    def test_intervals_outside_300_to_2000_ms_are_never_normal(self):
        slow = 1000.0 + np.cumsum(2100.0 + np.random.default_rng(3).normal(0, 10, 60))
        self.assertFalse(B.correct_beats(to_samples(slow), FS)[1].any())
        few = np.array([1000.0, 1850.0, 2700.0, 5200.0, 6050.0, 6900.0])       # 박동 여섯: 보정은 하지 않는 길이
        self.assertEqual(B.correct_beats(to_samples(few), FS)[1].tolist(), [True, True, False, True, True])

    def test_a_short_clean_series_with_large_variability_is_left_alone(self):
        # 2~3분짜리 phase 에서 있던 일: 양 끝에서 '그 사람의 흩어짐'이 0 으로 잡혀(끝 값을 되풀이해 채웠다)
        # 허용 폭이 60 ms 로 좁아지고, 멀쩡한 박동이 옮겨졌다.
        touched = 0
        for n in (50, 90, 150):
            for seed in range(20):
                t = beat_times(n=n, rsa_ms=110.0, noise_ms=45.0, seed=1000 + seed)
                t_ms, valid, n_fixed, info = B.correct_beats(to_samples(t), FS)
                touched += n_fixed + int((~valid).sum())
        self.assertLessEqual(touched, 12)                             # 박동 5,800개 가운데(끝 처리가 틀리면 수십 개다)

    def test_short_series(self):
        t_ms, valid, n_fixed, info = B.correct_beats(to_samples(self.t[:6]), FS)
        self.assertEqual((len(t_ms), len(valid), len(info['diff_ok']), n_fixed), (6, 5, 4, 0))


class StatsTest(unittest.TestCase):

    def test_definitions_match_pyhrv(self):
        import pyhrv.time_domain as td
        nni = np.diff(beat_times(n=500, seed=5))
        got = B.difference_stats(np.diff(nni))
        self.assertAlmostEqual(got['rmssd'], float(td.rmssd(nni=nni)['rmssd']), places=9)
        self.assertAlmostEqual(got['sdsd'], float(td.sdsd(nni=nni)['sdsd']), places=9)
        self.assertEqual(got['nn50'], int(td.nn50(nni=nni)['nn50']))
        self.assertAlmostEqual(got['pnn50'], float(td.nn50(nni=nni)['pnn50']), places=9)

    def test_too_few_differences(self):
        with self.assertRaises(ValueError):
            B.difference_stats([12.0])


class CurveTest(unittest.TestCase):

    def curve(self, t, **kw):
        t_ms, valid, _, info = B.correct_beats(to_samples(t), FS)
        n = int(t[-1] * FS / 1000) + FS
        return np.asarray(B.sliding_rmssd(t_ms, valid, info['diff_ok'], n, FS)), n

    def test_same_grid_as_before_and_no_empty_points(self):
        t = beat_times(n=1500, seed=6)
        out, n = self.curve(t)
        self.assertEqual(len(out), (n - 300 * FS) // (10 * FS) + 1)
        self.assertTrue(np.isfinite(out).all())
        self.assertLess(abs(np.median(out) / rmssd_of(t) - 1), 0.1)

    def test_one_large_difference_does_not_make_a_step(self):
        t = beat_times(n=1500, rsa_ms=15.0, noise_ms=5.0, seed=7)
        rr = np.diff(t)
        rr[750:] += 200.0                                             # 심박이 한 박자 만에 느려졌다: 큰 연속 차 하나(+200 ms)
        t = np.r_[t[0], t[0] + np.cumsum(rr)]
        tapered, n = self.curve(t)
        with mock.patch.object(B, 'TAPER_S', 1e-6):                   # 네모난 창
            boxcar, _ = self.curve(t)
        jump_box, jump_tap = np.abs(np.diff(boxcar)).max(), np.abs(np.diff(tapered)).max()
        self.assertGreater(jump_box, 2.5)                             # 네모난 창: 들어오는 10초에 한꺼번에 뛴다
        self.assertLess(jump_tap, 0.4 * jump_box)                     # 60초에 걸쳐 들어온다
        self.assertLess(abs(tapered.max() / boxcar.max() - 1), 0.1)   # 봉우리의 높이는 그대로

    def test_windows_without_enough_data_take_the_nearest_value(self):
        t = beat_times(n=1500, seed=8)
        t = np.r_[t[:500], t[500:] + 400e3]                           # 가운데 400초가 통째로 비었다
        out, n = self.curve(t)
        self.assertTrue(np.isfinite(out).all())
        self.assertEqual(len(out), (n - 300 * FS) // (10 * FS) + 1)
        whole, _ = self.curve(beat_times(n=1500, seed=8))
        self.assertGreater(out.min(), 0.8 * whole.min())              # 메운 값은 이웃 값이다(0 이나 엉뚱한 값이 아니다)
        self.assertLess(out.max(), 1.2 * whole.max())

    def test_only_usable_differences_go_into_the_curve(self):
        clean = beat_times(n=1500, seed=12)
        t = np.r_[clean[:700], clean[700:] + 600.0]                   # 고칠 수 없는 긴 간격 하나(+600 ms)
        t = np.delete(t, 1100)                                        # 놓친 박동 하나(끼워 넣는다)
        out, _ = self.curve(t)
        ref, _ = self.curve(clean)
        self.assertEqual(len(out), len(ref))
        self.assertLess(np.abs(out / ref - 1).max(), 0.05)            # 둘 다 곡선에 흔적을 남기지 않는다

    def test_a_difference_sits_at_its_middle_beat(self):
        # 1초 간격으로 뛰다가 한 박자 만에 1.2초 간격이 된다: 큰 연속 차는 하나뿐이고, 가운데 박동의 시각에 있다.
        # 네모난 창이면 그 시각이 든 창에서만 값이 0 이 아니다. 창 i 는 [10 i, 10 i + 300) 초.
        for when, zero, nonzero in ((400.5, 10, 11), (409.5, 41, 40)):
            with self.subTest(at=when), mock.patch.object(B, 'TAPER_S', 1e-6):
                before = 0.5 + np.arange(0, int(when) + 1)
                t = np.r_[before, before[-1] + 1.2 * np.arange(1, 300)] * 1000.0
                t_ms, valid, n_fixed, info = B.correct_beats(to_samples(t), FS)
                self.assertEqual((n_fixed, int((~valid).sum())), (0, 0))
                out = B.sliding_rmssd(t_ms, valid, info['diff_ok'], int(t[-1] * FS / 1000), FS)
                self.assertLess(out[zero], 1e-6)
                self.assertGreater(out[nonzero], 5.0)

    def test_the_last_full_window_counts(self):
        t = beat_times(n=500, seed=13)
        t_ms, valid, _, info = B.correct_beats(to_samples(t), FS)
        for seconds, points in ((299.9, 0), (300.0, 1), (319.9, 2), (320.0, 3)):
            got = B.sliding_rmssd(t_ms, valid, info['diff_ok'], int(round(seconds * FS)), FS)
            self.assertEqual(len(got), points, seconds)

    def test_nothing_usable_gives_an_empty_curve_not_an_error(self):
        # 이전 계산은 이런 때 NaN 을 채워 돌려줬다. 예외를 내면 HRV 가 통째로 빠진다. 빈 목록은 5분이 안 되는
        # 녹화에서 이미 있던 결과다.
        t = beat_times(n=40, seed=9)
        t_ms, valid, _, info = B.correct_beats(to_samples(t), FS)
        self.assertEqual(B.sliding_rmssd(t_ms, np.zeros_like(valid), np.zeros_like(info['diff_ok']), 400 * FS, FS), [])
        self.assertEqual(B.sliding_rmssd(t_ms, valid, info['diff_ok'], 200 * FS, FS), [])      # 5분이 안 되는 녹화
        self.assertEqual(B.sliding_rmssd(t_ms[:2], valid[:1], info['diff_ok'][:0], 400 * FS, FS), [])


class FullCurveTest(unittest.TestCase):
    """rmssd_curve: 녹화 처음부터 끝까지의 곡선. 양 끝 2.5분은 녹화 안에 든 부분만 쓴 창."""

    @staticmethod
    def beats(t):
        t_ms, valid, _, info = B.correct_beats(to_samples(t), FS)
        return t_ms, valid, info['diff_ok']

    def test_from_the_first_marker_to_the_end_every_10_s(self):
        t = beat_times(n=1500, seed=6)
        t_ms, valid, ok = self.beats(t)
        for n in (int(t[-1] * FS / 1000) + FS, 1200 * FS, 1200 * FS + 7):
            with self.subTest(n=n):
                pts = B.rmssd_curve(t_ms, valid, ok, n, FS)
                times = [p[0] for p in pts]
                self.assertEqual(times, [10.0 * k for k in range(n // (10 * FS) + 1)])   # 0초부터, 끝까지
                self.assertLessEqual(times[-1], n / FS)
                self.assertTrue(all(len(p) == 2 and np.isfinite(p[1]) for p in pts))
                json.dumps(pts, allow_nan=False)                                     # 서버가 받는 꼴

    def test_the_middle_is_the_previous_curve_exactly(self):
        # 5분 창이 다 들어가는 가운데(2.5분 ~ 끝 2.5분 전)는 이전 곡선(sliding_rmssd)의 창·값 그대로다.
        for seed in (6, 7, 8):
            t = beat_times(n=1500, seed=seed)
            t_ms, valid, ok = self.beats(t)
            n = int(t[-1] * FS / 1000) + FS
            pts = B.rmssd_curve(t_ms, valid, ok, n, FS)
            old = B.sliding_rmssd(t_ms, valid, ok, n, FS)
            middle = [v for s, v in pts if 150.0 <= s <= (n - 150 * FS) / FS]
            self.assertEqual(middle, old, seed)                                       # 비트까지 같다
            self.assertEqual([s for s, _ in pts].index(150.0), 15)

    def test_the_ends_are_measured_not_copied(self):
        # 처음 2분 반만 호흡 변동이 크다: 맨 앞 점은 그 2분 반의 값에 가깝고(첫 5분 창의 값을 베낀 것이 아니다),
        # 가운데로 갈수록 내려가 5분 창(2.5분)의 값으로 이어진다.
        calm = beat_times(n=1200, rsa_ms=8.0, noise_ms=3.0, seed=31)
        rr = np.diff(calm)
        lively = (calm[1:] - calm[0]) < 150e3
        rr = rr + np.where(lively, 60.0 * np.sin(np.arange(rr.size) * 1.7), 0.0)      # 박동마다 크게 흔들린다
        t = np.r_[calm[0], calm[0] + np.cumsum(rr)]
        t_ms, valid, ok = self.beats(t)
        n = int(t[-1] * FS / 1000) + FS
        pts = B.rmssd_curve(t_ms, valid, ok, n, FS)
        v = np.array([p[1] for p in pts])
        first_150 = rmssd_of(t[t - t[0] < 150e3])
        self.assertLess(abs(v[0] / first_150 - 1), 0.25)
        self.assertGreater(v[0], 1.3 * v[15])                                         # 첫 창(0~5분)의 값보다 크다
        self.assertTrue(np.all(np.diff(v[:16]) <= 1e-9))                             # 가운데로 갈수록 내려간다

    def test_the_end_is_measured_too(self):
        # 같은 것을 끝쪽에서: 마지막 2분 반만 변동이 크다. 맨 끝 점은 그 2분 반의 값에 가깝고, 마지막 5분 창
        # (끝 2.5분 전)의 값에서 끝으로 갈수록 올라간다(수평으로 잇지 않는다).
        calm = beat_times(n=1200, rsa_ms=8.0, noise_ms=3.0, seed=32)
        rr = np.diff(calm)
        lively = (calm[-1] - calm[1:]) < 150e3
        rr = rr + np.where(lively, 60.0 * np.sin(np.arange(rr.size) * 1.7), 0.0)
        t = np.r_[calm[0], calm[0] + np.cumsum(rr)]
        t_ms, valid, ok = self.beats(t)
        n = int(t[-1] * FS / 1000) + FS
        v = np.array([p[1] for p in B.rmssd_curve(t_ms, valid, ok, n, FS)])
        last = len(v) - 1
        last_150 = rmssd_of(t[t[-1] - t < 150e3])
        self.assertLess(abs(v[-1] / last_150 - 1), 0.25)
        self.assertGreater(v[-1], 1.3 * v[last - 15])
        self.assertTrue(np.all(np.diff(v[last - 15:]) >= -1e-9))

    def test_the_recording_ends_are_not_tapered(self):
        # 가중치는 원래 5분 창의 끝에서 잰다: 녹화 끝에 닿은 쪽은 낮추지 않는다(녹화 밖에서 박동이 들어오고 나가지
        # 않는다). 처음·끝 15초쯤에 심박이 한 박자 만에 바뀐 큰 연속 차가 하나씩 있으면, 맨 앞·맨 뒤 점에는 그 차가
        # 온전한 가중치로 들어간다(창을 자른 자리부터 재면 1/7 쯤만 들어간다). 손으로 구한 값과 비교한다.
        calm = beat_times(n=1200, rsa_ms=8.0, noise_ms=3.0, seed=34)
        rr = np.diff(calm)
        rel = calm[1:] - calm[0]
        rr = rr + np.where(rel > 15e3, 100.0, 0.0) + np.where(calm[-1] - calm[1:] < 15e3, 100.0, 0.0)
        t = np.r_[calm[0], calm[0] + np.cumsum(rr)]
        t_ms, valid, ok = self.beats(t)
        n = int(t[-1] * FS / 1000) + FS
        v = np.array([p[1] for p in B.rmssd_curve(t_ms, valid, ok, n, FS)])
        pos = (t_ms * FS / 1000.0)[1:-1][ok]
        d2 = np.diff(np.diff(t_ms))[ok] ** 2
        self.assertGreater(np.sqrt(d2.max()), 80.0)                                  # 전제: 큰 차가 쓰이는 차로 남았다
        win, edge = 300 * FS, 60.0 * FS

        def by_hand(centre):
            start = centre - win // 2
            inside = (pos >= start) & (pos < start + win)
            near = np.minimum(pos[inside] - start, start + win - pos[inside])
            w = np.where(near < edge, 0.5 - 0.5 * np.cos(np.pi * near / edge), 1.0)
            return float(np.sqrt(np.sum(w * d2[inside]) / w.sum()))

        last_centre = (n // (10 * FS)) * 10 * FS
        self.assertAlmostEqual(v[0], by_hand(0), places=9)
        self.assertAlmostEqual(v[-1], by_hand(last_centre), places=9)
        self.assertGreater(v[0], 1.3 * v[15])                                         # 큰 차가 온전히 들어간 첫 점
        self.assertGreater(v[-1], 1.3 * v[len(v) - 16])

    def test_end_windows_without_enough_data_take_the_nearest_value(self):
        # 처음 140초는 쓸 연속 차가 없다(전극이 붙기 전 같은 잡음): 그 구간에 걸린 끝 창은 연속 차가 MIN_DIFFS 보다
        # 적으니 몇 개만으로 값을 지어내지 않고, 자료가 넉넉한 가장 가까운 창의 값을 쓴다.
        t = beat_times(n=1500, seed=14)
        t_ms, valid, ok = self.beats(t)
        ok = ok.copy()
        ok[t_ms[1:-1] < 140e3] = False
        n = int(t[-1] * FS / 1000) + FS
        v = [p[1] for p in B.rmssd_curve(t_ms, valid, ok, n, FS)]
        pos = (t_ms * FS / 1000.0)[1:-1][ok]
        counts = [int(np.sum(pos < (c + 150) * FS)) for c in (0, 10, 20)]           # 가운데 0·10·20초 창의 연속 차 수
        self.assertTrue(counts[0] < B.MIN_DIFFS and counts[1] < B.MIN_DIFFS <= counts[2], counts)   # 전제
        self.assertEqual(v[0], v[2])
        self.assertEqual(v[1], v[2])

    def test_no_step_where_the_ends_meet_the_middle(self):
        t = beat_times(n=1500, seed=11)
        t_ms, valid, ok = self.beats(t)
        n = int(t[-1] * FS / 1000) + FS
        v = np.array([p[1] for p in B.rmssd_curve(t_ms, valid, ok, n, FS)])
        old = B.sliding_rmssd(t_ms, valid, ok, n, FS)
        last = len(v) - 1
        # 가운데 창은 점 15 ~ 점 last-15: 이전 곡선의 첫 점·마지막 점과 같은 자리, 같은 값
        self.assertEqual((v[15], v[last - 15]), (old[0], old[-1]))
        self.assertEqual(last - 15 - 15 + 1, len(old))
        steps = np.abs(np.diff(v))
        middle = steps[15:last - 15]                                                  # 가운데 창끼리의 10초 변화
        for k in (14, last - 15):                                                     # 끝 창 <-> 가운데 창
            with self.subTest(at=k):
                self.assertLessEqual(steps[k], middle.max())

    def test_short_or_empty_recordings_give_an_empty_curve(self):
        t = beat_times(n=600, seed=9)
        t_ms, valid, ok = self.beats(t)
        self.assertEqual(B.rmssd_curve(t_ms, valid, ok, 299 * FS, FS), [])               # 5분이 안 되는 녹화(이전과 같다)
        self.assertEqual(len(B.rmssd_curve(t_ms, valid, ok, 300 * FS, FS)), 31)           # 딱 5분: 0 ~ 300초
        self.assertEqual(B.rmssd_curve(t_ms, np.zeros_like(valid), np.zeros_like(ok), 400 * FS, FS), [])

    def test_windows_without_enough_data_take_the_nearest_value(self):
        t = beat_times(n=1500, seed=8)
        t = np.r_[t[:500], t[500:] + 400e3]                                            # 가운데 400초가 통째로 비었다
        t_ms, valid, ok = self.beats(t)
        n = int(t[-1] * FS / 1000) + FS
        pts = B.rmssd_curve(t_ms, valid, ok, n, FS)
        self.assertTrue(all(np.isfinite(p[1]) for p in pts))
        self.assertEqual(len(pts), n // (10 * FS) + 1)


class ExtractorTest(unittest.TestCase):
    """ECGFeatureExtractor 가 beats.py 를 제대로 쓰는가 - 만든 ECG 로(6분 남짓, HRV 가 낮은 사람)."""

    @classmethod
    def setUpClass(cls):
        import matplotlib
        matplotlib.use('Agg')
        import pandas as pd
        import utils.ecg.feature_extraction as FE
        cls.FE = FE
        cls.truth = beat_times(n=470, rsa_ms=10.0, noise_ms=4.0, seed=21, start_ms=1500.0)
        n = int(cls.truth[-1] * FS / 1000) + 2 * FS
        cls.sig = pd.Series(ecg_from(cls.truth, n) + np.random.default_rng(22).normal(0, 0.01, n))
        cls.true_rmssd = rmssd_of(cls.truth)

    def extractor(self, save_path=None):
        ext = object.__new__(self.FE.ECGFeatureExtractor)             # __init__ 은 CSV 를 읽는다 - 건너뛴다
        ext.data_path, ext.save_path, ext.sfreq, ext.age, ext.sex = None, save_path, FS, 18, 'male'
        ext.ecg, ext.rows, ext.filtered_trigger = self.sig, len(self.sig), np.array([0])
        return ext

    @staticmethod
    def run_mode(legacy, func):
        with mock.patch.dict(os.environ, {B.ENV_LEGACY: '1' if legacy else '0'}), \
                contextlib.redirect_stdout(io.StringIO()):
            return func()

    def test_whole_recording(self):
        ext = self.extractor()
        nni_old, rm_old = self.run_mode(True, ext.whole)
        nni_new, rm_new = self.run_mode(False, ext.whole)
        self.assertLessEqual(abs(len(nni_new) - (len(self.truth) - 1)), 2)        # 전제: 박동이 다 검출됐다
        off_grid = lambda v: np.abs(np.asarray(v) / 8.0 - np.round(np.asarray(v) / 8.0)) > 1e-6   # noqa: E731
        self.assertFalse(off_grid(nni_old).any())                                 # 이전: 모두 8 ms 의 배수
        self.assertGreater(off_grid(nni_new).mean(), 0.9)                         # 새 계산: 격자가 아니다
        self.assertTrue(np.allclose(np.asarray(nni_new) * 10, np.round(np.asarray(nni_new) * 10)))   # 0.1 ms 까지
        # 이전 곡선: 값만, 5분 창이 다 들어가는 자리만(첫 점 = 2.5분). 새 곡선: [시각, 값], 0초부터 끝까지 -
        # 양 끝 2.5분(15점씩)이 더 있다.
        self.assertTrue(all(isinstance(v, float) for v in rm_old))
        self.assertEqual(len(rm_old), (len(self.sig) - 300 * FS) // (10 * FS) + 1)
        self.assertEqual(len(rm_new), len(self.sig) // (10 * FS) + 1)
        self.assertEqual(len(rm_new), len(rm_old) + 30)
        self.assertEqual([p[0] for p in rm_new[:3]], [0.0, 10.0, 20.0])
        values = np.array([p[1] for p in rm_new])
        self.assertLess(abs(np.median(values) / self.true_rmssd - 1), 0.06)
        self.assertLess(abs(np.median(values[:15]) / self.true_rmssd - 1), 0.15)   # 양 끝도 실제 값
        self.assertLess(abs(np.median(values[-15:]) / self.true_rmssd - 1), 0.15)
        self.assertGreater(np.median(rm_old) / self.true_rmssd, 1.05)             # 격자 잡음만큼 부풀어 있었다
        json.dumps({'nni': nni_new, 'rmssd': rm_new}, allow_nan=False)            # 서버가 받는 꼴(빈 값 없음)

    def test_phase_values(self):
        ext = self.extractor()
        old = self.run_mode(True, lambda: ext.feature_extract(self.sig, whole=True, phase='x'))
        new = self.run_mode(False, lambda: ext.feature_extract(self.sig, whole=True, phase='x'))
        self.assertEqual(sorted(old), sorted(new))
        for key, value in new.items():
            self.assertTrue(np.isfinite(value), key)
        self.assertLess(abs(new['rmssd'] / self.true_rmssd - 1), 0.05)
        self.assertGreater(old['rmssd'] / self.true_rmssd, 1.05)
        self.assertLess(abs(new['sdnn'] / old['sdnn'] - 1), 0.03)                 # SDNN 은 거의 그대로다
        json.dumps({k: float(v) for k, v in new.items()}, allow_nan=False)

    def test_no_new_exception_when_hardly_any_difference_is_usable(self):
        # 잡음뿐인 구간: 쓸 수 있는 연속 차가 없다. 이전 계산은 이런 때도 값을 냈다. 예외를 내면 main.py 가 HRV 를
        # 통째로 건너뛰고 EEG 는 phase 를 나누지 못한다.
        import pyhrv.time_domain as td
        ext = self.extractor()
        real = ext._beats
        seen = {}

        def none_usable(filtered_ecg, rpeaks, label, legacy=False):
            t_ms, valid, diff_ok = real(filtered_ecg, rpeaks, label, legacy)
            seen['nni'] = np.diff(t_ms)[valid]
            return t_ms, valid, np.zeros_like(diff_ok)

        with mock.patch.object(ext, '_beats', none_usable):
            new = self.run_mode(False, lambda: ext.feature_extract(self.sig, whole=True, phase='x'))
            self.assertAlmostEqual(new['rmssd'], float(td.rmssd(nni=seen['nni'])['rmssd']), places=9)
            nni, rmssd = self.run_mode(False, ext.whole)
        self.assertGreater(len(nni), 400)
        self.assertEqual(rmssd, [])

    def test_what_the_new_computation_cannot_do_is_done_the_previous_way(self):
        # 잡음뿐인 구간에서는 새 계산이 쓸 간격을 하나도 남기지 않는다. 그대로 두면 pyhrv 가 예외를 내고,
        # main.py 는 HRV 를 통째로 건너뛰며 EEG 는 phase 를 나누지 못한다. 이전 계산은 그런 구간에서도 값을 냈다.
        ext = self.extractor()
        want = self.run_mode(True, lambda: ext.feature_extract(self.sig, whole=True, phase='x'))
        want_whole = self.run_mode(True, ext.whole)
        real = ext._beats

        def nothing_left(filtered_ecg, rpeaks, label, legacy=False):
            t_ms, valid, diff_ok = real(filtered_ecg, rpeaks, label, legacy)
            if diff_ok is None:
                return t_ms, valid, diff_ok
            return t_ms, np.zeros_like(valid), np.zeros_like(diff_ok)

        def broken(filtered_ecg, rpeaks, label, legacy=False):
            if not legacy:
                raise RuntimeError('boom')
            return real(filtered_ecg, rpeaks, label, True)

        for name, stub in (('nothing left', nothing_left), ('exception', broken)):
            with self.subTest(case=name), mock.patch.object(ext, '_beats', stub):
                self.assertEqual(self.run_mode(False, lambda: ext.feature_extract(self.sig, whole=True, phase='x')), want)
                self.assertEqual(self.run_mode(False, ext.whole), want_whole)
        nan = {'rmssd': float('nan'), 'sdsd': 1.0, 'nn50': 0, 'pnn50': 0.0}
        with self.subTest(case='value that is not finite'), mock.patch.object(self.FE, 'difference_stats', lambda d: nan):
            self.assertEqual(self.run_mode(False, lambda: ext.feature_extract(self.sig, whole=True, phase='x')), want)

    def test_rhythms_and_noise_the_new_computation_gives_up_on(self):
        import pandas as pd
        ext = self.extractor()
        # (1) 잡음뿐인 2분, 실제 검출기를 거쳐서. 새 계산은 간격을 거의 다 버려 대개 값을 내지 못한다(그때는
        #     이전 계산의 값이 나온다). 어느 쪽이든 예외 없이, 유한한 값이 나와야 한다.
        same = 0
        for seed in range(71, 77):
            noise = pd.Series(np.random.default_rng(seed).normal(0, 1.0, 120 * FS))
            want = self.run_mode(True, lambda: ext.feature_extract(noise, whole=True, phase='x'))
            got = self.run_mode(False, lambda: ext.feature_extract(noise, whole=True, phase='x'))
            same += got == want
            for key, value in got.items():
                self.assertTrue(np.isfinite(value), (seed, key))
        self.assertGreaterEqual(same, 1)                               # 적어도 한 번은 물러났다(이 시험이 그 길을 지난다)
        # (2) 이단맥이 phase 내내(짧은-긴 간격이 번갈아): 정상 박동이 없으니 새 계산은 값을 내지 못한다.
        rr = np.tile([550.0, 1150.0], 150) + np.random.default_rng(72).normal(0, 8.0, 300)
        peaks = to_samples(np.r_[1000.0, 1000.0 + np.cumsum(rr)])

        def from_list(filtered_ecg, rpeaks, label, legacy=False):
            if legacy:
                t_ms, valid, _ = self.FE.correct_rpeak_artifacts(np.round(peaks).astype(int), FS)
                return t_ms, valid, None
            t_ms, valid, _, info = B.correct_beats(peaks, FS)
            return t_ms, valid, info['diff_ok']

        with mock.patch.object(ext, '_beats', from_list):
            want = self.run_mode(True, lambda: ext.feature_extract(self.sig, whole=True, phase='x'))
            got = self.run_mode(False, lambda: ext.feature_extract(self.sig, whole=True, phase='x'))
        self.assertEqual(got, want)
        for key, value in got.items():
            self.assertTrue(np.isfinite(value), key)

    def test_noise_rejected_by_the_detector_reaches_the_correction(self):
        # 실제 검출기를 거쳐서: 심박이 열두 박동 동안 1.7배 느려진다. 신호가 깨끗하면 그대로 쓴다. 그 3초 앞에
        # QRS 가 아닌 넓은 혹이 있으면(검출됐다가 모양 때문에 지워진다) 그 10초 안의 긴 간격은 놓친 박동으로 본다.
        import pandas as pd
        base = beat_times(n=470, rsa_ms=10.0, noise_ms=4.0, seed=21, start_ms=1500.0)
        rr = np.diff(base)
        rr[200:212] *= 1.7
        truth = np.r_[base[0], base[0] + np.cumsum(rr)]
        n = int(truth[-1] * FS / 1000) + 2 * FS
        x = np.arange(n) / FS * 1000.0
        clean = ecg_from(truth, n) + np.random.default_rng(22).normal(0, 0.01, n)
        bump = 3.0 * np.exp(-0.5 * ((x - (truth[196] + truth[197]) / 2.0) / 80.0) ** 2)
        kept = {}
        for name, sig in (('clean', clean), ('bump', clean + bump)):
            ext = self.extractor()
            ext.ecg, ext.rows = pd.Series(sig), n
            self.run_mode(False, ext.whole)
            t_ms, valid, _ = ext.whole_beats
            inside = (t_ms[:-1] >= truth[200] - 5.0) & (t_ms[1:] <= truth[212] + 5.0)
            kept[name] = (int(valid[inside].sum()), int(inside.sum()))
        self.assertEqual(kept['clean'], (12, 12))
        self.assertEqual(kept['bump'][1], 12)
        self.assertLessEqual(kept['bump'][0], 8)

    def test_the_table_uses_adjacent_beats_only(self):
        # 간격 하나가 제외된 구간(5초 동안 박동이 없다; 그 앞은 850 ms, 뒤는 1000 ms 쯤): 그 앞뒤 간격의 차는
        # 정말 이웃한 박동의 차가 아니므로 표의 RMSSD·pNN50 에 넣지 않는다. NN 목록을 pyhrv 에 넘기면 들어간다.
        import pyhrv.time_domain as td
        a = beat_times(n=200, mean_ms=850.0, rsa_ms=5.0, noise_ms=3.0, seed=41)
        b = beat_times(n=200, mean_ms=1000.0, rsa_ms=5.0, noise_ms=3.0, seed=42, start_ms=a[-1] + 5000.0)
        t_ms, valid, _, info = B.correct_beats(to_samples(np.r_[a, b]), FS)
        self.assertEqual(int((~valid).sum()), 1)                                  # 전제: 빈 구간 하나만 제외됐다
        ext = self.extractor()
        with mock.patch.object(ext, '_beats', lambda *args: (t_ms, valid, info['diff_ok'])):
            new = self.run_mode(False, lambda: ext.feature_extract(self.sig, whole=True, phase='x'))
        want = B.difference_stats(np.diff(np.diff(t_ms))[info['diff_ok']])
        across = float(td.rmssd(nni=np.diff(t_ms)[valid])['rmssd'])
        self.assertGreater(across, 1.2 * want['rmssd'])                           # 전제: 건너뛴 차가 값을 올린다
        for key in ('rmssd', 'sdsd', 'nn50', 'pnn50'):
            self.assertAlmostEqual(new[key], want[key], places=9, msg=key)

    def test_the_comparison_chart_gets_the_values_of_the_table(self):
        import pandas as pd
        # 앞 200초(Baseline)는 변동이 크고, 그 뒤는 작다: 'Rest' 가 정말 Baseline 뒤쪽만인지 가릴 수 있다.
        first = beat_times(n=236, rsa_ms=45.0, noise_ms=8.0, seed=31, start_ms=1500.0)
        truth = np.r_[first, beat_times(n=260, rsa_ms=8.0, noise_ms=3.0, seed=32, start_ms=first[-1] + 850.0)]
        n = int(truth[-1] * FS / 1000) + 2 * FS
        sig = pd.Series(ecg_from(truth, n) + np.random.default_rng(33).normal(0, 0.01, n))
        cut = int((first[-1] + 425.0) * FS / 1000)
        calls = []
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(self.FE, 'radar_chart', lambda **kw: calls.append(kw)), \
                mock.patch.object(self.FE, 'heart_rate_heatplot', lambda **kw: (mock.Mock(),)):
            for legacy in (False, True):
                ext = self.extractor(d)
                ext.ecg, ext.rows = sig, len(sig)
                del calls[:]
                self.run_mode(legacy, ext.whole)
                base, _ = self.run_mode(legacy, lambda: ext.feature_extract(sig[:cut], phase='Baseline'))
                stim, _ = self.run_mode(legacy, lambda: ext.feature_extract(sig[cut:], phase='Stimulation 1'))
                self.assertEqual([c['reference_label'] for c in calls], ['Baseline', 'Stimulation 1'])
                if legacy:                                             # 이전 계산: 그림은 전처럼 NN 목록에서 구한다
                    self.assertTrue(all(c['reference_values'] is None and c['comparison_values'] is None for c in calls))
                    continue
                self.assertGreater(base['rmssd'], 2.5 * stim['rmssd'])                          # 전제
                for call, table in zip(calls, (base, stim)):
                    for key in ('rmssd', 'sdsd', 'pnn50'):
                        self.assertEqual(call['reference_values'][key], table[key], key)
                self.assertEqual(calls[1]['comparison_values']['rmssd'], base['rmssd'])       # 비교 대상 = Baseline
                rest = calls[0]['comparison_values']                                           # 비교 대상 = Baseline 뒤 전부
                self.assertLess(abs(rest['rmssd'] / stim['rmssd'] - 1), 0.05)
                t_w, valid_w, ok_w = ext.whole_beats                                           # ... 정확히: 전체 NN 목록에서
                later = (np.cumsum(valid_w) - 1)[:-1] >= len(calls[0]['nni'])                  # Baseline 의 개수만큼 뺀 나머지
                want = B.difference_stats(np.diff(np.diff(t_w))[ok_w & later])
                for key in ('rmssd', 'sdsd', 'pnn50'):
                    self.assertAlmostEqual(rest[key], want[key], places=9, msg=key)

    def test_the_chart_shows_the_values_it_is_given(self):
        import utils.ecg.charts.radar_chart as RC
        shown = []

        def grab(path):
            for ax in RC.plt.gcf().axes:
                if ax.get_legend() is not None:
                    shown.extend(text.get_text() for text in ax.get_legend().get_texts())

        nni = np.diff(self.truth)
        with mock.patch.object(RC.plt, 'savefig', grab), contextlib.redirect_stdout(io.StringIO()):
            RC.radar_chart(nni=nni[:200], comparison_nni=nni[200:], parameters=['sdnn', 'rmssd', 'sdsd', 'fft_ratio', 'pnn50'],
                           legend=True, save_path='unused.png',
                           reference_values={'rmssd': 123.45, 'sdsd': 67.89, 'pnn50': 12.34},
                           comparison_values={'rmssd': 23.45, 'sdsd': 34.56, 'pnn50': 45.67})
        for ref, comp in (('123.45', '23.45'), ('67.89', '34.56'), ('12.34', '45.67')):
            self.assertTrue(any(ref in s and comp in s for s in shown), (ref, comp, shown))


class SwitchTest(unittest.TestCase):

    def test_legacy_switch(self):
        for value, want in (('1', True), ('true', True), ('ON', True), ('0', False), ('', False), ('no', False)):
            with self.subTest(value=value), mock.patch.dict(os.environ, {B.ENV_LEGACY: value}):
                self.assertEqual(B.legacy(), want)
        env = {k: v for k, v in os.environ.items() if k != B.ENV_LEGACY}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertFalse(B.legacy(), '설정하지 않으면 새 계산이어야 한다')


if __name__ == '__main__':
    unittest.main()
