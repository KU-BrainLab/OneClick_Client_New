# -*- coding: utf-8 -*-
"""좁은 선 잡음 제거(line_noise.py) 단위 테스트 — 측정 파일 없이, 합성 신호로.

지키려는 것:
  1) 자극기 고조파 묶음과 31.25 Hz 장비 선이 지워진다.
  2) 선이 없는 녹화는 한 비트도 바뀌지 않는다(이전 버전과 결과가 같아야 한다).
  3) 알파·방추파 같은 진짜 리듬은 깎이지 않는다.
  4) 50 Hz 이상(전원 60 Hz)은 건드리지 않는다.
  5) 실패해도 분석을 죽이지 않고 원신호로 넘어간다.
  6) auto_crop_csv 가 크롭 '전에' 지운다(이음매에서 선의 위상이 끊기기 전에).

    python -m unittest tests.test_line_noise -v
"""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.eeg.eeg_analysis import line_noise as LN    # noqa: E402

FS = 125.0
N_CH = 13
N = int(FS * 360)            # 6분


def eeg_like(n_ch=N_CH, n=N, seed=0, rms_uv=10.0):
    """1/f 꼴 잡음(채널 사이 일부 공통), 0.5-60 Hz, 단위 V."""
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(n, 1 / FS)
    shape = np.zeros_like(f)
    band = (f >= 0.5) & (f <= 60)
    shape[band] = f[band] ** -0.75

    def one():
        spec = (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size)) * shape
        return np.fft.irfft(spec, n)

    common = one()
    x = np.stack([0.5 * common + one() for _ in range(n_ch)])
    return x / x.std(axis=1, keepdims=True) * rms_uv * 1e-6


def comb(f0, rms_uv, on, n_ch=N_CH, n=N, seed=1):
    """k*f0 사인파 묶음. 125 Hz 표본화라 62.5 Hz 위 고조파는 저절로 접혀 들어온다."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FS
    env = ((t >= on[0]) & (t < on[1])).astype(float)
    k = np.hanning(51)
    env = np.convolve(env, k / k.sum(), mode='same')
    scale = rng.uniform(0.3, 1.5, n_ch)
    out = np.zeros((n_ch, n))
    for h, a in enumerate(rms_uv, start=1):
        ph = rng.uniform(0, 2 * np.pi, n_ch)
        out += (scale * a * np.sqrt(2) * 1e-6)[:, None] * np.cos(2 * np.pi * h * f0 * t[None] + ph[:, None])
    return out * env[None]


def narrow_rhythm(fc, bw, rms_uv, n_ch=N_CH, n=N, seed=2):
    """선이 아닌 좁은 대역 리듬: 주파수 영역에서 fc±bw/2 만 남긴 잡음."""
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(n, 1 / FS)
    m = (f >= fc - bw / 2) & (f <= fc + bw / 2)
    out = np.zeros((n_ch, n))
    common = np.zeros(f.size, complex)
    common[m] = rng.standard_normal(m.sum()) + 1j * rng.standard_normal(m.sum())
    for c in range(n_ch):
        spec = np.zeros(f.size, complex)
        spec[m] = rng.standard_normal(m.sum()) + 1j * rng.standard_normal(m.sum())
        y = np.fft.irfft(0.7 * common + 0.3 * spec, n)
        out[c] = y / y.std() * rms_uv * 1e-6
    return out


def power(x):
    return float(np.mean(np.asarray(x) ** 2))


def db(a, b):
    return 10 * np.log10(max(a, 1e-300) / max(b, 1e-300))


def below_50(x):
    """0.5-50 Hz 성분만 (그 위는 뒤의 100 Hz 재표본화가 지운다)."""
    spec = np.fft.rfft(x, axis=-1)
    f = np.fft.rfftfreq(x.shape[-1], 1 / FS)
    spec[..., f > 50] = 0
    return np.fft.irfft(spec, x.shape[-1], axis=-1)


def band_power(x, lo, hi):
    spec = np.abs(np.fft.rfft(x, axis=-1)) ** 2
    f = np.fft.rfftfreq(x.shape[-1], 1 / FS)
    return float(spec[..., (f >= lo) & (f <= hi)].sum())


def peak_db(x, f0, seg_s=32):
    """f0 자리의 파워가 바로 옆(0.15~0.5 Hz 떨어진 곳)보다 몇 dB 높은지. 채널 중앙값.

    32초 조각을 평균한 스펙트럼에서 본다 — 봉우리면 양수, 홈이면 음수, 평평하면 0 근처.
    """
    nper = int(FS * seg_s)
    starts = range(0, x.shape[-1] - nper + 1, nper // 2)
    win = np.hanning(nper)
    spec = np.mean([np.abs(np.fft.rfft(x[:, s:s + nper] * win, axis=-1)) ** 2 for s in starts], axis=0)
    f = np.fft.rfftfreq(nper, 1 / FS)
    centre = spec[:, np.abs(f - f0) <= 0.04].mean(axis=1)
    side = spec[:, (np.abs(f - f0) >= 0.15) & (np.abs(f - f0) <= 0.5)].mean(axis=1)
    return float(np.median(10 * np.log10(centre / side)))


class CoreTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.base = eeg_like()

    def test_recording_without_lines_is_returned_bit_identical(self):
        cleaned, info = LN.remove_lines(self.base, FS)
        self.assertTrue(np.array_equal(cleaned, self.base))
        self.assertEqual(info['lines'], [])

    def test_stimulation_comb_is_removed_and_the_rest_left_alone(self):
        art = comb(9.9375, [0.4, 2.0, 1.5, 3.0, 1.5, 0.8, 0.5, 0.4, 0.3], on=(90, 270))
        x = self.base + art
        cleaned, info = LN.remove_lines(x, FS)
        on = slice(int(100 * FS), int(260 * FS))
        off = np.r_[0:int(70 * FS), int(290 * FS):N]
        err = below_50(cleaned - self.base)
        self.assertLessEqual(db(power(err[:, on]), power(below_50(art)[:, on])), -12.0)
        self.assertLessEqual(db(power(err[:, off]), power(self.base[:, off])), -35.0)
        self.assertGreaterEqual(len(info['lines']), 4)

    def test_forty_hz_stimulation_with_its_alias(self):
        art = comb(39.875, [2.0, 1.2], on=(60, 300), seed=5)     # 2배 고조파 79.75 Hz -> 45.25 Hz 로 접힘
        cleaned, info = LN.remove_lines(self.base + art, FS)
        on = slice(int(70 * FS), int(290 * FS))
        err = below_50(cleaned - self.base)
        self.assertLessEqual(db(power(err[:, on]), power(below_50(art)[:, on])), -12.0)
        freqs = sorted(round(l['freq'], 1) for l in info['lines'])
        self.assertTrue(any(abs(f - 39.9) < 0.2 for f in freqs), freqs)
        self.assertTrue(any(abs(f - 45.25) < 0.2 for f in freqs), freqs)

    def test_weak_device_line_at_a_quarter_of_the_sampling_rate(self):
        art = comb(31.25, [0.5], on=(0, 361), seed=6)
        x = self.base + art
        cleaned, info = LN.remove_lines(x, FS)
        self.assertGreater(peak_db(x, 31.25), 8.0, '시험 신호에 선이 서 있어야 한다')
        self.assertLess(peak_db(cleaned, 31.25), 4.0)          # 봉우리가 사라지고
        self.assertGreater(peak_db(cleaned, 31.25), -4.0)       # 홈이 패이지도 않는다
        self.assertTrue(all(abs(l['freq'] - 31.25) < 0.02 for l in info['lines']), info['lines'])

    def test_no_notch_is_left_where_a_strong_line_was(self):
        art = comb(39.7, [4.0], on=(0, 361), seed=18)
        x = self.base + art
        cleaned, _ = LN.remove_lines(x, FS)
        self.assertGreater(peak_db(x, 39.7), 25.0)
        self.assertLess(abs(peak_db(cleaned, 39.7)), 4.0)

    def test_real_rhythms_are_not_shaved(self):
        for fc, bw, rms in ((10.0, 1.0, 8.0), (10.3, 0.4, 8.0), (13.5, 1.0, 4.0)):
            with self.subTest(center=fc, width=bw):
                x = self.base + narrow_rhythm(fc, bw, rms)
                cleaned, _ = LN.remove_lines(x, FS)
                before = band_power(x, fc - 1, fc + 1)
                after = band_power(cleaned, fc - 1, fc + 1)
                self.assertLess(abs(after - before) / before, 0.01)

    def test_a_line_inside_alpha_goes_but_the_alpha_stays(self):
        # 자극 기본 주파수(약 10 Hz)는 알파 대역 한가운데 선다. 선은 빠지고 알파는 남아야 한다.
        alpha = narrow_rhythm(10.0, 1.0, 4.0, seed=9)
        art = comb(9.9375, [5.0], on=(60, 300), seed=10)
        cleaned, info = LN.remove_lines(self.base + alpha + art, FS)
        truth = self.base + alpha
        on = slice(int(70 * FS), int(290 * FS))
        self.assertLessEqual(db(power(cleaned[:, on] - truth[:, on]), power(art[:, on])), -12.0)
        kept = band_power(cleaned, 9.0, 11.0) / band_power(truth, 9.0, 11.0)
        self.assertGreater(kept, 0.96)
        self.assertLess(kept, 1.04)
        self.assertTrue(all(abs(l['freq'] - 9.9375) < 0.02 for l in info['lines']), info['lines'])

    def test_stable_alpha_alone_is_never_taken_for_a_line(self):
        # 폭 0.15 Hz 의 매우 안정적인 리듬 — 스펙트럼에서는 선처럼 뾰족하지만 위상이 유지되지 않는다.
        for fc, seed in ((9.8, 15), (11.3, 16), (13.0, 17)):
            with self.subTest(center=fc):
                x = self.base + narrow_rhythm(fc, 0.15, 6.0, seed=seed)
                cleaned, info = LN.remove_lines(x, FS)
                self.assertTrue(np.array_equal(cleaned, x))
                self.assertEqual(info['lines'], [])

    def test_nothing_at_or_above_50_hz_is_touched(self):
        mains = comb(59.94, [40.0], on=(0, 361), seed=11) + comb(51.0, [3.0], on=(0, 361), seed=12)
        x = self.base + mains
        cleaned, info = LN.remove_lines(x, FS)
        self.assertTrue(np.array_equal(cleaned, x))
        self.assertEqual(info['lines'], [])

    def test_input_is_not_modified_and_the_result_is_deterministic(self):
        x = self.base + comb(39.7, [2.0], on=(60, 300), seed=13)
        keep = x.copy()
        a, _ = LN.remove_lines(x, FS)
        b, _ = LN.remove_lines(x, FS)
        self.assertTrue(np.array_equal(x, keep))
        self.assertTrue(np.array_equal(a, b))

    def test_degenerate_inputs_do_not_crash(self):
        cases = {
            '3초': self.base[:, :int(3 * FS)],
            '20초': self.base[:, :int(20 * FS)],
            '채널 1개': self.base[:1],
            '홀수 길이': self.base[:, :int(100 * FS) + 1],
            '전부 0': np.zeros((N_CH, int(60 * FS))),
            'DC 오프셋': self.base + 1e-3,
        }
        flat = self.base.copy()
        flat[3] = 0.0
        cases['평평한 채널'] = flat
        for name, x in cases.items():
            with self.subTest(case=name):
                cleaned, info = LN.remove_lines(x, FS)
                self.assertEqual(cleaned.shape, x.shape)
                self.assertTrue(np.isfinite(cleaned).all())
                self.assertIn('lines', info)

    def test_info_describes_what_was_removed(self):
        x = self.base + comb(39.7, [2.0], on=(60, 300), seed=14)
        _, info = LN.remove_lines(x, FS)
        self.assertTrue(info['lines'])
        for line in info['lines']:
            for key in ('freq', 't_start', 't_end', 'n_channels', 'max_db'):
                self.assertIn(key, line)
            self.assertGreaterEqual(line['freq'], 2.0)
            self.assertLess(line['freq'], 50.0)
        text = LN.describe(info)
        self.assertIn('39.7', text)


def make_rows(seed=20, minutes=5, line=None, burst_at=None):
    """BrainFlow csv 와 같은 32열 배열(µV). EEG 열에는 수천 µV 의 DC 가 얹혀 있다."""
    n = int(FS * 60 * minutes)
    rng = np.random.default_rng(seed)
    rows = np.zeros((n, 32))
    rows[:, 0] = np.arange(n) % 256
    eeg = eeg_like(15, n, seed) * 1e6
    if line is not None:
        eeg[[i for i in range(15) if i not in (7, 14)]] += line(n) * 1e6
    if burst_at is not None:
        a = int(burst_at * FS)
        eeg[:, a:a + int(2 * FS)] += 900.0 * rng.standard_normal((15, int(2 * FS)))
    rows[:, 1:16] = eeg.T + rng.uniform(1000, 9000, 15)[None]
    rows[:, 16] = 5000 + 50 * np.sin(2 * np.pi * 1.2 * np.arange(n) / FS)
    rows[:, 30] = 1.7e9 + np.arange(n) / FS
    for m in (int(0.1 * 60 * FS), int(2.1 * 60 * FS), int(4.1 * 60 * FS)):
        rows[m, 31] = 1.0
    return rows


class WrapperTest(unittest.TestCase):
    EEG_COLS = [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14]

    def line(self, n):
        return comb(39.7, [3.0], on=(40, 260), n=n, seed=21)

    def test_rows_only_the_eeg_columns_change(self):
        rows = make_rows(line=self.line)
        keep = rows.copy()
        log = []
        out = LN.strip_line_noise_rows(rows, self.EEG_COLS, FS, log=log.append)
        self.assertTrue(np.array_equal(rows, keep), '입력 배열이 바뀌었다')
        other = [c for c in range(32) if c not in self.EEG_COLS]
        self.assertTrue(np.array_equal(out[:, other], rows[:, other]))
        self.assertFalse(np.array_equal(out[:, self.EEG_COLS], rows[:, self.EEG_COLS]))
        # DC 는 그대로, 빠진 것은 선뿐이다
        removed = (rows[:, self.EEG_COLS] - out[:, self.EEG_COLS]) * 1e-6
        self.assertLess(abs(removed.mean()), 1e-9)
        injected = self.line(len(rows)).T
        on = slice(int(60 * FS), int(240 * FS))
        self.assertLessEqual(db(power(removed[on] - injected[on]), power(injected[on])), -12.0)
        self.assertTrue(any('39.7' in str(m) for m in log), log)

    def test_rows_without_lines_come_back_as_the_same_object(self):
        rows = make_rows(seed=22)
        self.assertIs(LN.strip_line_noise_rows(rows, self.EEG_COLS, FS, log=lambda m: None), rows)

    def test_switch_off(self):
        rows = make_rows(line=self.line)
        for value in ('0', 'false', 'OFF', 'no'):
            with self.subTest(value=value), mock.patch.dict(os.environ, {LN.ENV_SWITCH: value}):
                self.assertFalse(LN.enabled())
                self.assertIs(LN.strip_line_noise_rows(rows, self.EEG_COLS, FS, log=lambda m: None), rows)
        with mock.patch.dict(os.environ, {LN.ENV_SWITCH: '1'}):
            self.assertTrue(LN.enabled())
        env = {k: v for k, v in os.environ.items() if k != LN.ENV_SWITCH}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertTrue(LN.enabled(), '설정하지 않으면 켜져 있어야 한다')

    def test_a_failure_never_kills_the_analysis(self):
        rows = make_rows(line=self.line)
        log = []
        with mock.patch.object(LN, 'remove_lines', side_effect=RuntimeError('boom')):
            out = LN.strip_line_noise_rows(rows, self.EEG_COLS, FS, log=log.append)
        self.assertIs(out, rows)
        self.assertTrue(any('boom' in str(m) for m in log), log)

    def test_non_finite_rows_are_passed_through(self):
        rows = make_rows(line=self.line)
        rows[1000, 3] = np.nan
        out = LN.strip_line_noise_rows(rows, self.EEG_COLS, FS, log=lambda m: None)
        self.assertIs(out, rows)

    def test_raw_is_cleaned_in_place(self):
        import mne
        base = eeg_like(seed=30)
        art = comb(39.7, [3.0], on=(40, 320), seed=31)
        names = ['Fp1', 'F7', 'F3', 'T3', 'C3', 'Cz', 'P3', 'Fp2', 'F4', 'F8', 'C4', 'T4', 'P4']
        raw = mne.io.RawArray(base + art, mne.create_info(names, FS, 'eeg'), verbose=False)
        log = []
        LN.strip_line_noise_raw(raw, log=log.append)
        on = slice(int(60 * FS), int(300 * FS))
        self.assertLessEqual(db(power(raw.get_data()[:, on] - base[:, on]), power(art[:, on])), -12.0)
        self.assertTrue(log)
        clean = mne.io.RawArray(base.copy(), mne.create_info(names, FS, 'eeg'), verbose=False)
        LN.strip_line_noise_raw(clean, log=log.append)
        self.assertTrue(np.array_equal(clean.get_data(), base))


class AutoCropTest(unittest.TestCase):
    """auto_crop_csv 는 크롭 전에 선을 지우고, 그 밖의 동작은 그대로다."""

    def run_crop(self, rows):
        import pandas as pd
        from utils.eeg.eeg_analysis.auto_crop import auto_crop_csv
        with tempfile.TemporaryDirectory() as d:
            src, dst = os.path.join(d, 'in.csv'), os.path.join(d, 'out.csv')
            pd.DataFrame(rows).to_csv(src, sep='\t', header=False, index=False, float_format='%.6f')
            with contextlib.redirect_stdout(io.StringIO()):
                spans, trigger = auto_crop_csv(src, dst, amp_threshold=200.0)
            out = pd.read_csv(dst, sep='\t', header=None).to_numpy(dtype=float)
        return spans, trigger, out

    def test_clean_recording_is_written_through_unchanged(self):
        rows = np.round(make_rows(seed=40), 6)
        spans, trigger, out = self.run_crop(rows)
        self.assertEqual(spans, [])
        self.assertEqual(trigger, [0, 2, 4])
        self.assertTrue(np.array_equal(out, rows))

    def test_line_is_gone_from_the_cropped_copy_and_seams_are_as_before(self):
        def line(n):
            return comb(39.7, [3.0], on=(20, 280), n=n, seed=41)

        rows = np.round(make_rows(seed=42, line=line, burst_at=150.0), 6)
        spans, trigger, out = self.run_crop(rows)
        with mock.patch.dict(os.environ, {LN.ENV_SWITCH: '0'}):
            spans_off, trigger_off, out_off = self.run_crop(rows)
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans, spans_off)
        self.assertEqual(trigger, trigger_off)
        self.assertEqual(out.shape, out_off.shape)
        cols = WrapperTest.EEG_COLS
        seg = slice(int(40 * FS), int(140 * FS))          # 이음매 앞쪽, 선이 켜져 있는 구간

        def line_db(a):
            x = a[seg][:, cols].T
            x = x - x.mean(axis=1, keepdims=True)
            spec = np.abs(np.fft.rfft(x * np.hanning(x.shape[1]), axis=1)) ** 2
            f = np.fft.rfftfreq(x.shape[1], 1 / FS)
            peak = spec[:, (f > 39.6) & (f < 39.8)].max(axis=1)
            floor = np.median(spec[:, (f > 38.5) & (f < 41) & ((f < 39.4) | (f > 40.0))], axis=1)
            return float(np.median(10 * np.log10(peak / floor)))

        self.assertGreater(line_db(out_off), 20.0, '끈 상태에서는 선이 남아 있어야 한다')
        self.assertLess(line_db(out), 12.0)
        other = [c for c in range(32) if c not in cols]
        self.assertTrue(np.array_equal(out[:, other], out_off[:, other]))


if __name__ == '__main__':
    unittest.main()
