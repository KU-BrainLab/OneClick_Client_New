# -*- coding: utf-8 -*-
"""좁은 선 잡음 제거(line_noise.py) 단위 테스트 - 측정 파일 없이, 합성 신호로.

지키려는 것:
  1) 자극기 고조파 묶음과 31.25 Hz 장비 선이 지워진다.
  2) 선이 없는 녹화는 한 비트도 바뀌지 않는다(이전 버전과 결과가 같아야 한다).
  3) 알파·방추파 같은 진짜 리듬은 깎이지 않는다. 16 Hz 아래는 자극 고조파와 묶일 때만 지운다.
  4) 50 Hz 이상(전원 60 Hz)은 건드리지 않는다.
  5) 선을 뺀 자리에 홈이 패이지 않고, 그 둘레의 파워가 보존된다.
  6) 실패해도(로그 실패 포함) 분석을 죽이지 않고, 지운 결과를 버리지도 않는다.
  7) auto_crop_csv 가 크롭 '전에' 지우되, 무엇을 자를지는 예전과 똑같이 원신호로 정한다.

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
COMB = [0.4, 2.0, 1.5, 3.0, 1.5, 0.8, 0.5, 0.4, 0.3]     # 9.9375 Hz 자극의 고조파별 세기(uV)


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


def comb(f0, rms_uv, on, n_ch=N_CH, n=N, seed=1, drift_hz=0.0):
    """k*f0 사인파 묶음. 125 Hz 표본화라 62.5 Hz 위 고조파는 저절로 접혀 들어온다.

    drift_hz: 켜져 있는 동안 기본 주파수가 이만큼 곧게 올라간다.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FS
    env = ((t >= on[0]) & (t < on[1])).astype(float)
    k = np.hanning(51)
    env = np.convolve(env, k / k.sum(), mode='same')
    scale = rng.uniform(0.3, 1.5, n_ch)
    span = max(min(on[1], n / FS) - max(on[0], 0.0), 1.0)
    theta = 2 * np.pi * (f0 * t + 0.5 * drift_hz * np.clip(t - max(on[0], 0.0), 0, span) ** 2 / span)
    out = np.zeros((n_ch, n))
    for h, a in enumerate(rms_uv, start=1):
        ph = rng.uniform(0, 2 * np.pi, n_ch)
        out += (scale * a * np.sqrt(2) * 1e-6)[:, None] * np.cos(h * theta[None] + ph[:, None])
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


def oscillator(fc, coherence_s, rms_uv, seed, n_ch=N_CH, n=N):
    """위상이 천천히 흩어지는 진동자: 선처럼 좁지만(폭 약 1/(pi*coherence_s) Hz) 자극기 시계를 따르지 않는다."""
    rng = np.random.default_rng(seed)
    phi = np.cumsum(rng.standard_normal(n)) * np.sqrt(2.0 / coherence_s / FS) + rng.uniform(0, 2 * np.pi)
    gains = rng.uniform(0.5, 1.5, n_ch) * rng.choice([-1.0, 1.0], n_ch)
    return gains[:, None] * np.cos(2 * np.pi * fc * np.arange(n) / FS + phi)[None] * np.sqrt(2) * rms_uv * 1e-6


def bell_rhythm(fc, fwhm, rms_uv, seed, n_ch=N_CH, n=N):
    """스펙트럼이 종 모양(반치폭 fwhm)인 리듬 - 실제 알파 봉우리에 가까운 모양. 한 원천이 채널마다 다른 세기로 실린다."""
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(n, 1 / FS)
    spec = (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size)) * np.exp(-0.25 * ((f - fc) / (fwhm / 2.355)) ** 2)
    y = np.fft.irfft(spec, n)
    y = y / y.std() * rms_uv * 1e-6
    return rng.uniform(0.5, 1.5, n_ch)[:, None] * y[None]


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

    32초 조각을 평균한 스펙트럼에서 본다 - 봉우리면 양수, 홈이면 음수, 평평하면 0 근처.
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
        art = comb(9.9375, COMB, on=(90, 270))
        x = self.base + art
        cleaned, info = LN.remove_lines(x, FS)
        on = slice(int(100 * FS), int(260 * FS))
        off = np.r_[0:int(70 * FS), int(290 * FS):N]
        err = below_50(cleaned - self.base)
        self.assertLessEqual(db(power(err[:, on]), power(below_50(art)[:, on])), -10.0)
        self.assertLessEqual(db(power(err[:, off]), power(self.base[:, off])), -35.0)
        self.assertGreaterEqual(len(info['lines']), 4)
        for f0 in (19.875, 29.8125, 39.75, 45.5, 35.5625):       # 마지막 둘은 접혀 들어온 8배·9배 고조파
            with self.subTest(freq=f0):
                self.assertGreater(peak_db(x[:, on], f0), 6.0, '시험 신호에 선이 서 있어야 한다')
                self.assertLess(abs(peak_db(cleaned[:, on], f0)), 3.0)

    def test_forty_hz_stimulation_with_its_alias(self):
        art = comb(39.875, [2.0, 1.2], on=(60, 300), seed=5)     # 2배 고조파 79.75 Hz -> 45.25 Hz 로 접힘
        cleaned, info = LN.remove_lines(self.base + art, FS)
        on = slice(int(70 * FS), int(290 * FS))
        err = below_50(cleaned - self.base)
        self.assertLessEqual(db(power(err[:, on]), power(below_50(art)[:, on])), -10.0)
        freqs = sorted(round(l['freq'], 1) for l in info['lines'])
        self.assertTrue(any(abs(f - 39.9) < 0.2 for f in freqs), freqs)
        self.assertTrue(any(abs(f - 45.25) < 0.2 for f in freqs), freqs)

    def test_weak_device_line_at_a_quarter_of_the_sampling_rate(self):
        art = comb(31.25, [0.5], on=(0, 361), seed=6)
        x = self.base + art
        cleaned, info = LN.remove_lines(x, FS)
        self.assertGreater(peak_db(x, 31.25), 8.0, '시험 신호에 선이 서 있어야 한다')
        self.assertLess(abs(peak_db(cleaned, 31.25)), 3.0)      # 봉우리가 사라지고 홈이 패이지도 않는다
        self.assertTrue(all(abs(l['freq'] - 31.25) < 0.02 for l in info['lines']), info['lines'])

    def test_no_notch_is_left_and_the_power_around_the_line_is_conserved(self):
        for f0, rms, seed in ((39.7, 4.0, 18), (22.3, 1.0, 19)):
            with self.subTest(freq=f0):
                art = comb(f0, [rms], on=(0, 361), seed=seed)
                x = self.base + art
                cleaned, _ = LN.remove_lines(x, FS)
                self.assertGreater(peak_db(x, f0), 12.0)
                self.assertLess(abs(peak_db(cleaned, f0)), 2.0)
                kept = band_power(cleaned, f0 - 0.5, f0 + 0.5) / band_power(self.base, f0 - 0.5, f0 + 0.5)
                self.assertLess(abs(kept - 1.0), 0.03, '선 둘레 1 Hz 의 파워가 원래 뇌파와 3%% 넘게 다르다 (%.3f)' % kept)

    def test_real_rhythms_are_not_shaved(self):
        for fc, bw, rms in ((10.0, 1.0, 8.0), (10.3, 0.4, 8.0), (13.5, 1.0, 4.0)):
            with self.subTest(center=fc, width=bw):
                x = self.base + narrow_rhythm(fc, bw, rms)
                cleaned, info = LN.remove_lines(x, FS)
                self.assertTrue(np.array_equal(cleaned, x))
                self.assertEqual(info['lines'], [])

    def test_stable_alpha_alone_is_never_taken_for_a_line(self):
        # 폭 0.15~0.03 Hz 의 매우 안정적인 리듬 - 스펙트럼에서는 선처럼 뾰족하다. 자극 고조파가
        # 16 Hz 위에 함께 서 있지 않으므로, 아무리 안정적이어도 손대지 않는다.
        for fc, bw, seed in ((9.8, 0.15, 15), (11.3, 0.15, 16), (13.0, 0.15, 17), (10.0, 0.06, 15), (10.0, 0.03, 16)):
            with self.subTest(center=fc, width=bw):
                x = self.base + narrow_rhythm(fc, bw, 6.0, seed=seed)
                cleaned, info = LN.remove_lines(x, FS)
                self.assertTrue(np.array_equal(cleaned, x))
                self.assertEqual(info['lines'], [])

    def test_a_lone_line_below_16_hz_is_left_alone(self):
        # 규칙 4): 16 Hz 아래는 같은 때 16 Hz 위에 고조파가 확정돼야 지운다. 순수한 10 Hz 사인파라도 혼자면 둔다.
        x = self.base + comb(10.0, [5.0], on=(30, 330), seed=23)
        cleaned, info = LN.remove_lines(x, FS)
        self.assertTrue(np.array_equal(cleaned, x))
        self.assertEqual(info['lines'], [])

    def test_stimulation_fundamental_inside_alpha_goes_but_the_alpha_stays(self):
        # 자극 기본 주파수(약 10 Hz)는 알파 대역 한가운데 선다. 고조파가 위에 함께 있으면 선은 빠지고 알파는 남아야 한다.
        alpha = narrow_rhythm(10.0, 1.0, 4.0, seed=9)
        art = comb(9.9375, [5.0, 2.0, 1.5, 3.0], on=(60, 300), seed=10)
        x = self.base + alpha + art
        cleaned, info = LN.remove_lines(x, FS)
        truth = self.base + alpha
        on = slice(int(70 * FS), int(290 * FS))
        self.assertGreater(peak_db(x[:, on], 9.9375), 10.0)
        self.assertLess(abs(peak_db(cleaned[:, on], 9.9375) - peak_db(truth[:, on], 9.9375)), 2.5)
        kept = band_power(cleaned, 9.0, 11.0) / band_power(truth, 9.0, 11.0)
        self.assertLess(abs(kept - 1.0), 0.03, kept)
        self.assertTrue(any(abs(l['freq'] - 9.9375) < 0.02 for l in info['lines']), info['lines'])

    def test_narrow_alpha_where_a_harmonic_would_be_is_left_alone(self):
        # 자극 묶음(19.9·29.8·39.75 Hz)은 있지만 기본 주파수 자리(9.94 Hz)에 있는 것은 선이 아니라
        # 폭 0.1 Hz 의 리듬이다. 위의 선들은 빠지고, 알파 대역은 한 비트도 바뀌지 않아야 한다.
        for seed in (31, 32, 33):
            with self.subTest(seed=seed):
                art = comb(9.9375, [0.0, 2.0, 1.5, 3.0], on=(40, 320), seed=seed)
                x = self.base + art + narrow_rhythm(9.9375, 0.1, 6.0, seed=seed + 100)
                cleaned, info = LN.remove_lines(x, FS)
                self.assertGreaterEqual(len(info['lines']), 3)
                self.assertTrue(all(l['freq'] > 16.0 for l in info['lines']), info['lines'])
                self.assertLess(band_power(cleaned - x, 8.0, 12.0), 1e-6 * band_power(x, 8.0, 12.0))

    def test_a_line_whose_frequency_drifts_is_removed(self):
        # 자극기 주파수가 블록 동안 0.1 Hz 움직인다: 구간 전체의 결합도는 깎이지만 창마다 보면 또렷하다.
        art = comb(39.7, [3.0], on=(30, 330), seed=24, drift_hz=0.1)
        x = self.base + art
        cleaned, info = LN.remove_lines(x, FS)
        on = slice(int(60 * FS), int(300 * FS))
        self.assertTrue(info['lines'])
        self.assertLessEqual(db(power((cleaned - self.base)[:, on]), power(art[:, on])), -8.0)

    def test_channels_without_the_line_are_bit_identical(self):
        art = comb(39.7, [3.0], on=(60, 300), seed=13)
        art[6:] = 0.0
        x = self.base + art
        cleaned, info = LN.remove_lines(x, FS)
        self.assertTrue(info['lines'])
        self.assertTrue(np.array_equal(cleaned[6:], x[6:]))
        on = slice(int(80 * FS), int(280 * FS))
        self.assertLessEqual(db(power((cleaned - self.base)[:6, on]), power(art[:6, on])), -10.0)

    def test_nothing_is_written_before_a_sharp_onset_or_after_the_end(self):
        n = int(FS * 900)
        base = eeg_like(n=n, seed=77)
        art = comb(39.7, [5.0], on=(300, 600), n=n, seed=78)
        cleaned, _ = LN.remove_lines(base + art, FS)
        err = cleaned - base
        ref = power(art[:, int(400 * FS):int(500 * FS)])
        before, first = slice(int(297 * FS), int(300 * FS)), slice(int(300 * FS), int(303 * FS))
        last, after = slice(int(597 * FS), int(600 * FS)), slice(int(600 * FS), int(603 * FS))
        for outside in (before, after):
            self.assertLessEqual(db(power(err[:, outside]), ref), -15.0, '선이 없는 곳에 선을 그려 넣었다')
        for inside in (first, last):
            self.assertLessEqual(db(power(err[:, inside]), ref), -5.0, '블록의 처음/마지막 3초가 지워지지 않았다')

    def test_a_line_that_runs_to_the_last_sample_is_removed_to_the_end(self):
        n = int(FS * 369) + 61                             # 64초 창·16초 간격에도, 1초 묶음에도 맞아떨어지지 않는 길이
        base = eeg_like(n=n, seed=3)
        art = comb(39.7, [3.0], on=(-5, 1e9), n=n, seed=4)
        cleaned, _ = LN.remove_lines(base + art, FS)
        last = slice(n - int(15 * FS), n - int(1 * FS))
        self.assertLessEqual(db(power((cleaned - base)[:, last]), power(art[:, last])), -10.0)
        tail = slice(n - int(0.45 * FS), n)                # 마지막 묶음에 들지 못한 나머지 표본
        self.assertLessEqual(db(power((cleaned - base)[:, tail]), power(art[:, tail])), -6.0)

    def test_big_bursts_marked_bad_do_not_spoil_the_removal(self):
        # 크롭이 잘라 낼 큰 잡음(수백 uV)이 선 구간에 끼어 있다. 그 표본을 bad 로 넘기면 선은 그대로 지워진다.
        rng = np.random.default_rng(55)
        art = comb(39.7, [1.0], on=(30, 330), seed=56)
        x = self.base + art
        bad = np.zeros(N, dtype=bool)
        for start in range(50, 320, 27):
            a = int(start * FS)
            x[:, a:a + int(1.5 * FS)] += 300e-6 * rng.standard_normal((N_CH, int(1.5 * FS)))
            bad[a - int(0.5 * FS):a + int(2.0 * FS)] = True
        cleaned, info = LN.remove_lines(x, FS, bad=bad)
        self.assertTrue(info['lines'])
        keep = ~bad
        keep[:int(40 * FS)] = False
        keep[int(320 * FS):] = False
        self.assertLessEqual(db(power((cleaned - x + art)[:, keep]), power(art[:, keep])), -8.0)

    def test_single_channel_noise_is_left_alone(self):
        # 채널이 하나면 순수한 잡음의 시차 결합도도 자주 0.4 를 넘는다(두 규칙을 다 끄면 20분에 2~7군데가 지워진다).
        # 옆 주파수와 견주는 규칙(Z_SURE)과 '혼자 선 선' 규칙이 저마다 혼자서도 이를 막아야 한다.
        alone_rule_off = dict(COH_ALONE=0.0, COH_FIRM=0.0, Z_ALONE=-99.0)
        for seed in (100, 101, 103):
            x = eeg_like(n_ch=1, n=int(FS * 1200), seed=seed)
            with self.subTest(seed=seed):
                cleaned, info = LN.remove_lines(x, FS)
                self.assertEqual(info['lines'], [])
                self.assertTrue(np.array_equal(cleaned, x))
            with self.subTest(seed=seed, only='neighbour comparison'), mock.patch.multiple(LN, **alone_rule_off):
                self.assertEqual(LN.remove_lines(x, FS)[1]['lines'], [])
            with self.subTest(seed=seed, only='lone-line rule'), mock.patch.object(LN, 'Z_SURE', -99.0):
                self.assertEqual(LN.remove_lines(x, FS)[1]['lines'], [])

    def test_a_short_weak_stretch_is_not_trusted(self):
        # 100초짜리 약한 선(결합도 0.5 안팎)은 우연과 가르기 어렵다: 3분은 이어지거나, 짧으면 아주 또렷해야(0.70) 한다.
        # ('혼자 선 선' 규칙을 꺼서, 길이 규칙만으로 걸러지는지 본다.)
        alone_rule_off = dict(COH_ALONE=0.0, COH_FIRM=0.0, Z_ALONE=-99.0)
        weak = self.base + comb(39.7, [0.15], on=(120, 220), seed=61)
        with mock.patch.multiple(LN, **alone_rule_off):
            cleaned, info = LN.remove_lines(weak, FS)
        self.assertEqual(info['lines'], [])
        self.assertTrue(np.array_equal(cleaned, weak))
        clear = self.base + comb(39.7, [1.0], on=(120, 220), seed=61)       # 짧아도 또렷하면 지운다
        _, info = LN.remove_lines(clear, FS)
        self.assertEqual(len(info['lines']), 1)
        self.assertLess(abs(info['lines'][0]['t_start'] - 120), 10)
        self.assertLess(abs(info['lines'][0]['t_end'] - 220), 10)

    def test_a_rhythm_on_a_harmonic_position_needs_a_firm_lock(self):
        # 20 Hz 자극(19.875·39.75 Hz)이 있고, 그 절반 자리(9.9375 Hz)에 놓인 것은 자극과 무관한 좁은 알파 리듬이다
        # (결맞음 시간 10초). 블록 전체로 평균하면 우연히 0.3~0.6 쯤 묶여 보일 수 있다: 16 Hz 아래는 0.65 를 넘어야 한다.
        art = comb(19.875, [3.0, 2.0], on=(40, 320), seed=70)
        for seed in (204, 206):
            with self.subTest(seed=seed):
                x = self.base + art + oscillator(9.9375, 10.0, 5.0, seed)
                cleaned, info = LN.remove_lines(x, FS)
                self.assertGreaterEqual(len(info['lines']), 2)
                self.assertTrue(all(l['freq'] > 16.0 for l in info['lines']), info['lines'])
                self.assertLess(band_power(cleaned - x, 8.0, 12.0), 1e-6 * band_power(x, 8.0, 12.0))

    def test_a_line_only_on_a_comb_finer_than_4_hz_is_left_alone(self):
        # 5 Hz 자극의 고조파(19.9~39.75 Hz)와, 그 절반(2.48 Hz)의 정수배에만 놓이는 7.45 Hz 선.
        # 기본 주파수를 4 Hz 아래로 잡으면 아무 주파수나 고조파가 되므로, 이 선은 자극과 묶이지 않는다.
        art = comb(4.96875, [0.0, 0.0, 0.0, 2.0, 1.5, 2.0, 1.0, 1.5], on=(40, 320), seed=65)
        lone = comb(7.453125, [5.0], on=(40, 320), seed=66)
        x = self.base + art + lone
        cleaned, info = LN.remove_lines(x, FS)
        self.assertGreaterEqual(len(info['lines']), 5)
        self.assertTrue(all(l['freq'] > 16.0 for l in info['lines']), info['lines'])
        self.assertLess(band_power(cleaned - x, 6.5, 8.5), 1e-6 * band_power(x, 6.5, 8.5))

    def test_refill_does_not_pull_in_a_neighbouring_rhythm(self):
        # 메울 뇌파는 0.3 Hz 옆에서 떠 온다. 바로 그 자리에 센 리듬(선은 아님)이 있으면 그쪽은 쓰지 않아야 한다 -
        # 쓰면 그 리듬의 파워가 선이 있던 자리로 옮겨 와 16 dB 짜리 봉우리가 새로 선다.
        truth = self.base + narrow_rhythm(40.0, 0.15, 6.0, seed=63)
        x = truth + comb(39.7, [3.0], on=(0, 361), seed=64)
        cleaned, info = LN.remove_lines(x, FS)
        self.assertTrue(all(abs(l['freq'] - 39.7) < 0.02 for l in info['lines']), info['lines'])
        self.assertLess(abs(peak_db(cleaned, 39.7) - peak_db(truth, 39.7)), 2.0)

    def test_nothing_at_or_above_50_hz_is_touched(self):
        mains = (comb(59.94, [40.0], on=(0, 361), seed=11) + comb(51.0, [3.0], on=(0, 361), seed=12)
                 + comb(50.02, [3.0], on=(0, 361), seed=25))
        x = self.base + mains
        cleaned, info = LN.remove_lines(x, FS)
        self.assertTrue(np.array_equal(cleaned, x))
        self.assertEqual(info['lines'], [])

    def test_nothing_is_written_into_a_line_free_head(self):
        # 선이 녹화 거의 전부에 걸쳐 있으면 구간 밖에서 바닥을 잴 수 없다. 그래도 선이 없는 머리 15초에는 손대지 않는다.
        n = int(FS * 600)
        base = eeg_like(n=n, seed=91)
        x = base + comb(39.7, [5.0], on=(15, 1e9), n=n, seed=92)
        cleaned, info = LN.remove_lines(x, FS)
        head = slice(0, int(10 * FS))
        self.assertTrue(np.array_equal(cleaned[:, head], x[:, head]), '선이 없는 머리 부분이 바뀌었다')
        self.assertEqual(len(info['lines']), 1)
        self.assertLess(abs(info['lines'][0]['t_start'] - 15), 4)

    def test_a_bad_stretch_beside_a_block_does_not_stretch_the_line(self):
        # 블록이 끝나고 10초 뒤(또는 시작 18초 전)의 잡음 구간. 잡음 구간은 양옆이 켜져 있을 때만 켜진 것으로 잇는다.
        n = int(FS * 900)
        base = eeg_like(n=n, seed=77)
        x = base + comb(39.7, [3.0], on=(300, 600), n=n, seed=78)
        for at in (610, 280):
            with self.subTest(bad_at=at):
                bad = np.zeros(n, dtype=bool)
                bad[int(at * FS):int((at + 2) * FS)] = True
                _, info = LN.remove_lines(x, FS, bad=bad)
                self.assertEqual(len(info['lines']), 1)
                self.assertLess(abs(info['lines'][0]['t_start'] - 300), 4, info['lines'])
                self.assertLess(abs(info['lines'][0]['t_end'] - 600), 4, info['lines'])

    def test_the_first_and_last_second_are_cleaned_like_the_rest(self):
        # 후보 주파수 격자(1/32 Hz) 한가운데의 선: 주파수 보정이 가장 크다. 그 보정이 녹화 양 끝에서 멈추면
        # 처음과 마지막 2초에 선이 5% 쯤 남는다(-13 dB).
        n = int(FS * 400)
        base = eeg_like(n=n, seed=93)
        art = comb(39.703125, [3.0], on=(-5, 1e9), n=n, seed=94)
        cleaned, _ = LN.remove_lines(base + art, FS)
        for name, sl in (('처음 1초', slice(0, int(FS))), ('마지막 1초', slice(n - int(FS), n))):
            with self.subTest(part=name):
                self.assertLessEqual(db(power((cleaned - base)[:, sl]), power(art[:, sl])), -16.0)

    def test_a_line_whose_strength_wobbles_with_breathing_is_not_copied_back(self):
        # 선의 세기가 호흡(0.33 Hz)에 따라 30% 흔들리면 선 양옆 0.33 Hz 에 옆띠가 선다. 메울 뇌파를 뜨는 자리(±0.3 Hz)가
        # 바로 거기라, 옆띠를 뇌파인 줄 알고 옮겨 오면 뺀 선이 3~5 dB 로 되살아난다.
        t = np.arange(N) / FS
        on = slice(int(40 * FS), int(320 * FS))
        for seed in (90, 91):
            with self.subTest(seed=seed):
                art = comb(39.76, [2.0], on=(30, 330), seed=seed) * (1 + 0.3 * np.sin(2 * np.pi * 0.33 * t))[None]
                x = self.base + art
                cleaned, _ = LN.remove_lines(x, FS)
                self.assertGreater(peak_db(x[:, on], 39.76), 15.0)
                self.assertLess(abs(peak_db(cleaned[:, on], 39.76)), 2.0)

    def test_a_fundamental_on_a_narrow_alpha_peak_never_costs_alpha(self):
        # 자극 기본 주파수(10 Hz, 3 uV)가 좁은 알파 봉우리(반치폭 0.5 Hz, 8 uV) 꼭대기에 선 경우. 선과 알파를
        # 확실히 가를 수 없으면 선을 남기고(대역 파워가 선만큼 높게 나온다), 지울 때는 알파를 깎지 않아야 한다.
        for seed in (3, 4, 5):
            with self.subTest(seed=seed):
                truth = self.base + bell_rhythm(10.0, 0.5, 8.0, seed)
                x = truth + comb(10.0, [3.0, 2.0, 1.5, 2.0], on=(0, 361), seed=seed + 50)
                cleaned, info = LN.remove_lines(x, FS)
                kept = band_power(cleaned, 9.5, 10.5) / band_power(truth, 9.5, 10.5)
                self.assertGreater(kept, 0.97, '알파 대역 파워가 3%% 넘게 줄었다 (%.3f)' % kept)
                self.assertLess(kept, band_power(x, 9.5, 10.5) / band_power(truth, 9.5, 10.5) + 0.01)
                for line in info['lines']:
                    if line['freq'] < 16.0:                # 16 Hz 아래에서는 7.5초보다 짧게 다듬지 않는다
                        self.assertGreaterEqual(line['track_s'], 7.5)
        self.assertTrue(all(l['freq'] > 16.0 for l in LN.remove_lines(
            self.base + bell_rhythm(10.0, 0.5, 8.0, 5) + comb(10.0, [0.0, 2.0, 1.5, 2.0], on=(0, 361), seed=55), FS)[1]['lines']))

    def test_the_edge_just_below_50_hz(self):
        # 49.9 Hz 위는 후보로도 보지 않는다(49.985 Hz 선은 남는다). 후보 범위를 넓혀 놓아도 50 Hz 이상은 빼지 않는다.
        x = self.base + comb(49.985, [3.0], on=(30, 330), seed=62)
        cleaned, info = LN.remove_lines(x, FS)
        self.assertTrue(np.array_equal(cleaned, x))
        y = self.base + comb(50.02, [3.0], on=(30, 330), seed=62)
        with mock.patch.object(LN, 'EDGE_HZ', -3.0):
            cleaned, info = LN.remove_lines(y, FS)
        self.assertTrue(np.array_equal(cleaned, y))
        self.assertEqual(info['lines'], [])

    def test_a_weak_stretch_of_the_device_line_counts_only_next_to_a_confirmed_one(self):
        # 장비 선(31.25 Hz)은 약하고 짧게도 나온다. 그런 구간은 이 녹화에서 그 선이 확정된 적이 있을 때만 같은 선으로 본다.
        n = int(FS * 600)
        base = eeg_like(n=n, seed=71)
        weak = comb(31.25, [0.12], on=(400, 500), n=n, seed=72)
        confirmed = comb(31.25, [0.4], on=(20, 300), n=n, seed=73)
        alone, info = LN.remove_lines(base + weak, FS)
        self.assertEqual(info['lines'], [])
        self.assertTrue(np.array_equal(alone, base + weak))
        _, info = LN.remove_lines(base + weak + confirmed, FS)
        self.assertEqual(len(info['lines']), 2, info['lines'])
        self.assertTrue(any(l['t_start'] > 350 for l in info['lines']), info['lines'])

    def test_input_is_not_modified_and_the_result_is_deterministic(self):
        x = self.base + comb(39.7, [2.0], on=(60, 300), seed=13)
        keep = x.copy()
        a, _ = LN.remove_lines(x, FS)
        b, _ = LN.remove_lines(x, FS)
        self.assertTrue(np.array_equal(x, keep))
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, x))

    def test_degenerate_inputs_do_not_crash(self):
        cases = {
            '3초': self.base[:, :int(3 * FS)],
            '20초': self.base[:, :int(20 * FS)],
            '채널 1개': self.base[:1],
            '홀수 길이': self.base[:, :int(130 * FS) + 1],
            '전부 0': np.zeros((N_CH, int(130 * FS))),
            'DC 오프셋': self.base + 1e-3,
            '전부 bad': self.base,
        }
        flat = self.base.copy()
        flat[3] = 0.0
        cases['평평한 채널'] = flat
        for name, x in cases.items():
            with self.subTest(case=name):
                bad = np.ones(x.shape[1], dtype=bool) if name == '전부 bad' else None
                cleaned, info = LN.remove_lines(x, FS, bad=bad)
                self.assertEqual(cleaned.shape, x.shape)
                self.assertTrue(np.isfinite(cleaned).all())
                self.assertIn('lines', info)
        short, info = LN.remove_lines(self.base[:, :int(20 * FS)], FS)
        self.assertEqual(info['skipped'], 'too short')

    def test_info_describes_what_was_removed(self):
        x = self.base + comb(39.7, [2.0], on=(60, 300), seed=14)
        _, info = LN.remove_lines(x, FS)
        self.assertTrue(info['lines'])
        for line in info['lines']:
            for key in ('freq', 't_start', 't_end', 'n_channels', 'max_db', 'coherence', 'z', 'rms_uv'):
                self.assertIn(key, line)
            self.assertGreaterEqual(line['freq'], 2.0)
            self.assertLess(line['freq'], 50.0)
            self.assertLess(abs(line['t_start'] - 60), 12)
            self.assertLess(abs(line['t_end'] - 300), 12)
        text = LN.describe(info)
        self.assertIn('39.7', text)
        text.encode('cp949')                               # 한국어 Windows 의 리다이렉트된 stdout 에 쓸 수 있어야 한다


def make_rows(seed=20, minutes=5, line=None, burst_at=None):
    """BrainFlow csv 와 같은 32열 배열(uV). EEG 열에는 수천 uV 의 DC 가 얹혀 있다."""
    n = int(FS * 60 * minutes)
    rng = np.random.default_rng(seed)
    rows = np.zeros((n, 32))
    rows[:, 0] = np.arange(n) % 256
    eeg = eeg_like(15, n, seed) * 1e6
    if line is not None:
        eeg[[i for i in range(15) if i not in (7, 14)]] += line(n) * 1e6
    for at in ([] if burst_at is None else np.atleast_1d(burst_at)):
        a = int(at * FS)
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
        self.assertLessEqual(db(power(removed[on] - injected[on]), power(injected[on])), -10.0)
        self.assertTrue(any('39.7' in str(m) for m in log), log)

    def test_rows_without_lines_come_back_as_the_same_object(self):
        rows = make_rows(seed=22)
        log = []
        self.assertIs(LN.strip_line_noise_rows(rows, self.EEG_COLS, FS, log=log.append), rows)
        self.assertEqual(len(log), 1, '지울 것이 없었다는 것도 한 줄 남긴다')

    def test_rows_marked_bad_are_kept_out_of_the_estimate(self):
        rows = make_rows(line=self.line, burst_at=150.0)
        bad = np.zeros(len(rows), dtype=bool)
        bad[int(149 * FS):int(153 * FS)] = True
        out = LN.strip_line_noise_rows(rows, self.EEG_COLS, FS, log=lambda m: None, bad=bad)
        removed = (rows[:, self.EEG_COLS] - out[:, self.EEG_COLS]) * 1e-6
        injected = self.line(len(rows)).T
        for on in (slice(int(60 * FS), int(145 * FS)), slice(int(157 * FS), int(240 * FS))):
            self.assertLessEqual(db(power(removed[on] - injected[on]), power(injected[on])), -10.0)

    def test_saturation_inside_rows_marked_bad_does_not_spoil_the_rest(self):
        # 전극이 떨어져 증폭기 끝값(187500 uV)에 붙은 4초 구간 셋. 그대로 거르면 계단이 필터를 타고 번져
        # 녹화 전체에서 선을 놓친다(잘려 나갈 구간을 양 끝을 잇는 직선으로 바꿔 놓고 거르는 이유).
        rows = make_rows(line=self.line)
        bad = np.zeros(len(rows), dtype=bool)
        for start in (100, 149, 190):
            a, b = int(start * FS), int((start + 4) * FS)
            rows[a:b, 1:16] = 187500.0
            bad[a - 62:b + 62] = True
        out = LN.strip_line_noise_rows(rows, self.EEG_COLS, FS, log=lambda m: None, bad=bad)
        removed = (rows[:, self.EEG_COLS] - out[:, self.EEG_COLS]) * 1e-6
        injected = self.line(len(rows)).T
        keep = ~bad
        keep[:int(60 * FS)] = False
        keep[int(240 * FS):] = False
        self.assertLessEqual(db(power(removed[keep] - injected[keep]), power(injected[keep])), -10.0)

    def test_a_protected_row_inside_a_burst_is_not_an_anchor(self):
        # 크롭은 잡음 구간 안의 트리거 행을 지키려고 그 한 줄을 남긴다. 그 값이 증폭기 끝값이면, 잘려 나갈 구간을
        # 직선으로 이을 때 닻이 되어 앞뒤 수십 초의 추정을 망친다. 그런 조각은 추정에 쓰지 않는다.
        rows = make_rows(line=self.line, burst_at=150.0)
        bad = np.zeros(len(rows), dtype=bool)
        bad[int(149 * FS):int(153 * FS)] = True
        kept_row = int(150.5 * FS)
        bad[kept_row] = False
        rows[kept_row, 1:16] = 187500.0
        out = LN.strip_line_noise_rows(rows, self.EEG_COLS, FS, log=lambda m: None, bad=bad)
        removed = (rows[:, self.EEG_COLS] - out[:, self.EEG_COLS]) * 1e-6
        injected = self.line(len(rows)).T
        near = np.r_[int(130 * FS):int(148.5 * FS), int(153.5 * FS):int(172 * FS)]
        self.assertLessEqual(db(power(removed[near] - injected[near]), power(injected[near])), -15.0)

    def test_a_message_the_stream_cannot_encode_arrives_escaped(self):
        # 한글을 쓸 수 없는 스트림: 로그가 예외를 던지면 같은 내용을 ASCII 로 바꿔 한 번 더 보낸다.
        got = []

        def ascii_only(msg):
            msg.encode('ascii')
            got.append(msg)

        rows = make_rows(line=self.line)
        out = LN.strip_line_noise_rows(rows, self.EEG_COLS, FS, log=ascii_only)
        self.assertIsNot(out, rows)
        self.assertEqual(len(got), 1)
        self.assertTrue(got[0].startswith('[LINE]'))
        self.assertIn('39.7', got[0])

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

    def test_a_logger_that_raises_neither_kills_the_analysis_nor_discards_the_result(self):
        # 한국어 Windows 에서 stdout 을 파일·파이프로 돌리면 cp949 가 되고, 쓸 수 없는 글자를 만나면 print 가 죽는다.
        def broken(msg):
            raise UnicodeEncodeError('cp949', msg, 0, 1, 'illegal multibyte sequence')

        rows = make_rows(line=self.line)
        out = LN.strip_line_noise_rows(rows, self.EEG_COLS, FS, log=broken)
        self.assertIsNot(out, rows, '로그가 실패했다고 지운 결과를 버렸다')
        with mock.patch.object(LN, 'remove_lines', side_effect=RuntimeError('boom')):
            self.assertIs(LN.strip_line_noise_rows(rows, self.EEG_COLS, FS, log=broken), rows)

    def test_every_log_message_can_be_written_to_a_cp949_stream(self):
        rows = make_rows(line=self.line)
        log = []
        LN.strip_line_noise_rows(rows, self.EEG_COLS, FS, log=log.append)                       # 지움
        LN.strip_line_noise_rows(make_rows(seed=22), self.EEG_COLS, FS, log=log.append)         # 지울 것 없음
        LN.strip_line_noise_rows(rows[:int(60 * FS)], self.EEG_COLS, FS, log=log.append)        # 짧음
        with mock.patch.object(LN, 'remove_lines', side_effect=RuntimeError('boom')):
            LN.strip_line_noise_rows(rows, self.EEG_COLS, FS, log=log.append)                   # 실패
        with mock.patch.dict(os.environ, {LN.ENV_SWITCH: '0'}):
            LN.strip_line_noise_rows(rows, self.EEG_COLS, FS, log=log.append)                   # 꺼짐
        nan = rows.copy()
        nan[1000, 3] = np.nan
        LN.strip_line_noise_rows(nan, self.EEG_COLS, FS, log=log.append)                        # NaN
        self.assertEqual(len(log), 6, log)
        for m in log:
            self.assertTrue(m.startswith('[LINE]'), m)
            m.encode('cp949')
        self.assertIn('숫자가 아닌 값', log[5])
        self.assertIn('boom', log[3])

    def test_non_finite_rows_are_passed_through(self):
        rows = make_rows(line=self.line)
        rows[1000, 3] = np.nan
        out = LN.strip_line_noise_rows(rows, self.EEG_COLS, FS, log=lambda m: None)
        self.assertIs(out, rows)


class AutoCropTest(unittest.TestCase):
    """auto_crop_csv 는 크롭 전에 선을 지우고, 그 밖의 동작(무엇을 자르는지 포함)은 그대로다."""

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

    def test_line_is_gone_from_the_cropped_copy_and_the_cut_is_as_before(self):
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

        def line_db(a, seg):
            x = a[seg][:, cols].T
            x = x - x.mean(axis=1, keepdims=True)
            spec = np.abs(np.fft.rfft(x * np.hanning(x.shape[1]), axis=1)) ** 2
            f = np.fft.rfftfreq(x.shape[1], 1 / FS)
            peak = spec[:, (f > 39.6) & (f < 39.8)].max(axis=1)
            floor = np.median(spec[:, (f > 38.5) & (f < 41) & ((f < 39.4) | (f > 40.0))], axis=1)
            return float(np.median(10 * np.log10(peak / floor)))

        # 이음매 앞쪽과 뒤쪽 모두에서 선이 사라져야 한다(크롭 뒤에 지우면 이음매에서 위상이 끊겨 남는다)
        for seg in (slice(int(40 * FS), int(140 * FS)), slice(int(160 * FS), int(260 * FS))):
            self.assertGreater(line_db(out_off, seg), 20.0, '끈 상태에서는 선이 남아 있어야 한다')
            self.assertLess(line_db(out, seg), 12.0)
        other = [c for c in range(32) if c not in cols]
        self.assertTrue(np.array_equal(out[:, other], out_off[:, other]))

    def test_lines_are_removed_before_the_cut(self):
        # 잡음 묶음이 22초마다 있으면 크롭 뒤에는 20초마다 선의 위상이 끊긴다. 자른 뒤에 지우면 이음매마다 찌꺼기가
        # 남으므로, 자르기 전에 지운 결과여야 이음매를 가로질러서도 선이 없다.
        def line(n):
            return comb(39.7, [3.0], on=(10, 290), n=n, seed=46)

        rows = np.round(make_rows(seed=47, line=line, burst_at=[30 + 22 * k for k in range(11)]), 6)
        spans, _, out = self.run_crop(rows)
        with mock.patch.dict(os.environ, {LN.ENV_SWITCH: '0'}):
            spans_off, _, out_off = self.run_crop(rows)
        self.assertEqual(len(spans), 11)
        self.assertEqual(spans, spans_off)
        cols = WrapperTest.EEG_COLS

        def line_db(a):
            x = a[int(20 * FS):int(250 * FS), cols].T
            nper = int(8 * FS)
            segs = [x[:, i:i + nper] for i in range(0, x.shape[1] - nper + 1, nper // 2)]
            spec = np.mean([np.abs(np.fft.rfft((g - g.mean(axis=1, keepdims=True)) * np.hanning(nper), axis=1)) ** 2
                            for g in segs], axis=0)
            f = np.fft.rfftfreq(nper, 1 / FS)
            peak = spec[:, (f > 39.5) & (f < 39.9)].max(axis=1)
            floor = np.median(spec[:, (f > 37.5) & (f < 42) & ((f < 39.2) | (f > 40.2))], axis=1)
            return float(np.median(10 * np.log10(peak / floor)))

        self.assertGreater(line_db(out_off), 15.0, '끈 상태에서는 선이 남아 있어야 한다')
        self.assertLess(line_db(out), 6.0)

    def test_the_cut_is_decided_on_the_recording_as_it_came(self):
        # 선을 지운 신호로 잘라 낼 곳을 정하면 기울기 문턱(중앙값 + k*MAD)이 내려가 크롭이 달라진다.
        # 원신호에서 문턱 바로 아래인 급변은 선을 지워도 잘리지 않아야 한다.
        from utils.eeg.eeg_analysis import auto_crop

        def line(n):
            return comb(39.7, [12.0], on=(20, 280), n=n, seed=43)

        rows = np.round(make_rows(seed=44, line=line), 6)
        seen = []
        real = auto_crop.detect_noise

        def spy(arr, *a, **k):
            seen.append(arr.copy())
            return real(arr, *a, **k)

        with mock.patch.object(auto_crop, 'detect_noise', side_effect=spy):
            self.run_crop(rows)
        self.assertEqual(len(seen), 1)
        self.assertTrue(np.array_equal(seen[0], rows), '잡음 판정에 원신호가 아닌 것이 들어갔다')


if __name__ == '__main__':
    unittest.main()
