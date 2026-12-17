import os
import pyhrv
import biosppy

import warnings
import matplotlib.cbook
import matplotlib as mpl

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import pyhrv.time_domain as td
import pyhrv.frequency_domain as fd
from scipy.ndimage import median_filter
from matplotlib.projections import register_projection

from matplotlib.ticker import FixedLocator, LogFormatter, ScalarFormatter
from matplotlib.scale import FuncScale


######################## Custom Import ########################
from .charts.radar_chart import radar_chart, MIN_COMPARE_NNI
from .charts.heart_rate_heatplot import heart_rate_heatplot
from .beats import (correct_beats, difference_stats, refine_rpeaks, rmssd_curve,
                    legacy as hrv_legacy)
###############################################################

sns.set()
sns.set_palette("muted")
warnings.filterwarnings("ignore", category=matplotlib.MatplotlibDeprecationWarning)


def remove_noise_beats(filtered, rpeaks, sfreq, corr_min=0.5,
                       amp_lo=0.25, amp_hi=4.0, max_bad_frac=0.3):
    """Template 상관 + R 진폭으로 노이즈 위의 가짜 R-peak 를 제거한다.

    센서 접촉 불량 구간에서는 QRS 가 아예 없는데도 검출기가 노이즈 위에
    그럴듯한 간격의 가짜 피크를 찍는다. interval 값만 보는 보정으로는 이런
    구간을 거를 수 없으므로, 각 비트 파형을 중앙값 template 과 비교해
    상관이 낮거나(모양이 QRS 가 아님) R 진폭이 비정상인 피크를 먼저 제거한다.
    제거 후 남는 긴 구멍은 correct_rpeak_artifacts 의 valid 마스크가 제외한다.

    비정상 비트가 max_bad_frac 를 넘으면 template 자체를 신뢰할 수 없으므로
    아무것도 제거하지 않는다 (기록 전체가 이상한 경우 안전장치).

    Returns (rpeaks_kept, n_removed)
    """
    rpeaks = np.asarray(rpeaks, dtype=int)
    before = int(0.2 * sfreq)
    after = int(0.4 * sfreq)
    ok_win = (rpeaks - before >= 0) & (rpeaks + after < len(filtered))
    if ok_win.sum() < 10:
        return rpeaks, 0
    idx = np.where(ok_win)[0]

    beats = np.stack([filtered[r - before: r + after] for r in rpeaks[idx]])
    beats = beats - beats.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(beats, axis=1)
    norm[norm == 0] = 1e-12
    beats = beats / norm[:, None]
    template = np.median(beats, axis=0)
    template = template - template.mean()
    template = template / max(np.linalg.norm(template), 1e-12)
    corr = beats @ template

    amp = np.abs(filtered[rpeaks[idx]])
    med_amp = np.median(amp)
    bad = (corr < corr_min) | (amp < amp_lo * med_amp) | (amp > amp_hi * med_amp)

    if bad.mean() > max_bad_frac:
        print(f'[SQI] 비정상 비트 {100 * bad.mean():.0f}% -> template 신뢰 불가, SQI 생략')
        return rpeaks, 0

    keep = np.ones(len(rpeaks), dtype=bool)
    keep[idx[bad]] = False
    return rpeaks[keep], int(bad.sum())


def correct_rpeak_artifacts(rpeaks, sfreq, dev_ms=250.0, local_window=11,
                            max_insert=2, nni_min=300.0, nni_max=2000.0):
    """R-peak 시각(ms) 수준의 아티팩트 보정 (Kubios threshold 방식 유사).

    국소 중앙값(local_window-beat rolling median) 대비 |RR - median| > dev_ms 인
    interval 을 아티팩트로 보고, 유형별로 보정한다:
      - extra  : 짧은 interval 쌍의 합 ~ median      -> 가운데 가짜 피크 삭제
      - missed : RR ~ k*median (k-1 <= max_insert)   -> 놓친 피크 삽입
      - ectopic: 반대 부호 short-long 쌍의 합이 정상 2박자 -> 피크 재배치

    보정할 수 없는 구간(장시간 노이즈, 센서 dropout 등)은 valid 마스크에서
    제외하기만 하고 가짜 비트를 만들어내지 않는다. max_insert 를 제한하는
    이유도 같다: 검출기가 길게 놓친 구간을 등간격 가짜 비트로 채우면 RMSSD 가
    실제보다 작아진다.

    Returns
    -------
    t_ms : (n_peaks,) 보정된 R-peak 시각 (ms, float)
    valid : (n_peaks-1,) bool, 사용 가능한 NN interval 마스크
    n_fixed : 보정 횟수
    """
    t = np.asarray(rpeaks, dtype=float) / float(sfreq) * 1000.0
    if len(t) < local_window:
        rr = np.diff(t)
        return t, (rr >= nni_min) & (rr <= nni_max), 0

    banned = []          # 보정 실패로 제외 확정된 interval 의 시작 시각(ms)
    n_fixed = 0
    for _ in range(2 * len(t)):
        rr = np.diff(t)
        med = median_filter(rr, size=local_window, mode='nearest')
        dev = rr - med
        bad = np.abs(dev) > dev_ms
        for b in banned:
            j = int(np.searchsorted(t, b))
            if j < len(bad) and abs(t[j] - b) < 1e-6:
                bad[j] = False
        if not bad.any():
            break
        i = int(np.argmax(np.abs(dev) * bad))   # 가장 심한 아티팩트부터 처리

        fixed = False
        if dev[i] < 0:
            # extra beat: 가짜 피크가 정상 interval 을 둘로 쪼갠 경우 -> 병합
            if i + 1 < len(rr) and abs(rr[i] + rr[i + 1] - med[i]) <= dev_ms:
                t = np.delete(t, i + 1)
                fixed = True
            elif i >= 1 and abs(rr[i - 1] + rr[i] - med[i]) <= dev_ms:
                t = np.delete(t, i)
                fixed = True
        else:
            # missed beat: 피크를 놓쳐 interval 이 k배로 늘어난 경우 -> 삽입
            k = int(round(rr[i] / max(med[i], 1.0)))
            if 2 <= k <= max_insert + 1 and abs(rr[i] / k - med[i]) <= dev_ms:
                t = np.insert(t, i + 1, t[i] + np.arange(1, k) * rr[i] / k)
                fixed = True
        if not fixed:
            # ectopic/misaligned: 반대 부호 쌍만 재배치 (정상 RSA 는 같은 부호로
            # 천천히 변하므로 건드리지 않는다)
            for a, b2 in ((i, i + 1), (i - 1, i)):
                if 0 <= a and b2 < len(rr) and dev[a] * dev[b2] < 0:
                    pair_sum = rr[a] + rr[b2]
                    if abs(pair_sum - (med[a] + med[b2])) <= dev_ms:
                        t[a + 1] = t[a] + pair_sum / 2.0
                        fixed = True
                        break

        if fixed:
            n_fixed += 1
        else:
            banned.append(t[i])

    # 2차 보정: 보상성 휴지를 동반한 조기박동(PAC/PVC) 쌍.
    # 고정 임계값(dev_ms)보다 작은 편차라도, 국소 변동성(MAD) 대비 뚜렷한
    # 반대부호 short-long 쌍이면서 합이 정상 2박자에 가까우면 이소성 박동으로
    # 보고 재배치한다. 정상 RSA 는 여러 박자에 걸쳐 천천히 변하므로 한 박자
    # 만에 반대부호로 튀는 쌍과 구분된다.
    for _ in range(len(t)):
        rr = np.diff(t)
        med = median_filter(rr, size=local_window, mode='nearest')
        dev = rr - med
        scale = 1.4826 * median_filter(np.abs(dev), size=91, mode='nearest')
        thr = np.clip(3.5 * scale, 100.0, dev_ms)
        cand = np.where((dev[:-1] * dev[1:] < 0) &
                        (np.abs(dev[:-1]) > thr[:-1]) &
                        (np.abs(dev[1:]) > thr[1:]))[0]
        cand = [i for i in cand
                if abs(rr[i] + rr[i + 1] - (med[i] + med[i + 1])) <= dev_ms]
        if not cand:
            break
        i = max(cand, key=lambda j: abs(dev[j]) + abs(dev[j + 1]))
        t[i + 1] = t[i] + (rr[i] + rr[i + 1]) / 2.0
        n_fixed += 1

    rr = np.diff(t)
    med = median_filter(rr, size=local_window, mode='nearest')
    valid = (np.abs(rr - med) <= dev_ms) & (rr >= nni_min) & (rr <= nni_max)
    return t, valid, n_fixed


class ECGFeatureExtractor:
    def __init__(
            self,
            data_path,
            save_path,
            sfreq=125,
            age=18,
            sex='male'
    ):
        self.data_path = data_path
        self.save_path = save_path
        self.sfreq = sfreq
        self.age = age
        self.sex= sex

        data = pd.read_csv(data_path)

        trigger = data.iloc[:, 1]
        filtered_trigger = np.where(trigger > 0)[0]
        self.rows = data.shape[0]
        ecg = data.iloc[:, 0]

        self.filtered_trigger = filtered_trigger
        self.ecg = ecg

    def get_image_encoder(self, tmp_name):
        import base64
        with open(tmp_name, 'rb') as f:
            im_bytes = f.read()
        im_b64 = base64.b64encode(im_bytes).decode("utf8")
        return im_b64

    def extract(self):
        from utils.phase_defs import PHASE_SETS, PHASE_TITLES, phase_names

        n_markers = len(self.filtered_trigger)
        nni, rmssd = self.whole()

        # phase 구성은 마커 개수로만 정한다. EEG·프론트와 같은 규칙
        # (phase_defs.phase_names): 6 이면 6-phase, 그 밖에는 9-phase 순서의
        # 앞 min(n, 9) 개. 2/4/7/8 은 중간에 끝난 세션으로 보고 앞에서부터 그
        # 개수만큼의 phase 를 계산한다. 예전에는 가까운 아래 모드로 잘랐는데
        # (4 -> 3-phase, 7+ -> 5) EEG 는 마커 개수만큼 나눠서, 한 세션 안에서
        # HRV 와 EEG 의 구간 정의가 서로 달랐다.
        names = phase_names(n_markers)
        if n_markers > len(names):
            ignored_min = ', '.join('%.1f' % (t / 7500)
                                    for t in self.filtered_trigger[len(names):])
            print(f'[ECG] 경고: 마커가 {n_markers}개입니다. 앞 {len(names)}개만 쓰고 '
                  f'나머지 {n_markers - len(names)}개(첫 마커 기준 {ignored_min}분)는 '
                  f'무시합니다. 마지막 phase({names[-1]})가 녹화 끝까지 갑니다.')

        # 서버 5-phase 계약 키는 항상 존재해야 한다 (없는 phase 는 빈 dict —
        # 구버전 서버가 .get() 없이 읽는 키가 있어 비워서라도 보낸다).
        sample = {'nni': nni, 'rmssd': rmssd}
        for key in PHASE_SETS[5]:
            sample[key] = {}

        for i, key in enumerate(names):
            title = PHASE_TITLES[key]
            # 그 세션의 마지막 phase 는 뒤에 마커가 더 있어도 녹화 끝까지 간다.
            # 구버전 recovery2() 의 스퓨리어스 트리거 방어를 일반화한 것이다:
            # 5-phase 의 recovery2 는 여전히 마지막이라 결과가 같고, 9-phase 의
            # recovery2 는 중간 구간이라 다음 마커에서 끝난다.
            hrv, psd = self._phase_hrv(i, title, to_end=(i == len(names) - 1))
            hrv.update({
                'psd': psd,
                'heart_rate': self.get_image_encoder(
                    os.path.join(self.save_path, 'fig1_%s.png' % title)),
                'comparison': self.get_image_encoder(
                    os.path.join(self.save_path, 'fig2_%s.png' % title)),
            })
            sample[key] = hrv

        # 분 단위 목록도 실제로 쓴 마커만 돌려준다. EEG 가 이 목록의 길이로
        # phase 를 세므로, 무시한 마커까지 돌려주면 HRV 와 구간이 어긋난다.
        self.filtered_trigger //= 7500
        return sample, self.filtered_trigger[:len(names)].tolist()

    def _phase_hrv(self, i, title, to_end=False):
        """i번째 phase 구간의 HRV. 구간 = [trigger[i], trigger[i+1] 또는 끝).

        예전의 baseline()~recovery2() 메서드 다섯 개를 일반화한 것이다.
        cleaned CSV 는 첫 트리거가 0행에 오도록 잘려 있어(clean_up.py)
        trigger[0] == 0 이므로 baseline 도 같은 식으로 계산된다.
        to_end 면 이후 트리거를 무시하고 녹화 끝까지 자른다 (그 세션의 마지막
        phase — 마커가 9개를 넘어 뒤 마커를 버린 경우에도 끝까지 간다).
        """
        print(title.lower())
        start = self.filtered_trigger[i] if i > 0 else 0
        if to_end:
            end = len(self.ecg)
        else:
            end = (self.filtered_trigger[i + 1]
                   if len(self.filtered_trigger) > i + 1 else len(self.ecg))
        return self.feature_extract(self.ecg[start:end], phase=title)

    def _beats(self, filtered_ecg, rpeaks, label, legacy=False):
        """검출된 R-peak -> (보정된 시각 t_ms, 쓸 수 있는 간격 valid, 쓸 수 있는 연속 차 diff_ok).

        노이즈 위 가짜 피크 제거 -> R-peak 시각을 표본 사이까지 다듬기 -> 아티팩트 보정(beats.py).
        legacy=True 면 이전 계산이고 diff_ok 는 None 이다: 8 ms 격자, 250 ms 허용폭, 그리고 RMSSD 를 유효 간격
        목록의 이웃끼리(제외된 간격을 건너뛰고) 구한다. ONECLICK_HRV_LEGACY=1 이거나 새 계산이 값을 내지
        못했을 때 whole() 과 feature_extract() 가 그렇게 부른다.
        """
        detected = np.asarray(rpeaks)
        rpeaks, n_noise = remove_noise_beats(filtered_ecg, rpeaks, self.sfreq)
        if legacy:
            t_ms, valid, n_fixed = correct_rpeak_artifacts(rpeaks, self.sfreq)
            print(f'[{label}] beats={len(rpeaks)}, noise_removed={n_noise}, fixed={n_fixed}, '
                  f'excluded={100 * (1 - valid.mean()):.2f}%')
            return t_ms, valid, None
        # 잡음으로 지운 검출의 자리도 넘긴다: 그 근처에서만 '연달아 놓친 박동' 규칙을 쓴다(beats._local)
        t_ms, valid, n_fixed, info = correct_beats(refine_rpeaks(filtered_ecg, rpeaks), self.sfreq,
                                                   removed=np.setdiff1d(detected, rpeaks))
        diff_ok = info['diff_ok']
        print(f'[{label}] beats={len(rpeaks)}, noise_removed={n_noise}, fixed={n_fixed} '
              f"(inserted={info['n_inserted']}, deleted={info['n_deleted']}, moved={info['n_moved']}), "
              f'excluded={100 * (1 - valid.mean()):.2f}%, '
              f'differences_used={100 * diff_ok.mean() if diff_ok.size else 0:.2f}%')
        return t_ms, valid, diff_ok

    @staticmethod
    def _difference_stats(t_ms, diff_ok, label):
        """RMSSD·SDSD·NN50·pNN50 을 실제로 검출된, 정말 이웃한 박동끼리의 연속 차만으로 구한다 -> dict 또는 None.

        pyhrv 에 NN 목록을 넘기면 제외된 간격을 건너뛴 두 간격의 차와, 끼워 넣거나 옮긴 박동이 낀 차까지 들어간다.
        None 이면 호출한 쪽이 이전 방식(NN 목록의 이웃 차, pyhrv)으로 구한다: 이전 계산(ONECLICK_HRV_LEGACY=1)
        이거나, 쓸 수 있는 연속 차가 2개도 안 되는 구간(잡음뿐)이다. 그런 구간에서도 예외를 내지 않는다 -
        HRV 가 예외로 통째로 빠지면 EEG 가 phase 구분을 잃는다(main.py).
        """
        if diff_ok is None:
            return None
        diffs = np.diff(np.diff(t_ms))[diff_ok]
        if diffs.size < 2:
            print(f'[{label}] 쓸 수 있는 연속 차가 {diffs.size}개뿐 -> RMSSD·SDSD·pNN50 을 NN 목록의 이웃 차로 구함(이전 방식)')
            return None
        return difference_stats(diffs)

    def _rest_stats(self, n_first):
        """Baseline 의 비교 대상 'Rest'(전체 NN 목록에서 앞 n_first 개를 뺀 나머지)의 연속 차 값. 없으면 None."""
        beats = getattr(self, 'whole_beats', None)
        if beats is None:
            return None
        t_ms, valid, diff_ok = beats
        if valid.sum() - n_first < MIN_COMPARE_NNI:
            return None                           # 비교할 것이 없다(마커가 하나뿐인 세션 등): radar 는 기준만 그린다
        rank = np.cumsum(valid) - 1               # 간격마다: 유효한 간격 가운데 몇 번째인가(0부터)
        return self._difference_stats(t_ms, diff_ok & (rank[:-1] >= n_first), 'Rest')

    def whole(self):
        _, filtered_ecg, rpeaks = biosppy.signals.ecg.ecg(self.ecg, show=False, sampling_rate=self.sfreq)[:3]

        self.whole_beats = None
        if not hrv_legacy():
            # 새 계산이 실패하거나 NN 간격을 남기지 못하면(잡음뿐인 녹화) 이전 계산으로 구한다. 여기서 예외가
            # 나가면 main.py 가 HRV 를 통째로 건너뛰고 EEG 는 phase 구분을 잃는다. 빈 NNI 는 화면이 그리지 못한다.
            try:
                t_ms, valid, diff_ok = self._beats(filtered_ecg, rpeaks, 'whole')
                # RMSSD 시간 경과: 실제로 이웃한 박동의 연속 차만, 창 양 끝을 완만하게, 녹화 처음부터 끝까지
                # [시각(초), 값] 으로(beats.rmssd_curve; 양 끝 2.5분은 녹화 안에 든 부분만 쓴 창). 이전 계산은
                # 아래처럼 값만 있는 목록(첫 점 = 2.5분)이고, 화면은 둘을 구분해 그린다.
                rmssd = rmssd_curve(t_ms, valid, diff_ok, len(self.ecg), self.sfreq)
                if valid.sum() >= 2:
                    self.whole_beats = (t_ms, valid, diff_ok)
                    # NNI 는 0.1 ms 까지만 보낸다(표본 사이까지 다듬은 값이라 자릿수가 길다)
                    self.whole_nni = np.round(np.diff(t_ms)[valid], 1).tolist()
                    return self.whole_nni, rmssd
                why = 'NN 간격이 남지 않음'
            except Exception as e:  # noqa: BLE001
                why = f'{type(e).__name__}: {e}'
            print(f'[whole] 새 계산으로 구하지 못해 이전 계산으로 구함 ({why})')

        # ── 아래는 이전 계산(ONECLICK_HRV_LEGACY=1, 또는 새 계산이 값을 내지 못한 녹화) ──
        t_ms, valid, _ = self._beats(filtered_ecg, rpeaks, 'whole', legacy=True)
        nni_all = np.diff(t_ms)
        self.whole_nni = nni_all[valid].tolist()

        # 보정된 R-peak 위치 (샘플 단위, 윈도우 분할용)
        rpeaks_corr = t_ms * self.sfreq / 1000.0

        # sliding RMSSD
        window_size = int(self.sfreq * 300)  # 5 min
        step_size = int(self.sfreq * 10)  # 10 sec

        start_idx, end_idx = 0, window_size
        trigger_idx = 0
        rmssd = []
        trigger_list = []

        signal_len = len(self.ecg)  # or len(filtered_ecg) if same length

        while end_idx <= signal_len:
            # trigger가 처음 들어간 시점 탐지
            if (trigger_idx < len(self.filtered_trigger)) and (self.filtered_trigger[trigger_idx] <= start_idx):
                trigger_idx += 1
                trigger_list.append(trigger_idx)
            else:
                trigger_list.append(0)

            # pick corrected rpeaks inside this window
            left = np.searchsorted(rpeaks_corr, start_idx, side='left')
            right = np.searchsorted(rpeaks_corr, end_idx, side='left')

            # RMSSD from window intervals (피크 left..right-1 사이의 interval 은
            # nni_all[left:right-1] 이고, valid 한 것만 사용)
            if right - left >= 3:
                nni_win = nni_all[left:right - 1][valid[left:right - 1]]

                if len(nni_win) >= 2:
                    rmssd_val = np.sqrt(np.mean(np.diff(nni_win) ** 2))
                else:
                    rmssd_val = np.nan
            else:
                rmssd_val = np.nan

            rmssd.append(rmssd_val)

            start_idx += step_size
            end_idx += step_size

        # original code tried to overwrite last trigger entry
        if len(trigger_list) > 0:
            trigger_list[-1] = trigger_idx

        return self.whole_nni, rmssd

    def feature_extract(self, ecg, whole=False, phase=''):
        # R-peak 검출: biosppy 기본 파이프라인 (FIR 0.67-45Hz bandpass +
        # Hamilton segmenter + local-max 보정). 이전에 쓰던
        # mne.preprocessing.find_ecg_events 는 MEG/EEG 심장 아티팩트 탐지용이라
        # 노이즈 구간에서 비트를 통째로 놓쳐 RMSSD 가 크게 부풀었다.
        _, filtered_ecg, rpeaks = biosppy.signals.ecg.ecg(ecg, show=False, sampling_rate=self.sfreq)[:3]

        if not hrv_legacy():
            # 새 계산이 값을 내지 못하는 구간(잡음뿐이라 쓸 박동이 남지 않는 등)은 이전 계산으로 구한다.
            # 여기서 예외가 나가면 main.py 가 HRV 를 통째로 건너뛰고 EEG 는 phase 구분을 잃는다.
            # 유한하지 않은 값은 서버가 받지 못한다.
            try:
                out = self._features(filtered_ecg, rpeaks, whole, phase)
                if all(np.isfinite(v) for v in (out if whole else out[0]).values()):
                    return out
                why = '유한하지 않은 값'
            except Exception as e:  # noqa: BLE001
                why = f'{type(e).__name__}: {e}'
            print(f'[{phase}] 새 계산으로 구하지 못해 이전 계산으로 구함 ({why})')
        return self._features(filtered_ecg, rpeaks, whole, phase, legacy=True)

    def _features(self, filtered_ecg, rpeaks, whole, phase, legacy=False):
        # 노이즈 위 가짜 피크 제거 -> R-peak 시각 다듬기 -> 아티팩트 보정 + 아티팩트 interval 제외
        # (고정 400-1500ms 컷 대체: 국소 중앙값 기반이라 심박수와 무관하게
        # 놓친/가짜/이소성 비트를 잡는다)
        t_ms, valid, diff_ok = self._beats(filtered_ecg, rpeaks, phase, legacy)
        nni = np.diff(t_ms)[valid]
        # 연속 차에서 나오는 값들. None 이면 이전 방식으로 구한다(_difference_stats).
        stats = self._difference_stats(t_ms, diff_ok, phase)

        if whole is False:
            params = ['sdnn', 'rmssd', 'sdsd', 'fft_ratio', 'pnn50']
            fig = heart_rate_heatplot(nni=nni, age=int(self.age), gender=str(self.sex), show=False)
            fig[0].savefig(os.path.join(self.save_path, f'fig1_{phase}.png'))
            plt.close('all')
            _, frequency, power = fd.welch_psd(nni=nni, show=False, mode='dev')

            idx = np.where(frequency < 0.4)[0]
            self.frequency = frequency[idx]
            self.power = power[idx]

            if phase == 'Baseline':
                self.baseline_nni = nni
                self.baseline_stats = stats
                # 그림의 RMSSD·SDSD·pNN50 도 표와 같은 값을 쓴다(reference_values / comparison_values)
                radar_chart(
                    nni=nni, comparison_nni=self.whole_nni[len(nni):], parameters=params, legend=True,
                    reference_label='Baseline', comparison_label='Rest',
                    save_path=os.path.join(self.save_path, f'fig2_{phase}.png'),
                    reference_values=stats, comparison_values=self._rest_stats(len(nni))
                )
                plt.close('all')
            else:
                radar_chart(
                    nni=nni, comparison_nni=self.baseline_nni, parameters=params, legend=True,
                    reference_label=phase, comparison_label='Baseline',
                    save_path=os.path.join(self.save_path, f'fig2_{phase}.png'),
                    reference_values=stats, comparison_values=getattr(self, 'baseline_stats', None)
                )
                plt.close('all')

        sdnn = td.sdnn(nni=nni)['sdnn']
        if stats is None:
            rmssd = td.rmssd(nni=nni)['rmssd']
            sdsd = td.sdsd(nni=nni)['sdsd']
            nn50 = td.nn50(nni=nni)['nn50']
            pnn50 = td.nn50(nni=nni)['pnn50']
        else:
            rmssd, sdsd, nn50, pnn50 = stats['rmssd'], stats['sdsd'], stats['nn50'], stats['pnn50']
        tri_index = td.triangular_index(nni=nni, show=False)['tri_index']

        fd_hrv, _, _ = fd.welch_psd(nni=nni, show=False, mode='dev')
        vlf_rel_power, lf_rel_power, hf_rel_power = fd_hrv['fft_rel']
        lh_ratio = fd_hrv["fft_ratio"]
        norm_lf = fd_hrv["fft_norm"][0]
        norm_hf = fd_hrv["fft_norm"][1]
        plt.close('all')

        data = {
            'sdnn': sdnn,
            'rmssd': rmssd,
            'sdsd': sdsd,
            'nn50': nn50,
            'pnn50': pnn50,
            'tri_index': tri_index,
            'vlf_rel_power': vlf_rel_power,
            'lf_rel_power': lf_rel_power,
            'hf_rel_power': hf_rel_power,
            'lh_ratio': lh_ratio,
            'norm_lf': norm_lf,
            'norm_hf': norm_hf,
        }

        if whole is False:
            psd_data = {
                'frequency': list(self.frequency),
                'power': list(self.power)
            }
            return data, psd_data

        else:
            return data

