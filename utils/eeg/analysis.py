# -*- coding:utf-8 -*-
import mne
import uuid
import matplotlib as mpl
from brainflow.data_filter import DataFilter
import networkx as nx
# from mne.viz import circular_layout
from scipy.signal import welch
import pandas as pd

######################## Custom Import ########################
from .eeg_analysis.faa import get_frontal_alpha_asymmetry 
from .eeg_analysis.psd import get_psd_analysis
from .eeg_analysis.psd_diff import get_psd_diff_analysis
from .eeg_analysis.psd_topography import get_psd_topography
from .eeg_analysis.brain_connectivity import get_brain_connectivity
from .eeg_analysis.brain_connectivity_diff import get_diff_brain_connectivity
from .eeg_analysis.fronto_limbic import get_fronto_limbic_analysis
from .eeg_analysis.sleep_staging import get_sleep_staging, DEFAULT_MODEL as DEFAULT_SLEEP_MODEL
from .eeg_analysis.brain_spectrogram import get_brain_spectrogram
from .eeg_analysis.brain_delta_power_topo import get_brain_delta_power_topo
from .eeg_analysis.brain_delta_fc import get_brain_delta_connectivity
from .eeg_analysis.phase_amplitude_coupling import get_phase_amplitude_coupling
from .eeg_analysis.sleep_spindle_coupling import get_spindle_coupling_per_phase
from .eeg_analysis.timing_offset import correct_timing_offset_raw
from .eeg_analysis.average_reference import average_reference
from .eeg_analysis.regional_fc import get_regional_fc
###############################################################

mpl.rcParams['figure.constrained_layout.use'] = True


def epoching(data, epoch_duration=30., artifact_rejection=False):
    epoched = mne.make_fixed_length_epochs(raw=data, duration=epoch_duration,
                                           reject_by_annotation=artifact_rejection)
    return epoched

def main_analysis(path, trigger, sleep_model=DEFAULT_SLEEP_MODEL):
    data = DataFilter.read_file(path)
    eeg_data = data[1:16, :] / 1e6

    ch_list = ['Fp1', 'F7', 'F3', 'T3', 'C3', 'Cz', 'P3', 'O1', 'Fp2', 'F4', 'F8', 'C4', 'T4', 'P4', 'O2']
    sfreq, rfreq = 125, 100
    eeg_info = mne.create_info(ch_names=ch_list, sfreq=sfreq, ch_types="eeg")
    data_ = mne.io.RawArray(eeg_data, info=eeg_info)
    data_.drop_channels(['O1', 'O2'])
    filter_data = data_.copy().filter(l_freq=0.5, h_freq=60.)

    # 오른쪽 전극(장치 채널 9번부터, Daisy 보드)은 같은 행의 왼쪽 전극보다 4 ms 전의 값이다. 그대로 두면
    # 좌우에 함께 실린 신호가 wPLI 를 가짜로 올린다. ch_list 는 장치 채널 1번부터의 순서다.
    correct_timing_offset_raw(filter_data, [ch for ch in ch_list[8:] if ch in filter_data.ch_names])

    montage = mne.channels.make_standard_montage('standard_1020')
    filter_data.set_montage(montage)

    # ICA 로 잡음을 지우지 않는다. 전극 13개로는 뇌파와 잡음이 한 성분에 섞이고, MNE 의 근전도 판정
    # (find_bads_muscle)은 전극이 이만큼 적으면 스펙트럼 기울기 하나로 정해져서 실제 뇌파까지 지웠다.

    # resampling (125 Hz -> 100 Hz)
    filter_data = filter_data.copy().resample(rfreq)

    epoch_data = epoching(data=filter_data)
    myuuid = uuid.uuid4()

    # PLV·wPLI 만 평균 기준 신호로 계산한다. 나머지 분석은 원래 신호(filter_data, epoch_data)를 쓴다.
    fc_data = average_reference(filter_data)
    fc_epoch_data = epoching(data=fc_data)

    #End experiment time
    trigger.append(int((epoch_data.get_data().shape[0] * (epoch_data.get_data().shape[2] / 100)) / 60))

    # ECG 실패 등으로 phase 마커가 없으면 전체 구간을 baseline으로 처리 (1-phase)
    if len(trigger) == 1:
        trigger.insert(0, 0)

    # 입구 방어: phase 는 최대 MAX_PHASES(9)개다. 더 많이 들어오면 앞 9개
    # phase 만 분석하고 마지막 phase 가 녹화 끝까지 가게 한다 (ECG extract() 와
    # 같은 규칙). main.py/gui.py 는 이미 잘라서 넘기므로 main_analysis 를 직접
    # 부른 경우의 방어다 — 그대로 두면 phase 이름이 9개뿐이라 모듈들이 죽는다.
    from utils.phase_defs import MAX_PHASES as _MAX_PHASES
    if len(trigger) - 1 > _MAX_PHASES:
        print(f'[EEG] 경고: phase 가 {len(trigger) - 1}개 들어왔습니다. 앞 {_MAX_PHASES}개만 '
              f'분석하고 뒤 마커 {trigger[_MAX_PHASES:-1]}(분)는 무시합니다. '
              f'마지막 phase 가 녹화 끝({trigger[-1]}분)까지 갑니다.')
        del trigger[_MAX_PHASES:-1]


    brain_topograhpy = get_psd_topography(epoch_data, myuuid, trigger)
    brain_conn_coh, fc_wpli = get_brain_connectivity(fc_epoch_data, myuuid, 'wpli', trigger)
    brain_conn_plv, fc_plv = get_brain_connectivity(fc_epoch_data, myuuid, 'plv', trigger)
    brain_psd = get_psd_analysis(epoch_data)
    brain_fronto_limbic = get_fronto_limbic_analysis(fc_data, myuuid)
    brain_sleep_stage = get_sleep_staging(epoch_data, ch_list, model=sleep_model)
    brain_psd_diff = get_psd_diff_analysis(epoch_data, myuuid, trigger)
    brain_conn_diff_coh = get_diff_brain_connectivity(fc_epoch_data, myuuid, 'wpli', trigger)
    brain_conn_diff_plv = get_diff_brain_connectivity(fc_epoch_data, myuuid, 'plv', trigger)
    brain_faa = get_frontal_alpha_asymmetry(epoch_data, myuuid, trigger)
    brain_spectrogram = get_brain_spectrogram(filter_data, myuuid, trigger)
    brain_delta_power_topo = get_brain_delta_power_topo(epoch_data, myuuid, trigger, brain_sleep_stage['sleep_stage'])
    brain_delta_connectivity = get_brain_delta_connectivity(epoch_data, myuuid, trigger, brain_sleep_stage['sleep_stage'])
    brain_spindle_coupling = get_spindle_coupling_per_phase(filter_data, trigger, brain_sleep_stage['sleep_stage'])
    # 영역별 FC 변화 그림. 위에서 계산한 PLV·wPLI 행렬을 그대로 쓴다. 실패하면 이 항목만 비운다 —
    # 예외를 올리면 main.py 가 크롭 탓으로 보고 크롭 안 한 원본으로 전체 분석을 다시 돌린다.
    try:
        brain_regional_fc = get_regional_fc({'plv': fc_plv, 'wpli': fc_wpli},
                                            epoch_data.ch_names, myuuid, trigger)
    except Exception as e:
        print(f'[REGIONAL_FC] 영역별 FC 그림 실패, 이 항목 없이 진행: {e}')
        brain_regional_fc = {}
    # brain_pac = get_phase_amplitude_coupling(epoch_data, myuuid, trigger)
    '''
    brain_pac = {
        'baseline':    {'comodulogram': '', 'delta_theta': '', 'beta_gamma': ''},
        'stimulation': {'comodulogram': '', 'delta_theta': '', 'beta_gamma': ''},
        'recovery':    {'comodulogram': '', 'delta_theta': '', 'beta_gamma': ''},
        'diff_stimulation_vs_baseline': '',
        'diff_recovery_vs_stimulation': '',
    }
    '''

    brain_sleep = {key: brain_sleep_stage[key] for key in ['sleep_stage', 'sleep_stage_prob']}
    brain_report_summary = brain_sleep_stage['sleep_summary']

    # diff 조립: 서버 eeg_diff_obj_save 구조에 맞게 매핑.
    # 슬롯은 DIFF_KEYS(diff1~diff8) 개수만큼 만들고, 쌍이 없는 슬롯은 빈 dict.
    from utils.phase_defs import DIFF_KEYS as _DIFF_KEYS, diff_pairs as _diff_pairs
    _BANDS_LOWER = {
        'Delta': 'delta', 'Theta': 'theta', 'Alpha': 'alpha',
        'Sigma': 'sigma', 'Beta': 'beta',   'Gamma': 'gamma',
    }
    _SS_MAP = {'W': 'wake', 'N1': 'n1', 'N2': 'n2', 'N3': 'n3', 'REM': 'rem'}

    n_phases = len(trigger) - 1  # trigger에 end가 append된 후 기준
    _pairs = _diff_pairs(n_phases, spaced=True)
    diffs = []
    for i in range(len(_DIFF_KEYS)):
        if i >= len(_pairs):
            diffs.append({})
            continue
        targ, ref = _pairs[i]
        key = _DIFF_KEYS[i]
        pair_fn = f'{targ.replace(" ", "_")}_vs_{ref.replace(" ", "_")}'
        d = {}
        for band, band_lower in _BANDS_LOWER.items():
            # base: 기존 PSD diff figure (BsrsrChartWidget / Bsrsr1ChartWidget에서 사용)
            d[f'topography_{band_lower}']    = brain_psd_diff.get(key, {}).get(band_lower, '')
            d[f'connectivity_{band_lower}']  = brain_conn_diff_coh.get(key, {}).get(band_lower, '')
            d[f'connectivity2_{band_lower}'] = brain_conn_diff_plv.get(key, {}).get(band_lower, '')
            # 수면단계별 (없으면 'all' fallback)
            topo_all = brain_delta_power_topo.get(f'topography_{pair_fn}_{band}_all', '')
            conn_all = brain_delta_connectivity.get(f'connectivity_{pair_fn}_{band}_all', '')
            for ss, ss_key in _SS_MAP.items():
                d[f'topography_{band_lower}_{ss_key}']   = brain_delta_power_topo.get(f'topography_{pair_fn}_{band}_{ss}', topo_all)
                d[f'connectivity_{band_lower}_{ss_key}'] = brain_delta_connectivity.get(f'connectivity_{pair_fn}_{band}_{ss}', conn_all)
        diffs.append(d)
    # 개수를 고정해 풀지 않는다 — MAX_DIFFS 가 바뀌면 여기서 모든 모드가 죽는다.
    diff_results = dict(zip(_DIFF_KEYS, diffs))

    # ══════════════════════════════════════════════════════════════
    #  최종 요약 출력
    # ══════════════════════════════════════════════════════════════
    band_ratios = brain_psd_diff.get('band_ratios', {})
    if band_ratios:
        avg_phases = ['baseline', 'stimulation', 'recovery']
        phases     = list(band_ratios.keys())
        band_names = list(next(iter(band_ratios.values())).keys())
        col_w = 13
        col_labels = phases
        # phase 가 7개 이상(7·8·9-phase)이면 13자 열로는 한 줄이 118~144자라
        # 120자 콘솔에서 줄이 접혀 표가 깨진다. 짧은 표기(Stim1/Rec1)와 9자
        # 열로 줄인다(9-phase 가 104자). 6개 이하는 기존 출력 그대로.
        if len(phases) > 6:
            from utils.phase_defs import PHASE_SHORT as _PHASE_SHORT
            col_w = 9
            col_labels = [_PHASE_SHORT.get(p, p) for p in phases]
        # 평균 낼 phase — 실제로 존재하는 것만.
        # 6-phase 이상은 키가 정식 표기(stimulation1~4)라 레거시 3종이 안 잡힌다.
        # 그때는 전 구간 평균으로 바꾸고 라벨도 avg(all) 로 정직하게 붙인다.
        avg_keys = [p for p in avg_phases if p in band_ratios]
        avg_label = 'avg(B/S/R)'
        if len(avg_keys) < 3 and 'stimulation1' in band_ratios:
            avg_keys = list(band_ratios.keys())
            avg_label = 'avg(all)'

        total_w = col_w * len(phases) + (col_w + 2) if avg_keys else col_w * len(phases)
        print('\n' + '=' * (12 + total_w))
        print('  PSD Band Power Ratio  (채널 평균 상대 파워, 0~1)')
        print('=' * (12 + total_w))
        header = f"  {'Band':<10}" + ''.join(f'{p:>{col_w}}' for p in col_labels)
        if avg_keys:
            header += f"  {avg_label:>{col_w}}"
        print(header)
        print(f"  {'-' * (10 + total_w)}")
        for band in band_names:
            row = f"  {band:<10}"
            for p in phases:
                row += f"{band_ratios[p][band]:>{col_w}.4f}"
            if avg_keys:
                avg_val = sum(band_ratios[p][band] for p in avg_keys) / len(avg_keys)
                row += f"  {avg_val:>{col_w}.4f}"
            print(row)
        print('=' * (12 + total_w))

    return {
        'topography': brain_topograhpy,
        'connectivity': brain_conn_coh,
        'connectivity2': brain_conn_plv,
        'psd_result': brain_psd,
        'frontal_limbic': brain_fronto_limbic,
        'sleep_stage': brain_sleep,
        'sleep_report' : brain_report_summary,
        'topography_diff': brain_psd_diff,
        'connectivity_diff': brain_conn_diff_coh,
        'connectivity2_diff': brain_conn_diff_plv,
        **diff_results,   # 'diff1' ~ 'diff8' (DIFF_KEYS)
        'psd_spectrogram': brain_spectrogram,
        'faa' : brain_faa,
        'spindle_coupling': brain_spindle_coupling,
        'regional_fc': brain_regional_fc,
        #'pac' : brain_pac,
    }