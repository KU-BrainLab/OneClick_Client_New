import os
import matplotlib.pyplot as plt
import cv2
import copy
import base64
import mne
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from mne_connectivity import spectral_connectivity_epochs
from mne_connectivity.viz import plot_connectivity_circle
from PIL import Image

from utils.eeg.eeg_analysis.fc_window import fc_epochs
from utils.eeg.eeg_analysis.mpl_compat import get_cmap

# 빨강 = 증가, 파랑 = 감소, 흰색 = 변화 없음. 수면단계별 diff 그림과 같은 RdBu_r 인데, 거의 검은색인 양 끝
# 10% 는 잘라 냈다. 가는 선에서는 그 색으로 증가와 감소를 구분하기 어렵다.
DIFF_COLORS = LinearSegmentedColormap.from_list('fc_diff', get_cmap('RdBu_r')(np.linspace(0.1, 0.9, 256)))
# 색의 범위. 그림마다 자동으로 잡으면 같은 색이 그림마다 다른 변화량을 뜻하므로 모든 그림에서 고정한다.
# 실제 녹화 45개의 그림 1,944장에서 채널 쌍의 97% 가 이 안에 든다. 넘는 값은 양 끝 색으로 그려진다.
DIFF_LIMIT = 0.3
# JPEG 는 보통 색을 절반 해상도로 저장해서 가는 선의 색이 절반쯤 바랜다. 색도 원래 해상도로 저장한다.
JPEG_OPTIONS = {'quality': 90, 'subsampling': 0}


def center_crop(img, dim):
    width, height = img.shape[1], img.shape[0]

    # process crop width and height for max available dimension
    crop_width = dim[0] if dim[0] < img.shape[1] else img.shape[1]
    crop_height = dim[1] if dim[1] < img.shape[0] else img.shape[0]
    mid_x, mid_y = int(width / 2), int(height / 2)
    cw2, ch2 = int(crop_width / 2), int(crop_height / 2)
    crop_img = img[mid_y-ch2:mid_y+ch2, mid_x-cw2:mid_x+cw2]
    return crop_img


def add_color_key(fig, label):
    """색이 뜻하는 변화량을 왼쪽 아래 구석에 적는다. center_crop 뒤에도 남고 원과 겹치지 않는 자리다."""
    key = fig.add_axes((0.16, 0.176, 0.156, 0.016))
    scale = ScalarMappable(Normalize(-DIFF_LIMIT, DIFF_LIMIT), DIFF_COLORS)
    bar = fig.colorbar(scale, cax=key, orientation='horizontal', extend='both', ticks=[-DIFF_LIMIT, 0, DIFF_LIMIT])
    bar.outline.set_linewidth(0.5)
    key.set_xticklabels([f'\u2212{DIFF_LIMIT:g}', '0', f'+{DIFF_LIMIT:g}'])
    key.tick_params(length=0, pad=2, labelsize=8, labelcolor='black')
    key.set_title(label, fontsize=8, pad=3, color='black')


def get_diff_brain_connectivity(epoch_data, uuid, type, trigger):

    def connecitivy(sample, band_range, eeg_info, type):
        if len(sample) == 0:
            return None
        fc_method = type

        raw = mne.EpochsArray(sample, info=eeg_info)
        con = spectral_connectivity_epochs(data=raw, names=raw.info['ch_names'], sfreq=sfreq,
                                           mode="multitaper",
                                           method=fc_method, fmin=band_range[0], fmax=band_range[1],
                                           faverage=True,
                                           mt_adaptive=True, n_jobs=1)
        conmat = con.get_data(output="dense")[:, :, 0]
        return conmat

    if(type == 'wpli'):
        dir, label = 'connectivity_diff', 'Δ wPLI'
    elif(type == 'plv'):
        dir, label = 'connectivity_diff2', 'Δ PLV'
        
    epoch_data = copy.deepcopy(epoch_data)
    eeg_info = epoch_data.info
    sfreq = eeg_info['sfreq']
    epoch_data = epoch_data.get_data()
    sample_size = epoch_data.shape[0]
    step = sample_size // 5
    from utils.phase_defs import DIFF_KEYS
    exp_names = list(DIFF_KEYS)   # 9-phase 는 인접 쌍이 8개라 diff8 까지 필요
    bands = {'delta': [0.5, 4], 'theta': [4, 8], 'alpha': [8, 12], 'beta': [12, 30], 'gamma': [30, 40], 'sigma': [12, 15]}
    files = {exp_name: {band_name: None for band_name in bands.keys()} for exp_name in exp_names}

    epochs = []



    n_phases = len(trigger) - 1 if (trigger is not None and len(trigger) > 1) else 1
    for i in range(n_phases):
        start, end = fc_epochs(trigger, i)  # 녹화의 처음 30초는 빠진다

        sample = epoch_data[start: end, ...]
        if sample.shape[0] == 0 or sample.shape[2] == 0:
            continue  # 빈 샘플 건너뛰기
        epoch = mne.EpochsArray(sample, info=eeg_info)
        epochs.append(epoch)

    for diff_i, (i_epoch, j_epoch) in enumerate(zip(epochs[:-1], epochs[1:])):
        for band_name, band_range in bands.items():
            conmat_1 = connecitivy(i_epoch, band_range, eeg_info, type)
            conmat_2 = connecitivy(j_epoch, band_range, eeg_info, type)
            if conmat_1 is None or conmat_2 is None:
                files[exp_names[diff_i]][band_name] = ''
                continue
            conmat_d = conmat_2 - conmat_1
            tmp_name = os.path.join('image', dir, '{}_{}_{}.jpg'.format(uuid, exp_names[diff_i], band_name))
            tmp_name = os.path.abspath(tmp_name)

            fig, ax = plt.subplots(1, figsize=(5, 5), subplot_kw={'projection': 'polar'})
            plot_connectivity_circle(conmat_d, i_epoch.info['ch_names'], n_lines=50,
                                     facecolor='white', textcolor='black',
                                     colormap=DIFF_COLORS, vmin=-DIFF_LIMIT, vmax=DIFF_LIMIT,
                                     node_colors=['#e7e7e7'],  # 띠에 색이 있으면 증가·감소로 읽힌다
                                     ax=ax,
                                     colorbar=False,
                                     show=False,
                                     node_linewidth=1)
            add_color_key(fig, label)
            fig.savefig(tmp_name, pil_kwargs=JPEG_OPTIONS)
            image = cv2.imread(tmp_name)
            crop_img = center_crop(image, (370, 370))
            Image.fromarray(crop_img[..., ::-1]).save(tmp_name, **JPEG_OPTIONS)

            plt.close('all')
            plt.clf()

            with open(tmp_name, 'rb') as f:
                im_bytes = f.read()
            im_b64 = base64.b64encode(im_bytes).decode("utf8")
            files[exp_names[diff_i]][band_name] = im_b64

    # 존재하지 않는 phase의 diff는 빈 문자열로 채움
    for diff_i in range(max(len(epochs) - 1, 0), len(exp_names)):
        for band_name in bands:
            files[exp_names[diff_i]][band_name] = ''

    return files
