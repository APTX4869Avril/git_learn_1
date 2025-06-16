import os

import numpy as np
from scipy.io import loadmat
from scipy.signal import hilbert
#from torch import T

classes = 4
# source
# Sim, Signal
# 100N, 200N
# 1200RPM, 1500RPM, 1800RPM

# target
# Sim, Signal
# 100N, 200N
# 1200RPM, 1500RPM, 1800RPM

#data_name_source = [
#                      "Sim_200N_1500RPM_内圈1RE_filter.mat", "Sim_200N_1500RPM_内圈双点1-60度_filter.mat",
#                      "Sim_200N_1500RPM_外圈1.5RE_filter.mat", "Sim_200N_1500RPM_外圈双点1.5-60度_filter.mat"]

#data_name_target = [
#                     "Signal_200N_1500RPM_内圈1.mat", "Signal_200N_1500RPM_内圈双点1-60度.mat",
#                     "Signal_200N_1500RPM_外圈1.5.mat", "Signal_200N_1500RPM_外圈双点1.5-60度.mat"]

data_name_source = [
                    "5000rpm_5rpm_train.mat", "5000rpm_10rpm_train.mat",
                    "5000rpm_15rpm_train.mat", "5000rpm_20rpm_train.mat"]

data_name_target = [
                    "5000rpm_5rpm_test.mat", "5000rpm_10rpm_test.mat",
                    "5000rpm_15rpm_test.mat", "5000rpm_20rpm_test.mat"]

fault_label = [0, 1, 2, 3]


def get_source(data_dir,signal_size):
    source_data = []
    source_label = []
    data_root = os.path.join(data_dir, 'source/')

    for i in range(len(data_name_source)):
        data_path = os.path.join(data_root, data_name_source[i])
        data, lab = data_load(data_path, data_name_source[i],
                              label=fault_label[i], signal_size=signal_size, train=True, resample=False)
        source_data += data
        source_label += lab

    return source_data, source_label


def get_target(data_dir,signal_size):
    target_data = []
    target_label = []
    data_root = os.path.join(data_dir, 'source/')

    for i in range(len(data_name_target)):
        data_path = os.path.join(data_root, data_name_target[i])
        data, lab = data_load(data_path, data_name_target[i],
                              label=fault_label[i], signal_size=signal_size, train=False, resample=False)
        target_data += data
        target_label += lab

    return target_data, target_label


def data_load(filename, data_name, label, signal_size, train, resample=True):
    fl = loadmat(filename)['datas']
    fl = fl.T
    print('信号长度:{}'.format(fl.shape))
    data = []
    lab = []
    start, end = 0, signal_size
    if train:
        length = fl.shape[1]
        # length = 16 * signal_size+100
    else:
        length = 2000*50+100
    if resample:
        while end <= fl.shape[1]:
            x = fl[0, start:end]
            
            # 频域
            # x = abs(hilbert(x))
            # x = np.fft.fft(x)
            # x = np.abs(x) / len(x)
            # x = x[range(int(x.shape[0] / 2))]

            data.append(x)
            lab.append(label)
            start += int(signal_size/4) # /2是为了两个样本之间有一半的重叠区域，以增加样本数量
            end += int(signal_size/4)
    else:
        while end <= fl.shape[1]:
            x = fl[0, start:end]

            # 频域
            # x = abs(hilbert(x))
            # x = np.fft.fft(x)
            # x = np.abs(x) / len(x)
            # x = x[range(int(x.shape[0] / 2))]

            data.append(x)
            lab.append(label)
            start += signal_size # /2是为了两个样本之间有一半的重叠区域，以增加样本数量
            end += signal_size
    
    return data, lab
