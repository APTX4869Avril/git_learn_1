import torch
from torch.utils.data import Dataset

import numpy as np


class Signal(Dataset):
    def __init__(self, data_frame, transform=True):
        self.data_np = np.array(data_frame[0])
        self.label_np = np.array(data_frame[1])

    def __len__(self):
        return len(self.data_np)

    def __getitem__(self, item):
        data = self.data_np[item]
        data = data.reshape(1,-1)
        data = torch.FloatTensor(data)
        label = self.label_np[item]
        label = np.int64(label)
        return data, label
