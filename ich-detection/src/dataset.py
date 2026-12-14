"""PyTorch Dataset: reads cached PNGs (fast) or DICOMs (slow fallback)."""
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from common import LABELS, load_slice

# ImageNet statistics, because the backbone was pretrained on ImageNet
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class ICHDataset(Dataset):
    def __init__(self, df, png_dir=None, dcm_dir=None, size=256, train=False):
        self.ids = df["image"].tolist()
        self.y = df[LABELS].values.astype(np.float32)
        self.png_dir, self.dcm_dir = png_dir, dcm_dir
        self.size, self.train = size, train

    def __len__(self):
        return len(self.ids)

    def _read(self, img_id):
        if self.png_dir:
            img = cv2.imread(os.path.join(self.png_dir, f"{img_id}.png"))
            return img.astype(np.float32) / 255.0
        return load_slice(os.path.join(self.dcm_dir, f"{img_id}.dcm"), self.size)

    def __getitem__(self, i):
        img = self._read(self.ids[i])
        if self.train:
            # light augmentation: horizontal flip + small shift/rotation/zoom
            if np.random.rand() < 0.5:
                img = img[:, ::-1]
            h, w = img.shape[:2]
            m = cv2.getRotationMatrix2D((w / 2, h / 2),
                                        np.random.uniform(-10, 10),
                                        np.random.uniform(0.9, 1.1))
            m[:, 2] += np.random.uniform(-0.05, 0.05, 2) * (w, h)
            img = cv2.warpAffine(np.ascontiguousarray(img), m, (w, h),
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        img = (img - MEAN) / STD
        x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        return x, torch.from_numpy(self.y[i])
