# SPDX-FileCopyrightText: 2024 Helmholtz Centre Potsdam - GFZ German Research Centre for Geosciences
# SPDX-FileCopyrightText: 2024 Ekin Celikkan <ekin.celikkan@gfz-potsdam.de>
# SPDX-License-Identifier: Apache-2.0

from PIL import Image
import torch
from torch.utils.data import Dataset
import os
import numpy as np
import matplotlib.pyplot as plt
from utils import augment_data


class WeedsGaloreDataset(Dataset):
    def __init__(self, dataset_path, dataset_size, in_bands, num_classes, is_training, split, augmentation,
                 split_dir=None, norm_stats=None, spectral_aug=False):
        self.img_dir = os.path.join(dataset_path)
        self.in_bands = in_bands
        self.num_classes = num_classes
        self.is_training = is_training
        self.augmentation = augmentation
        self.split = split
        self.spectral_aug = spectral_aug
        self.norm = None
        if norm_stats is not None:
            self.norm = (np.asarray(norm_stats['mean'], np.float32)[:in_bands, None, None],
                         np.asarray(norm_stats['std'], np.float32)[:in_bands, None, None])

        # split_dir=None keeps the legacy 104/26/26 split next to this module
        base = split_dir if split_dir else os.path.dirname(os.path.abspath(__file__)) + '/splits'
        with open(os.path.join(base, f'{self.split}.txt'), 'r') as file:
            data = [line.rstrip('\n') for line in file if line.strip()]
        self.img_list = np.array(data)

        if self.is_training and split_dir:
            # LODO: lengths differ per fold; use the real train list so no image is skipped or indexed out of range
            self.dataset_size = self.img_list.size
        elif self.is_training:
            if dataset_size is not None and dataset_size > self.img_list.size:
                raise ValueError(f'dataset_size {dataset_size} > train list {self.img_list.size}')
            self.dataset_size = dataset_size
        else:
            self.dataset_size = self.img_list.size  # always take full validation list

    def __len__(self):
        return self.dataset_size

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        # load single bands and construct input image
        img_path = os.path.join(self.img_dir, self.img_list[idx][:10], 'images', self.img_list[idx])
        red_band = plt.imread(img_path + '_R.png')
        green_band = plt.imread(img_path + '_G.png')
        blue_band = plt.imread(img_path + '_B.png')
        nir_band = plt.imread(img_path + '_NIR.png')
        re_band = plt.imread(img_path + '_RE.png')
        if self.in_bands == 3:
            img = np.stack((red_band, green_band, blue_band))
        elif self.in_bands == 5:
            img = np.stack((red_band, green_band, blue_band, nir_band, re_band))

        # load semantic label
        label_path = os.path.join(self.img_dir, self.img_list[idx][:10], 'semantics', self.img_list[idx])
        label = Image.open(label_path + '.png')
        label = np.array(label)

        # binary label (bg:0, crop:1, weed:2)
        binary_label = np.copy(label)
        binary_label[binary_label > 1] = 2

        # Data Augmentation
        if self.is_training and self.augmentation:
            img, label, binary_label = augment_data(img, label, binary_label)
            if self.spectral_aug:
                img = self._spectral_aug(img)
        if self.norm is not None:
            img = ((img - self.norm[0]) / self.norm[1]).astype(np.float32)

        return img, label, binary_label

    @staticmethod
    def _spectral_aug(img):
        """Train-only radiometric jitter: per-band gain/offset and occasional NIR/RE dropout.
        Applied on raw reflectance, before any z-score."""
        img = np.asarray(img, dtype=np.float32).copy()
        bands = img.shape[0]
        gain = np.random.uniform(0.9, 1.1, size=(bands, 1, 1)).astype(np.float32)
        offset = np.random.uniform(-0.02, 0.02, size=(bands, 1, 1)).astype(np.float32)
        img = img * gain + offset
        if bands == 5 and np.random.rand() < 0.1:
            img[3 + np.random.randint(2)] = 0.0
        return np.clip(img, 0.0, 1.0)
