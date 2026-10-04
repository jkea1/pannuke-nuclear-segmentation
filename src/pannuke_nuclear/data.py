from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .targets import build_hovernet_targets

class PanNukeNuclearDataset(Dataset):
    def __init__(self, image_path: str, mask_path: str, augmentation=None):
        self.image_path = Path(image_path)
        self.mask_path = Path(mask_path)

        self.augmentation = augmentation

        self.images = np.load(self.image_path, mmap_mode="r")
        self.masks = np.load(self.mask_path, mmap_mode="r")

        if len(self.images) != len(self.masks):
            raise ValueError("Images and masks must have the same sample count.")

        if self.images.shape[1:3] != self.masks.shape[1:3]:
            raise ValueError("Images and masks must have matching spatial sizes.")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        mask = self.masks[idx]

        if self.augmentation is not None:
            image, mask = self.augmentation(image, mask)

        # Generate targets from the corresponding mask.
        np_map, hv_map, tp_map, instance_map = build_hovernet_targets(mask)

        # Image: HWC -> CHW, float32
        # Official HoVer-Net normalizes to [0, 1] internally.
        image = np.ascontiguousarray(image.astype(np.float32).transpose(2, 0, 1))
        image = torch.from_numpy(image)

        # HV: HWC -> CHW, preserving H and V channel order.
        hv_map = np.ascontiguousarray(np.transpose(hv_map, (2, 0, 1)))

        targets = {
            "np": torch.from_numpy(np_map).long(),
            "hv": torch.from_numpy(hv_map),
            "tp": torch.from_numpy(tp_map).long(),
            "instance": torch.from_numpy(instance_map).long(),
        }

        return image, targets