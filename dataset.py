"""Đọc clip dạng thư mục frame .jpg."""
import random
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset


class ClipTransform:
    """Áp dụng CÙNG một tham số ngẫu nhiên cho mọi frame trong clip."""

    def __init__(self, mean, std, image_size: int = 224, train: bool = False):
        self.mean = torch.tensor(mean).view(1, 3, 1, 1)
        self.std = torch.tensor(std).view(1, 3, 1, 1)
        self.size = [image_size, image_size]
        self.train = train

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.train:
            h, w = x.shape[-2:]
            scale = random.uniform(0.8, 1.0)
            ch, cw = int(h * scale), int(w * scale)
            x = TF.crop(x, random.randint(0, h - ch), random.randint(0, w - cw), ch, cw)
        x = TF.resize(x, self.size, antialias=True)
        if self.train:
            if random.random() < 0.5:
                x = TF.hflip(x)
            for adjust in (TF.adjust_brightness, TF.adjust_contrast, TF.adjust_saturation):
                if random.random() < 0.3:
                    x = adjust(x, random.uniform(0.9, 1.1))
        return (x - self.mean) / self.std


def list_clips(root: Path, classes=None):
    """Trả về [(id, thư mục, nhãn)]. classes=None: root/<id> (tập test, không nhãn)."""
    root = Path(root)
    if classes is None:
        clips = [(d.name, d, -1) for d in sorted(root.iterdir()) if d.is_dir()]
    else:
        clips = [(d.name, d, i) for i, c in enumerate(classes)
                 for d in sorted((root / c).iterdir()) if d.is_dir()]
    if not clips:
        raise RuntimeError(f"Không tìm thấy clip nào trong {root}")
    return clips


class ClipDataset(Dataset):
    def __init__(self, clips, num_frames: int, transform: ClipTransform):
        self.clips, self.num_frames, self.transform = clips, num_frames, transform

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx):
        _, folder, label = self.clips[idx]
        frames = sorted(folder.glob("*.jpg"))
        picks = np.linspace(0, len(frames) - 1, self.num_frames).round().astype(int)
        images = []
        for i in picks:
            with Image.open(frames[i]) as img:
                images.append(TF.to_tensor(img.convert("RGB")))
        return self.transform(torch.stack(images)), label
