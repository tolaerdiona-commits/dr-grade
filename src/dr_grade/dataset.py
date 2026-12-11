"""Image cache and the PyTorch dataset used for training.

Raw APTOS photos are up to ~3000 px PNGs, so decoding and preprocessing them every
epoch would bottleneck the GPU. `cache_images` runs `preprocess` once per image and
stores the result at the training size; the dataset reads the cached files and only
applies augmentation on the fly.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from dr_grade.preprocess import augment, load_image, preprocess


def _cache_one(args: tuple[Path, Path, int, bool]) -> None:
    src, dst, size, use_ben_graham = args
    img = preprocess(load_image(src), size=size, use_ben_graham=use_ben_graham)
    if not cv2.imwrite(str(dst), cv2.cvtColor(img, cv2.COLOR_RGB2BGR)):
        raise OSError(f"cannot write {dst}")


def cache_images(
    ids: list[str],
    image_dir: str | Path,
    cache_dir: str | Path,
    size: int,
    use_ben_graham: bool = False,
    workers: int = 4,
    ext: str = ".png",
) -> Path:
    """Preprocess `<image_dir>/<id><ext>` into `<cache_dir>/<size>[_bg]/<id>.png`.

    Files already in the cache are skipped. Returns the cache sub-directory.
    """
    out_dir = Path(cache_dir) / f"{size}{'_bg' if use_ben_graham else ''}"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for id_code in ids:
        dst = out_dir / f"{id_code}.png"
        if dst.exists():
            continue
        src = Path(image_dir) / f"{id_code}{ext}"
        if not src.exists():
            raise FileNotFoundError(f"missing image: {src}")
        jobs.append((src, dst, size, use_ben_graham))
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(_cache_one, jobs, chunksize=8))
    else:
        for job in jobs:
            _cache_one(job)
    return out_dir


class FundusDataset(Dataset):
    """Cached fundus images with float grade targets (for a regression head).

    Augmentation randomness is seeded from (seed, epoch, index), so a run is
    reproducible regardless of the number of DataLoader workers. Call `set_epoch`
    at the start of every epoch.
    """

    def __init__(
        self,
        ids: list[str],
        labels: list[int],
        image_dir: str | Path,
        mean: tuple[float, float, float],
        std: tuple[float, float, float],
        train: bool = False,
        seed: int = 42,
        fill: int = 0,
    ) -> None:
        if len(ids) != len(labels):
            raise ValueError("ids and labels differ in length")
        self.ids = list(ids)
        self.labels = [int(y) for y in labels]
        self.image_dir = Path(image_dir)
        self.mean = np.asarray(mean, np.float32) * 255
        self.std = np.asarray(std, np.float32) * 255
        self.train = train
        self.seed = seed
        self.fill = fill
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = load_image(self.image_dir / f"{self.ids[idx]}.png")
        if self.train:
            rng = np.random.default_rng([self.seed, self.epoch, idx])
            img = augment(img, rng, fill=self.fill)
        x = (img.astype(np.float32) - self.mean) / self.std
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))
        return x, torch.tensor(self.labels[idx], dtype=torch.float32)
