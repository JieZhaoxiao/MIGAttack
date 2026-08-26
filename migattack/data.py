"""Dataset utilities for the two released 1,000-image sets."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .settings import ATTACK_SETTINGS, DATASETS


@dataclass(frozen=True)
class Sample:
    image_id: int
    clean_filename: str
    adversarial_filename: str
    label: int
    class_name: str
    instance_count: int | None


def read_samples(dataset_root: Path) -> list[Sample]:
    labels_path = dataset_root / "labels.csv"
    with labels_path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))

    samples = []
    for row in rows:
        value = row.get("instance_count", "").strip()
        samples.append(
            Sample(
                image_id=int(row["image_id"]),
                clean_filename=row["clean_filename"],
                adversarial_filename=row["adversarial_filename"],
                label=int(row["label"]),
                class_name=row["class_name"],
                instance_count=int(value) if value else None,
            )
        )
    return samples


class ImageDataset(torch.utils.data.Dataset):
    """Load clean or supplied adversarial images with ImageNet labels."""

    def __init__(
        self,
        root: Path,
        dataset: str,
        image_type: str,
        adversarial_root: Path | None = None,
    ) -> None:
        if dataset not in DATASETS:
            raise ValueError(f"Unknown dataset: {dataset}")
        if image_type not in {"clean", "adversarial"}:
            raise ValueError("image_type must be 'clean' or 'adversarial'")

        self.dataset_root = Path(root) / dataset
        self.image_type = image_type
        self.adversarial_root = (
            Path(adversarial_root) if adversarial_root is not None else None
        )
        self.samples = read_samples(self.dataset_root)
        if len(self.samples) != 1000:
            raise RuntimeError(
                f"{dataset} must contain 1,000 samples, found {len(self.samples)}"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        filename = (
            sample.clean_filename
            if self.image_type == "clean"
            else sample.adversarial_filename
        )
        image_directory = self.dataset_root / self.image_type
        if self.image_type == "adversarial" and self.adversarial_root is not None:
            image_directory = self.adversarial_root
        image_path = image_directory / filename
        with Image.open(image_path) as image:
            image = image.resize(
                (ATTACK_SETTINGS.image_size, ATTACK_SETTINGS.image_size)
            ).convert("RGB")
            array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array.copy()).permute(2, 0, 1)
        return tensor, sample.label, sample.class_name, sample.image_id
