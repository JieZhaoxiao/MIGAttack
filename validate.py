#!/usr/bin/env python3
"""Validate released labels, images, and the L-infinity perturbation bound."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from migattack.data import read_samples
from migattack.settings import ATTACK_SETTINGS, DATASETS


def validate_dataset(root: Path, dataset_name: str) -> dict:
    dataset_root = root / dataset_name
    samples = read_samples(dataset_root)
    if len(samples) != 1000:
        raise RuntimeError(f"{dataset_name}: expected 1,000 samples")
    if [sample.image_id for sample in samples] != list(range(1, 1001)):
        raise RuntimeError(f"{dataset_name}: image IDs must be numbered 1 to 1000")

    expected_clean = {f"{index}.JPEG" for index in range(1, 1001)}
    expected_adversarial = {f"{index}.png" for index in range(1, 1001)}
    clean_names = {path.name for path in (dataset_root / "clean").iterdir()}
    adversarial_names = {
        path.name for path in (dataset_root / "adversarial").iterdir()
    }
    if clean_names != expected_clean or adversarial_names != expected_adversarial:
        raise RuntimeError(f"{dataset_name}: numbered image files are incomplete")

    if dataset_name == "imagenet":
        labels = [sample.label for sample in samples]
        if sorted(labels) != list(range(1000)):
            raise RuntimeError("ImageNet validation set must cover all 1,000 categories")
    else:
        if any((sample.instance_count or 0) < 2 for sample in samples):
            raise RuntimeError("ImageNet-MI1K samples must contain at least two instances")

    maximum_difference = 0
    for sample in samples:
        with Image.open(dataset_root / "clean" / sample.clean_filename) as image:
            clean = np.asarray(
                image.resize(
                    (ATTACK_SETTINGS.image_size, ATTACK_SETTINGS.image_size)
                ).convert("RGB"),
                dtype=np.int16,
            )
        with Image.open(
            dataset_root / "adversarial" / sample.adversarial_filename
        ) as image:
            adversarial = np.asarray(image.convert("RGB"), dtype=np.int16)
        if adversarial.shape != (224, 224, 3):
            raise RuntimeError(
                f"{dataset_name}/{sample.adversarial_filename}: invalid shape"
            )
        maximum_difference = max(
            maximum_difference, int(np.abs(adversarial - clean).max())
        )

    if maximum_difference > 16:
        raise RuntimeError(
            f"{dataset_name}: L-infinity difference is {maximum_difference}/255"
        )
    return {
        "sample_count": len(samples),
        "max_linf_pixels": maximum_difference,
    }


def main() -> None:
    data_root = Path(__file__).resolve().parent / "data"
    payload = {
        name: validate_dataset(data_root, name) for name in DATASETS
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

