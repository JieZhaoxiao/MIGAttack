#!/usr/bin/env python3
"""Generate MIGAttack adversarial examples with the paper settings."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from migattack import ATTACK_SETTINGS, MIGAttack
from migattack.data import ImageDataset
from migattack.mllm import build_recognizer
from migattack.settings import DATASETS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=(*DATASETS, "all"), default="all"
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--mllm-model", default=ATTACK_SETTINGS.mllm)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--mllm-batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=ATTACK_SETTINGS.seed)
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_batch(
    output_root: Path,
    images: torch.Tensor,
    perturbations: torch.Tensor,
    image_ids: torch.Tensor,
) -> None:
    original_pixels = (
        images.detach()
        .clamp(0, 1)
        .mul(255)
        .round()
        .to(torch.uint8)
        .permute(0, 2, 3, 1)
        .cpu()
        .numpy()
    )
    adversarial_pixels = (
        (images + perturbations.cpu())
        .detach()
        .clamp(0, 1)
        .mul(255)
        .round()
        .to(torch.uint8)
        .permute(0, 2, 3, 1)
        .numpy()
    )
    perturbation_arrays = perturbations.detach().cpu().numpy()

    for directory in ("adversarial", "original", "perturbations"):
        (output_root / directory).mkdir(parents=True, exist_ok=True)

    for original, adversarial, perturbation, image_id in zip(
        original_pixels,
        adversarial_pixels,
        perturbation_arrays,
        image_ids.tolist(),
        strict=True,
    ):
        Image.fromarray(original).save(
            output_root / "original" / f"{image_id}.png", format="PNG"
        )
        Image.fromarray(adversarial).save(
            output_root / "adversarial" / f"{image_id}.png", format="PNG"
        )
        np.save(output_root / "perturbations" / f"{image_id}.npy", perturbation)


def generate_dataset(
    dataset_name: str,
    args: argparse.Namespace,
    attacker: MIGAttack,
) -> dict:
    dataset = ImageDataset(args.data_root, dataset_name, "clean")
    indices = list(range(len(dataset)))
    if args.limit > 0:
        indices = indices[: args.limit]
    indices = indices[args.shard_id :: args.num_shards]
    subset = Subset(dataset, indices)
    loader = DataLoader(
        subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )
    output_directory = args.output_root / dataset_name

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    for images, labels, class_names, image_ids in tqdm(loader):
        perturbations = attacker(images, labels, class_names)
        save_batch(output_directory, images, perturbations, image_ids)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    runtime = {
        "dataset": dataset_name,
        "sample_count": len(subset),
        "runtime_seconds": elapsed,
        "per_image_seconds": elapsed / len(subset),
        "peak_memory_bytes": torch.cuda.max_memory_allocated(),
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
    }
    log_directory = output_directory / "logs"
    log_directory.mkdir(parents=True, exist_ok=True)
    runtime_path = log_directory / f"runtime_shard_{args.shard_id}.json"
    runtime_path.write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(runtime))
    return runtime


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("MIGAttack generation requires a CUDA GPU")
    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        raise ValueError("Require 0 <= shard-id < num-shards")

    set_seed(args.seed)
    device = torch.device(args.device)
    recognizer = build_recognizer(
        args.mllm_model,
        device,
        batch_size=args.mllm_batch_size,
        image_size=ATTACK_SETTINGS.image_size,
    )
    attacker = MIGAttack(recognizer=recognizer, device=device)
    datasets = list(DATASETS) if args.dataset == "all" else [args.dataset]
    for dataset_name in datasets:
        set_seed(args.seed)
        generate_dataset(dataset_name, args, attacker)


if __name__ == "__main__":
    main()
