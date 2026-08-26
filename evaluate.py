#!/usr/bin/env python3
"""Evaluate the supplied MIGAttack samples on the eight black-box targets."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from migattack.data import ImageDataset
from migattack.models import load_imagenet_model
from migattack.settings import DATASETS, TARGET_MODELS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=(*DATASETS, "all"), default="all"
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--adversarial-root",
        type=Path,
        help="Optional directory containing generated <id>.png files.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=("cuda", "cpu"),
    )
    parser.add_argument(
        "--models",
        help="Comma-separated internal model names. The default evaluates all targets.",
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def selected_models(value: str | None) -> list[str]:
    if value is None:
        return list(TARGET_MODELS)
    names = [name.strip() for name in value.split(",") if name.strip()]
    unknown = set(names) - set(TARGET_MODELS)
    if unknown:
        raise ValueError(f"Unknown target models: {sorted(unknown)}")
    if not names:
        raise ValueError("At least one target model is required")
    return names


@torch.inference_mode()
def attack_success_rate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    incorrect = 0
    total = 0
    for images, labels, _, _ in tqdm(loader, leave=False):
        predictions = model(images.to(device)).argmax(dim=1).cpu()
        incorrect += int((predictions != labels).sum())
        total += labels.numel()
    return 100.0 * incorrect / total


def evaluate_dataset(
    dataset_name: str,
    args: argparse.Namespace,
    model_names: list[str],
    device: torch.device,
) -> dict:
    adversarial_root = None
    if args.adversarial_root is not None:
        adversarial_root = args.adversarial_root / dataset_name / "adversarial"
    dataset = ImageDataset(
        args.data_root,
        dataset_name,
        "adversarial",
        adversarial_root=adversarial_root,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    values = {}
    runtimes = {}
    dataset_started = time.perf_counter()
    for model_name in model_names:
        load_started = time.perf_counter()
        model = load_imagenet_model(model_name, device)
        load_seconds = time.perf_counter() - load_started

        evaluation_started = time.perf_counter()
        asr = attack_success_rate(model, loader, device)
        evaluation_seconds = time.perf_counter() - evaluation_started
        values[model_name] = asr
        runtimes[model_name] = {
            "load_seconds": load_seconds,
            "evaluation_seconds": evaluation_seconds,
        }
        print(
            f"{dataset_name} | {TARGET_MODELS[model_name]} | "
            f"ASR {asr:.1f}% | {evaluation_seconds:.1f}s"
        )

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    average = sum(values.values()) / len(values)
    return {
        "sample_count": len(dataset),
        "asr": values,
        "average_black_box_asr": average,
        "runtime": {
            "models": runtimes,
            "total_seconds": time.perf_counter() - dataset_started,
        },
    }


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    device = torch.device(args.device)
    names = selected_models(args.models)
    datasets = list(DATASETS) if args.dataset == "all" else [args.dataset]

    started = time.perf_counter()
    payload = {
        "device": str(device),
        "targets": names,
        "datasets": {
            name: evaluate_dataset(name, args, names, device) for name in datasets
        },
    }
    payload["total_runtime_seconds"] = time.perf_counter() - started
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

