"""Paper settings and model names used by MIGAttack."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AttackSettings:
    surrogate: str = "resnet50"
    epsilon: float = 16 / 255
    iterations: int = 10
    step_size: float = 1.6 / 255
    momentum: float = 1.0
    neighborhoods: int = 30
    transformations: int = 30
    guidance_interval: int = 2
    mllm: str = "Qwen/Qwen3-VL-2B-Instruct"
    seed: int = 0
    image_size: int = 224


ATTACK_SETTINGS = AttackSettings()

DATASETS = {
    "imagenet": "ImageNet validation set",
    "imagenet_mi1k": "ImageNet-MI1K",
}

# ResNet50 is the white-box surrogate and is intentionally excluded here.
TARGET_MODELS = {
    "vgg16": "VGG-16",
    "mobilenet_v2": "MobileNet-v2",
    "densenet121": "DenseNet-121",
    "visformer_small": "Visformer-S",
    "convnext_tiny": "ConvNeXt-T",
    "swin_tiny_patch4_window7_224": "Swin-T",
    "maxvit_tiny_tf_224": "MaxViT-T",
    "mixer_b16_224": "MLP-Mixer-B/16",
}

