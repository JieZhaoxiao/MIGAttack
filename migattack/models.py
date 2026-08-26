"""ImageNet surrogate and black-box target model loading."""

from __future__ import annotations

import timm
import torch
from torch import nn
from torchvision import models, transforms


TORCHVISION_MODELS = {
    "resnet50": models.resnet50,
    "vgg16": models.vgg16,
    "mobilenet_v2": models.mobilenet_v2,
    "densenet121": models.densenet121,
    "convnext_tiny": models.convnext_tiny,
}


class NormalizeInput(nn.Module):
    def __init__(self, mean, std, image_size: int = 224) -> None:
        super().__init__()
        self.resize = transforms.Resize(image_size)
        self.normalize = transforms.Normalize(mean=mean, std=std)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.normalize(self.resize(images))


def load_imagenet_model(model_name: str, device: torch.device) -> nn.Module:
    """Load a pretrained classifier with its ImageNet normalization."""
    if model_name in TORCHVISION_MODELS:
        classifier = TORCHVISION_MODELS[model_name](weights="DEFAULT")
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
    elif model_name in timm.list_models():
        classifier = timm.create_model(model_name, pretrained=True)
        config = classifier.default_cfg
        mean = config["mean"]
        std = config["std"]
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    model = nn.Sequential(NormalizeInput(mean, std), classifier.eval())
    return model.eval().to(device)

