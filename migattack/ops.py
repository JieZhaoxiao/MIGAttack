"""OPS candidate-direction generation used by MIGAttack."""

from __future__ import annotations

import functools
import random
from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.transforms import functional as vision_functional

from .models import load_imagenet_model
from .settings import ATTACK_SETTINGS


TensorTransform = Callable[[torch.Tensor], torch.Tensor]


def identity(images: torch.Tensor) -> torch.Tensor:
    return images


def vertical_flip(images: torch.Tensor) -> torch.Tensor:
    return images.flip(dims=(2,))


def horizontal_flip(images: torch.Tensor) -> torch.Tensor:
    return images.flip(dims=(3,))


def vertical_shift(images: torch.Tensor) -> torch.Tensor:
    offset = np.random.randint(0, images.shape[2], dtype=np.int32)
    return images.roll(int(offset), dims=2)


def horizontal_shift(images: torch.Tensor) -> torch.Tensor:
    offset = np.random.randint(0, images.shape[3], dtype=np.int32)
    return images.roll(int(offset), dims=3)


class Scale:
    def __init__(self, factor: float) -> None:
        self.factor = factor

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        return images / self.factor


class Rotate:
    def __init__(self, angle: float) -> None:
        self.angle = angle

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        return vision_functional.rotate(images, angle=self.angle)


class InputDiversity:
    def __init__(self, resize_rate: float) -> None:
        self.resize_rate = resize_rate

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        image_size = images.shape[-1]
        resized_size = int(image_size * self.resize_rate)
        random_size = int(
            torch.randint(
                low=min(image_size, resized_size),
                high=max(image_size, resized_size),
                size=(1,),
                dtype=torch.int32,
            ).item()
        )
        resized = F.interpolate(
            images,
            size=(random_size, random_size),
            mode="bilinear",
            align_corners=False,
        )
        remaining = resized_size - random_size
        top = int(torch.randint(0, remaining, size=(1,), dtype=torch.int32).item())
        left = int(torch.randint(0, remaining, size=(1,), dtype=torch.int32).item())
        padded = F.pad(
            resized,
            (left, remaining - left, top, remaining - top),
            value=0,
        )
        return F.interpolate(
            padded,
            size=(image_size, image_size),
            mode="bilinear",
            align_corners=False,
        )


class OPS:
    """Generate the averaged OPS direction and per-neighborhood directions."""

    def __init__(
        self,
        device: torch.device,
        surrogate: nn.Module | None = None,
        epsilon: float = ATTACK_SETTINGS.epsilon,
        iterations: int = ATTACK_SETTINGS.iterations,
        step_size: float = ATTACK_SETTINGS.step_size,
        momentum: float = ATTACK_SETTINGS.momentum,
        neighborhoods: int = ATTACK_SETTINGS.neighborhoods,
        transformations: int = ATTACK_SETTINGS.transformations,
    ) -> None:
        self.device = torch.device(device)
        self.model = surrogate or load_imagenet_model(
            ATTACK_SETTINGS.surrogate, self.device
        )
        self.model.eval()
        self.epsilon = epsilon
        self.iterations = iterations
        self.step_size = step_size
        self.momentum_factor = momentum
        self.neighborhoods = neighborhoods
        self.transformations = transformations
        self.loss = nn.CrossEntropyLoss()
        self._epsilon_neighborhoods: list[torch.Tensor] = []

        self._basic_transforms: list[TensorTransform] = [
            identity,
            vertical_flip,
            horizontal_flip,
            vertical_shift,
            horizontal_shift,
            *[Rotate(angle) for angle in (5, -5, 15, -15, 45, -45, 90, -90, 180)],
            *[Scale(factor) for factor in range(2, 9)],
            *[InputDiversity(rate) for rate in np.arange(1.1, 3.0, 0.2)],
        ]

    def initialize_delta(self, images: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(images, device=self.device, requires_grad=True)

    def initialize_neighborhoods(self, delta: torch.Tensor) -> None:
        self._epsilon_neighborhoods = []
        ratios = np.arange(0.0, 1.5, 0.25) + 0.25
        for radius in 2.0 * self.epsilon * ratios:
            shape = (self.neighborhoods, *delta.shape[1:])
            noise = torch.zeros(shape).uniform_(-radius, radius).to(self.device)
            self._epsilon_neighborhoods.extend(noise)

    def _composed_transform(self, level: int) -> TensorTransform:
        selected = random.choices(self._basic_transforms, k=level)
        return functools.reduce(
            lambda first, second: lambda x: first(second(x)),
            selected,
            identity,
        )

    def _sample_transforms(self) -> list[TensorTransform]:
        pool = [
            self._composed_transform(level)
            for level in (2, 3, 4)
            for _ in range(len(self._basic_transforms))
        ]
        return random.sample(pool, min(self.transformations, len(pool)))

    def _gradient(
        self, images: torch.Tensor, delta: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        loss = self.loss(self.model(images + delta), labels)
        return torch.autograd.grad(loss, delta)[0]

    def candidate_directions(
        self, images: torch.Tensor, delta: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Return the OPS averaged direction and one direction per neighborhood."""
        base_gradient = self._gradient(images, delta, labels)
        total_gradient = base_gradient.clone()
        total_count = 1
        neighborhood_directions = []

        selected_neighborhoods = random.sample(
            self._epsilon_neighborhoods,
            min(self.neighborhoods, len(self._epsilon_neighborhoods)),
        )
        for perturbation in selected_neighborhoods:
            nearby_images = images + delta + perturbation
            neighborhood_sum = torch.zeros_like(delta)
            selected_transforms = self._sample_transforms()
            for transform in selected_transforms:
                loss = self.loss(self.model(transform(nearby_images)), labels)
                gradient = torch.autograd.grad(loss, delta)[0]
                neighborhood_sum += gradient
                total_gradient += gradient
            count = len(selected_transforms)
            neighborhood_directions.append(neighborhood_sum / count)
            total_count += count

        return total_gradient / total_count, neighborhood_directions

    def update_momentum(
        self, gradient: torch.Tensor, momentum: torch.Tensor
    ) -> torch.Tensor:
        scale = gradient.abs().mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-12)
        return self.momentum_factor * momentum + gradient / scale

    def update_delta(
        self,
        images: torch.Tensor,
        delta: torch.Tensor,
        momentum: torch.Tensor,
    ) -> torch.Tensor:
        updated = delta + self.step_size * momentum.sign()
        updated = updated.clamp(-self.epsilon, self.epsilon)
        updated = torch.minimum(torch.maximum(updated, -images), 1.0 - images)
        return updated.detach().requires_grad_(True)
