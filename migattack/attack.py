"""MIGAttack candidate generation, measurement, and selection."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from .ops import OPS
from .settings import ATTACK_SETTINGS


class MIGAttack(OPS):
    """Use a frozen MLLM to select among OPS candidate perturbation directions."""

    def __init__(
        self,
        recognizer,
        device: torch.device,
        surrogate: nn.Module | None = None,
        guidance_interval: int = ATTACK_SETTINGS.guidance_interval,
        **kwargs,
    ) -> None:
        super().__init__(device=device, surrogate=surrogate, **kwargs)
        if guidance_interval < 0:
            raise ValueError("guidance_interval must be non-negative")
        self.recognizer = recognizer
        self.guidance_interval = guidance_interval

    def _candidate_updates(
        self,
        images: torch.Tensor,
        delta: torch.Tensor,
        momentum: torch.Tensor,
        directions: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        candidate_deltas = []
        candidate_momenta = []
        for direction in directions:
            next_momentum = self.update_momentum(direction, momentum)
            next_delta = self.update_delta(images, delta, next_momentum)
            candidate_deltas.append(next_delta.detach())
            candidate_momenta.append(next_momentum.detach())
        return torch.stack(candidate_deltas), torch.stack(candidate_momenta)

    def _select_candidates(
        self,
        images: torch.Tensor,
        delta: torch.Tensor,
        momentum: torch.Tensor,
        candidate_deltas: torch.Tensor,
        candidate_momenta: torch.Tensor,
        class_names: Sequence[str],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        candidate_count, batch_size = candidate_deltas.shape[:2]
        current = (images + delta).detach()
        candidates = (images.unsqueeze(0) + candidate_deltas).detach()

        score_images = torch.cat((current.unsqueeze(0), candidates), dim=0)
        score_images = score_images.permute(1, 0, 2, 3, 4).reshape(
            batch_size * (candidate_count + 1), *images.shape[1:]
        )
        score_names = [
            name for name in class_names for _ in range(candidate_count + 1)
        ]
        scores = self.recognizer.score(score_images, score_names).reshape(
            batch_size, candidate_count + 1
        )
        rewards = scores[:, :1] - scores[:, 1:]
        selected = rewards.argmax(dim=1)
        batch_indices = torch.arange(batch_size, device=self.device)
        selected_rewards = rewards[batch_indices, selected]
        accept = (selected_rewards > 0).view(batch_size, 1, 1, 1)
        selected_delta = candidate_deltas[selected, batch_indices]
        selected_momentum = candidate_momenta[selected, batch_indices]
        next_delta = torch.where(accept, selected_delta, delta)
        next_momentum = torch.where(accept, selected_momentum, momentum)
        return next_delta.detach().requires_grad_(True), next_momentum

    def __call__(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        class_names: Sequence[str],
    ) -> torch.Tensor:
        images = images.detach().to(self.device)
        labels = labels.detach().to(self.device)
        delta = self.initialize_delta(images)
        self.initialize_neighborhoods(delta)
        momentum = torch.zeros_like(images)

        for iteration in range(self.iterations):
            averaged, neighborhoods = self.candidate_directions(
                images, delta, labels
            )
            if self.guidance_interval > 0 and (
                iteration + 1
            ) % self.guidance_interval == 0:
                candidate_deltas, candidate_momenta = self._candidate_updates(
                    images,
                    delta,
                    momentum,
                    [averaged, *neighborhoods],
                )
                delta, momentum = self._select_candidates(
                    images,
                    delta,
                    momentum,
                    candidate_deltas,
                    candidate_momenta,
                    class_names,
                )
            else:
                momentum = self.update_momentum(averaged, momentum)
                delta = self.update_delta(images, delta, momentum)

        return delta.detach()
