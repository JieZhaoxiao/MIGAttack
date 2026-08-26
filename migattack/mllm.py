"""Frozen Qwen3-VL recognizability measurement for MIGAttack."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from PIL import Image


PROMPT = (
    "Does this image contain any visible object instance that is still "
    "recognizable as {class_name}? Consider all visible instances in the image "
    "and answer only Yes or No."
)


def yes_probability(logits: torch.Tensor, yes_id: int, no_id: int) -> torch.Tensor:
    answer_logits = torch.stack(
        (logits[..., yes_id], logits[..., no_id]), dim=-1
    )
    return answer_logits.softmax(dim=-1)[..., 0]


class QwenRecognizer:
    """Measure whether any ground-truth object instance remains recognizable."""

    def __init__(
        self,
        model_name: str,
        device: torch.device,
        batch_size: int = 16,
        image_size: int = 224,
    ) -> None:
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.device = torch.device(device)
        self.batch_size = batch_size
        self.image_size = image_size
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.processor.tokenizer.padding_side = "left"
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_name,
            dtype=dtype,
            attn_implementation="sdpa",
        ).eval().to(self.device)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        yes_tokens = self.processor.tokenizer.encode("Yes", add_special_tokens=False)
        no_tokens = self.processor.tokenizer.encode("No", add_special_tokens=False)
        if len(yes_tokens) != 1 or len(no_tokens) != 1:
            raise RuntimeError(
                f"Yes and No must each map to one token, got {yes_tokens} and {no_tokens}"
            )
        self.yes_id = yes_tokens[0]
        self.no_id = no_tokens[0]

    @staticmethod
    def _to_pil(images: torch.Tensor) -> list[Image.Image]:
        pixels = (
            images.detach()
            .clamp(0, 1)
            .mul(255)
            .round()
            .to(torch.uint8)
            .permute(0, 2, 3, 1)
            .cpu()
            .numpy()
        )
        return [Image.fromarray(array) for array in pixels]

    def _messages(
        self, images: Sequence[Image.Image], class_names: Sequence[str]
    ) -> list[list[dict]]:
        return [
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "image": image,
                            "resized_height": self.image_size,
                            "resized_width": self.image_size,
                        },
                        {
                            "type": "text",
                            "text": PROMPT.format(class_name=class_name),
                        },
                    ],
                }
            ]
            for image, class_name in zip(images, class_names, strict=True)
        ]

    @torch.inference_mode()
    def score(
        self, images: torch.Tensor, class_names: Sequence[str]
    ) -> torch.Tensor:
        if len(images) != len(class_names):
            raise ValueError("images and class_names must have the same length")

        pil_images = self._to_pil(images)
        scores = []
        for start in range(0, len(pil_images), self.batch_size):
            stop = min(start + self.batch_size, len(pil_images))
            inputs = self.processor.apply_chat_template(
                self._messages(pil_images[start:stop], class_names[start:stop]),
                tokenize=True,
                add_generation_prompt=True,
                padding=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**inputs, use_cache=False).logits[:, -1, :]
            scores.append(
                yes_probability(logits.float(), self.yes_id, self.no_id).cpu()
            )
        return torch.cat(scores).to(images.device)

