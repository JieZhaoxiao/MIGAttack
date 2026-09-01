"""Frozen MLLM recognizability measurement for MIGAttack."""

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
    """Return the normalized probability assigned to the answer `Yes'."""
    answer_logits = torch.stack(
        (logits[..., yes_id], logits[..., no_id]), dim=-1
    )
    return answer_logits.softmax(dim=-1)[..., 0]


def _answer_token_ids(tokenizer) -> tuple[int, int]:
    yes_tokens = tokenizer.encode("Yes", add_special_tokens=False)
    no_tokens = tokenizer.encode("No", add_special_tokens=False)
    if len(yes_tokens) != 1 or len(no_tokens) != 1:
        raise RuntimeError(
            f"Yes and No must each map to one token, got {yes_tokens} and {no_tokens}"
        )
    return yes_tokens[0], no_tokens[0]


def _freeze(model) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(False)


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


def _validate_batch(images: torch.Tensor, class_names: Sequence[str]) -> None:
    if len(images) != len(class_names):
        raise ValueError("images and class_names must have the same length")


class QwenRecognizer:
    """Measure recognizability with Qwen3-VL-2B-Instruct."""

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
        _freeze(self.model)
        self.yes_id, self.no_id = _answer_token_ids(self.processor.tokenizer)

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
        _validate_batch(images, class_names)
        pil_images = _to_pil(images)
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


class InternVLRecognizer:
    """Measure recognizability with the Transformers-format InternVL3.5-2B."""

    def __init__(
        self,
        model_name: str,
        device: torch.device,
        batch_size: int = 16,
        image_size: int = 224,
    ) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        del image_size
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.processor = AutoProcessor.from_pretrained(
            model_name, trust_remote_code=True
        )
        self.processor.tokenizer.padding_side = "left"
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            dtype=dtype,
            trust_remote_code=True,
        ).eval().to(self.device)
        _freeze(self.model)
        self.yes_id, self.no_id = _answer_token_ids(self.processor.tokenizer)

    @staticmethod
    def _messages(
        images: Sequence[Image.Image], class_names: Sequence[str]
    ) -> list[list[dict]]:
        return [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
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
        _validate_batch(images, class_names)
        pil_images = _to_pil(images)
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


class Blip2Recognizer:
    """Measure recognizability with BLIP-2 Flan-T5-XL."""

    def __init__(
        self,
        model_name: str,
        device: torch.device,
        batch_size: int = 16,
        image_size: int = 224,
    ) -> None:
        from transformers import Blip2ForConditionalGeneration, Blip2Processor

        del image_size
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.processor = Blip2Processor.from_pretrained(model_name)
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.model = Blip2ForConditionalGeneration.from_pretrained(
            model_name,
            dtype=dtype,
        ).eval().to(self.device)
        _freeze(self.model)
        self.yes_id, self.no_id = _answer_token_ids(self.processor.tokenizer)

    @torch.inference_mode()
    def score(
        self, images: torch.Tensor, class_names: Sequence[str]
    ) -> torch.Tensor:
        _validate_batch(images, class_names)
        pil_images = _to_pil(images)
        scores = []
        for start in range(0, len(pil_images), self.batch_size):
            stop = min(start + self.batch_size, len(pil_images))
            prompts = [
                PROMPT.format(class_name=class_name)
                for class_name in class_names[start:stop]
            ]
            inputs = self.processor(
                images=pil_images[start:stop],
                text=prompts,
                padding=True,
                return_tensors="pt",
            )
            inputs = {
                name: tensor.to(
                    device=self.device,
                    dtype=self.model.dtype if tensor.is_floating_point() else None,
                )
                for name, tensor in inputs.items()
            }
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=1,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
            )
            logits = outputs.scores[0]
            scores.append(
                yes_probability(logits.float(), self.yes_id, self.no_id).cpu()
            )
        return torch.cat(scores).to(images.device)


def build_recognizer(
    model_name: str,
    device: torch.device,
    batch_size: int = 16,
    image_size: int = 224,
):
    """Build the recognizer associated with a supported Table 4 checkpoint."""
    normalized_name = model_name.replace("\\", "/").lower()
    common = {
        "model_name": model_name,
        "device": device,
        "batch_size": batch_size,
        "image_size": image_size,
    }
    if "qwen3-vl" in normalized_name:
        return QwenRecognizer(**common)
    if "internvl3_5" in normalized_name or "internvl3.5" in normalized_name:
        if not normalized_name.endswith("-hf"):
            raise ValueError(
                "InternVL requires the Transformers-format checkpoint "
                "OpenGVLab/InternVL3_5-2B-HF"
            )
        return InternVLRecognizer(**common)
    if "blip2" in normalized_name:
        return Blip2Recognizer(**common)
    raise ValueError(
        "Unsupported MLLM checkpoint. Use Qwen3-VL-2B-Instruct, "
        "InternVL3_5-2B-HF, or blip2-flan-t5-xl."
    )
