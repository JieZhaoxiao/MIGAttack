# MIGAttack

Official implementation of **MIGAttack: Transfer Attacks on Multi-Instance Images via Multimodal Large Language Model Guidance**.

## Dataset

The repository contains the two 1,000-image sets used in the paper. `data/imagenet` contains images from 1,000 ImageNet validation categories, and `data/imagenet_mi1k` contains images with at least two object instances from the ground-truth category. Each directory includes the clean images, adversarial examples generated on ResNet50, and `labels.csv`.

## Hardware Requirements

GPU: 1x high-end NVIDIA GPU with at least 16GB memory

## Software Requirements

Python: 3.10

CUDA: 12.8

cuDNN: a version compatible with CUDA 12.8

To install other requirements:

```bash
pip install -r requirements.txt
```

## MLLM Models

The MLLMs evaluated in the paper can be downloaded from Hugging Face:

- [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)
- [InternVL3.5-2B](https://huggingface.co/OpenGVLab/InternVL3_5-2B-HF)
- [BLIP-2 Flan-T5-XL](https://huggingface.co/Salesforce/blip2-flan-t5-xl)

## Evaluation

To evaluate the crafted adversarial examples on the nine normally trained models reported in the paper, run:

```bash
python evaluate.py --dataset imagenet --device cuda
python evaluate.py --dataset imagenet_mi1k --device cuda
```

The evaluator reports the ASR and running time of every model. Add `--output outputs/evaluation.json` to save the complete per-model results.

## Crafting Adversarial Examples

To craft adversarial examples, run this command:

```bash
python generate.py --dataset imagenet --mllm-model Qwen/Qwen3-VL-2B-Instruct
python generate.py --dataset imagenet --mllm-model OpenGVLab/InternVL3_5-2B-HF
python generate.py --dataset imagenet --mllm-model Salesforce/blip2-flan-t5-xl
```

Replace `imagenet` with `imagenet_mi1k` to craft adversarial examples on ImageNet-MI1K. The recognizer backend is selected automatically from `--mllm-model`. For InternVL3.5-2B, use the Transformers-format checkpoint ending in `-HF`.

The specific surrogate and black-box models supported by this release can be found in `migattack/settings.py` and `migattack/models.py`. You can use the `--dataset` parameter to generate adversarial examples on the ImageNet validation set or ImageNet-MI1K.

The results will be saved in the directory `<save path>`, including adversarial examples, perturbations, original images, and logs. The logs report total and per-image generation time on one GPU. Set `<save path>` with the `--output-root` parameter. Its default value is `outputs`.

## Acknowledgement

Thanks for the open-source code of [OPS](https://github.com/the-full/OPS). Some of our code is based on it.
