# MIGAttack

Official implementation of **MIGAttack: Transfer Attacks on Multi-Instance Images via Multimodal Large Language Model Guidance**.

## Dataset

The repository contains the two 1,000-image sets used in the paper. `data/imagenet` contains images from 1,000 ImageNet validation categories, and `data/imagenet_mi1k` contains images with at least two object instances from the ground-truth category. Each directory includes the clean images, adversarial examples generated on ResNet50, and `labels.csv`. Images are numbered from 1 to 1000.

The images originate from ImageNet and remain subject to the ImageNet terms of access and use.

## Environment

```bash
pip install -r requirements.txt
```

The paper uses Python 3.10, PyTorch 2.11.0, CUDA 12.8, and eight NVIDIA RTX 5090 GPUs.

## Evaluation

The evaluator uses the eight black-box target models reported in the paper and excludes the ResNet50 surrogate, defense models, and MLLMs.

```bash
python validate.py
python evaluate.py --dataset imagenet --device cuda
python evaluate.py --dataset imagenet_mi1k --device cuda
```

ASR and per-model running time are printed after evaluation. Add `--output outputs/evaluation.json` to save them.

## Generation

```bash
python generate.py --dataset imagenet --mllm-model Qwen/Qwen3-VL-2B-Instruct
python generate.py --dataset imagenet_mi1k --mllm-model Qwen/Qwen3-VL-2B-Instruct
```

The default configuration follows the paper: ResNet50 surrogate, untargeted $L_\infty$ attack, perturbation budget $16/255$, 10 iterations, step size $1.6/255$, momentum factor 1, 30 perturbation neighborhoods, 30 stochastic transformations per neighborhood, and Qwen3-VL-2B-Instruct guidance every two iterations. Generated images and runtime records are written to `outputs/`.

The OPS candidate-direction implementation follows the official [TransferAttack](https://github.com/Trustworthy-AI-Group/TransferAttack) project.

