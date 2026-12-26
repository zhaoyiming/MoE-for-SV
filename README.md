# MoE for speaker verification

**English** · [简体中文](README_zh.md)

Explore how input-dependent convolutions route different examples through a mixture of experts. This repository includes speaker-verification research experiments and a CIFAR-10 training example using ResNet-56.

[Models](models/)　·　[Configurations](config/)　·　[Visualizations](show/)

<p align="center"><img src="show/01_gray.jpg" alt="Expert-weight visualization from the archived experiment" width="500"></p>

## Follow one experiment

| Topic | Files |
| --- | --- |
| Dynamic convolution | [train_moe_dynamic.py](train_moe_dynamic.py) · [resnet56_dynamic.py](models/resnet56_dynamic.py) |
| Conditional convolution | [train_moe_cond.py](train_moe_cond.py) · [condconv.py](models/condconv.py) |
| Visualization | [draw.py](draw.py) · [show/](show/) |

Check the data path and device in the [dynamic configuration](config/config_moe_dynamic.py). Match each training script to the configuration it imports.

## Related papers

[Dynamic Convolution](https://arxiv.org/abs/1912.03458)　·　[WeightNet](https://arxiv.org/abs/2007.11823)

Set `MOE_ROOT` to the experiment directory and `MOE_DATA` to the CIFAR directory. Defaults are the repository and its `data/` folder. Checkpoints go under `$MOE_ROOT/checkpoints`. Use `CUDA_VISIBLE_DEVICES=1 python train_moe_dynamic.py` to select the second GPU or set `MOE_USE_CUDA=0` for the CPU path.
