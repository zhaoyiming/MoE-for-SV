# 说话人验证中的混合专家模型

[English](README.md) · **简体中文**

研究动态卷积如何根据输入选择或组合专家参数。仓库收录面向说话人验证的探索及使用 ResNet-56 的 CIFAR-10 训练示例。

[模型](models/)　·　[配置](config/)　·　[可视化](show/)

<p align="center"><img src="show/01_gray.jpg" alt="实验保存的专家权重可视化" width="500"></p>

## 从一项实验开始

| 主题 | 文件 |
| --- | --- |
| 动态卷积 | [train_moe_dynamic.py](train_moe_dynamic.py) · [resnet56_dynamic.py](models/resnet56_dynamic.py) |
| 条件卷积 | [train_moe_cond.py](train_moe_cond.py) · [condconv.py](models/condconv.py) |
| 可视化 | [draw.py](draw.py) · [show/](show/) |

先检查[动态卷积配置](config/config_moe_dynamic.py)中的数据路径和设备。不同训练脚本使用各自导入的配置。

## 相关论文

[Dynamic Convolution](https://arxiv.org/abs/1912.03458)　·　[WeightNet](https://arxiv.org/abs/2007.11823)

通过 `MOE_ROOT` 指定实验根目录，`MOE_DATA` 指向 CIFAR 数据。默认使用仓库及其 `data/` 目录。权重写入 `$MOE_ROOT/checkpoints`。使用 `CUDA_VISIBLE_DEVICES=1 python train_moe_dynamic.py` 选择第二张 GPU，或设置 `MOE_USE_CUDA=0` 走 CPU 路径。
