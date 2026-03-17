# Lab 2 VAE Solution

本目录提供一个可直接运行的 VAE 实验实现，用于完成 `lab2.md` 中的全部要求。

## 目录说明

- `vae_lab.py`: 主训练脚本，包含数据读取、VAE 模型、训练、采样与插值可视化。
- `lab2_analysis.md`: 第 6 题分析答案。
- `outputs/`: 训练后自动生成的结果目录。

## 环境准备

使用 **项目根目录** 的 `uv` 统一虚拟环境并安装依赖：

```bash
cd "/Users/forrestshu/Labs/GenAI"
uv venv
uv sync
```

## 运行方式

默认数据目录已经设置为：

```text
/Users/forrestshu/Database/Coursework Datasets/Face_Attributes_Data/Image
```

直接运行完整实验：

```bash
cd "/Users/forrestshu/Labs/GenAI"
uv run python lab2/vae_lab.py
```

如果只想做一次快速验证，可限制图片数量和训练轮数：

```bash
cd "/Users/forrestshu/Labs/GenAI"
uv run python lab2/vae_lab.py --limit-images 512 --epochs 1 --batch-size 64
```

## 输出结果

脚本默认会在 `outputs/` 下生成：

- `train_batch_grid.png`: 训练集一个 batch 的图像网格
- `best_vae.pt`: 验证集最优模型
- `loss_curves.png`: 训练/验证集的 MSE、KL 和总损失曲线
- `reconstructions.png`: 原图与重建图对比
- `generated_samples.png`: 从标准正态采样生成的人脸图像
- `latent_interpolation.png`: 潜空间线性插值结果
- `training_summary.json`: 训练摘要与损失历史
- `config.json`: 运行配置

## 说明

- 模型结构遵循题目要求：4 层卷积编码器、100 维潜变量、重参数化、双线性上采样解码器、Sigmoid 输出。
- 训练使用 `AdamW`，损失为 `MSE + beta * KL`。
- 默认会自动选择 `cuda`、`mps` 或 `cpu`。
