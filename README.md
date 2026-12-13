# Retina-CSNN

基于仿生视网膜与脉冲神经元的协同网络图像识别研究

[论文全文](manuscript/paper.md) · [比较协议](manuscript/comparison-v1.md) · [逐种子结果](manuscript/comparison-scores.csv) · [机制对照](runs/four/remote/paired-seeds.csv)

研究在相近参数量和训练步数下，固定的中心–周边差分前端与脉冲神经元能否改善受扰图像识别。模型在 CIFAR-10 上训练，在 CIFAR-10-C 的 15 类干扰、5 档强度上等权评测。每种条件保留 9,488 张图像，五个训练种子使用同一数据划分。

| 模型 | 可训练参数量 | 清晰准确率 | 受扰准确率 |
|---|---:|---:|---:|
| Retina-CSNN | 61,322 | 69.99% | 61.20% |
| 残差 CNN | 61,049 | 74.68% | 54.53% |
| 小型 ViT | 61,290 | 59.59% | 52.91% |

主实验训练 15 轮，按清晰验证集准确率选择检查点。相同浅层结构下，固定视网膜前端搭配连续激活也达到 60.98% 的平均受扰准确率。现有数据未显示稳定的正交互效应。评测集曾用于探索，结果限于本研究设置。

![各类干扰的准确率差](manuscript/category-gap.svg)

## 复核统计

在仓库根目录使用 Python 3.12 运行以下命令。仅依赖标准库，读取已保存的逐种子结果、尺度训练记录和干预数据，打印统计量并重绘图 5 和图 6。

```bash
python -X utf8 manuscript/chapter6.py
```

## 检查模型与重新训练

本地模型检查使用以下版本。训练环境需要支持 CUDA 的 PyTorch，原始 Colab 环境未完整记录，重新训练的数值可能不同。

```bash
python -m pip install torch==2.6.0 numpy==2.2.6 requests==2.34.2
python -m unittest test_cv
python parameter_audit.py
```

训练和评测脚本会按需下载 [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) 和 [CIFAR-10-C](https://zenodo.org/records/2535967) 至 data/cv。以下示例使用种子 17，需要 CUDA。运行前请确认磁盘空间和算力预算。

```bash
python followup.py fixed 17 train
python followup.py fixed 17 eval
python competition.py res 17 train
python competition.py res 17 eval
python competition.py vit 17 train
python competition.py vit 17 eval
```

- 五个种子为 17、42、73、101、137。followup.py 接受 cnn、raw、dogcnn、fixed、scale，依次对应原图 CNN、原图 CSNN、固定前端 CNN、固定前端 CSNN、可学习尺度 CSNN。
- 45 轮续训使用 competition.py 的 fixedlong、reslong、vitlong，先完成对应的 15 轮训练。检查点和评测计数写入 runs/four/full。续训会校验源码摘要。
- 完成五个种子的 fixed 和 scale 训练后，可用 python probe.py 重做尺度干预，输出 probe-retrained.csv。已发表格所用的 probe.csv 保留原值。
- 仓库提供实验源码、训练曲线数据、统计结果和论文。原始数据集、训练权重、云端授权及调度环境不随仓库分发。两份 fashion-grid 表供早期回归测试使用，未纳入论文主实验。
