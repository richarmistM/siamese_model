# Complex Lighting Status Detection with Siamese Networks
# 复杂光照环境下的状态标签检测系统
![项目截图]( chart/embeddings_train.png)
![项目截图]( chart/embeddings_val.png)

这是一个基于 **孪生网络 (Siamese Network)** 和 **度量学习 (Metric Learning)** 的计算机视觉项目。

本项目旨在解决工业或设备场景下，**复杂光照条件**（如强反光、暗光、阴影）下的状态标签识别问题。通过将图片映射到高维特征空间，利用对比损失（Contrastive Loss）或三元组损失（Triplet Loss）拉近同类距离、推开异类距离，从而实现高精度的分类。

## 📌 项目特点

* **鲁棒性强**：专门针对复杂光照设计，通过 `ColorJitter` 和 `RandomAdjustSharpness` 进行强力数据增强，模拟现实世界的恶劣环境。
* **度量学习架构**：支持 **Siamese Network (孪生网络)** 和 **Triplet Network (三元组网络)** 两种架构。
* **高效骨干网**：基于预训练的 **ResNet-18**，去除全连接层并添加 L2 归一化嵌入层 (128维)，兼顾速度与精度。
* **可视化分析**：提供 t-SNE 和 PCA 可视化工具，直观展示特征在空间中的分布情况。

---

## 数据与训练

直接传入 ZIP 或解压后的类别根目录。每个子目录对应一类，ZIP 可多包一层根目录。
本次数据共 167,776 张、20 类，包括数字 0–9、`-`、`k`，以及
`10`、`char-fenhe`、`isolate` 的 open/close 状态和 IndicatorLight 的 Bright/Dark 状态。
类别按目录名排序，使用旧模型时请核对类别顺序。

每类按原图组随机划分约 80% 训练、20% 验证，固定种子 42。
若同目录存在 `a.jpg`，则 `a_0.jpg` 等数字后缀版本随原图分组。
其他命名方式或缺失原图时需要自行核对分组。每个划分中每类至少需要两张图片才能训练。
`--max-samples-per-class` 在划分后对两边分别限量。验证配对固定，分类参考图只来自训练集。

在仓库根目录执行，以下示例假设压缩包位于上一级目录。

```powershell
python -m pip install -r requirements.txt
python -m unittest test_pipeline
python main.py --dataset-path "../孪生网络训练样本.zip" --batch-size 8 --epochs 30
python test_model0.py --dataset-path "../孪生网络训练样本.zip" --model-path saved_models/siamese_model.best.pth
```

默认使用 ImageNet 预训练权重。离线检查可加 `--no-pretrained --max-samples-per-class 2 --epochs 1`。
三元组训练加 `--model-type triplet --save-model saved_models/triplet.pth`。
每轮保存最新检查点和验证损失最低的 `.best.pth`。中断后用 `--resume saved_models/siamese_model.pth`
恢复上一完整轮，保持数据和训练参数一致。`--workers` 默认 0，每增加一个进程都会额外加载 ZIP 索引。

## 🛠️ 目录结构

```text
.
├── datasets/               # 数据集根目录
│   ├── 0/                  # 类别文件夹
│   ├── 1/
│   ├── ...
│   └── open/
├── saved_models/           # 存放训练好的模型权重 (.pth)
├── test_images/            # 存放用于单张测试的图片
│   └── img.jpg
├── datasets.py             # PyTorch Dataset 定义 (Siamese/Triplet 数据对构建)
├── losses.py               # 损失函数 (ContrastiveLoss, TripletLoss)
├── networks.py             # 网络结构 (ResNet18 Embedding Net)
├── main.py                 # 训练主程序
├── test_model.py           # 模型评估与可视化 (生成散点图)
├── test_model0.py          # 单张图片推理与批量准确率测试
├── metrics.py              # 评价指标
└── README.md               # 项目说明文档
```
