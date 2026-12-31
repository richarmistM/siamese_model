# 视检 · Siamese 设备状态识别

使用孪生网络识别设备面板上的数字、指示灯和开关状态。将裁剪好的单个目标拖入桌面应用，就能查看最相似的三个类别，批量筛选可疑结果，并导出需要复核的图片。

**20 个类别** · **167,776 张图片** · **99.65% 验证准确率**（排除与训练集重复的图片及其同组样本后，FP32 复测）

[识别与复核](#识别与复核) · [训练结果](#训练结果) · [启动桌面应用](#启动桌面应用) · [自行训练](#自行训练)

![识别工作台显示一张模糊的数字 8，右侧按相似度列出 8、6、0 三个候选](docs/screenshots/workbench.png)

## 识别与复核

上图中，模型将 [示例图片](test_images/img.jpg) 识别为数字 **8**，余弦相似度为 **0.9996**。次选是 6，两者相差 0.3501。相似度反映特征与类别中心的接近程度，不能直接当作正确概率。

| 操作 | 工作台行为 |
| --- | --- |
| 拖入图片或文件夹 | 递归处理图片，在列表中查看原图、前三个候选和分数。新批次会替换当前列表。 |
| 勾选「父目录名作为标注」 | 仅采用与模型类别完全匹配的目录名，自动标出预测与标注不一致的图片。 |
| 筛选并修正 | 首选低于默认阈值 0.75 时提示「疑似未知」，前两名分差小于 0.08 时提示「候选接近」。已知误判优先显示。 |
| 导出结果与复核图片 | 导出全批次 CSV，按复核状态及标注复制需复核的图片。人工修正不会改写原图或自动更新模型。 |
| 开启摄像头 | 将单个目标对准画面中央的绿色方框。画面在本机处理，停止后释放设备，不保存视频。 |

当前版本对**单个目标**分类，整张配电柜照片需要先裁剪。复核阈值是经验值，尚未用独立的未知类别数据校准。摄像头流程已用模拟视频帧测试，实体设备需现场验证。

<details>
<summary>查看本次训练的 20 个类别</summary>

| 类别组 | 目录标签 |
| --- | --- |
| 数字 | `0` 至 `9` |
| 符号与字母 | `-`、`k` |
| 指示灯 | `IndicatorLight-Bright`、`IndicatorLight-Dark` |
| 分合字样 | `char-fenhe-open`、`char-fenhe-close` |
| 隔离刀闸 | `isolate-open`、`isolate-close` |
| 开关标识 | `10-open`、`10-close` |

</details>

## 训练结果

在一张 **NVIDIA GeForce RTX 3060 Ti** 上完成 6 轮训练和逐轮验证，耗时约 **6 分 50 秒**，不含数据准备。第 5 轮在完整验证集上只错了 113 张。第 6 轮的训练损失继续下降，但多错了 2 张，因此保留第 5 轮模型。

![模型分析页展示六轮完整验证集准确率和训练损失，第五轮验证准确率最高](docs/screenshots/training.png)

| 第 5 轮评估方式 | 正确数 / 总数 | 错误数 | Top-1 准确率 |
| --- | ---: | ---: | ---: |
| 完整验证集 · 混合精度选模 | 33,695 / 33,808 | 113 | 99.67% |
| 完整验证集 · FP32 复测 | 33,693 / 33,808 | 115 | 99.66% |
| 排除重复组 · 混合精度 | 31,870 / 31,979 | 109 | 99.66% |
| **排除重复组 · FP32 复测** | **31,868 / 31,979** | **111** | **99.65%** |

### 为什么要排除重复组？

按类别和原图组划分后，训练集包含 133,968 张图片，验证集包含 33,808 张。例如同一目录有 `a.jpg` 时，`a_0.jpg` 和 `a_1.jpg` 会随原图一起划分。随后逐字节比对发现，仍有 **1,142 张**验证图片与训练图片内容完全相同。复测时一并排除同组的另外 687 张，保留 31,979 张。

这批验证数据也用于选择最佳轮次。尚未按设备、采集地点或时间做独立测试，文件名规则也可能漏掉近似图片，因此 99.65% 仅描述本次验证集表现。

### 哪些类别容易混淆？

在排除重复组后的 111 张 FP32 错例中，最常见的是将 `k` 判成 `isolate-open`（11 张），其次是将 `5` 判成 `0`（7 张）。工作台的「验证错例」可从本地压缩包重新读取这些图片。

<details>
<summary>混淆矩阵 · 完整验证集 33,808 张</summary>

行表示真实标签，列表示预测类别。下图来自第 5 轮的混合精度验证，对角线以外的数字是误判数量。

![二十类设备状态的混淆矩阵，行是标注，列是预测](docs/screenshots/confusion.png)

</details>

<details>
<summary>特征空间 · 训练集类别中心与 111 张错例</summary>

菱形代表训练集类别中心，圆点代表导入的错例，按预测类别着色。PCA 将 128 维特征投影到二维以便观察。实际分类使用完整的 128 维向量。

![PCA 投影展示类别中心与错例的位置](docs/screenshots/pca.png)

</details>

## 启动桌面应用

> **仓库不提供训练数据集和模型权重。** 启动识别需要本地 `best.pth`。已有兼容权重时，单图、批量和摄像头推理均无需原始训练集。没有权重时可按下节自行训练。

在仓库根目录打开 Anaconda PowerShell Prompt。本次 Windows 环境使用 Python 3.13、PyTorch 2.11.0、torchvision 0.26.0 和 CUDA 12.8。

```powershell
conda env create -f environment.yml
conda activate siamese_model
python -m unittest discover
```

已有同名环境可跳过创建。默认目录布局如下，`gpu_run` 和仓库放在同一级。

```text
工作目录/
├── siamese_model/            # 本仓库
├── gpu_run/
│   ├── best.pth              # 识别必需，含网络权重和类别中心
│   ├── metrics.jsonl         # 训练曲线
│   ├── fp32.json             # 全精度复测摘要
│   ├── confusion.csv         # 混淆矩阵
│   └── fp32_errors.csv       # 验证错例索引
└── 孪生网络训练样本.zip       # 训练或回看历史错例时使用
```

运行 `python desktop.py`。若 Miniconda 安装在 Windows 用户目录下，也可双击 [Start-Siamese.cmd](Start-Siamese.cmd)。应用优先使用 CUDA，推理时可回退到 CPU。

自定义运行目录时，在启动前设置 `$env:SIAMESE_RUN = "D:\experiments\gpu_run"`。错例回看会从该目录的上一级读取压缩包。

## 自行训练

### 生成桌面端权重

[GPU 训练流程](training/train.py) 使用 ImageNet 预训练的 ResNet-18，将 96 × 96 的 RGB 图像映射到 128 维归一化向量。训练时使用批内正负样本对的对比损失和辅助分类交叉熵。每轮结束后，用训练集同类向量的均值归一化得到类别中心，按余弦相似度选择最近类别。

训练需要支持 BF16 的 CUDA 显卡。首次运行可能下载 ResNet-18 预训练参数。将自己的 ZIP 放到上图位置，内部按 `类别名/图片` 组织，每类准备多组独立原图。下列命令使用新的输出目录，本次规模的图像缓存约需 4.64 GB。

```powershell
$env:SIAMESE_RUN = Join-Path (Split-Path $PWD.Path -Parent) "gpu_run_new"
python training/cache.py
python training/train.py
python training/audit.py
python training/report.py
python training/verify.py
python desktop.py
```

缓存脚本要求目标目录为空或尚未创建。训练采用批量大小 128、AdamW、余弦退火和 6 轮训练，保存最佳模型 `best.pth` 与末轮检查点 `last.pth`。后三个脚本依次检查跨集合重复文件、按组筛除重复样本、加载最佳权重做 FP32 复测。使用自己的数据时，结果会随类别和样本分布变化。

### 其他训练入口

[main.py](main.py) 保留了 224 × 224 的孪生网络和三元组训练入口，支持 ZIP 或解压目录、样本限量、续训和按验证损失保存检查点。可用 [test_model0.py](test_model0.py) 从训练集建立参考向量，用 [test_model.py](test_model.py) 绘制 PCA 或 t-SNE。

```powershell
python main.py --dataset-path "../孪生网络训练样本.zip" --model-type siamese --batch-size 8 --epochs 30
python test_model0.py --dataset-path "../孪生网络训练样本.zip" --model-path saved_models/siamese_model.best.pth
```

该入口生成的检查点缺少桌面端所需的类别中心。桌面端 [推理模块](inspection.py) 读取的字段为 `model_state_dict`、`classes`、`centers`、`input_size` 和 `epoch`，请使用上方 96 × 96 流程生成的权重。
