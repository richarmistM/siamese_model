import csv
import json

import numpy as np
from inspection import RUN, title
from matplotlib import colormaps, rc_context
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

TEAL = "#007b70"
INK = "#193346"


class Analysis(QWidget):
    def __init__(self):
        super().__init__()
        box = QVBoxLayout(self)
        row = QHBoxLayout()
        self.choice = QComboBox()
        self.choice.addItems(["训练曲线", "混淆矩阵", "特征空间 · PCA"])
        row.addWidget(self.choice)
        self.info = QLabel()
        row.addWidget(self.info)
        row.addStretch()
        box.addLayout(row)
        self.figure = Figure(layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        box.addWidget(self.canvas, 1)
        self.choice.currentIndexChanged.connect(self.render)

    def load(self, engine, items):
        self.engine, self.items = engine, items
        self.render()

    def render(self):
        with rc_context(
            {
                "font.family": ["Microsoft YaHei", "DejaVu Sans"],
                "font.size": 10,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "text.color": INK,
                "axes.edgecolor": "#bfd1d9",
            }
        ):
            self.figure.clear()
            try:
                [self.curves, self.matrix, self.pca][self.choice.currentIndex()]()
            except (ValueError, OSError, KeyError, IndexError, TypeError) as exc:
                self.info.setText("分析数据不可用")
                self.info.setToolTip(str(exc))
            self.canvas.draw()

    def curves(self):
        entries = [
            json.loads(line)
            for line in (RUN / "metrics.jsonl").read_text().splitlines()
            if line
        ]
        fp = json.loads((RUN / "fp32.json").read_text())
        self.info.setText(
            f"第 {fp['epoch']} 轮  ·  排除重复组后全精度准确率 "
            f"{fp['filtered_correct'] / fp['filtered_total']:.2%}  ·  {fp['filtered_total']:,} 张"
        )
        x = [d["epoch"] for d in entries]
        for ax, key, text, color in zip(
            self.figure.subplots(2, 1),
            ["accuracy", "loss"],
            ["完整验证集准确率 (%) · 混合精度", "训练损失"],
            [TEAL, "#4266ba"],
        ):
            y = [d[key] * (100 if key == "accuracy" else 1) for d in entries]
            ax.set_title(text, loc="left", pad=10)
            ax.grid(axis="y", alpha=0.2)
            ax.plot(x, y, color=color, marker="o", lw=2.5)
            ax.margins(y=0.25)
            ax.set_xticks(x, [f"第 {i} 轮" for i in x])
            for a, b in zip(x, y):
                ax.annotate(
                    f"{b:.3f}",
                    (a, b),
                    xytext=(0, 9),
                    textcoords="offset points",
                    ha="center",
                )

    def matrix(self):
        with (RUN / "confusion.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        names = [title(n) for n in rows[0][1:]]
        data = np.array([r[1:] for r in rows[1:]], dtype=int)
        self.info.setText(
            f"完整验证集 · 混合精度 · {data.sum():,} 张　 行：标注　列：预测　单位：张"
        )
        ax = self.figure.subplots()
        ax.imshow(
            data / data.sum(1, keepdims=True).clip(min=1),
            cmap="BuGn",
            aspect="auto",
            vmin=0,
            vmax=1,
        )
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(names)), names, fontsize=8)
        for i, j in zip(*data.nonzero()):
            ax.text(
                j,
                i,
                str(data[i, j]),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if i == j else INK,
            )

    def pca(self):
        centers = self.engine.centers.cpu().numpy()
        names = self.engine.classes
        valid = [r for r in self.items if r.ranks]
        self.info.setText(
            f"训练集类别中心（菱形）与当前批次（圆点） · {len(valid):,} 张 · 按预测类别着色"
        )
        base = centers.mean(0)
        axes = np.linalg.svd(centers - base, full_matrices=False)[2][:2].T
        xy = (centers - base) @ axes
        ax = self.figure.subplots()
        for i, key in enumerate(names):
            color = colormaps["tab20"](i % 20)
            vectors = [r.vector for r in valid if r.ranks[0][0] == key]
            if vectors:
                points = (np.array(vectors) - base) @ axes
                ax.scatter(*points.T, s=23, alpha=0.55, color=color)
            ax.scatter(*xy[i], s=55, marker="D", color=color)
            ax.annotate(
                key if key.isdigit() else title(key),
                xy[i],
                xytext=(6, 5) if key != "10-open" else (6, -12),
                textcoords="offset points",
                fontsize=9,
            )
        ax.margins(0.18)
        ax.set_xlabel("第一主成分")
        ax.set_ylabel("第二主成分")
        ax.grid(alpha=0.15)
