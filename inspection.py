"""Local inference and review data for the Siamese desktop application."""

import csv
import io
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path

import torch
from networks import EnhancedEmbeddingNet, EnhancedSiameseNet
from PIL import Image, ImageOps
from torchvision.transforms import functional as TF

HERE = Path(__file__).resolve().parent
RUN = Path(os.getenv("SIAMESE_RUN", HERE.parent / "gpu_run"))
ARCHIVE = RUN.parent / "孪生网络训练样本.zip"
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
NAMES = {
    "IndicatorLight-Bright": "指示灯亮",
    "IndicatorLight-Dark": "指示灯灭",
    "isolate-close": "刀闸合闸",
    "isolate-open": "刀闸分闸",
    "char-fenhe-open": "分合字样 · 分",
    "char-fenhe-close": "分合字样 · 合",
    "-": "减号",
    "k": "k",
    **{str(i): f"数字 {i}" for i in range(10)},
}


def title(key):
    return NAMES.get(key, key)


@dataclass
class Result:
    source: str
    truth: str = ""
    ranks: tuple = ()
    vector: object = None
    error: str = ""
    raw: bytes = b""

    def status(self, threshold):
        if self.error:
            return "读取失败"
        if self.truth and self.truth != self.ranks[0][0]:
            return "误判"
        if self.ranks[0][1] < threshold:
            return "疑似未知"
        if self.ranks[0][1] - self.ranks[1][1] < 0.08:
            return "候选接近"
        return "正确" if self.truth else "已识别"

    def read(self):
        return self.raw or Path(self.source).read_bytes()


def list_images(paths):
    seen = set()
    for path in map(Path, paths):
        for p in path.rglob("*") if path.is_dir() else [path]:
            if p.suffix.lower() in EXTENSIONS and p.is_file() and p not in seen:
                seen.add(p)
                yield Result(str(p))


def mistakes():
    with (
        (RUN / "fp32_errors.csv").open(encoding="utf-8-sig") as f,
        zipfile.ZipFile(ARCHIVE) as z,
    ):
        for row in csv.DictReader(f):
            yield Result(row["file"], row["actual"], raw=z.read(row["file"]))


def decode(raw):
    with Image.open(io.BytesIO(raw)) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


class Engine:
    def __init__(self):
        weights = torch.load(RUN / "best.pth", map_location="cpu", weights_only=True)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.hardware = torch.cuda.get_device_name() if self.device == "cuda" else "CPU"
        self.classes = weights["classes"]
        self.centers = weights["centers"].to(self.device)
        self.size = weights["input_size"]
        self.epoch = weights["epoch"]
        self.net = EnhancedSiameseNet(EnhancedEmbeddingNet(pretrained=False))
        self.net.load_state_dict(weights["model_state_dict"])
        self.net.eval().to(self.device)

    @torch.inference_mode()
    def infer(self, images):
        batch = torch.stack(
            [
                TF.to_tensor(
                    im.resize((self.size, self.size), Image.Resampling.BILINEAR)
                )
                for im in images
            ]
        )
        batch = TF.normalize(batch, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        z = self.net.get_embedding(batch.to(self.device))
        scores, ids = (z @ self.centers.T).topk(3)
        return [
            (
                tuple((self.classes[j], score) for j, score in zip(indices, values)),
                vector,
            )
            for indices, values, vector in zip(
                ids.tolist(), scores.tolist(), z.cpu().numpy()
            )
        ]

    def batch(self, items, folders=False):
        pending, images = [], []
        for item in items:
            parent = Path(item.source).parent.name
            if folders and parent in self.classes:
                item.truth = parent
            try:
                images.append(
                    decode(item.read()).resize(
                        (self.size, self.size), Image.Resampling.BILINEAR
                    )
                )
                pending.append(item)
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                item.error = str(exc)
        if pending:
            for item, (ranks, vector) in zip(pending, self.infer(images)):
                item.ranks, item.vector = ranks, vector
        return items


def export_results(items, dest, threshold, cancelled=lambda: False):
    """Create a new review folder. Source files are never moved or overwritten."""
    dest.mkdir()
    with (dest / "识别结果.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "来源",
                "标注",
                "状态",
                "候选1",
                "相似度1",
                "候选2",
                "相似度2",
                "候选3",
                "相似度3",
                "备注",
            ]
        )
        for i, item in enumerate(items):
            if cancelled():
                return
            status = item.status(threshold)
            fields = [
                value for name, score in item.ranks for value in (name, round(score, 6))
            ]
            row = [
                item.source,
                item.truth,
                status,
                *fields,
                *([""] * (6 - len(fields))),
                item.error,
            ]
            w.writerow(
                [
                    "'" + v
                    if isinstance(v, str)
                    and len(v) > 1
                    and v.lstrip().startswith(("=", "+", "-", "@"))
                    else v
                    for v in row
                ]
            )
            if status in ("误判", "疑似未知", "候选接近"):
                folder = dest / status / (item.truth or "未标注")
                if folder.resolve().is_relative_to(dest.resolve()):
                    folder.mkdir(parents=True, exist_ok=True)
                    (folder / f"{i + 1:06d}_{Path(item.source).name}").write_bytes(
                        item.read()
                    )
