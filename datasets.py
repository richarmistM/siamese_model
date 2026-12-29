import os
import random
import zipfile
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset, BatchSampler


def image_index(root):
    root = Path(root)
    index = defaultdict(list)
    extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    if root.is_dir():
        for folder in root.iterdir():
            if folder.is_dir() and not folder.name.startswith('.'):
                index_paths = [str(p) for p in folder.iterdir()
                               if p.name.lower().endswith(extensions) and p.is_file()]
                if index_paths:
                    index[folder.name] = index_paths
    else:
        with zipfile.ZipFile(root) as archive:
            for name in archive.namelist():
                parts = name.split('/')
                if (len(parts) >= 2 and name.lower().endswith(extensions)
                        and not any(p.startswith('.') or p == '__MACOSX' for p in parts)):
                    index[parts[-2]].append(name)
    if not index:
        raise ValueError(f'找不到按类别分目录的图片: {root}')
    return index


def split_images(paths, mode, val_split):
    # 只有原文件也存在时，才把末尾的 _数字 识别为增强编号。
    stems = {Path(p).stem for p in paths}
    groups = defaultdict(list)
    for path in sorted(paths):
        stem = Path(path).stem
        while True:
            parent, _, suffix = stem.rpartition('_')
            if not suffix.isdecimal() or parent not in stems:
                break
            stem = parent
        groups[stem].append(path)
    rng = random.Random(42)
    keys = list(groups)
    rng.shuffle(keys)
    if mode != 'all':
        if len(keys) < 2:
            raise ValueError(f'至少需要两组独立原图: {paths[0]}')
        count = min(len(keys) - 1, max(1, round(len(keys) * val_split)))
        keys = keys[:count] if mode == 'val' else keys[count:]
    selected = [p for key in keys for p in groups[key]]
    rng.shuffle(selected)
    return selected


class StatusDataset(Dataset):
    def __init__(self, root_dir, transform=None, max_samples_per_class=float('inf'),
                 mode='train', val_split=0.2, index=None):
        if mode not in ('train', 'val', 'all') or not 0 < val_split < 1 or max_samples_per_class < 1:
            raise ValueError('请检查 mode、val_split 和 max_samples_per_class')
        self.root_dir = root_dir
        self.transform = transform
        self.mode = mode
        self.is_zip = Path(root_dir).is_file()
        self._archive = None
        self._pid = None
        index = image_index(root_dir) if index is None else index
        self.classes = sorted(index)
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}
        self.img_paths, self.labels = [], []
        for name, label in self.class_to_idx.items():
            paths = split_images(index[name], mode, val_split)
            paths = paths[:int(min(len(paths), max_samples_per_class))]
            self.img_paths.extend(paths)
            self.labels.extend([label] * len(paths))

    def close(self):
        if self._archive is not None:
            self._archive.close()
            self._archive = self._pid = None

    def __getstate__(self):
        return dict(self.__dict__, _archive=None, _pid=None)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        path = self.img_paths[idx]
        source = path
        if self.is_zip:
            if self._pid != os.getpid():
                self._archive = zipfile.ZipFile(self.root_dir)
                self._pid = os.getpid()
            source = BytesIO(self._archive.read(path))
        try:
            with Image.open(source) as src:
                image = src.convert('RGB')
        except OSError as exc:
            raise OSError(f'图片读取失败: {path}') from exc
        return (self.transform(image) if self.transform else image), self.labels[idx]


class _MetricDataset(Dataset):
    def __init__(self, status_dataset):
        self.status_dataset = status_dataset
        self.labels = status_dataset.labels
        self.label_to_indices = defaultdict(list)
        for i, label in enumerate(self.labels):
            self.label_to_indices[label].append(i)
        if len(self.label_to_indices) < 2 or min(map(len, self.label_to_indices.values())) < 2:
            raise ValueError('配对需要至少两类，每类在当前划分中至少两张图')
        self.others = {k: [j for j in self.label_to_indices if j != k]
                       for k in self.label_to_indices}

    def __len__(self):
        return len(self.labels)

    def rng(self, index):
        return random.Random(42 + index) if self.status_dataset.mode == 'val' else random

    def partner(self, index, positive, rng):
        label = self.labels[index]
        if not positive:
            label = rng.choice(self.others[label])
        indices = self.label_to_indices[label]
        other = rng.choice(indices)
        while other == index:
            other = rng.choice(indices)
        return self.status_dataset[other][0]


class SiameseStatusDataset(_MetricDataset):
    def __getitem__(self, index):
        rng = self.rng(index)
        target = rng.randrange(2)
        return (self.status_dataset[index][0], self.partner(index, target, rng)), target


class TripletStatusDataset(_MetricDataset):
    def __getitem__(self, index):
        rng = self.rng(index)
        return (self.status_dataset[index][0], self.partner(index, True, rng),
                self.partner(index, False, rng)), []


class BalancedBatchSampler(BatchSampler):
    # 不需要修改
    def __init__(self, labels, n_classes, n_samples):
        self.labels = labels
        self.labels_set = list(set(self.labels.numpy()))
        self.label_to_indices = {label: np.where(self.labels.numpy() == label)[0]
                                 for label in self.labels_set}
        for l in self.labels_set:
            np.random.shuffle(self.label_to_indices[l])
        self.used_label_indices_count = {label: 0 for label in self.labels_set}
        self.count = 0
        self.n_classes = n_classes
        self.n_samples = n_samples
        self.n_dataset = len(self.labels)
        self.batch_size = self.n_samples * self.n_classes

    def __iter__(self):
        self.count = 0
        while self.count + self.batch_size < self.n_dataset:
            classes = np.random.choice(self.labels_set, self.n_classes, replace=False)
            indices = []
            for class_ in classes:
                indices.extend(self.label_to_indices[class_][
                               self.used_label_indices_count[class_]:self.used_label_indices_count[
                                                                         class_] + self.n_samples])
                self.used_label_indices_count[class_] += self.n_samples
                if self.used_label_indices_count[class_] + self.n_samples > len(self.label_to_indices[class_]):
                    np.random.shuffle(self.label_to_indices[class_])
                    self.used_label_indices_count[class_] = 0
            yield indices
            self.count += self.n_classes * self.n_samples

    def __len__(self):
        return self.n_dataset // self.batch_size
