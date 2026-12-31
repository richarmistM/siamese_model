"""PySide6 inspection workstation. Run from the siamese_model Conda environment."""

import sys
from datetime import datetime
from itertools import islice
from pathlib import Path

from inspection import (
    HERE,
    Engine,
    Result,
    decode,
    export_results,
    list_images,
    mistakes,
    title,
)
from PIL import Image
from PySide6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QSortFilterProxyModel,
    Qt,
    QThread,
    Signal,
)
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QTableView,
    QVBoxLayout,
    QWidget,
)

STYLE = """
QWidget { color:#193347; font: 10pt "Microsoft YaHei UI"; }
QWidget#window {background:#eff4f6}
QFrame#card, QFrame#header {background:white; border:1px solid #dbe5ea;border-radius:13px}
QFrame#header {background:#112e40; border:0; border-radius:0}
QLabel#brand {color:#ffffff; font:bold 14pt "Microsoft YaHei UI"}
QLabel#device {color:#8ee4cd;font:10pt "Segoe UI"}
QLabel#heading {font:bold 12pt "Microsoft YaHei UI"}
QLabel#main {font:bold 18pt "Microsoft YaHei UI";color:#006f65}
QLabel#hint {color:#526c7e;font-size:9pt}
QLabel#badge {background:#daf4ec;color:#075b52;border-radius:6px;padding:4px 10px}
QPushButton,QComboBox,QDoubleSpinBox,QSpinBox {background:white;border:1px solid #cddbe1;padding:6px 11px;border-radius:7px;min-height:20px}
QPushButton:hover {background:#e4f3ef;border-color:#61af9d}
QPushButton:pressed {background:#cce7e0}
QPushButton:disabled {color:#899da7;background:#ebeff1}
QPushButton#primary {background:#007b70;border-color:#007b70;color:white;font-weight:bold}
QPushButton#primary:hover {background:#00695f}
QPushButton#primary:disabled {background:#759793;border-color:#759793}
QPushButton#nav {color:#cbdee6;background:transparent;border:0;padding:8px 15px}
QPushButton#nav:checked {color:#fff;background:#28506a;font-weight:bold}
QPushButton#nav:hover {background:#21465e}
QComboBox {padding-right:22px}
QComboBox QAbstractItemView {background:white;selection-background-color:#d1ede8;selection-color:#16394a}
QProgressBar {background:#eaf0f3;border:0;border-radius:3px;max-height:6px}
QProgressBar::chunk {background:#008577;border-radius:3px}
QTableView {border:0;background:white;alternate-background-color:#f7fafb;selection-background-color:#d9f1ec;selection-color:#133e40;outline:none}
QHeaderView::section {background:#edf3f6;border:0;text-align:left;color:#526878;padding:7px}
QToolTip {color:#153349;background:white;padding:5px}
"""


def label(text="", kind=""):
    x = QLabel(text)
    x.setTextFormat(Qt.PlainText)
    x.setObjectName(kind)
    return x


def button(text, slot, kind=""):
    x = QPushButton(text)
    x.setObjectName(kind)
    x.clicked.connect(slot)
    x.setCursor(Qt.PointingHandCursor)
    return x


def card(parent, stretch=0):
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(18, 14, 18, 14)
    layout.setSpacing(9)
    parent.addWidget(frame, stretch)
    return layout


def row(parent):
    r = QHBoxLayout()
    r.setSpacing(10)
    parent.addLayout(r)
    return r


def qt_image(im):
    im = im.convert("RGB")
    return QImage(
        im.tobytes(), im.width, im.height, im.width * 3, QImage.Format_RGB888
    ).copy()


class Preview(QWidget):
    def __init__(self):
        super().__init__()
        self.image = None
        self.setMinimumSize(270, 175)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def show_image(self, image):
        self.image = image
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#142c3c"))
        p.setPen(QColor("#254052"))
        for x in range(10, self.width(), 18):
            for y in range(10, self.height(), 18):
                p.drawPoint(x, y)
        if self.image is None:
            p.setPen(QColor("#c8dee5"))
            p.drawText(self.rect(), Qt.AlignCenter, "拖入设备局部图片或文件夹")
            return
        bounds = self.rect().adjusted(24, 20, -24, -20)
        size = self.image.size().scaled(bounds.size(), Qt.KeepAspectRatio)
        bounds.setSize(size)
        bounds.moveCenter(self.rect().center())
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawImage(bounds, self.image)
        p.setPen(QPen(QColor("#62dfc1"), 2))
        r = bounds.adjusted(-6, -6, 6, 6)
        for x, s in [(r.left(), 1), (r.right(), -1)]:
            for y, t in [(r.top(), 1), (r.bottom(), -1)]:
                p.drawLine(x, y, x + 13 * s, y)
                p.drawLine(x, y, x, y + 13 * t)


class Records(QAbstractTableModel):
    headers = ("图像", "模型首选", "余弦相似度", "真实标注", "复核状态")

    def __init__(self):
        super().__init__()
        self.items = []
        self.threshold = 0.75

    def rowCount(self, parent=None):
        return len(self.items)

    def columnCount(self, parent=None):
        return len(self.headers)

    def headerData(self, i, orientation, role):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal:
            return self.headers[i]

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return
        r = self.items[index.row()]
        col = index.column()
        if role == Qt.ToolTipRole:
            return r.error or r.source
        if role == Qt.ForegroundRole and col == 4:
            return QColor(
                "#007767"
                if r.status(self.threshold) in ("正确", "已识别")
                else "#af4b15"
            )
        if role == Qt.DisplayRole:
            return [
                Path(r.source).name,
                title(r.ranks[0][0]) if r.ranks else "—",
                f"{r.ranks[0][1]:.4f}" if r.ranks else "—",
                title(r.truth) or "—",
                r.status(self.threshold),
            ][col]

    def append(self, items):
        n = len(self.items)
        self.beginInsertRows(QModelIndex(), n, n + len(items) - 1)
        self.items.extend(items)
        self.endInsertRows()

    def clear(self):
        self.beginResetModel()
        self.items.clear()
        self.endResetModel()


class Worker(QThread):
    ready = Signal(object)
    results = Signal(object)
    live = Signal(object, object)
    message = Signal(str)
    failure = Signal(str)

    def __init__(self, engine, task, args):
        super().__init__()
        self.engine, self.task, self.args = engine, task, args

    def run(self):
        try:
            if self.task == "load":
                self.ready.emit(Engine())
            elif self.task == "camera":
                self.camera()
            elif self.task == "export":
                export_results(*self.args, cancelled=self.isInterruptionRequested)
                self.message.emit(f"导出目录　{self.args[1]}")
            else:
                paths, folders = self.args
                stream = mistakes() if self.task == "errors" else list_images(paths)
                count = 0
                while not self.isInterruptionRequested():
                    part = list(islice(stream, 24))
                    if not part:
                        break
                    self.results.emit(self.engine.batch(part, folders))
                    count += len(part)
                if count == 0 and not self.isInterruptionRequested():
                    self.message.emit("没有找到支持的图片文件")
                elif count:
                    self.message.emit(f"已处理 {count:,} 张图片")
        except Exception as exc:  # noqa: BLE001 - report worker failures on the GUI thread
            self.failure.emit(f"{type(exc).__name__}  {exc}")

    def camera(self):
        import cv2

        cap = cv2.VideoCapture(self.args)
        try:
            if not cap.isOpened():
                raise RuntimeError("无法打开摄像头，请检查设备编号和相机权限")
            while not self.isInterruptionRequested():
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("摄像头画面中断")
                h, w = frame.shape[:2]
                side = max(1, int(min(h, w) * 0.65))
                x, y = (w - side) // 2, (h - side) // 2
                roi = Image.fromarray(
                    cv2.cvtColor(frame[y : y + side, x : x + side], cv2.COLOR_BGR2RGB)
                )
                ranks, vector = self.engine.infer([roi])[0]
                cv2.rectangle(frame, (x, y), (x + side, y + side), (167, 227, 69), 3)
                image = qt_image(
                    Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                )
                self.live.emit(
                    image, Result("摄像头中央区域", ranks=ranks, vector=vector)
                )
                self.msleep(75)
        finally:
            cap.release()


class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("window")
        self.setWindowTitle("视检  ·  Siamese 设备状态识别")
        self.resize(1150, 820)
        self.setAcceptDrops(True)
        self.engine = self.worker = self.live_item = self.analysis = None
        self.closing = False
        self.dirty = False
        self.records = Records()
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        header = QFrame()
        header.setObjectName("header")
        bar = QHBoxLayout(header)
        bar.setContentsMargins(24, 13, 24, 13)
        bar.addWidget(label("视检   /   Siamese", "brand"))
        bar.addSpacing(25)
        self.tabs = []
        for i, name in enumerate(["识别工作台", "模型分析"]):
            b = button(name, lambda checked=False, i=i: self.page(i), "nav")
            b.setCheckable(True)
            self.tabs.append(b)
            bar.addWidget(b)
        self.tabs[0].setChecked(True)
        bar.addStretch()
        self.device = label("正在载入模型…", "device")
        bar.addWidget(self.device)
        root.addWidget(header)
        self.pages = QStackedWidget()
        root.addWidget(self.pages, 1)
        work = QWidget()
        self.pages.addWidget(work)
        box = QVBoxLayout(work)
        box.setContentsMargins(22, 16, 22, 10)
        box.setSpacing(13)
        tools = row(box)
        self.imports = [
            button("＋  导入图片", self.files, "primary"),
            button("导入文件夹", self.folder),
            button("验证错例", lambda: self.process([], True)),
            button("开启摄像头", self.camera),
        ]
        for b in self.imports:
            tools.addWidget(b)
        self.camera_id = QSpinBox()
        self.camera_id.setRange(0, 15)
        self.camera_id.setPrefix("设备 ")
        tools.addWidget(self.camera_id)
        tools.addStretch()
        self.folders = QCheckBox("父目录名作为标注")
        self.folders.setToolTip("只有与模型类别完全相同的目录名会被采用")
        tools.addWidget(self.folders)
        self.stop = button("停止", self.cancel)
        tools.addWidget(self.stop)

        mid = QHBoxLayout()
        mid.setSpacing(14)
        box.addLayout(mid, 6)
        left = card(mid, 11)
        h = row(left)
        h.addWidget(label("图像预览", "heading"))
        h.addStretch()
        self.dim = label("", "hint")
        h.addWidget(self.dim)
        self.preview = Preview()
        left.addWidget(self.preview, 1)
        self.filename = label("可拖放多张图片或文件夹", "hint")
        self.filename.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        left.addWidget(self.filename)
        right = card(mid, 9)
        right.setSpacing(6)
        line = row(right)
        line.addWidget(label("识别结果", "heading"))
        line.addStretch()
        self.badge = label("等待输入", "badge")
        line.addWidget(self.badge)
        self.winner = label("—", "main")
        right.addWidget(self.winner)
        line = row(right)
        line.addWidget(label("候选类别", "hint"))
        line.addStretch()
        line.addWidget(label("余弦相似度（非概率）", "hint"))
        self.scores = []
        for i in range(3):
            line = row(right)
            name = label("—")
            score = label("—")
            line.addWidget(name)
            line.addStretch()
            line.addWidget(score)
            track = QProgressBar()
            track.setRange(0, 10000)
            track.setTextVisible(False)
            if i:
                track.setStyleSheet("QProgressBar::chunk{background:#86b2bb}")
            right.addWidget(track)
            self.scores.append((name, score, track))
        right.addStretch()
        self.explain = label("", "hint")
        self.explain.setWordWrap(True)
        right.addWidget(self.explain)
        line = row(right)
        line.addWidget(label("未知阈值", "hint"))
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0, 1)
        self.threshold.setSingleStep(0.05)
        self.threshold.setValue(0.75)
        self.threshold.setToolTip(
            "低于阈值提示疑似未知。前两名差值小于 0.08 也需复核。阈值尚未校准。"
        )
        self.threshold.valueChanged.connect(self.changed_threshold)
        line.addWidget(self.threshold)
        line.addStretch()
        line.addWidget(label("修正标注", "hint"))
        self.truth = QComboBox()
        self.truth.setMinimumWidth(126)
        self.truth.addItem("未标注", "")
        self.truth.activated.connect(self.correct)
        line.addWidget(self.truth)
        lower = card(box, 4)
        line = row(lower)
        line.addWidget(label("本次识别", "heading"))
        self.count = label("0 张", "hint")
        line.addWidget(self.count)
        line.addStretch()
        self.filter = QComboBox()
        self.filter.addItems(
            ["全部结果", "误判", "疑似未知", "候选接近", "读取失败", "正确", "已识别"]
        )
        self.filter.currentIndexChanged.connect(self.filter_rows)
        line.addWidget(self.filter)
        self.save = button("导出结果与复核图片", self.export)
        line.addWidget(self.save)
        self.table = QTableView()
        self.table.setMinimumHeight(108)
        self.proxy = QSortFilterProxyModel()
        self.proxy.setSourceModel(self.records)
        self.proxy.setFilterKeyColumn(4)
        self.table.setModel(self.proxy)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(34)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Interactive)
        self.table.setColumnWidth(0, 300)
        self.table.selectionModel().currentRowChanged.connect(self.selected)
        lower.addWidget(self.table)
        self.status = label("正在载入最佳权重…", "hint")
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        box.addWidget(self.status)
        self.start("load", None)

    def page(self, i):
        if i:
            if self.analysis is None:
                from inspection_charts import Analysis

                self.analysis = Analysis()
                self.pages.addWidget(self.analysis)
            self.analysis.load(self.engine, self.records.items)
        self.pages.setCurrentIndex(i)
        for j, b in enumerate(self.tabs):
            b.setChecked(j == i)

    def busy(self):
        return self.worker is not None

    def controls(self):
        idle = not self.busy() and self.engine is not None
        for w in [*self.imports, self.tabs[1], self.camera_id, self.folders]:
            w.setEnabled(idle)
        self.save.setEnabled(idle and bool(self.records.items))
        self.stop.setEnabled(self.busy() and self.worker.task not in ("load", "export"))
        self.table.setEnabled(
            not self.live_item and not (self.busy() and self.worker.task == "camera")
        )
        self.truth.setEnabled(idle and self.current() is not None)
        self.threshold.setEnabled(not self.busy() or self.worker.task == "camera")
        self.filter.setEnabled(idle)

    def start(self, task, args):
        if self.busy():
            return
        w = self.worker = Worker(self.engine, task, args)
        w.ready.connect(self.loaded)
        w.results.connect(self.add)
        w.live.connect(self.frame)
        w.message.connect(self.message)
        w.failure.connect(self.failed)
        w.finished.connect(self.finished)
        self.controls()
        w.start()

    def message(self, text):
        if text.startswith("导出目录"):
            self.dirty = False
        self.status.setText(text)
        self.status.setToolTip(text)

    def loaded(self, engine):
        self.engine = engine
        self.device.setText(
            f"{engine.hardware}    /    ResNet-18    ·    Epoch {engine.epoch}"
        )
        for c in engine.classes:
            self.truth.addItem(title(c), c)

    def failed(self, text):
        self.message(text)
        if not self.closing:
            QMessageBox.warning(self, "操作未完成", text)

    def finished(self):
        w = self.worker
        self.worker = None
        w.deleteLater()
        if self.closing:
            self.close()
            return
        if w.task == "camera":
            self.message("摄像头已关闭")
            self.live_item = None
            self.selected()
        self.controls()
        if w.task == "load" and self.engine:
            self.process([HERE / "test_images" / "img.jpg"])

    def cancel(self):
        if self.worker:
            self.worker.requestInterruption()
            self.message("已请求停止，等待当前任务结束")

    def discard_ok(self):
        if not self.dirty:
            return True
        return (
            QMessageBox.question(
                self,
                "标注尚未导出",
                "继续将丢失未导出的人工修正，是否放弃修正？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            == QMessageBox.Yes
        )

    def closeEvent(self, event):
        if self.busy() and self.worker.task == "export":
            self.message("正在导出，请在完成后关闭窗口")
            event.ignore()
            return
        if not self.closing and not self.discard_ok():
            event.ignore()
            return
        if self.busy():
            self.closing = True
            self.cancel()
            event.ignore()
        else:
            event.accept()

    def files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "选择设备局部图片",
            "",
            "图像 (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff)",
        )
        if paths:
            self.process(paths)

    def folder(self):
        folder = QFileDialog.getExistingDirectory(self, "选择要递归识别的文件夹")
        if folder:
            self.process([folder])

    def dragEnterEvent(self, event):
        if self.engine and not self.busy() and event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = [
            url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()
        ]
        if paths and not self.busy():
            self.page(0)
            self.process(paths)
            event.acceptProposedAction()

    def process(self, paths, errors=False):
        if self.busy():
            return
        if not self.discard_ok():
            return
        self.dirty = False
        self.filter.setCurrentIndex(0)
        self.records.clear()
        self.selected()
        self.count.setText("0 张")
        self.message("正在读取历史错例…" if errors else "正在识别…")
        self.start("errors" if errors else "images", (paths, self.folders.isChecked()))

    def add(self, items):
        self.records.append(items)
        if len(self.records.items) == len(items):
            self.table.selectRow(0)
        self.counter()
        self.message(f"正在识别　已处理 {len(self.records.items):,} 张")

    def counter(self):
        self.count.setText(
            f"{self.proxy.rowCount():,} / {len(self.records.items):,} 张"
        )

    def filter_rows(self):
        self.proxy.setFilterFixedString(
            self.filter.currentText() if self.filter.currentIndex() else ""
        )
        if self.proxy.rowCount():
            self.table.selectRow(0)
        self.selected()
        self.counter()

    def current(self):
        ix = self.proxy.mapToSource(self.table.currentIndex())
        if ix.isValid() and ix.row() < len(self.records.items):
            return self.records.items[ix.row()]

    def selected(self, *args):
        if self.live_item:
            return
        r = self.current()
        self.truth.setEnabled(r is not None and not self.busy())
        self.truth.setCurrentIndex(self.truth.findData(r.truth) if r else 0)
        self.preview.show_image(None)
        self.dim.clear()
        self.filename.setText(
            Path(r.source).name if r else "拖入图片或文件夹后自动识别"
        )
        if r:
            self.filename.setToolTip(r.error or r.source)
            if not r.error:
                try:
                    im = decode(r.read())
                    self.dim.setText(f"{im.width} × {im.height} px")
                    im.thumbnail((1200, 1200))
                    self.preview.show_image(qt_image(im))
                except (OSError, ValueError, Image.DecompressionBombError) as exc:
                    self.filename.setText(str(exc))
        self.render_result(r)

    def render_result(self, r):
        ranks = r.ranks if r else ()
        status = r.status(self.threshold.value()) if r else "等待输入"
        warn = status in ("误判", "疑似未知", "候选接近", "读取失败")
        self.badge.setText(status)
        tip = {
            "误判": "模型首选与标注不同，请核对原图。",
            "疑似未知": "首选低于阈值，建议人工确认。",
            "候选接近": "前两名相似度差值小于 0.08，建议人工确认。",
            "读取失败": "无法解码图像，请检查格式或文件是否完整。",
        }
        self.explain.setText(
            tip.get(
                status,
                f"首选与次选相差 {ranks[0][1] - ranks[1][1]:.4f}" if ranks else "",
            )
        )
        self.badge.setStyleSheet("background:#fff0dd;color:#934500" if warn else "")
        self.winner.setText(
            ("待复核" if ranks[0][1] < self.threshold.value() else title(ranks[0][0]))
            if ranks
            else "—"
        )
        for i, (lab, value, track) in enumerate(self.scores):
            name, v = ranks[i] if ranks else ("", 0)
            lab.setText(f"{i + 1}    {title(name)}" if ranks else "—")
            value.setText(f"{v:.4f}" if ranks else "—")
            track.setValue(max(0, round(v * 10000)))

    def changed_threshold(self, v):
        self.records.threshold = v
        if self.records.items:
            self.records.dataChanged.emit(
                self.records.index(0, 4),
                self.records.index(len(self.records.items) - 1, 4),
            )
        self.counter()
        self.render_result(self.live_item or self.current())

    def correct(self, index):
        r = self.current()
        if r:
            i = self.proxy.mapToSource(self.table.currentIndex()).row()
            self.dirty = True
            r.truth = self.truth.itemData(index)
            self.records.dataChanged.emit(
                self.records.index(i, 3), self.records.index(i, 4)
            )
            self.selected()
            self.counter()

    def export(self):
        path = QFileDialog.getExistingDirectory(
            self, "选择导出位置（导出本次全部结果）"
        )
        if path:
            dest = Path(path) / datetime.now().strftime("视检_%Y%m%d_%H%M%S_%f")
            self.message("正在导出全部结果与复核图片…")
            self.start("export", (self.records.items, dest, self.threshold.value()))

    def camera(self):
        self.message("正在打开摄像头…")
        self.start("camera", self.camera_id.value())

    def frame(self, image, item):
        self.live_item = item
        self.preview.show_image(image)
        self.filename.setText("实时预览 · 请将单个目标放在绿色方框内")
        self.dim.setText("中央裁剪")
        self.truth.setCurrentIndex(0)
        self.render_result(item)
        self.message("实时识别中 · 画面仅在本机处理，不保存视频")


def main():
    app = QApplication(sys.argv)
    app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = Window()
    area = app.primaryScreen().availableGeometry()
    window.resize(min(1150, area.width() - 30), min(820, area.height() - 65))
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
