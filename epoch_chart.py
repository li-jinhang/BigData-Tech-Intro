"""Validation curves from measured epochs, including isolated validation replays."""

import math
from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W

from storage import load_json


GROUPS = {
    "推荐质量": (
        ("Recall@10", "recall@10"),
        ("NDCG@10", "ndcg@10"),
        ("Recall@20", "recall@20"),
        ("NDCG@20", "ndcg@20"),
    ),
    "有文本目标": (
        ("Recall@10", "recall@10"),
        ("NDCG@10", "ndcg@10"),
        ("Recall@20", "recall@20"),
        ("NDCG@20", "ndcg@20"),
    ),
    "曝光与覆盖": (
        ("热门曝光@20", "head_exposure@20"),
        ("目录覆盖@20", "coverage@20"),
        ("长尾 Recall@20", "tail_recall@20"),
    ),
    "训练损失": (("BPR 总损失", "loss"),),
}
PENS = (("#303030", None), ("#50778c", None), ("#886b44", (7, 3)), ("#655e82", (3, 3)))


def read_epochs(run):
    manifest = load_json(run / "training.json")
    for filename, title in (("epochs.json", "训练记录"), ("replay_epochs.json", "同配置复跑")):
        if (run / filename).is_file():
            history = load_json(run / filename)
            if history["graph_file_sha256"] == manifest["graph_file_sha256"] and history["epochs"]:
                return history["epochs"], title
    observed = {}
    for name in ("valid.json", "latest.json"):
        if (run / name).is_file():
            metrics = load_json(run / name)
            if "epoch" in metrics:
                observed.setdefault(metrics["epoch"], metrics)
    return [observed[k] for k in sorted(observed)], "历史快照 · 仅显示已保存轮次"


class Plot(W.QWidget):
    changed = C.pyqtSignal(int)

    def __init__(self):
        super().__init__()
        self.rows = []
        self.selected = 0
        self.setMinimumHeight(175)
        self.setMouseTracking(True)
        self.setFocusPolicy(C.Qt.StrongFocus)
        self.setAccessibleName("逐轮指标折线图")

    def set_series(self, rows, group):
        self.rows, self.group = rows, group
        self.fields = GROUPS[group]
        self.selected = max(0, len(rows) - 1)
        self.update()

    def values(self, row):
        if self.group == "有文本目标":
            row = row.get("content_subgroups", {}).get("archive_text", {})
        return [row.get(key) for _, key in self.fields]

    def x(self, epoch):
        return 66 + (self.width() - 98) * (epoch - 1) / max(1, self.rows[-1]["epoch"] - 1)

    def select(self, i):
        if self.rows and i != self.selected:
            self.selected = min(max(i, 0), len(self.rows) - 1)
            self.changed.emit(self.selected)
            self.update()

    def mouseMoveEvent(self, event):
        if self.rows:
            self.select(
                min(range(len(self.rows)), key=lambda i: abs(self.x(self.rows[i]["epoch"]) - event.x()))
            )

    def keyPressEvent(self, event):
        if event.key() in (C.Qt.Key_Left, C.Qt.Key_Right):
            self.select(self.selected + (1 if event.key() == C.Qt.Key_Right else -1))
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event):
        p = G.QPainter(self)
        p.setRenderHints(G.QPainter.Antialiasing | G.QPainter.TextAntialiasing)
        p.setFont(G.QFont("Aptos", 10))
        values = [self.values(r) for r in self.rows]
        nums = [v for vs in values for v in vs if v is not None]
        if not nums:
            p.drawText(self.rect(), C.Qt.AlignCenter, "此配置尚无该组逐轮记录")
            return
        top, bottom = 16, self.height() - 36
        peak = max(nums) or 1
        unit = 10 ** math.floor(math.log10(peak))
        ceiling = math.ceil(peak / unit * 2) * unit / 2

        def yp(v):
            return bottom - (bottom - top) * v / ceiling

        for i in range(5):
            v = ceiling * i / 4
            y = yp(v)
            p.setPen(G.QColor("#e3e8e8"))
            p.drawLine(C.QPointF(66, y), C.QPointF(self.width() - 32, y))
            p.setPen(G.QColor("#5d686d"))
            p.drawText(C.QRectF(0, y - 10, 55, 20), C.Qt.AlignRight | C.Qt.AlignVCenter, f"{v:.3f}")
        last = self.rows[-1]["epoch"]
        step = max(1, math.ceil(last / max(2, (self.width() - 98) // 44)))
        for epoch in range(1, last + 1, step):
            p.drawText(C.QRectF(self.x(epoch) - 22, bottom + 6, 44, 22), C.Qt.AlignCenter, str(epoch))
        x = self.x(self.rows[self.selected]["epoch"])
        p.setPen(G.QPen(G.QColor("#91a3a6"), 1, C.Qt.DotLine))
        p.drawLine(C.QPointF(x, top), C.QPointF(x, bottom))
        for j in range(len(self.fields)):
            prev = None
            color = G.QColor(PENS[j][0])
            for i, (r, vs) in enumerate(zip(self.rows, values)):
                if vs[j] is None:
                    prev = None
                    continue
                point = C.QPointF(self.x(r["epoch"]), yp(vs[j]))
                pen = G.QPen(color, 2.2)
                if PENS[j][1]:
                    pen.setDashPattern(list(PENS[j][1]))
                p.setPen(pen)
                if prev is not None and r["epoch"] == self.rows[i - 1]["epoch"] + 1:
                    p.drawLine(prev, point)
                p.setBrush(G.QColor("#ffffff"))
                p.setPen(G.QPen(color, 1.8))
                size = 4.5 if i == self.selected else 2.6
                p.drawEllipse(point, size, size)
                prev = point


class EpochChart(W.QWidget):
    def __init__(self):
        super().__init__()
        self.runs = {}
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        bar = W.QHBoxLayout()
        self.models = W.QComboBox()
        self.models.setMinimumContentsLength(14)
        self.models.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.group = W.QComboBox()
        self.group.addItems(GROUPS)
        bar.addWidget(W.QLabel("模型"))
        bar.addWidget(self.models, 1)
        bar.addSpacing(16)
        bar.addWidget(W.QLabel("指标"))
        bar.addWidget(self.group)
        layout.addLayout(bar)
        self.cardbar = W.QHBoxLayout()
        self.cardbar.setSpacing(10)
        layout.addLayout(self.cardbar)
        panel = W.QFrame()
        panel.setObjectName("panel")
        layout.addWidget(panel, 1)
        inside = W.QVBoxLayout(panel)
        inside.setContentsMargins(14, 12, 14, 8)
        self.caption = W.QLabel()
        self.caption.setObjectName("section")
        inside.addWidget(self.caption)
        self.plot = Plot()
        inside.addWidget(self.plot, 1)
        self.source = W.QLabel("正在读取训练记录…")
        self.source.setObjectName("muted")
        layout.addWidget(self.source)
        self.numbers = []
        self.models.currentIndexChanged.connect(self.select)
        self.group.currentIndexChanged.connect(self.select)
        self.plot.changed.connect(self.mark)

    def configure_runs(self, runs, active):
        self.runs = runs
        self.models.blockSignals(True)
        self.models.clear()
        self.models.addItems(runs)
        self.models.setCurrentText(
            next((k for k, v in runs.items() if v.name == active), next(iter(runs), ""))
        )
        self.models.blockSignals(False)
        self.select()

    def select(self, *_):
        run = self.runs.get(self.models.currentText())
        if run is None:
            return
        rows, source = read_epochs(run)
        group = self.group.currentText()
        self.plot.set_series(rows, group)
        while self.cardbar.count():
            old = self.cardbar.takeAt(0).widget()
            old.hide()
            old.deleteLater()
        self.numbers = []
        for i, (name, _) in enumerate(GROUPS[group]):
            cell = W.QFrame()
            cell.setObjectName("metric")
            col = W.QVBoxLayout(cell)
            col.setContentsMargins(14, 10, 14, 10)
            label = W.QLabel("●  " + name)
            label.setStyleSheet("color:" + PENS[i][0])
            value = W.QLabel("—")
            value.setObjectName("numeric")
            col.addWidget(label)
            col.addWidget(value)
            self.cardbar.addWidget(cell, 1)
            self.numbers.append(value)
        scope = "训练集" if group == "训练损失" else "验证集"
        self.source.setText(f"{scope}   /   {source}   /   {len(rows)} 个已记录轮次")
        self.mark(self.plot.selected)

    def mark(self, i):
        rows = self.plot.rows
        self.caption.setText(
            f"{self.group.currentText()}   ·   Epoch {rows[i]['epoch']:02d}" if rows else "逐轮指标"
        )
        if rows:
            for label, v in zip(self.numbers, self.plot.values(rows[i])):
                label.setText(f"{v:.5f}" if v is not None else "—")
