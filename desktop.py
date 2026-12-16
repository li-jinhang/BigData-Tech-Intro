"""Native Windows demonstration of recommendations and measured validation results."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import os
import random
import subprocess
import sys
from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W

from epoch_chart import EpochChart
from recommendation import RecommendationIndex
from storage import DATA, PROJECT, load_json

PILOT = "336h_random_pr_s42_u0"
MONTH = "720h_random_pr_s42_u0"
PILOT_RUN = "multirel-content_text_g1.0_s42_d64_none_text0.25"
METRICS = ("recall@10", "ndcg@10", "recall@20", "ndcg@20")


def ready_index(dataset, run):
    if dataset is None:
        dataset, run = PILOT, PILOT_RUN
        monthly = DATA / "datasets" / MONTH
        if (monthly / "test_results.json").is_file():
            rows = load_json(monthly / "selection.json")["results"]
            best = max((r for r in rows if r["model"] != "pop"), key=lambda r: r["metrics"]["ndcg@20"])
            dataset = MONTH
            run = f"{best['model']}_{best['view']}_g{best['gamma']}_s42_d64_{best['pruning']}"
            if best["view"] == "text" and best["text_weight"] != 1:
                run += f"_text{best['text_weight']}"
    root = DATA / "datasets" / dataset / "runs" / run
    if not (root / "inference.npz").exists():
        from experiments import GPU_PYTHON

        config = load_json(root / "training.json")["config"]
        args = [str(GPU_PYTHON), str(PROJECT / "train.py"), dataset, "--export"]
        for key in (
            "model",
            "modality",
            "gamma",
            "dim",
            "seed",
            "pruning",
            "keep_rate",
            "msg_dropout",
            "text_weight",
        ):
            if key in config:
                args.extend(["--" + key.replace("_", "-"), str(config[key])])
        subprocess.run(
            args, check=True, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        )
    return RecommendationIndex(dataset, run)


def metric_rows(dataset):
    root = DATA / "datasets" / dataset
    splits = ["valid", "test"] if (root / "test_results.json").is_file() else ["valid"]
    for run in sorted((root / "runs").iterdir()):
        if not (run / "completed.json").is_file():
            continue
        config = load_json(run / "training.json")["config"]
        model = model_label(config)
        for split in splits:
            path = run / (split + ".json")
            if not path.is_file():
                continue
            scores = load_json(path)
            groups = [
                ("全图", scores),
                ("有文本目标", scores.get("content_subgroups", {}).get("archive_text", {})),
            ]
            for group, values in groups:
                if values.get("users", 0):
                    yield (
                        model,
                        split.title(),
                        group,
                        f"{values['users']:,}",
                        *(f"{values[k]:.5f}" for k in METRICS),
                    )


def model_label(config):
    model = {
        "lightgcn": "LightGCN",
        "ngcf": "NGCF",
        "mf": "BPR-MF",
        "pop": "PR 热门",
        "merged-content": "合并行为图",
        "multirel": "多关系图",
        "multirel-content": "多关系图",
    }.get(config["model"], config["model"])
    if config["model"].startswith("multirel"):
        model += f" · γ {config['gamma']:g}"
    if config["model"].endswith("-content"):
        model += f" · 文本 {config.get('text_weight', 1):g}"
    if config["pruning"] != "none":
        pruning_name = {
            "random": "随机剪枝",
            "uniform-rate": "FREEDOM 剪枝",
            "protect-pr": "保护PR剪枝",
        }.get(config["pruning"], config["pruning"])
        kr = config.get("keep_rate", 0.8)
        model += f" · {pruning_name}" + (f" {kr:g}" if kr != 0.8 else "")
    return model


STYLE = """
QWidget { font-family:'Microsoft YaHei UI'; font-size:14px; color:#232d31 }
QMainWindow,QWidget#work,QStackedWidget { background:#ffffff }
QFrame#rail { background:#f5f6f5; border-right:1px solid #e0e3e2 }
QLabel#title { font-size:30px;font-weight:700; }
QLabel#brand { font-size:18px;font-weight:700 }
QLabel#section { font-size:16px;font-weight:600 }
QLabel#muted { color:#53636a;font-size:13px }
QLabel#numeric { font-family:'Aptos','Microsoft YaHei UI';font-size:27px;font-weight:600 }
QFrame#metric { background:#f3f5f5;border-radius:10px }
QFrame#panel { background:white;border:1px solid #dce2e2;border-radius:12px }
QFrame#detail { background:#f2f5f4; border-radius:10px }
QPushButton,QComboBox,QLineEdit {background:white;border:1px solid #cbd3d2;border-radius:7px;min-height:28px;padding:2px 9px}
QPushButton:hover,QComboBox:hover {background:#f2f4f3}
QPushButton:focus,QLineEdit:focus,QComboBox:focus {border:1px solid #487779}
QPushButton#primary {background:#293b3c;color:white;border:1px solid #293b3c}
QPushButton#nav {text-align:left;background:transparent;border:none;padding:8px 12px;color:#536166}
QPushButton#nav:checked {background:#e1e7e5;color:#1d3233;font-weight:600}
QPushButton#nav:hover {background:#e8ecea}
QPushButton#nav:focus {border:1px solid #708987}
QComboBox::drop-down {width:20px;border:0}
QComboBox::down-arrow {image:url(__CHEVRON__);width:12px;height:12px}
QTableWidget { background:white;border:1px solid #e0e5e4;border-radius:9px;outline:0;selection-background-color:#e6efed;selection-color:#233936;alternate-background-color:#fafbfa }
QTableWidget::item { padding:2px 6px;border-bottom:1px solid #edf0ef }
QHeaderView::section {background:#f2f5f4;color:#4d5f61;border:none;padding:8px 5px;font-size:13px}
QToolTip {background:#ffffff;color:#24302f;border:1px solid #b7c7c3}
"""


def label(text, role=""):
    widget = W.QLabel(text)
    widget.setTextFormat(C.Qt.PlainText)
    widget.setObjectName(role)
    return widget


def table(titles, flex):
    view = W.QTableWidget(0, len(titles))
    view.setHorizontalHeaderLabels(titles)
    view.horizontalHeaderItem(flex).setTextAlignment(C.Qt.AlignLeft | C.Qt.AlignVCenter)
    view.setSelectionBehavior(W.QAbstractItemView.SelectRows)
    view.setSelectionMode(W.QAbstractItemView.SingleSelection)
    view.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
    view.setAlternatingRowColors(True)
    view.setShowGrid(False)
    view.verticalHeader().hide()
    view.verticalHeader().setDefaultSectionSize(34)
    header = view.horizontalHeader()
    header.setMinimumSectionSize(48)
    header.setSectionResizeMode(W.QHeaderView.ResizeToContents)
    header.setSectionResizeMode(flex, W.QHeaderView.Stretch)
    return view


def fill_table(view, rows):
    view.setRowCount(len(rows))
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            item = W.QTableWidgetItem(str(v))
            item.setToolTip(str(v))
            if str(v).replace(".", "").replace(",", "").isdigit():
                item.setTextAlignment(C.Qt.AlignRight | C.Qt.AlignVCenter)
            view.setItem(i, j, item)


def icon(path, light=False):
    from PyQt5.QtSvg import QSvgRenderer

    color = "#ffffff" if light else "#465855"
    doc = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="{path}" fill="none" stroke="{color}" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    pix = G.QPixmap(96, 96)
    pix.fill(C.Qt.transparent)
    painter = G.QPainter(pix)
    QSvgRenderer(doc.encode()).render(painter)
    painter.end()
    pix.setDevicePixelRatio(4)
    return G.QIcon(pix)


class Desktop(W.QMainWindow):
    def __init__(self, dataset=None, run=None):
        super().__init__()
        self.setWindowTitle("GitHub 开源项目推荐")
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.index = None
        self.cards = []
        self.setStyleSheet(
            STYLE.replace("__CHEVRON__", '"' + (PROJECT / "ui" / "chevron.svg").as_posix() + '"')
        )
        host = W.QWidget()
        self.setCentralWidget(host)
        row = W.QHBoxLayout(host)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        self.rail = W.QFrame()
        self.rail.setObjectName("rail")
        self.rail.setFixedWidth(192)
        row.addWidget(self.rail)
        nav = W.QVBoxLayout(self.rail)
        nav.setContentsMargins(13, 27, 13, 24)
        nav.setSpacing(5)
        brand = W.QHBoxLayout()
        mark = label("")
        mark.setFixedSize(32, 32)
        mark.setAlignment(C.Qt.AlignCenter)
        mark.setStyleSheet("background:#293b3c;border-radius:9px")
        mark.setPixmap(icon("M4 18 L10 5 L20 12 Z M4 18 L20 12", True).pixmap(24, 24))
        brand.addWidget(mark)
        brand.addWidget(label("开源项目推荐", "brand"))
        brand.addStretch()
        nav.addLayout(brand)
        nav.addSpacing(32)
        self.nav = []
        self.names = ("项目推荐", "训练曲线", "指标对照")
        for i, (name, path) in enumerate(
            zip(
                self.names,
                (
                    "M4 6H20 M4 12H17 M4 18H13",
                    "M3 4V20H21 M6 15L11 9L15 12L21 5",
                    "M3 5H21V19H3Z M3 10H21 M10 10V19",
                ),
            )
        ):
            btn = W.QPushButton(icon(path), "   " + name)
            btn.setObjectName("nav")
            btn.setCheckable(True)
            btn.clicked.connect(lambda _, i=i: self.show_page(i))
            nav.addWidget(btn)
            self.nav.append(btn)
        nav.addStretch()
        nav.addWidget(label("当前推荐模型", "muted"))
        self.run_name = label("加载中…", "section")
        self.run_name.setWordWrap(True)
        nav.addWidget(self.run_name)
        work = W.QWidget()
        work.setObjectName("work")
        row.addWidget(work, 1)
        body = W.QVBoxLayout(work)
        body.setContentsMargins(26, 20, 26, 16)
        body.setSpacing(10)
        self.title = label("项目推荐", "title")
        body.addWidget(self.title)
        self.caption = label("正在读取本地模型与归档索引…", "muted")
        body.addWidget(self.caption)
        body.addSpacing(6)
        self.stack = W.QStackedWidget()
        body.addWidget(self.stack, 1)
        rec = W.QWidget()
        recbox = W.QVBoxLayout(rec)
        recbox.setContentsMargins(0, 0, 0, 0)
        recbox.setSpacing(10)
        self.stack.addWidget(rec)
        bar = W.QHBoxLayout()
        self.query = W.QLineEdit()
        self.query.setPlaceholderText("登录名或开发者 ID")
        self.query.setMinimumWidth(108)
        self.query.returnPressed.connect(self.search)
        bar.addWidget(self.query, 1)
        search = W.QPushButton("查找")
        search.setObjectName("primary")
        search.clicked.connect(self.search)
        bar.addWidget(search)
        self.people = W.QComboBox()
        self.people.setMinimumContentsLength(9)
        self.people.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.people.currentIndexChanged.connect(self.rank)
        bar.addWidget(self.people, 1)
        sample = W.QPushButton("随机换人")
        sample.clicked.connect(self.sample)
        bar.addWidget(sample)
        self.mode = W.QComboBox()
        self.mode.addItems(("个性化推荐", "PR 热门推荐"))
        self.mode.currentIndexChanged.connect(self.rank)
        bar.addWidget(self.mode)
        recbox.addLayout(bar)
        self.status = label("正在加载…", "muted")
        recbox.addWidget(self.status)
        self.ranking = table(("排名", "推荐仓库", "排序分数", "训练开发者", "PR 开发者"), 1)
        self.ranking.currentCellChanged.connect(self.detail)
        recbox.addWidget(self.ranking, 1)
        panel = W.QFrame()
        panel.setObjectName("detail")
        details = W.QVBoxLayout(panel)
        details.setContentsMargins(14, 9, 14, 9)
        details.setSpacing(4)
        self.repo = label("仓库详情", "section")
        self.repo.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        details.addWidget(self.repo)
        self.note = label("", "muted")
        self.note.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        self.note.setWordWrap(True)
        details.addWidget(self.note)
        recbox.addWidget(panel)
        self.chart = EpochChart()
        self.stack.addWidget(self.chart)
        met = W.QWidget()
        layout = W.QVBoxLayout(met)
        layout.setContentsMargins(0, 0, 0, 0)
        self.grid = table(
            ("模型", "划分", "目标范围", "人数", "Recall@10", "NDCG@10", "Recall@20", "NDCG@20"), 0
        )
        layout.addWidget(self.grid)
        layout.addWidget(label("全图与有文本目标子集共用全候选排名。", "muted"))
        self.stack.addWidget(met)
        self.timer = C.QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.show_page(0)
        self.resize(1240, 786)
        self.submit(ready_index, (dataset, run), self.loaded)

    def show_page(self, i):
        self.stack.setCurrentIndex(i)
        self.title.setText(self.names[i])
        for n, button in enumerate(self.nav):
            button.setChecked(n == i)

    def submit(self, fn, args, done):
        if self.future:
            self.future.cancel()
        self.future = self.pool.submit(fn, *args)
        self.done = done
        self.timer.start(50)

    def poll(self):
        if self.future is None or not self.future.done():
            return
        self.timer.stop()
        future, self.future = self.future, None
        try:
            self.done(future.result())
        except Exception as e:
            self.status.setText(f"读取失败 · {e}")
            if not self.index:
                self.caption.setText(self.status.text())

    def loaded(self, index):
        self.index = index
        folder = DATA / "datasets" / index.dataset / "runs"
        self.run_name.setText(model_label(load_json(folder / index.run / "training.json")["config"]))
        self.caption.setText(
            f"GH Archive   /   {index.hours//24} 天历史数据      ·      {len(index.users):,} 名开发者      ·      {len(index.items):,} 个候选仓库"
        )
        runs = {}
        for path in sorted(folder.iterdir()):
            if (path / "training.json").is_file():
                cfg = load_json(path / "training.json")["config"]
                if cfg["model"] != "pop":
                    name = model_label(cfg)
                    runs[name if name not in runs else f"{name} ({path.name})"] = path
        self.chart.configure_runs(runs, index.run)
        fill_table(self.grid, list(metric_rows(index.dataset)))
        self.sample()

    def choose(self, ids):
        self.people.blockSignals(True)
        self.people.clear()
        for uid in ids:
            self.people.addItem(f"{self.index.names.get(uid) or uid}  ·  {uid}", uid)
        self.people.blockSignals(False)
        self.rank()

    def sample(self):
        if self.index is None:
            return
        self.query.clear()
        self.choose(
            int(self.index.users[i])
            for i in random.sample(range(len(self.index.users)), min(12, len(self.index.users)))
        )

    def search(self):
        if self.index is None:
            return
        q = self.query.text().strip().casefold()
        if not q:
            return self.sample()
        names = self.index.names
        exact = [u for u, n in names.items() if (n or "").casefold() == q or str(u) == q]
        self.choose(exact or islice((u for u, n in names.items() if q in (n or "").casefold()), 40))

    def rank(self, *_):
        if self.index is None:
            return
        self.cards = []
        self.ranking.setRowCount(0)
        self.repo.setText("仓库详情")
        self.note.clear()
        uid = self.people.currentData()
        if uid is None:
            if self.future:
                self.future.cancel()
                self.future = None
            self.timer.stop()
            self.status.setText("找不到匹配的历史开发者。")
            return
        self.status.setText("正在计算全候选排名…")
        self.submit(
            self.index.recommend,
            (int(uid), ("personal", "popular")[self.mode.currentIndex()]),
            self.ranked,
        )

    def ranked(self, result):
        self.cards = result["results"]
        self.status.setText(
            f"交互过 {result['degree']} 个仓库     /     "
            + "     ".join(
                f"{name}  {v}" for name, v in zip(("Star", "Fork", "Issue", "PR"), result["behaviors"])
            )
        )
        fill_table(
            self.ranking,
            [
                (f"{i:02d}", r["name"], f"{r['score']:.4f}", r["train_users"], r["pr_users"])
                for i, r in enumerate(self.cards, 1)
            ],
        )
        if self.cards:
            self.ranking.selectRow(0)

    def detail(self, row, *_):
        if not 0 <= row < len(self.cards):
            return
        r = self.cards[row]
        self.repo.setText(r["name"])
        b = r["bridge"]
        obs = (
            f"有 {b['users']} 名开发者也与历史仓库 {b['repo']} 交互。"
            if b
            else "未找到共同交互的训练开发者。"
        )
        self.note.setText(
            obs + "\n归档文本　" + (r["archive_text"][:220] or "本次文本库未覆盖该仓库。")
        )

    def closeEvent(self, event):
        self.timer.stop()
        self.pool.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(event)


def make_app():
    W.QApplication.setAttribute(C.Qt.AA_EnableHighDpiScaling)
    W.QApplication.setAttribute(C.Qt.AA_UseHighDpiPixmaps)
    G.QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        C.Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = W.QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?")
    parser.add_argument("run", nargs="?")
    args = parser.parse_args()
    if bool(args.dataset) != bool(args.run):
        parser.error("Specify both dataset and run, or neither")
    app = make_app()
    w = Desktop(args.dataset, args.run)
    size = app.primaryScreen().availableGeometry().size()
    w.resize(min(size.width() - 16, 1240), min(size.height() - 40, 786))
    w.show()
    sys.exit(app.exec_())
