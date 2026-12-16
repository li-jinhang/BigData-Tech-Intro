# 大规模 GitHub 行为日志的开源项目推荐系统

> 《大数据技术导论》课程设计项目：基于 2024 年 4 月完整 720 小时 GH Archive 公开行为日志（1.59 亿条原始事件），构建覆盖 Spark/DuckDB 大数据清洗审计、多基线图协同对照、原创 **IGD-GCN** 推荐模型与交互式综合展示平台的端到端开源项目推荐系统。

主实验在 2024 年 4 月的公开事件中随机留出开发者—仓库对，预测隐藏的 PR 关系（`720h_random_pr_s42_u0`，985,297 候选仓库）；时序实验另行按 UTC 划窗预测未来周首次 PR 参与（`720h_temporal_pr_s42_u0`，984,782 候选仓库）。

## 最新核心实验结果（720h 全目录精确评估，dim=64，10 epochs）

| 模型 | Random Test NDCG@20 | Random Test Recall@20 | Random Tail R@20 | Random Head Exp | Temporal Test NDCG@20 | Temporal Test Recall@20 |
|---|---:|---:|---:|---:|---:|---:|
| `PR Popular` | `0.00994` | `0.02113` | `0.01362` | `60.09%` | `0.00879` | `0.01780` |
| `NGCF (lr=0.001)` | `0.05758` | `0.10235` | `0.14203` | `20.60%` | `0.03403` | `0.06284` |
| `MF-BPR` | `0.14400` | `0.21875` | `0.28138` | `49.74%` | `0.09549` | `0.16991` |
| `LightGCN (base)` | `0.18835` | `0.32363` | `0.39009` | `53.15%` | `0.12613` | `0.23818` |
| `LightGCN + Random DropEdge (0.8)` | `0.19289` | `0.32920` | `0.39767` | `49.68%` | `0.12886` | `0.24234` |
| `LightGCN + FREEDOM (0.6)` | `0.20764` | `0.34523` | `0.41395` | `40.48%` | `0.14090` | `0.26065` |
| `LightGCN + FREEDOM (0.5)` | `0.20865` | `0.34444` | `0.41727` | `37.63%` | `0.13962` | `0.25880` |
| **`IGD-GCN (原创模型, seed=42)`** | **`0.26755`** | **`0.42502`** | **`0.50466`** | **`33.31%`** | **`0.18589`** | **`0.32883`** |
| **`IGD-GCN (3 种子 Mean ± Std)`** | **`0.26533 ± 0.00198`** | **`0.42385 ± 0.00165`** | **`0.50406 ± 0.00131`** | **`33.93% ± 0.56%`** | **`0.18673 ± 0.00228`** | **`0.33010 ± 0.00111`** |

- 完整实验归档：[IGD-GCN 原创模型与消融报告](docs/experiments/2024-04-pr-igd-gcn/README.md) · [NGCF 与 FREEDOM 度敏感剪枝对照报告](docs/experiments/2024-04-pr-ngcf-freedom-dropout/README.md) · [720h 复现基线报告](docs/experiments/2024-04-pr-reproduction/README.md)

## 团队开发

| 要做的工作 | 主要入口 |
|---|---|
| 下载 GH Archive、清洗和核对数据 | `fetch.py`、`pipeline.py`、`audit.py` |
| 划分数据集、提取仓库文本和构建特征 | `dataset.py`、`archive_text.py`、`features.py` |
| 基线训练（MF / NGCF / LightGCN / FREEDOM）与评测 | `train.py`、`experiments.py`、`study.py`、`report.py` |
| 原创模型 **IGD-GCN** 训练、消融与导出 | `igd_gcn.py` |
| **综合展示平台（推荐，含曲线实验室与实时 GitHub Fold-in）** | `studio.py`、`ui/studio.html`、`启动综合展示平台.cmd` |
| 传统桌面或旧版网页演示 | `desktop.py`、`epoch_chart.py`、`serve.py`、`demo.html`，共用 `recommendation.py` |

复核已有结果可以直接查阅 [720 小时数据审计](docs/audits/720h.md)、[各阶段审计](docs/audits/)、[格式对照实验](docs/benchmarks/matched_format_benchmark.json)和[课程汇报 PPT](GitHub开源项目推荐_课程设计汇报.pptx)。这些资料可以独立阅读。原始归档、Parquet、模型权重和推理向量保存在各自的实验盘上。

在 Windows 的 Python 3.12 环境中克隆项目并查看本地进度。新克隆显示已完成 0 小时，状态查询不会启动下载。

```powershell
git clone https://github.com/li-jinhang/BigData-Tech-Intro.git
cd BigData-Tech-Intro
python pipeline.py status
Copy-Item settings.example.json settings.local.json
```

在 `settings.local.json` 中把 `data_dir` 和 `temp_dir` 设为同一数据盘上的绝对路径。例如使用 E 盘时，运行 `mountvol E:\ /L`，将输出中花括号内的 GUID 填入 `volume_guid`。开始清洗前，程序核对数据盘并预留 200 GiB 空间。Git 会忽略这份本机配置。

按负责的模块准备依赖。原实验的分环境版本见[运行环境记录](docs/environment.json)。

| 模块 | 依赖与本机设置 |
|---|---|
| 清洗与审计 | Windows Python 3.12、Java 21、PySpark 4.0.1、DuckDB 1.4.3、PyArrow、pandas、NumPy 和 requests。`java_home` 可指定 JDK 路径，留空时沿用系统 Java 环境。 |
| 推荐模型训练 | Python 3.11、支持 CUDA 的 PyTorch、NumPy 和 SciPy。`train_python` 填写该环境的 Python 路径。 |
| 文本特征 | Python 3.12、支持 CUDA 的 PyTorch、Transformers、FAISS、NumPy 和 SciPy。`feature_python` 指向该环境。`features.py` 从 `data_dir/encoders` 读取脚本中指定版本的 BGE 模型缓存。 |
| 桌面和网页演示 | 共用 DuckDB、PyArrow、NumPy 和 SciPy。桌面还需 PyQt5，`desktop_pythonw` 指向该环境的 `pythonw.exe`。网页还需 FastAPI 和 Uvicorn。演示读取已有的事件分区、数据集和模型产物。 |

`train_python` 和 `feature_python` 留空时，子进程沿用启动实验的 Python。正式对照会读取仓库中的 [文本权重选择记录](state/reports/text_scale_selection.json)。

## 运行和恢复

在本项目目录中，用数据处理环境运行以下 PowerShell 命令。

```powershell
python pipeline.py status
python pipeline.py run --hours 720
```

`run` 使用进程锁。再次运行时按小时核对提交记录和 Parquet 文件，跳过已验收小时。`supervise.py` 守护本次月度清洗任务，记录状态和缓存占用，失败后最多连续重启三次，数据盘恢复上线后可继续。监控记录位于 `state/monitor.json`。休眠期间任务暂停，系统重启后可从项目目录重新启动 `python supervise.py`。

## 数据布局

| 路径 | 内容 |
|---|---|
| `temp_dir/raw` | 正在下载的分片和压缩包。首小时原包用于性能实验，其余已验收的包按小时释放 |
| `data_dir/events` | 保留来源、UTC 时间、事件 ID、行为及 Bot 标记的 Parquet |
| `data_dir/snapshots` | 跨小时按事件 ID 去重并排除标记 Bot 后的关系边和用户—仓库对 |
| `data_dir/datasets` | 派生训练集、映射、划分、模型结果及可选内容特征 |
| `state/sources`、`state/hours`、`state/reports` | 源文件大小与 MD5、逐小时验收记录、阶段审计 |

Spark 读取 gzip，以显式 schema 筛选四种行为。Issues 和 PR 只取 opened。明细保留符合行为口径的 Bot 事件。16 小时起的审计区分 GitHub App、以连字符或下划线加 bot 结尾的账号、自述为 Bot 的 Flathub 账号及已观察到的临时 CI 和 smoke-test 命名模式。保留原始 ID 和命中原因统计；高活跃度本身不触发排除。前 12 小时的试运行使用较早的 App 后缀口径。

正式里程碑使用 Spark SQL 完成跨小时事件去重和关系级聚合，分块写出 Parquet。DuckDB 独立对账，并完成阈值分析与划分。审计明细包含 PR 度数最高的账号以便复核。可用 `python inventory.py` 通过归档响应头核算月度传输量。

## 划分与训练

用户评分按每个仓库的 Star、Fork、Issue、PR 是否出现分别计 1、2、3、5 分，单仓最多 6 分。用户需在 Train 内达到 10 分并覆盖至少 3 仓。随机主实验按目标对分层，全体唯一关系对在筛选前分配约 80%、10%、10%。用户筛选和训练已见仓库候选池会改变最终比例。审计同时保存过滤前后的正对数。时序实验按窗口起点约束首次交互和可用行为。

```powershell
python dataset.py --hours 720 --protocol random --cap 5000
python dataset.py --hours 720 --protocol temporal --cap 5000
# 切换到安装了 CUDA 版 PyTorch 的训练环境后运行
python train.py 720h_random_pr_s42_u5000 --model multirel --gamma 0.5
```

`--cap 0` 使用全部合格用户。训练对照包括热门 PR、BPR-MF、LightGCN 和多关系传播。通过 `--gamma 1` 和 `--gamma 0.5` 比较训练 Star 数前 10% 的仓库边权；使用同一数据集、种子和预算。`--pruning` 控制度数敏感采样的各关系保留率。验证有正样本时按 NDCG@20 保存 checkpoint。仅在最终配置冻结后显式运行 `--test`。统计中的“未见仓库”始终针对当前候选定义。

正式主实验保留完整候选图。从 Train 选 2,000 个仓库建立归档文本库，依次保留 1,000 个训练 PR 开发者最多的仓库，随机选 750 个其他有训练 PR 的仓库，再从其余候选中抽 250 个。候选不足时按实际数量补齐；固定种子为 42。全图和有文本目标子集都使用同一份全候选排名。时序实验使用行为特征。

`archive_text.py` 优先读取 opened PR 中经过仓库 ID 核验的简介与 Topics。两者均为空时，使用最多五条训练可见的 Issue 或 PR 标题，记录来源事件 ID；无文本的仓库保留缺失掩码。按小时清洗时额外导出精简文本分区。较早已释放的小时包只在需要补齐入选仓库的训练文本时，按归档清单择取重读。文本库只取 Train 已见的用户—仓库—行为，不读取 README、源码或 GitHub 账号凭据。`features.py` 使用本地冻结的 BGE 将归档文本编码为 384 维向量。

正式运行入口为 `python study.py --wait-for-month --target pr --cap 0 --repo-budget 0 --epochs 10`。两个 0 表示保留所有合格用户和训练已见仓库；文本预算在单独的仓库清单中控制。

本地月度任务在启动时立即巡检，此后每 20 分钟把完成小时数、最新归档小时、清洗进程状态和缓存占用写入 `state/cleaning-checks.jsonl`。等待期间每 30 秒查看月度审计标记。720 个小时全部提交、月度审计通过且两份关系快照就绪后，自动开始随机划分、训练和时序对照。进程锁覆盖等待和训练阶段。电脑休眠期间计时任务暂停；系统重启后，可重新运行上述月度命令和 `python supervise.py` 续跑。

编码使用本地冻结的 `BAAI/bge-small-en-v1.5`，通过 Transformers 读取最后一层的 CLS 向量并做 L2 归一化。对有文本的仓库按余弦相似度寻找最多 10 个邻居，归一化边权后，把邻居的可学习仓库向量按文本系数加到目标仓库的行为表示上。随机评测在全图和有文本目标的子集上同时报告 Recall@10、NDCG@10、Recall@20、NDCG@20。Valid NDCG@20 用于选择检查点。

## 综合展示平台（Web Studio）

`studio.py` 与 `ui/studio.html` 构成独立的交互式综合展示平台（默认搭载 `IGD-GCN` 引擎，支持在「训练曲线实验室」查看双协议逐轮验证曲线、在「我的 GitHub 实时推荐」通过零重训 Fold-in 对任意真实 GitHub 账号或自定义种子生成推荐、并在「历史开发者演示」查看历史开发者的个性化与热门基线对比）。

将权重包解压到项目根目录的 `weights_pack/` 后（或在 `settings.local.json` 配置已训练的 `data_dir`），直接双击 `启动综合展示平台.cmd`，或运行：

```powershell
python studio.py --host 127.0.0.1 --port 8788 --open
```

## 桌面演示

桌面界面使用 Qt 5（PyQt5），支持 Windows 高 DPI 缩放和抗锯齿曲线。双击 `启动桌面演示.cmd` 或使用装有 PyQt5 的环境运行 `python desktop.py`。在“项目推荐”中按登录名或 ID 查找开发者、随机换人、切换个性化与 PR 热门排名，并查看历史行为、共同交互与归档文本。“指标对照”展示全图与有文本目标子集的验证和测试指标。

“训练曲线”展示当前数据集各模型的逐轮验证指标与训练损失。移动指针或用左右键可读取指定 Epoch 的数值。新训练自动保存 `epochs.json`。整月随机 LightGCN 的十轮曲线来自同配置独立复跑，保存在 `replay_epochs.json`。其他历史模型按已保存的快照显示观测点，缺失轮次留空。推理、指标读取和绘图均在本机执行。

默认展示 14 天试验的文本系数 0.25 模型。整月随机实验生成正式测试汇总后，再次启动将采用按 Valid NDCG@20 入选的最佳个性化模型。可用 `python desktop.py 数据集名称 训练目录名` 打开其他已训练的个性化模型。首次打开某模型时会从已有检查点导出推理向量。

## 里程碑

满 24、168、336 和 720 小时生成独立审计。训练正式模型前先查看随机划分可评测用户数、仓库度门槛造成的 PR 损失、热门仓库的 Star 和 PR 份额，以及样本的显存峰值。短窗口的 CUDA 冒烟运行只能验证代码路径；全候选验证没有可命中正例时，报告用户数为零。
