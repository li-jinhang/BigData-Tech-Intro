"""Render a compact Chinese milestone report from measured, committed artifacts."""

from pathlib import Path
from storage import DATA, STATE, load_json
from fetch import hour_key


def render(hours):
    report = load_json(STATE / "reports" / f"{hours}h.json")
    raw = sum(load_json(STATE / "hours" / f"{hour_key(i)}.json")["raw_rows"] for i in range(hours))
    counts = report["event_counts"]
    lines = [
        f"# GitHub 公开行为审计 · {hours} 小时",
        "",
        f"从 2024 年 4 月 1 日 00:00 UTC 起，已核验 {hours} 个小时归档。输入 {raw:,} 条事件，"
        f"跨小时去重后得到 {counts['total']:,} 条目标行为。按本版自动化规则过滤后，{counts['retained']:,} 条进入关系聚合。",
        "",
        f"压缩归档共 {report['archive_bytes']/2**30:.2f} GiB，长期保留的小时明细共 {report['event_parquet_bytes']/2**20:.2f} MiB。",
        "",
        "## 目标行为与自动化账号",
        "",
        "| 排除原因 | 事件 | 其中 PR | 涉及用户 |",
        "|---|---:|---:|---:|",
    ]
    labels = {
        "bot_login_suffix": "用户名以 -bot 或 _bot 结尾",
        "github_app": "GitHub App 后缀",
        "self_identified_bot": "公开自述为 Bot 的 Flathub 账号",
        "test_fixture_repo": "已核实的 CI / smoke-test 仓库命名模式",
    }
    for row in report["excluded"]:
        lines.append(
            f"| {labels[row['automation_reason']]} | {row['events']:,} | {row['pr_events']:,} | {row['users']:,} |"
        )
    lines.extend(
        [
            "",
            "明细保留原始行为。自动化标签覆盖可识别的规则，按账号复查的候选名单见同名 JSON。",
            "",
            "## 用户和仓库门槛",
            "",
            "| 用户门槛 | 入选用户 | 关系对 | 跨至少 2 仓 PR 用户 | 跨至少 3 仓 PR 用户 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for key, label in (
        ("degree5", "至少五仓"),
        ("weighted", "加权分至少 10"),
        ("weighted_breadth", "加权分至少 10 且至少三仓"),
    ):
        c = report["cohorts"][key]
        lines.append(
            f"| {label} | {c['users']:,} | {c['pairs']:,} | {c['pr2_users']:,} | {c['pr3_users']:,} |"
        )
    lines.extend(
        ["", "| 每仓最低开发者数 | 仓库数 | 保留 PR 对 | 有 PR 的用户 |", "|---:|---:|---:|---:|"]
    )
    for r in report["repo_cuts"]:
        lines.append(f"| {r['m']} | {r['repos']:,} | {r['pr_pairs']:,} | {r['pr_users']:,} |")
    lines += ["", "## 热门集中度", ""]
    for r in report["popular_shares"]:
        lines.append(
            f"- 依 Star 人数排序的前 {r['q']:.0%} 仓库占全部 Star 关系的 {r['star_share']:.2%}，占 PR 关系的 {r['pr_share']:.2%}。"
        )
    lines += [
        "",
        "这些比例描述整个审计窗口。训练时仅从 Train 计算热门仓库。",
        "",
        "## 训练可见筛选与评测覆盖",
        "",
        "| 协议 | 用户 | 候选仓库 | 验证目标对 | 可评测验证用户 | 测试目标对 | 可评测测试用户 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    names = ["随机 PR", "随机 Issue 或 PR", "时序 PR"]
    for label, r in zip(names, report["candidate_protocols"]):
        valid, test = r["sets"][1:]
        lines.append(
            f"| {label} | {r['users']:,} | {r['items']:,} | {valid['positive_pairs']:,} | {valid['positive_users']:,} | {test['positive_pairs']:,} | {test['positive_users']:,} |"
        )
    lines += [
        "",
        "随机划分以用户—仓库对为单位，四种行为联动。筛选使用训练历史，评测使用训练已见候选仓库。上表中的测试列仅统计覆盖。",
    ]
    path = STATE / "reports" / f"{hours}h.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def render_study(release):
    config = load_json(release / "config.json")
    lines = [
        "# GitHub 多行为与归档文本增强推荐实验报告",
        "",
        f"数据窗口为 2024 年 4 月。主目标为 {config['target']}，随机种子为 {config['seed']}，"
        f"可训练模型的验证预算为 {config['epochs']} 轮。",
        "",
        "随机实验按关系对分层留出所有行为。时序实验按全局时间先后留出首次交互的仓库，采用行为模型。"
        "每组内部使用相同候选集进行全候选排序。训练已见仓库从该用户的排名中屏蔽。",
    ]
    for protocol, label in (("random", "随机关系补全"), ("temporal", "时序首次参与")):
        section = load_json(release / f"{protocol}.json")
        evaluation = section["test"]
        d = load_json(DATA / "datasets" / evaluation["dataset"] / "dataset.json")
        lines += [
            "",
            f"## {label}",
            "",
            f"训练可见条件筛出 {d['users']:,} 名开发者和 {d['items']:,} 个仓库。"
            f"验证覆盖 {d['sets'][1]['positive_users']:,} 人，测试覆盖 {d['sets'][2]['positive_users']:,} 人。",
        ]
        if not evaluation["results"]:
            lines += ["", "本协议的测试窗口没有可评测的暖目标。"]
            continue
        winner = section["selected"]
        validation = load_json(DATA / "datasets" / evaluation["dataset"] / "selection.json")
        def selected_metrics(rows):
            return next(row["metrics"] for row in rows if all(row[k] == v for k, v in winner.items()))
        valid_metrics = selected_metrics(validation["results"])
        test_metrics = selected_metrics(evaluation["results"])
        lines += [
            "",
            f"验证集按 NDCG@20 选择 {winner['model']}，模态 {winner['view']}，"
            f"热门 Star 系数 {winner['gamma']}，去噪方式 {winner['pruning']}。",
            "",
            "| 入选模型 | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 |",
            "|---|---:|---:|---:|---:|",
        ]
        metrics = ("recall@10", "ndcg@10", "recall@20", "ndcg@20")
        for split_name, scores in (("Valid", valid_metrics), ("Test", test_metrics)):
            lines.append(f"| {split_name} | " + " | ".join(f"{scores[k]:.5f}" for k in metrics) + " |")
        lines += [
            "| Test − Valid | " + " | ".join(f"{test_metrics[k]-valid_metrics[k]:+.5f}" for k in metrics) + " |",
            "",
            "Valid 同时用于选轮次和模型。两组的目标数量与用户构成也会影响指标差值。",
            "",
            "| 测试模型 / 模态 / 热门系数 / 去噪 / 文本系数 | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | 热门曝光@20 | 长尾 Recall@20 | 目录覆盖@20 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in evaluation["results"]:
            m = row["metrics"]
            values = [
                m.get(k)
                for k in (
                    "recall@10",
                    "ndcg@10",
                    "recall@20",
                    "ndcg@20",
                    "head_exposure@20",
                    "tail_recall@20",
                    "coverage@20",
                )
            ]
            lines.append(
                f"| {row['model']} / {row['view']} / {row['gamma']} / {row['pruning']} / {row.get('text_weight',0):g} | "
                + " | ".join(f"{v:.5f}" if v is not None else "—" for v in values)
                + " |"
            )
        lines += [
            "",
            "热门 Star 系数从 1 调整为 0.5 时，在相同用户上计算差值与配对自助法区间。",
            "",
        ]
        for metric, delta in evaluation["popular_star_attenuation_paired_ci95"].items():
            lines.append(
                f"- {metric} 平均差值 {delta['delta']:+.5f}，95% 区间 [{delta['lo']:+.5f}, {delta['hi']:+.5f}]。"
            )
        features = DATA / "datasets" / evaluation["dataset"] / "features.json"
        if features.exists():
            f = load_json(features)
            lines += [
                "",
                "以下指标沿用全候选排名，仅将相关目标限制到指定内容覆盖范围。每个分母只计具有该类目标的开发者。",
                "",
                "| 模型 / 模态 / 热门系数 / 去噪 / 文本系数 | 目标类型 | 用户 / 正对 | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
            for row in evaluation["results"]:
                for key, group in row["metrics"].get("content_subgroups", {}).items():
                    title = "有归档文本"
                    values = [
                        f"{group[m]:.5f}" if m in group else "—"
                        for m in ("recall@10", "ndcg@10", "recall@20", "ndcg@20")
                    ]
                    lines.append(
                        f"| {row['model']} / {row['view']} / {row['gamma']} / {row['pruning']} / {row.get('text_weight',0):g} | {title} | "
                        f"{group['users']} / {group['targets']} | " + " | ".join(values) + " |"
                    )
            lines += [
                "",
                f"候选仓库中 {f['views']['text']['available']:,} 个具有文本表示，"
                f"内容审计范围为 {f['collection_budget']:,} 个仓库。可用的文本表示参与固定近邻图传播，"
                "抽样优先覆盖有训练 PR 的仓库，因此子集指标的适用范围限于这批有文本目标。文本来源可按事件编号追溯。",
            ]
    lines += [
        "",
        "## 解释范围",
        "",
        "公开归档只覆盖被记录的行为。自动化规则可能遗漏脚本账号。"
        "未观测仓库用于训练负采样，其中可能包含开发者实际感兴趣的项目。"
        "随机实验从 Train 可见的归档事件提取文本，评估静态关系补全。时序结果受目标稀疏与仓库可见性变化影响。",
    ]
    path = release / "实验报告.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("hours", type=int)
    print(render(p.parse_args().hours))
