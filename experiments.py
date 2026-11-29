"""Run the same validation budget for all models on a specified frozen dataset."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

from storage import DATA, PROJECT, SETTINGS, load_json, save_json

GPU_PYTHON = Path(SETTINGS["train_python"] or sys.executable)


def paired_intervals(first, second):
    if first.keys() != second.keys() or not first:
        raise ValueError("Paired comparisons require the same nonempty user set")
    keys = sorted(first)
    names = ["recall@10", "recall@20", "ndcg@10", "ndcg@20"]
    delta = np.array([[second[u][m] - first[u][m] for m in names] for u in keys])
    rng = np.random.default_rng(42)
    bootstrap = np.array(
        [delta[rng.integers(len(keys), size=len(keys))].mean(0) for _ in range(2000)]
    )
    bounds = np.quantile(bootstrap, [0.025, 0.975], axis=0)
    return {
        m: {
            "delta": float(delta[:, i].mean()),
            "lo": float(bounds[0, i]),
            "hi": float(bounds[1, i]),
        }
        for i, m in enumerate(names)
    }


def compare(dataset, epochs, final):
    root = DATA / "datasets" / dataset
    details = load_json(root / "dataset.json")
    if details["sets"][1]["positive_users"] == 0:
        raise ValueError("No warm validation users with positive targets")
    # Scientific conclusions are only reported for the full month.
    if final and not dataset.startswith("720h_"):
        raise ValueError("Test reporting is reserved for the full-month experiment")
    variants = [
        ("pop", "none", 1.0, "none"),
        ("mf", "none", 1.0, "none"),
        ("lightgcn", "none", 1.0, "none"),
        ("multirel", "none", 1.0, "none"),
        ("multirel", "none", 0.5, "none"),
    ]
    if (root / "features.json").is_file():
        variants.extend(
            [
                ("merged-content", "text", 1.0, "none"),
                ("multirel-content", "text", 1.0, "none"),
                ("multirel-content", "text", 0.5, "none"),
                ("multirel-content", "text", 1.0, "protect-pr"),
            ]
        )
    table = []
    tuning = PROJECT / "state" / "reports" / "text_scale_selection.json"
    text_scale = load_json(tuning)["selected"] if tuning.exists() else 1.0
    variants = [(*v, text_scale if v[1] == "text" else 1.0) for v in variants]
    if text_scale != 1.0 and (root / "features.json").is_file():
        variants.append(("multirel-content", "text", 1.0, "none", 1.0))
    with (root / "graph.npz").open("rb") as stream:
        graph_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    for model, view, gamma, rule, weight in variants:
        run = root / "runs" / f"{model}_{view}_g{gamma}_s42_d64_{rule}"
        if weight != 1.0:
            run = run.with_name(run.name + f"_text{weight}")
        args = [
            str(GPU_PYTHON),
            str(PROJECT / "train.py"),
            dataset,
            "--model",
            model,
            "--gamma",
            str(gamma),
            "--epochs",
            str(epochs),
            "--modality",
            view,
            "--pruning",
            rule,
        ]
        args.extend(["--text-weight", str(weight)])
        if final:
            if not (root / "selection.json").exists():
                raise ValueError("Validation selection must be frozen before Test")
            frozen = load_json(root / "selection.json")
            if (
                frozen["epochs"] != epochs
                or frozen["variants"] != [list(v) for v in variants]
                or frozen.get("text_scale", 1.0) != text_scale
            ):
                raise ValueError("Variant or budget changed after freezing validation results")
            args.append("--test")
        done = run / "completed.json"
        verified = done.is_file() and load_json(done) == {
            "epochs": epochs,
            "graph_file_sha256": graph_hash,
        }
        if final or not (verified and (run / "valid.json").is_file()):
            subprocess.run(args, cwd=PROJECT, check=True)
        elif (root / "features.json").exists() and not load_json(run / "valid.json").get(
            "content_subgroups"
        ):
            subprocess.run([*args, "--valid-only"], cwd=PROJECT, check=True)
        metrics = load_json(run / ("test.json" if final else "valid.json"))
        table.append(
            {
                "model": model,
                "view": view,
                "gamma": gamma,
                "pruning": rule,
                "text_weight": weight if view == "text" else 0.0,
                "metrics": metrics,
            }
        )
    target = root / ("test_results.json" if final else "selection.json")
    report = {
        "dataset": dataset,
        "epochs": epochs,
        "text_scale": text_scale,
        "selection_metric": "ndcg@20",
        "variants": variants,
        "results": table,
    }
    if final:
        report["valid_winner"] = load_json(root / "selection.json")["valid_winner"]
        base = load_json(root / "runs" / "multirel_none_g1.0_s42_d64_none" / "test_users.json")
        reduced = load_json(root / "runs" / "multirel_none_g0.5_s42_d64_none" / "test_users.json")
        report["popular_star_attenuation_paired_ci95"] = paired_intervals(base, reduced)
    else:
        winner = max(table, key=lambda row: row["metrics"]["ndcg@20"])
        report["valid_winner"] = {
            k: winner[k] for k in ("model", "view", "gamma", "pruning", "text_weight")
        }
    save_json(target, report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--final-test", action="store_true")
    a = p.parse_args()
    print(json.dumps(compare(a.dataset, a.epochs, a.final_test), indent=2))
