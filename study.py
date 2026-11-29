"""Execute a frozen monthly study, resuming data collection and validated model runs."""

import argparse
import json
import msvcrt
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dataset import build
from experiments import GPU_PYTHON, compare
from storage import DATA, PROJECT, SETTINGS, STATE, check_disk, load_json, save_json

FEATURE_PYTHON = Path(SETTINGS["feature_python"] or sys.executable)
CHECK_INTERVAL = 20 * 60


def record_check(event, snapshot):
    row = {"time": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
           "event": event, "pid": os.getpid(), **snapshot}
    with (STATE / "cleaning-checks.jsonl").open("a", encoding="utf-8") as out:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")


def month_ready():
    report = STATE / "reports" / "720h.json"
    if not report.is_file():
        return False
    try:
        check_disk()
        snapshot = DATA / "snapshots" / "720h"
        return (load_json(report)["hours"] == 720
                and all((snapshot / f"{name}.parquet").stat().st_size > 0 for name in ("edges", "pairs")))
    except OSError:
        return False


def wait_for_month():
    from pipeline import status

    deadline = time.monotonic()
    while True:
        ready = month_ready()
        if ready or time.monotonic() >= deadline:
            st = status()
            row = {"hours": st["committed_hours"], "expected": st["expected_hours"],
                   "last_hour": st["last_hour"], "worker_running": st["running"],
                   "worker": st["worker"], "cache_bytes": st["cache_bytes"], "audit_ready": ready}
            if ready and st["committed_hours"] == st["expected_hours"]:
                record_check("cleaning_verified", row)
                return
            record_check("scheduled_check", row)
            deadline += CHECK_INTERVAL
            if deadline <= time.monotonic():
                deadline = time.monotonic() + CHECK_INTERVAL
        time.sleep(min(30, max(0.1, deadline - time.monotonic())))


def run_month(args):
    # The same lock covers waiting, handoff and training, including manual invocations.
    with (STATE / "month-study.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            if exc.errno != 13:
                raise
            print("The monthly study already has an active runner.", flush=True)
            return
        release = DATA / "studies" / f"2024-04_{args.target}_u{args.cap}_r{args.repo_budget}_e{args.epochs}"
        if (release / "progress.json").is_file() and load_json(release / "progress.json")["stage"] == "complete":
            print(release, flush=True)
            return
        if args.wait_for_month:
            wait_for_month()
        if not month_ready():
            raise RuntimeError("Monthly audit and both snapshot files must be available")
        record_check("study_starting", {"release": str(release)})
        try:
            print(execute(args.target, args.cap, args.repo_budget, args.epochs), flush=True)
        except Exception as exc:
            record_check("study_failed", {"error": str(exc)})
            raise
        record_check("study_complete", {"release": str(release)})


def weekly_pilot():
    from report import render

    while not (STATE / "reports" / "168h.json").is_file():
        time.sleep(60)
    render(168)
    trials = []
    for repo_budget in (0, 2000):
        report = build(168, "random", 42, 5000, "pr", repo_budget)
        trial = {"dataset": report}
        if report["sets"][1]["positive_users"]:
            subprocess.run(
                [
                    str(GPU_PYTHON),
                    str(PROJECT / "train.py"),
                    report["dataset"],
                    "--model",
                    "multirel",
                    "--epochs",
                    "1",
                ],
                check=True,
            )
            trial["cuda"] = load_json(
                DATA
                / "datasets"
                / report["dataset"]
                / "runs"
                / "multirel_none_g1.0_s42_d64_none"
                / "latest.json"
            )
        trials.append(trial)
    save_json(STATE / "reports" / "weekly_budget.json", {"trials": trials})


def execute(target, cap, repo_budget, epochs):
    check_disk()
    audit = STATE / "reports" / "720h.json"
    if not audit.is_file():
        raise FileNotFoundError("The audited monthly dataset is still being built")
    config = {
        "target": target,
        "users": cap,
        "repositories": repo_budget,
        "epochs": epochs,
        "seed": 42,
    }
    release = DATA / "studies" / f"2024-04_{target}_u{cap}_r{repo_budget}_e{epochs}"
    release.mkdir(parents=True, exist_ok=True)
    save_json(release / "config.json", config)
    for protocol in ("random", "temporal"):
        report = build(720, protocol, 42, cap, target, repo_budget)
        dataset = report["dataset"]
        dest = DATA / "datasets" / dataset
        if not report["sets"][1]["positive_users"]:
            raise ValueError(f"No evaluable validation users for {dataset}")
        if protocol == "random" and not (dest / "features.json").is_file():
            compare(dataset, epochs, False)
            save_json(
                release / "progress.json", {"stage": "selecting_archive_text", "dataset": dataset}
            )
            subprocess.run([sys.executable, str(PROJECT / "content.py"), dataset], check=True)
            save_json(release / "progress.json", {"stage": "encoding", "dataset": dataset})
            subprocess.run([str(FEATURE_PYTHON), str(PROJECT / "features.py"), dataset], check=True)
        result_path = release / f"{protocol}.json"
        if not result_path.exists():
            save_json(release / "progress.json", {"stage": "validation", "dataset": dataset})
            selection = compare(dataset, epochs, False)
            if report["sets"][2]["positive_users"]:
                result = compare(dataset, epochs, True)
            else:
                result = {"dataset": dataset, "test_users": 0, "results": []}
            save_json(result_path, {"selected": selection["valid_winner"], "test": result})
    from report import render_study

    render_study(release)
    save_json(release / "progress.json", {"stage": "complete", "protocols": ["random", "temporal"]})
    return release


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weekly-pilot", action="store_true")
    p.add_argument("--wait-for-month", action="store_true")
    p.add_argument("--target", choices=["pr", "participation"])
    p.add_argument("--cap", type=int)
    p.add_argument("--repo-budget", type=int)
    p.add_argument("--epochs", type=int, default=10)
    a = p.parse_args()
    if a.weekly_pilot:
        weekly_pilot()
    elif None in (a.target, a.cap, a.repo_budget):
        p.error("The monthly study requires --target, --cap and --repo-budget")
    else:
        run_month(a)
