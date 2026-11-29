"""Build deterministic train-visible cohorts and warm full-catalog evaluation data."""

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timedelta

from storage import DATA, STATE, TEMP, check_disk, save_json

sys.path.insert(0, str(DATA / "runtime"))
import duckdb
import numpy as np


def build(hours, protocol, seed, cap, target, repo_budget=0):
    check_disk(4 * 2**30)
    snapshot = DATA / "snapshots" / f"{hours}h"
    name = f"{hours}h_{protocol}_{target}_s{seed}_u{cap}"
    if repo_budget:
        name += f"_r{repo_budget}"
    dest = DATA / "datasets" / name
    dest.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect()
    db.execute("set TimeZone='UTC'")
    db.execute("set threads=4")
    db.execute("set memory_limit='3GB'")
    db.execute(f"set temp_directory='{(TEMP/'audit').as_posix()}'")
    target_expr = "pr>0" if target == "pr" else "(pr+issue)>0"
    if protocol == "random":
        db.read_parquet((snapshot / "pairs.parquet").as_posix()).create_view("pairs")
        db.execute(
            f"""create temp table split as with ranked as (select *,
            row_number() over(partition by {target_expr} order by hash(user_id,repo_id,{seed}),user_id,repo_id)-1 as k,
            count(*) over(partition by {target_expr}) as n from pairs)
            select * exclude(k,n), case when k<floor(0.8*n) then 0 when k<floor(0.9*n) then 1 else 2 end split_id
            from ranked"""
        )
    else:
        # Each pair enters at first observation. Only behaviors observed inside its window are available.
        dates = [datetime(2024, 4, 1) + timedelta(hours=hours * f) for f in (0.8, 0.9, 1.0)]
        db.read_parquet((snapshot / "edges.parquet").as_posix()).create_view("edges")
        db.execute(
            f"""create temp table split as with w as (select *,
            case when first_time < timestamp '{dates[0]}' then 0 when first_time < timestamp '{dates[1]}' then 1
            when first_time < timestamp '{dates[2]}' then 2 end w from edges), t as
            (select *,min(w) over(partition by user_id,repo_id) split_id from w)
            select user_id,repo_id,countif(behavior='star')::int star,countif(behavior='fork')::int fork,
            countif(behavior='issue')::int issue,countif(behavior='pr')::int pr,
            least(6,star+2*fork+3*issue+5*pr) score,split_id from t where w=split_id group by all"""
        )
    db.execute(
        """create temp table eligible as select user_id,count(*) degree,sum(pr) npr
        from split where split_id=0 group by user_id having sum(score)>=10 and count(*)>=3"""
    )
    if cap:
        # Proportional systematic sample across contribution and degree strata.
        db.execute(
            f"""create temp table users as with r as (select user_id,row_number() over
            (order by least(npr,3),floor(log2(degree)),hash(user_id,{seed}),user_id) i,count(*) over() n from eligible)
            select user_id from r where n<={cap} or floor(i*{cap}::double/n)>floor((i-1)*{cap}::double/n)"""
        )
    else:
        db.execute("create temp table users as select user_id from eligible")
    db.execute(
        "create temp view initial_cohort as select s.* from split s join users using(user_id)"
    )
    if repo_budget:
        # Admit complete train histories until the catalog budget is reached. No held-out labels are consulted.
        histories = db.execute(
            f"""select user_id,list(repo_id) repos from initial_cohort where split_id=0
                    group by user_id order by hash(user_id,{seed}),user_id"""
        ).fetchall()
        retained_users = []
        catalog = set()
        for user, repos in histories:
            extra = set(repos) - catalog
            if len(catalog) + len(extra) <= repo_budget:
                retained_users.append((user,))
                catalog.update(extra)
        db.execute("create temp table budget_users(user_id bigint)")
        if retained_users:
            db.executemany("insert into budget_users values (?)", retained_users)
        db.execute(
            "create temp view cohort as select s.* from initial_cohort s join budget_users using(user_id)"
        )
    else:
        db.execute("create temp view cohort as select * from initial_cohort")
    db.execute("create temp table items as select distinct repo_id from cohort where split_id=0")
    frame = db.execute(
        "select c.* from cohort c join items using(repo_id) order by user_id,repo_id"
    ).df()
    counts = db.execute(
        f"""select split_id,count(*) pairs,countif({target_expr}) positives from cohort
                          group by split_id order by split_id"""
    ).fetchall()
    support = db.execute(
        f"""with all_train as (select distinct repo_id from split where split_id=0)
        select c.split_id,count(*) targets_before_warm_filter,
        countif(t.repo_id is not null) item_seen_by_any_training_user,
        countif(i.repo_id is not null) item_seen_by_selected_training_user
        from cohort c left join all_train t using(repo_id) left join items i using(repo_id)
        where c.split_id>0 and {target_expr} group by c.split_id order by c.split_id"""
    ).fetchall()
    assert not frame.duplicated(["user_id", "repo_id"]).any()
    users, uid = np.unique(frame.user_id, return_inverse=True)
    items, iid = np.unique(frame.repo_id, return_inverse=True)
    tmp = dest / "graph.partial.npz"
    np.savez_compressed(
        tmp,
        users=users,
        items=items,
        u=uid.astype("int32"),
        i=iid.astype("int32"),
        split=frame.split_id.to_numpy("int8"),
        beh=frame[["star", "fork", "issue", "pr"]].to_numpy("uint8"),
    )
    os.replace(tmp, dest / "graph.npz")
    positive = frame.pr.gt(0) if target == "pr" else (frame.pr + frame.issue).gt(0)
    train_contributors = set(frame.loc[(frame.split_id == 0) & (frame.pr > 0), "user_id"])
    report = {
        "dataset": name,
        "target": target,
        "users": len(users),
        "items": len(items),
        "eligible_users": db.execute("select count(*) from eligible").fetchone()[0],
        "before_warm_filter": counts,
        "warm_pairs": len(frame),
        "sets": [],
        "heldout_target_support": [
            dict(zip(("split", "targets", "any_train", "cohort_train"), row)) for row in support
        ],
    }
    report["protocol"] = {
        "type": protocol,
        "seed": seed,
        "weights": {"star": 1, "fork": 2, "issue": 3, "pr": 5},
        "per_repo_cap": 6,
        "min_train_score": 10,
        "min_train_repos": 3,
        "user_cap": cap,
        "repo_budget": repo_budget,
        "duckdb": duckdb.__version__,
        "hours": hours,
    }
    if repo_budget:
        report["before_repo_budget"] = db.execute(
            f"""select count(distinct user_id),count(distinct repo_id),
                    count(*),countif({target_expr}) from initial_cohort where split_id=0"""
        ).fetchone()
    digest = hashlib.sha256()
    for a in (
        users,
        items,
        uid.astype("int32"),
        iid.astype("int32"),
        frame.split_id.to_numpy("int8"),
        frame[["star", "fork", "issue", "pr"]].to_numpy("uint8"),
    ):
        digest.update(a.tobytes(order="C"))
    report["graph_sha256"] = digest.hexdigest()
    degrees = (
        frame.loc[frame.split_id == 0]
        .groupby("user_id")
        .agg(degree=("repo_id", "size"), score=("score", "sum"))
    )
    if (
        len(degrees) != len(users)
        or (degrees.degree < 3).any()
        or (degrees.score < 10).any()
        or frame.loc[frame.split_id == 0, "repo_id"].nunique() != len(items)
    ):
        raise ValueError("Train cohort/candidate invariant failed")
    for s in range(3):
        keep = (frame.split_id == s) & positive
        report["sets"].append(
            {
                "split": s,
                "pairs": int((frame.split_id == s).sum()),
                "positive_pairs": int(keep.sum()),
                "positive_users": int(frame.loc[keep, "user_id"].nunique()),
                "positive_users_with_prior_train_pr": len(
                    train_contributors.intersection(frame.loc[keep, "user_id"])
                ),
            }
        )
    save_json(dest / "dataset.json", report)
    db.close()
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--hours", type=int, default=720)
    p.add_argument("--protocol", choices=["random", "temporal"], default="random")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cap", type=int, default=0)
    p.add_argument("--target", choices=["pr", "participation"], default="pr")
    p.add_argument("--repo-budget", type=int, default=0)
    a = p.parse_args()
    print(json.dumps(build(a.hours, a.protocol, a.seed, a.cap, a.target, a.repo_budget), indent=2))
