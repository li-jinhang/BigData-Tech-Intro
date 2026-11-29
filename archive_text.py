"""Compact textual evidence from GH Archive. All content is selected from training pairs."""

import gzip
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from fetch import fetch, hour_key
from storage import DATA, RAW, STATE, load_json, save_json, check_disk

sys.path.insert(0, str(DATA / "runtime"))

FIELDS = [
    "event_id",
    "user_id",
    "repo_id",
    "behavior",
    "event_time",
    "description",
    "topics",
    "title",
]


def part(key):
    return DATA / "archive_text" / key[:10] / f"{key}.parquet"


def save_hour(key, table):
    path = part(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    mask = pc.is_in(table["behavior"], value_set=pa.array(["pr", "issue"]))
    compact = table.filter(mask).select(FIELDS)
    temp = path.with_suffix(".partial")
    pq.write_table(compact, temp, compression="zstd")
    if pq.ParquetFile(temp).metadata.num_rows != compact.num_rows:
        raise ValueError(f"Incomplete archive text partition: {key}")
    os.replace(temp, path)


def recover_hour(key):
    """Recover only an already-committed hour, joining against its verified event IDs."""
    from datetime import datetime

    check_disk(2 * 2**30)
    if part(key).exists():
        return
    valid = pq.read_table(
        DATA / "events" / key[:10] / f"{key}.parquet", columns=["event_id", "behavior"]
    )
    ids = set(
        valid.filter(pc.is_in(valid["behavior"], value_set=pa.array(["pr", "issue"])))[
            "event_id"
        ].to_pylist()
    )
    path = fetch(key)
    rows = []
    with gzip.open(path, "rb") as src:
        for line in src:
            if b"PullRequestEvent" not in line and b"IssuesEvent" not in line:
                continue
            e = json.loads(line)
            if e.get("id") not in ids:
                continue
            ids.remove(e["id"])
            pl = e["payload"]
            p = pl.get("pull_request") or {}
            repo = (p.get("base") or {}).get("repo") or {}
            if repo.get("id") != e["repo"]["id"]:
                repo = {}
            rows.append(
                (
                    e["id"],
                    e["actor"]["id"],
                    e["repo"]["id"],
                    "pr" if p else "issue",
                    datetime.fromisoformat(e["created_at"]),
                    (repo.get("description") or "")[:2000],
                    " ".join(repo.get("topics") or []),
                    ((p or pl.get("issue") or {}).get("title") or "")[:300],
                )
            )
    if ids:
        raise ValueError(f"{len(ids)} verified text-event IDs missing in {key}")
    schema = pa.schema(
        list(
            zip(
                FIELDS,
                [
                    pa.string(),
                    pa.int64(),
                    pa.int64(),
                    pa.string(),
                    pa.timestamp("us", tz="UTC"),
                    pa.string(),
                    pa.string(),
                    pa.string(),
                ],
            )
        )
    )
    save_hour(key, pa.Table.from_pylist([dict(zip(FIELDS, r)) for r in rows], schema=schema))
    if key != hour_key(0):
        path.unlink(missing_ok=True)


def freeze_pool(root, budget=2000):
    graph = np.load(root / "graph.npz")
    items = graph["items"]
    budget = min(budget, len(items))
    train = (graph["split"] == 0) & (graph["beh"][:, 3] > 0)
    pr = np.bincount(graph["i"][train], minlength=len(items))
    rng = np.random.default_rng(42)
    anchor = np.lexsort((rng.random(len(items)), -pr))[: budget // 2]
    remaining = np.ones(len(items), dtype=bool)
    remaining[anchor] = False
    eligible = np.flatnonzero(remaining & (pr > 0))
    active = rng.choice(eligible, min(len(eligible), 3 * budget // 8), replace=False)
    remaining[active] = False
    other = rng.choice(np.flatnonzero(remaining), budget - len(anchor) - len(active), replace=False)
    pool = items[np.r_[anchor, active, other].astype("int64")]
    np.save(root / "content_pool.npy", pool)
    save_json(
        root / "content_pool.json",
        {
            "seed": 42,
            "catalog": len(items),
            "selected": len(pool),
            "highest_train_pr_degree": len(anchor),
            "other_train_pr": len(active),
            "rest": len(other),
        },
    )
    return pool


def corpus(dataset, backfill=True):
    import duckdb

    root = DATA / "datasets" / dataset
    if "_temporal_" in dataset:
        raise ValueError("The temporal protocol uses behavior only")
    pool = freeze_pool(root)
    graph = np.load(root / "graph.npz")
    selected = (graph["split"] == 0) & np.isin(graph["i"], np.searchsorted(graph["items"], pool))
    b = graph["beh"][selected]
    train = pa.table(
        {
            "user_id": graph["users"][graph["u"][selected]],
            "repo_id": graph["items"][graph["i"][selected]],
            "issue": b[:, 2],
            "pr": b[:, 3],
        }
    )
    hours = [hour_key(i) for i in range(int(dataset.split("h_")[0]))]
    db = duckdb.connect()
    db.execute("set TimeZone='UTC'")
    db.register("train", train)
    from audit import automation_reason

    db.read_parquet(
        [(DATA / "events" / h[:10] / f"{h}.parquet").as_posix() for h in hours]
    ).create_view("clean")
    db.execute(
        f"""create temp table usable_events as select e.event_id,e.user_id,e.repo_id,e.behavior,e.source_hour
        from clean e join train t using(user_id,repo_id) where ({automation_reason('regexp_matches')}) is null
        and ((e.behavior='pr' and t.pr>0) or (e.behavior='issue' and t.issue>0))
        qualify row_number() over(partition by event_id order by source_hour,event_time,user_id,repo_id)=1"""
    )
    db.execute(
        """create temp table evidence(event_id varchar,user_id bigint,repo_id bigint,behavior varchar,
           event_time timestamptz,description varchar,topics varchar,title varchar)"""
    )

    def add_parts(keys):
        if keys:
            db.read_parquet([part(h).as_posix() for h in keys]).create_view("source", replace=True)
            db.execute(
                """insert into evidence select s.* from source s join usable_events
                         using(event_id,user_id,repo_id,behavior)"""
            )

    add_parts([h for h in hours if part(h).exists()])

    def read_text():
        data = db.execute(
            """with meta as (select repo_id,
            first(description order by event_time desc,event_id) filter(where length(trim(description))>0) description,
            first(event_id order by event_time desc,event_id) filter(where length(trim(description))>0) desc_id,
            first(topics order by event_time desc,event_id) filter(where length(trim(topics))>0) topics,
            first(event_id order by event_time desc,event_id) filter(where length(trim(topics))>0) topic_id from evidence group by repo_id),
            titles as (select repo_id,title,max(event_time) stamp,first(event_id order by event_time desc,event_id) eid
            from evidence where length(trim(title))>0 group by all),
            recent as (select *,row_number() over(partition by repo_id order by stamp desc,title) n from titles)
            select m.repo_id,m.description,m.topics,string_agg(r.title,' · ' order by r.n) titles,
            m.desc_id,m.topic_id,list(r.eid order by r.n) filter(where r.eid is not null) title_ids from meta m
            left join recent r on r.repo_id=m.repo_id and r.n<=5 group by all order by m.repo_id"""
        ).fetchall()
        result = {}
        for rid, desc, topics, titles, desc_id, topic_id, title_ids in data:
            # Keep repository metadata first; use train-visible issue/PR titles when metadata is absent.
            text = " ".join(t.strip() for t in (desc, topics) if t and t.strip())
            kind = "repository_metadata" if text else "training_titles"
            if not text and titles:
                text = re.sub(r"https?://\S+|@[A-Za-z0-9_-]+", "", titles).strip()
            if text:
                evidence_ids = (
                    sorted({str(x) for x in (desc_id, topic_id) if x})
                    if kind == "repository_metadata"
                    else title_ids
                )
                result[rid] = {
                    "repo_id": rid,
                    "text": text,
                    "source": kind,
                    "source_event_ids": evidence_ids,
                }
        return result

    values = read_text()
    absent = [h for h in hours if not part(h).exists()]
    recovered = []
    if backfill and absent and len(values) < len(pool):
        candidates = db.execute(
            """select source_hour,list(distinct repo_id) from usable_events group by 1"""
        ).fetchall()
        coverage = {h: set(ids) for h, ids in candidates if h in absent}
        while coverage:
            missing = set(pool.tolist()) - values.keys()
            h = max(sorted(coverage), key=lambda h: len(coverage[h] & missing))
            if not coverage.pop(h) & missing:
                break
            recover_hour(h)
            recovered.append(h)
            add_parts([h])
            values = read_text()
    records = [
        values.get(int(rid), {"repo_id": int(rid), "text": "", "source": "missing"}) for rid in pool
    ]
    save_json(root / "archive_text_records.json", records)
    from collections import Counter

    result = {
        "source": "GH Archive",
        "selected": len(pool),
        "usable": len(values),
        "sources": dict(Counter(r["source"] for r in records)),
        "available_hours": [h for h in hours if part(h).exists()],
        "recovered_hours": recovered,
        "training_pairs_only": True,
    }
    save_json(root / "archive_corpus.json", result)
    db.close()
    return result


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("--available-only", action="store_true")
    a = p.parse_args()
    print(corpus(a.dataset, not a.available_only))
