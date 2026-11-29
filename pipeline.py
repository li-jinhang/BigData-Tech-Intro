"""Hourly GH Archive ingestion. Run with the Windows base Python 3.12."""

import argparse
import json
import msvcrt
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from fetch import fetch_batch, hour_key
from storage import DATA, RAW, SETTINGS, STATE, TEMP, check_disk, load_json, save_json

sys.path.insert(0, str(DATA / "runtime"))
SCHEMA = """id string, type string, created_at string,
actor struct<id:bigint,login:string>, repo struct<id:bigint,name:string>,
payload struct<action:string,issue:struct<title:string>,pull_request:struct<title:string,user:struct<id:bigint>,
base:struct<repo:struct<id:bigint,description:string,topics:array<string>>>>>,
_corrupt_record string"""


def spark_session():
    from pyspark.sql import SparkSession

    if SETTINGS["java_home"]:
        os.environ["JAVA_HOME"] = SETTINGS["java_home"]
    os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"
    spark = (
        SparkSession.builder.master("local[4]")
        .appName("GitHubRec")
        .config("spark.driver.memory", "4g")
        .config("spark.local.dir", str(TEMP / "spark"))
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def output(key):
    return DATA / "events" / key[:10] / f"{key}.parquet"


def marker(key):
    return STATE / "hours" / f"{key}.json"


def committed(key):
    return (
        marker(key).exists()
        and output(key).is_file()
        and output(key).stat().st_size == load_json(marker(key))["parquet_bytes"]
    )


def clean_hour(spark, key):
    import pyarrow.parquet as pq
    from pyspark.sql import functions as F

    check_disk(4 * 2**30)
    start = time.monotonic()
    path = RAW / f"{key}.json.gz"
    frame = (
        spark.read.schema(SCHEMA)
        .json(path.as_uri())
        .selectExpr(
            "id as event_id",
            "actor.id as user_id",
            "actor.login as username",
            "repo.id as repo_id",
            "repo.name as repo_name",
            "type as event_type",
            "payload.action as action",
            "try_cast(created_at as timestamp) as event_time",
            "payload.pull_request.user.id as pr_author_id",
            "case when payload.pull_request.base.repo.id=repo.id then left(payload.pull_request.base.repo.description,2000) end as description",
            "case when payload.pull_request.base.repo.id=repo.id then concat_ws(' ',payload.pull_request.base.repo.topics) end as topics",
            "left(case when type='IssuesEvent' then payload.issue.title when type='PullRequestEvent' then payload.pull_request.title end,300) as title",
            "_corrupt_record is not null as malformed",
            """case when type='WatchEvent' and payload.action='started' then 'star'
            when type='ForkEvent' then 'fork'
            when type='IssuesEvent' and payload.action='opened' then 'issue'
            when type='PullRequestEvent' and payload.action='opened' then 'pr' end as behavior""",
        )
    )
    frame = (
        frame.withColumn("bot", F.expr("coalesce(lower(username) like '%[bot]', false)"))
        .withColumn(
            "reason",
            F.expr(
                """
        case when malformed then 'malformed' when behavior is null then 'outside_target'
        when event_id is null or event_id='' or user_id is null or repo_id is null or event_time is null then 'invalid'
        when behavior='pr' and pr_author_id != user_id then 'author_mismatch' else 'accepted' end"""
            ),
        )
        .persist()
    )
    try:
        counts = {r.reason: r["count"] for r in frame.groupBy("reason").count().collect()}
        table = (
            frame.filter("reason='accepted'")
            .drop("malformed", "reason")
            .withColumn("source_hour", F.lit(key))
            .dropDuplicates(["event_id"])
            .toArrow()
        )
    finally:
        frame.unpersist()
    dest = output(key)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".partial")
    from archive_text import save_hour

    save_hour(key, table)
    pq.write_table(table.drop(["description", "topics", "title"]), temp, compression="zstd")
    verify = pq.read_table(temp, columns=["event_id", "behavior"])
    if (
        verify.num_rows != table.num_rows
        or len(set(verify["event_id"].to_pylist())) != table.num_rows
    ):
        raise ValueError(f"Parquet verification failed: {key}")
    os.replace(temp, dest)
    save_json(
        marker(key),
        {
            "hour": key,
            "raw_rows": sum(counts.values()),
            "reasons": counts,
            "rows": table.num_rows,
            "duplicates": counts.get("accepted", 0) - table.num_rows,
            "behavior": dict(Counter(verify["behavior"].to_pylist())),
            "parquet_bytes": dest.stat().st_size,
            "seconds": round(time.monotonic() - start, 2),
        },
    )
    if key != hour_key(0):
        path.unlink(missing_ok=True)


def status():
    rows = [load_json(p) for p in (STATE / "hours").glob("*.json")]
    active = load_json(STATE / "worker.json") if (STATE / "worker.json").exists() else {}
    running = False
    if (STATE / "worker.lock").exists():
        with (STATE / "worker.lock").open("r+b") as handle:
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                running = True
    cache = None
    try:
        check_disk()
        cache = sum(p.stat().st_size for p in RAW.iterdir() if p.is_file())
    except OSError:
        pass
    return {
        "committed_hours": len(rows),
        "expected_hours": 720,
        "raw_rows": sum(r["raw_rows"] for r in rows),
        "accepted_unique_within_hour": sum(r["rows"] for r in rows),
        "last_hour": max(
            (r["hour"] for r in rows), default=None, key=lambda k: (k[:10], int(k[11:]))
        ),
        "running": running,
        "cache_bytes": cache,
        "worker": active,
    }


def run(limit):
    check_disk(4 * 2**30)
    RAW.mkdir(parents=True, exist_ok=True)
    STATE.mkdir(exist_ok=True)
    lock = (STATE / "worker.lock").open("a+b")
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    spark = None
    prefetch_pool = ThreadPoolExecutor(max_workers=1)
    next_download = None
    try:
        for i in range(0, limit, 4):
            keys = [hour_key(h) for h in range(i, min(i + 4, limit)) if not committed(hour_key(h))]
            if keys:
                save_json(
                    STATE / "worker.json",
                    {"stage": "downloading", "hours": keys, "time": time.time()},
                )
                if next_download is None:
                    fetch_batch(keys)
                else:
                    next_download.result()
                    next_download = None
                upcoming = [
                    hour_key(h)
                    for h in range(i + 4, min(i + 8, limit))
                    if not committed(hour_key(h))
                ]
                if upcoming:
                    next_download = prefetch_pool.submit(fetch_batch, upcoming)
                if spark is None:
                    spark = spark_session()
                for key in keys:
                    save_json(
                        STATE / "worker.json",
                        {"stage": "cleaning", "hour": key, "time": time.time()},
                    )
                    clean_hour(spark, key)
                    print(json.dumps(load_json(marker(key))), flush=True)
            completed = min(i + 4, limit)
            if completed in (24, 168, 336, 720):
                from audit import audit

                audit(completed)
        save_json(
            STATE / "worker.json",
            {"stage": "complete", "requested_hours": limit, "time": time.time()},
        )
    except BaseException as exc:
        save_json(
            STATE / "worker.json", {"stage": "stopped", "error": str(exc), "time": time.time()}
        )
        raise
    finally:
        prefetch_pool.shutdown(wait=True, cancel_futures=True)
        if spark:
            spark.stop()
        lock.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "status"])
    parser.add_argument("--hours", type=int, default=720, choices=range(1, 721), metavar="1..720")
    args = parser.parse_args()
    if args.action == "run":
        run(args.hours)
    else:
        print(json.dumps(status(), ensure_ascii=False, indent=2))
