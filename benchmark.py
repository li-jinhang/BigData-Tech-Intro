"""Compare end-to-end grouped counts on the retained pilot archive."""

import gzip
import json
import time
from statistics import median
from itertools import islice
import pandas as pd
from pipeline import SCHEMA, spark_session
from storage import DATA, RAW, STATE, TEMP, check_disk, save_json

KEY = "2024-04-01-0"
GROUPS = ("user_id", "repo_id", "behavior")


def pandas_counts(path):
    groups = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        while batch := list(islice(f, 2048)):
            rows = []
            for line in batch:
                event = json.loads(line)
                kind = event["type"]
                payload = event["payload"]
                action = payload.get("action")
                behavior = {"ForkEvent": "fork"}.get(kind)
                if kind == "WatchEvent" and action == "started":
                    behavior = "star"
                if kind == "IssuesEvent" and action == "opened":
                    behavior = "issue"
                if kind == "PullRequestEvent" and action == "opened":
                    author = payload.get("pull_request", {}).get("user", {}).get("id")
                    if author in (None, event["actor"]["id"]):
                        behavior = "pr"
                if behavior:
                    rows.append((event["id"], event["actor"]["id"], event["repo"]["id"], behavior))
            groups.extend(rows)
    frame = pd.DataFrame(groups, columns=["event_id", *GROUPS]).dropna().drop_duplicates("event_id")
    return frame.groupby(list(GROUPS)).size().sort_index()


def benchmark():
    check_disk()
    path = RAW / f"{KEY}.json.gz"
    report = {"hour": KEY, "gzip_bytes": path.stat().st_size}
    start = time.monotonic()
    pandas = pandas_counts(path)
    report["pandas_seconds"] = time.monotonic() - start
    spark = spark_session()
    try:
        start = time.monotonic()
        spark.read.schema(SCHEMA).json(path.as_uri()).createOrReplaceTempView("raw")
        spark.sql(
            """create or replace temp view matched as select distinct id,
            actor.id user_id,repo.id repo_id, case when type='WatchEvent' and payload.action='started' then 'star'
            when type='ForkEvent' then 'fork' when type='IssuesEvent' and payload.action='opened' then 'issue'
            when type='PullRequestEvent' and payload.action='opened' and
                (payload.pull_request.user.id is null or payload.pull_request.user.id=actor.id) then 'pr' end behavior
            from raw where id is not null and actor.id is not null and repo.id is not null"""
        )
        counts = (
            spark.sql(
                """select user_id,repo_id,behavior,count(*) n from matched where behavior is not null
            group by user_id,repo_id,behavior"""
            )
            .toPandas()
            .set_index(list(GROUPS))
            .n.sort_index()
        )
        report["spark_seconds_excluding_startup"] = time.monotonic() - start
        pd.testing.assert_series_equal(counts, pandas, check_names=False, check_dtype=False)
        start = time.monotonic()
        parquet = DATA / "events" / KEY[:10] / f"{KEY}.parquet"
        counts2 = (
            spark.read.parquet(parquet.as_uri())
            .groupBy(*GROUPS)
            .count()
            .toPandas()
            .set_index(list(GROUPS))["count"]
            .sort_index()
        )
        pd.testing.assert_series_equal(counts2, pandas, check_names=False, check_dtype=False)
        report.update(
            spark_parquet_seconds=time.monotonic() - start,
            groups=len(counts),
            events=int(counts.sum()),
            parquet_bytes=parquet.stat().st_size,
        )
        save_json(STATE / "reports" / "pilot_benchmark.json", report)
        print(json.dumps(report))
    finally:
        spark.stop()


def matched_benchmark():
    """Compare the same rows and fields, independent of the effect of event filtering."""
    import pyarrow.parquet as pq

    check_disk()
    parquet = DATA / "events" / KEY[:10] / f"{KEY}.parquet"
    dest = TEMP / "benchmark"
    dest.mkdir(exist_ok=True)
    js = dest / "matched_events.json.gz"
    pq.read_table(parquet).to_pandas().to_json(
        js,
        orient="records",
        lines=True,
        date_format="iso",
        compression={"method": "gzip", "compresslevel": 6},
    )
    spark = spark_session()
    try:
        schema = spark.read.parquet(parquet.as_uri()).schema
        times = {"json.gz": [], "parquet": []}
        reference = None
        for order in (("json.gz", "parquet"), ("parquet", "json.gz"), ("json.gz", "parquet")):
            for kind in order:
                start = time.monotonic()
                frame = (
                    spark.read.schema(schema).json(js.as_uri())
                    if kind == "json.gz"
                    else spark.read.parquet(parquet.as_uri())
                )
                result = (
                    frame.groupBy(*GROUPS)
                    .count()
                    .toPandas()
                    .set_index(list(GROUPS))["count"]
                    .sort_index()
                )
                times[kind].append(time.monotonic() - start)
                if reference is None:
                    reference = result
                else:
                    pd.testing.assert_series_equal(reference, result, check_dtype=False)
        report = {
            "hour": KEY,
            "rows": int(reference.sum()),
            "groups": len(reference),
            "json_gzip_bytes": js.stat().st_size,
            "parquet_bytes": parquet.stat().st_size,
            "seconds": times,
            "median_seconds": {k: median(v) for k, v in times.items()},
        }
        save_json(STATE / "reports" / "matched_format_benchmark.json", report)
        print(json.dumps(report))
    finally:
        spark.stop()


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--matched", action="store_true")
    if p.parse_args().matched:
        matched_benchmark()
    else:
        benchmark()
