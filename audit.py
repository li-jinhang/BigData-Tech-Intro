"""Build globally deduplicated snapshots and compare cohort eligibility."""

import os
import time

from fetch import hour_key
from storage import DATA, STATE, TEMP, check_disk, load_json, save_json


def automation_reason(regex_function):
    return f"""case when bot then 'github_app'
          when {regex_function}(lower(username),'[-_]bot$') then 'bot_login_suffix'
          when user_id=45397632 and lower(username)='flathubbot' then 'self_identified_bot'
          when {regex_function}(lower(repo_name),'^stacklok-minder-tests/smoke-test-')
            or {regex_function}(lower(repo_name),'^direwolf-github/(ephemeral-ci-|my-app-[0-9a-f]{{8}}$)')
            then 'test_fixture_repo' end"""


def spark_edges(paths, stage, hours):
    import pyarrow.parquet as pq
    from pyspark.sql import SparkSession, functions as F
    from pipeline import spark_session

    spark = SparkSession.getActiveSession()
    owned = spark is None
    if owned:
        spark = spark_session()
    old_partitions = spark.conf.get("spark.sql.shuffle.partitions")
    try:
        spark.conf.set("spark.sql.shuffle.partitions", str(max(8, min(240, hours // 3))))
        source = spark.read.parquet(*(p.as_uri() for p in paths))
        source.createOrReplaceTempView("hourly_events")
        edges = spark.sql(
            f"""with ranked as (select *,row_number() over(partition by event_id
            order by source_hour,event_time,user_id,repo_id) rn from hourly_events)
            select user_id,repo_id,behavior,count(*) events,min(event_time) first_time,
            max(event_time) last_time from ranked where rn=1 and ({automation_reason('regexp_like')}) is null
            group by user_id,repo_id,behavior"""
        )
        buckets = max(1, (hours + 11) // 12)
        edges = edges.withColumn("bucket", F.pmod(F.xxhash64("user_id"), F.lit(buckets))).persist()
        tmp = stage / "spark_edges.partial"
        writer = None
        try:
            for bucket in range(buckets):
                table = edges.where(F.col("bucket") == bucket).drop("bucket").toArrow()
                if writer is None:
                    writer = pq.ParquetWriter(tmp, table.schema, compression="zstd")
                writer.write_table(table)
        finally:
            if writer:
                writer.close()
            edges.unpersist()
        os.replace(tmp, stage / "edges.parquet")
    finally:
        spark.conf.set("spark.sql.shuffle.partitions", old_partitions)
        if owned:
            spark.stop()


def records(conn, query):
    result = conn.execute(query)
    names = [col[0] for col in result.description]
    return [dict(zip(names, row)) for row in result.fetchall()]


def audit(hours):
    import duckdb

    start = time.monotonic()
    report_path = STATE / "reports" / f"{hours}h.json"
    stage = DATA / "snapshots" / f"{hours}h"
    if report_path.exists() and all((stage / f"{n}.parquet").exists() for n in ("edges", "pairs")):
        return
    keys = [hour_key(i) for i in range(hours)]
    paths = [DATA / "events" / k[:10] / f"{k}.parquet" for k in keys]
    size = sum(p.stat().st_size for p in paths)
    check_disk(max(4 * 2**30, size * 5))
    stage.mkdir(parents=True, exist_ok=True)
    (TEMP / "audit").mkdir(exist_ok=True)
    db = duckdb.connect()
    db.execute("set TimeZone='UTC'")
    db.execute("set threads=4")
    db.execute("set memory_limit='3GB'")
    db.execute(f"set temp_directory='{(TEMP/'audit').as_posix()}'")
    db.read_parquet([p.as_posix() for p in paths]).create_view("hours")
    db.execute(
        f"""create temp view dedup as select *,{automation_reason('regexp_matches')} as automation_reason from hours
        qualify row_number() over(partition by event_id order by source_hour,event_time,user_id,repo_id)=1"""
    )

    def materialize(name, sql):
        dest = stage / f"{name}.parquet"
        temp = dest.with_suffix(".partial")
        db.execute(f"copy ({sql}) to '{temp.as_posix()}' (format parquet, compression zstd)")
        os.replace(temp, dest)
        db.read_parquet(dest.as_posix()).create_view(name)

    try:
        if hours >= 24:
            spark_edges(paths, stage, hours)
            db.read_parquet((stage / "edges.parquet").as_posix()).create_view("edges")
        else:
            materialize(
                "edges",
                """select user_id,repo_id,behavior,count(*) as events,
                min(event_time) first_time,max(event_time) last_time from dedup where automation_reason is null group by all""",
            )
        materialize(
            "pairs",
            """select user_id,repo_id,
            countif(behavior='star')::int as star,countif(behavior='fork')::int as fork,
            countif(behavior='issue')::int as issue,countif(behavior='pr')::int as pr,
            least(6,star+2*fork+3*issue+5*pr) as score from edges group by user_id,repo_id""",
        )
        db.execute(
            """create temp table users as select user_id,count(*) degree,sum(score) strength,
                    sum(pr) pr_degree from pairs group by user_id"""
        )
        filters = {
            "degree5": "degree>=5",
            "weighted": "strength>=10",
            "weighted_breadth": "strength>=10 and degree>=3",
        }
        cohorts = {
            k: records(
                db,
                f"""select count(*) users,coalesce(sum(degree),0) pairs,
            countif(pr_degree>=1) pr_users,countif(pr_degree>=2) pr2_users,
            countif(pr_degree>=3) pr3_users from users where {condition}""",
            )[0]
            for k, condition in filters.items()
        }
        db.execute(
            """create temp table selected as select p.* from pairs p join users u using(user_id)
            where strength>=10 and degree>=3"""
        )
        repo_cuts = records(
            db,
            """with d as (select repo_id,count(*) n from selected group by repo_id),
            kept as (select s.*,d.n from selected s join d using(repo_id))
            select m,count(distinct repo_id) repos,count(user_id) pairs,coalesce(sum(pr),0) pr_pairs,
            count(distinct user_id) filter(where pr>0) pr_users from (values(1),(2),(5)) t(m)
            left join kept on n>=m group by m order by m""",
        )
        head = records(
            db,
            """with d as (select repo_id,sum(star) s,sum(pr) p from pairs group by repo_id),
            ranked as (select *,row_number() over(order by s desc,repo_id) r,count(*) over() n from d)
            select q,sum(s) filter(where r<=ceil(n*q))/nullif(sum(s),0) star_share,
            sum(p) filter(where r<=ceil(n*q))/nullif(sum(p),0) pr_share
            from ranked cross join (values (0.01),(0.10)) t(q) group by q order by q""",
        )
        audit_counts = records(
            db,
            """select count(*) total,countif(bot) bot_rows,countif(behavior='pr'
            and pr_author_id is null) pr_author_missing,countif(automation_reason is null) retained from dedup""",
        )[0]
        excluded = records(
            db,
            """select automation_reason,count(*) events,count(distinct user_id) users,
                countif(behavior='pr') pr_events from dedup where automation_reason is not null group by 1 order by 1""",
        )
        concentrated = records(
            db,
            """with d as (select user_id,arg_max(username,event_time) username,
            count(distinct repo_id) pr_repos,count(distinct split_part(repo_name,'/',1)) organizations
            from dedup where behavior='pr' and automation_reason is null group by user_id)
            select * from d order by pr_repos desc,user_id limit 20""",
        )
        n = db.execute("select coalesce(sum(events),0) from edges").fetchone()[0]
        if n != audit_counts["retained"]:
            raise ValueError("Deduplicated events disagree with edge counts")
        report = {
            "hours": hours,
            "archive_bytes": sum(load_json(STATE / "sources" / f"{k}.json")["bytes"] for k in keys),
            "event_parquet_bytes": size,
            "event_counts": audit_counts,
            "cohorts": cohorts,
            "repo_cuts": repo_cuts,
            "popular_shares": head,
            "automation_rules_version": 2,
            "excluded": excluded,
            "highest_pr_degrees_for_review": concentrated,
            "seconds": round(time.monotonic() - start, 2),
        }
        if hours >= 24:
            from dataset import build

            report["candidate_protocols"] = [
                build(hours, protocol, 42, 0, target)
                for protocol, target in (
                    ("random", "pr"),
                    ("random", "participation"),
                    ("temporal", "pr"),
                )
            ]
        import json

        save_json(report_path, json.loads(json.dumps(report, default=float)))
        if hours >= 24:
            from report import render

            render(hours)
    finally:
        db.close()
