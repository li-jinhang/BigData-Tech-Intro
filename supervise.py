"""Watch this one monthly ingestion through completion and resume recoverable exits."""

import msvcrt
import subprocess
import sys
import time
from datetime import datetime, timezone

from pipeline import status
from storage import PROJECT, STATE, TEMP, check_disk, load_json, save_json


def supervise():
    lock = (STATE / "supervisor.lock").open("a+b")
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    retries = 0
    previous = -1
    peak = 0
    while True:
        st = status()
        complete = st["committed_hours"]
        if complete > previous:
            retries = 0
            previous = complete
        stamp = datetime.now(timezone.utc).isoformat()
        try:
            check_disk(4 * 2**30)
            online = True
            spark_bytes = sum(p.stat().st_size for p in (TEMP / "spark").rglob("*") if p.is_file())
        except (OSError, FileNotFoundError):
            online = False
            spark_bytes = 0
        peak = max(peak, (st["cache_bytes"] or 0) + spark_bytes)
        snapshot = {
            "checked_at": stamp,
            "online_with_headroom": online,
            "hours": complete,
            "worker_running": st["running"],
            "worker_state": st["worker"],
            "sampled_peak_cache_and_spark_bytes": peak,
            "restarts_since_progress": retries,
        }
        save_json(STATE / "monitor.json", snapshot)
        if (STATE / "reports" / "720h.json").exists() and complete == 720:
            break
        if online and not st["running"]:
            if retries >= 3:
                save_json(STATE / "intervention.json", snapshot)
                break
            retries += 1
            with (STATE / "resume.log").open("ab") as out:
                subprocess.Popen(
                    [sys.executable, "-u", "pipeline.py", "run"],
                    cwd=PROJECT,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
        time.sleep(30)
    lock.close()


if __name__ == "__main__":
    supervise()
