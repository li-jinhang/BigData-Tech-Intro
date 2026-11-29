"""Measure archive transfer sizes without downloading or retaining an extra copy."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import requests
from fetch import hour_key
from storage import STATE, load_json, save_json


def inventory():
    local = threading.local()

    def head(h):
        key = hour_key(h)
        completed = STATE / "sources" / f"{key}.json"
        target = STATE / "inventory" / f"{key}.json"
        if completed.exists():
            return load_json(completed)
        if target.exists():
            return load_json(target)
        if not hasattr(local, "web"):
            local.web = requests.Session()
        url = f"https://data.gharchive.org/{key}.json.gz"
        for attempt in range(4):
            try:
                response = local.web.head(url, timeout=(10, 15), allow_redirects=True)
                response.raise_for_status()
                size = int(
                    response.headers.get("x-goog-stored-content-length")
                    or response.headers["Content-Length"]
                )
                row = {
                    "hour": key,
                    "bytes": size,
                    "md5": response.headers["ETag"].strip('"'),
                    "url": url,
                }
                save_json(target, row)
                return row
            except (requests.RequestException, KeyError, ValueError):
                time.sleep(2**attempt)
        return {"hour": key, "bytes": None}

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(head, range(720)))
    available = [r["bytes"] for r in rows if r["bytes"] is not None]
    report = {
        "checked_hours": len(available),
        "expected_hours": 720,
        "total_bytes": sum(available),
        "largest_archive_bytes": max(available, default=0),
        "missing_sizes": [r["hour"] for r in rows if r["bytes"] is None],
    }
    save_json(STATE / "reports" / "archive_inventory.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    inventory()
