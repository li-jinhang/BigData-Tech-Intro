import hashlib
import os
import shutil
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

from storage import RAW, STATE, check_disk, load_json, save_json


def download_ranges(url, partial, size):
    """Resume partial ranges and validate the assembled archive against the origin MD5."""
    import requests

    offset = partial.stat().st_size if partial.exists() else 0
    step = 8 * 2**20
    local = threading.local()

    def get(start):
        end = min(start + step, size) - 1
        part = partial.with_suffix(f".{start}-{end}.part")
        if not hasattr(local, "session"):
            local.session = requests.Session()
        for attempt in range(8):
            pos = start + (part.stat().st_size if part.exists() else 0)
            if pos == end + 1:
                return part
            source = (
                url
                if attempt % 2 == 0
                else url.replace(
                    "data.gharchive.org/", "storage.googleapis.com/data.gharchive.org/"
                )
            )
            try:
                with local.session.get(
                    source,
                    headers={"Range": f"bytes={pos}-{end}", "Accept-Encoding": "identity"},
                    timeout=(12, 15),
                    stream=True,
                ) as resp:
                    if (
                        resp.status_code != 206
                        or resp.headers.get("Content-Range") != f"bytes {pos}-{end}/{size}"
                    ):
                        raise OSError(f"Unexpected HTTP range response: {resp.status_code}")
                    started = time.monotonic()
                    with part.open("ab") as dst:
                        for block in resp.iter_content(64 * 1024):
                            dst.write(block)
                            if time.monotonic() - started > 90:
                                break
                if part.stat().st_size == end - start + 1:
                    return part
            except (requests.RequestException, OSError):
                if attempt == 7:
                    raise
                time.sleep(min(8, 2**attempt))
        raise OSError(f"Incomplete byte range {start}-{end}")

    with ThreadPoolExecutor(max_workers=3) as pool, partial.open("ab") as dst:
        for part in pool.map(get, range(offset, size, step)):
            with part.open("rb") as src:
                shutil.copyfileobj(src, dst)
            dst.flush()
            part.unlink()


def hour_key(index):
    stamp = datetime(2024, 4, 1) + timedelta(hours=index)
    return f"{stamp:%Y-%m-%d}-{stamp.hour}"


def fetch(key):
    check_disk(2 * 2**30)
    url = f"https://data.gharchive.org/{key}.json.gz"
    target = RAW / f"{key}.json.gz"
    partial = target.with_suffix(".partial")
    meta = STATE / "sources" / f"{key}.json"
    if target.exists() and meta.exists():
        row = load_json(meta)
        if target.stat().st_size == row["bytes"]:
            return target
    import requests

    for attempt in range(5):
        try:
            check_disk(2 * 2**30)
            inventory = STATE / "inventory" / f"{key}.json"
            if inventory.exists() and attempt == 0:
                expected = load_json(inventory)
                size, etag = expected["bytes"], expected["md5"]
            else:
                resp = requests.head(url, timeout=40, allow_redirects=True)
                resp.raise_for_status()
                size = int(
                    resp.headers.get("x-goog-stored-content-length")
                    or resp.headers["Content-Length"]
                )
                etag = resp.headers["ETag"].strip('"')
            source = target if target.exists() and target.stat().st_size == size else partial
            if source == partial and (not partial.exists() or partial.stat().st_size != size):
                download_ranges(url, partial, size)
            with source.open("rb") as stream:
                digest = hashlib.file_digest(stream, "md5").hexdigest()
            if source.stat().st_size != size or digest != etag:
                source.unlink(missing_ok=True)
                raise ValueError(f"Archive checksum mismatch: {key}")
            if source == partial:
                os.replace(partial, target)
            save_json(meta, {"hour": key, "url": url, "bytes": size, "md5": digest})
            for remainder in RAW.glob(f"{key}.json.*.part"):
                remainder.unlink(missing_ok=True)
            return target
        except (OSError, ValueError, requests.RequestException):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def fetch_batch(keys):
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(fetch, keys))
