"""Shared paths and data volume checks for the Windows runner."""

import ctypes
import json
import os
import shutil
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
STATE = PROJECT / "state"
settings_file = PROJECT / "settings.local.json"
if not settings_file.is_file():
    settings_file = PROJECT / "settings.example.json"
SETTINGS = json.loads(settings_file.read_text(encoding="utf-8-sig"))
DATA = Path(SETTINGS["data_dir"])
TEMP = Path(SETTINGS["temp_dir"])
RAW = TEMP / "raw"
RESERVE = 200 * 2**30


def check_disk(extra=0):
    guid = SETTINGS["volume_guid"].strip()
    if not guid:
        raise OSError("Set volume_guid in settings.local.json before writing data")
    expected = "\\\\?\\Volume{" + guid + "}\\"
    volume = ctypes.create_unicode_buffer(128)
    for root in {DATA.anchor, TEMP.anchor}:
        ok = ctypes.windll.kernel32.GetVolumeNameForVolumeMountPointW(root, volume, len(volume))
        if not ok or volume.value.casefold() != expected.casefold():
            raise OSError(f"Configured data volume is offline or does not match {root!r}")
    if shutil.disk_usage(DATA.anchor).free < RESERVE + extra:
        raise OSError("Insufficient space above the 200 GiB reserve on the data volume")


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))
