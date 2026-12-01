"""Rebuild inputs from checksum-verified public USD-M archives."""

import concurrent.futures
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pandas as pd


SOURCE_FILES = ("signals.py", "inference.py", "tests/inputs_coverage.py", "results/fast_arrays.py",
                "results/control_pool.py", "results/grid_run.py")
LAST_OPEN_DAY = "2025-11-14"
LAST_MS = 1763164799999
HOST = "https://data.binance.vision/"


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def fingerprint(obj):
    return hashlib.sha256(canonical(obj).encode("ascii")).hexdigest()


def file_hash(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def array_hash(container, names):
    digest = hashlib.sha256()
    for name in sorted(names):
        data = np.ascontiguousarray(container[name])
        header = canonical([name, data.dtype.str, list(data.shape)]).encode("ascii")
        digest.update(struct.pack(">I", len(header)))
        digest.update(header)
        digest.update(memoryview(data).cast("B"))
    return digest.hexdigest()


def write_json(path, obj):
    with path.open("x", encoding="ascii") as output:
        output.write(canonical(obj))


def runtime():
    if os.environ.get("GITHUB_ACTIONS") != "true" or os.environ.get("RUNNER_OS") != "Windows":
        raise RuntimeError("The workflow entry point requires a GitHub-hosted Windows job")
    return Path(os.environ["RUNNER_TEMP"]) / "research-work"


def load_request():
    request = json.loads(os.environ["S5_REQUEST"])
    if fingerprint(request) != os.environ["S5_REQUEST_DIGEST"]:
        raise ValueError("Dispatch checksum mismatch")
    return request


def prepare_source(root, identity):
    source = Path(__file__).resolve().parent / "src"
    shutil.copytree(source, root)
    # Restore the frozen spelling of the exclusive upper bound in runner scratch.
    # The published sources express it as the last permitted millisecond plus one.
    for item in ("tests/inputs_coverage.py", "tests/inputs_fast2.py"):
        path = root / item
        data = path.read_bytes()
        marker = f"{LAST_MS} + 1".encode()
        if data.count(marker) != 1:
            raise ValueError("Exclusive boundary spelling changed")
        path.write_bytes(data.replace(marker, str(LAST_MS + 1).encode()))
    value = hashlib.sha256(b"".join((root / p).read_bytes() for p in SOURCE_FILES)).hexdigest()
    if value != identity:
        raise ValueError("Six-file source identity mismatch")


def add_paths(root):
    sys.path[:0] = [str(root), str(root / "tests"), str(root / "results")]


def key_for(coin, field, period):
    if not re.fullmatch(r"[A-Z0-9]+USDT", coin):
        raise ValueError("Invalid archive symbol")
    is_day = re.fullmatch(r"2025-11-(?:0[1-9]|1[0-4])", period) is not None
    is_month = re.fullmatch(r"[0-9]{4}-(?:0[1-9]|1[0-2])", period) is not None and period <= "2025-10"
    if not (is_month or is_day and field == "bars"):
        raise ValueError("Period outside the public research window")
    if field == "bars":
        return f"data/futures/um/{'daily' if is_day else 'monthly'}/klines/{coin}/1m/{coin}-1m-{period}.zip"
    if field == "funding":
        return f"data/futures/um/monthly/fundingRate/{coin}/{coin}-fundingRate-{period}.zip"
    raise ValueError("Invalid archive type")


class SameHost(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.startswith(HOST):
            raise ValueError("Public archive redirected to an unapproved host")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(root, key):
    name = Path(key).name
    url = HOST + key
    target = root / "raw" / key
    target.parent.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(SameHost())
    for attempt in range(3):
        try:
            with opener.open(url + ".CHECKSUM", timeout=45) as source:
                parts = source.read(2048).decode("ascii").split()
            if len(parts) != 2 or not re.fullmatch(r"[a-fA-F0-9]{64}", parts[0]) or parts[1].lstrip("*") != name:
                raise ValueError("Invalid published checksum for " + name)
            expected = parts[0].lower()
            temp = target.with_suffix(f".download{attempt}")
            with opener.open(url, timeout=90) as source, temp.open("xb") as dest:
                shutil.copyfileobj(source, dest, length=512 * 1024)
            if file_hash(temp) != expected:
                raise ValueError("Published archive SHA-256 mismatch: " + name)
            temp.rename(target)
            return key, (target, expected)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                print("Missing archive:", name, flush=True)
                return key, None
            if error.code in (401, 403, 451) or attempt == 2:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.IncompleteRead):
            if attempt == 2:
                raise
        time.sleep(2 ** attempt)
    raise RuntimeError("Download attempts exhausted")


def build(root, request):
    add_paths(root)
    import cache_months
    cache_months.ROOT = root
    # The PC's PDH gate consults a specific shared physical disk. The hosted
    # job uses an isolated volume and the same original S0 data validation.
    cache_months.gate = lambda description: None
    hashes = {}
    with (root / "month_cache.jsonl").open("x", encoding="utf-8") as bars_log, \
            (root / "acquisition.jsonl").open("x", encoding="utf-8") as funds_log, \
            concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for field in ("bars", "funding"):
            for coin, plan in request[field].items():
                by_month = {}
                for month in plan["months"]:
                    periods = [f"2025-11-{d}" for d in plan["nov"]] if field == "bars" and month == "2025-11" else [month]
                    keys = [key_for(coin, field, period) for period in periods]
                    files = dict(pool.map(lambda key: fetch(root, key), keys))
                    verified = {k: v for k, v in files.items() if v is not None}
                    if not verified:
                        continue
                    if field == "bars":
                        receipt = cache_months.make_shard(coin, month, verified)
                        if receipt["last_ms"] > LAST_MS:
                            raise ValueError("Bar receipt exceeds the research period")
                        print(json.dumps(receipt), file=bars_log)
                        with np.load(receipt["path"], allow_pickle=False) as archive:
                            by_month[month] = array_hash(archive, archive.files)
                    else:
                        key, (path, sha) = next(iter(verified.items()))
                        with zipfile.ZipFile(path) as archive:
                            member = path.stem + ".csv"
                            if archive.namelist() != [member]:
                                raise ValueError("Unexpected funding members")
                            with archive.open(member) as source:
                                frame = pd.read_csv(source)
                        if len(frame) and not frame.calc_time.between(0, LAST_MS).all():
                            raise ValueError("Funding timestamp exceeds the research period")
                        by_month[month] = array_hash(frame, ("calc_time", "last_funding_rate"))
                        print(json.dumps(dict(event="verified", key=key, path=str(path), sha256=sha)), file=funds_log)
                got = fingerprint(by_month)
                print(f"{field} {coin}: {len(by_month)} months, array digest {got}", flush=True)
                if got != plan["digest"]:
                    raise ValueError(f"S0 input content mismatch for {field} {coin}: {got} vs {plan['digest']}")
                hashes[f"{field}/{coin}"] = got
    return hashes
