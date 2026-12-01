"""Reproduce the two fixed proof groups or calculate a claimed research unit."""

import ast
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import sqlite3
import struct
import subprocess
import sys
import time

import numpy as np

from cloud_inputs import add_paths, build, canonical, file_hash, fingerprint, load_request, prepare_source, runtime, write_json


class BudgetReached(Exception):
    pass


def hash_rows(rows):
    digest = hashlib.sha256()
    for row in rows:
        digest.update(struct.pack(">I", len(row)))
        for value in row:
            if value is None:
                marker, data = b"N", b""
            elif isinstance(value, bytes):
                marker, data = b"B", value
            elif isinstance(value, str):
                marker, data = b"S", value.encode("utf-8")
            elif isinstance(value, int):
                marker, data = b"I", struct.pack(">q", value)
            else:
                marker, data = b"F", struct.pack(">d", value)
            digest.update(marker + struct.pack(">Q", len(data)) + data)
    return digest.hexdigest()


class Committed(io.TextIOBase):
    def __init__(self, names, receipt, deadline):
        self.names = names
        self.receipt = receipt
        self.deadline = deadline
        self.pending = ""
        self.committed = set()

    def write(self, text):
        sys.__stdout__.write(text)
        self.pending += text
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            match = re.fullmatch(r"\S+ (?:True|False) (\d+) (-?\d+) exit group (\d+) settings (.+)", line)
            if match:
                frame, side, count, label = match.groups()
                family, variant = ast.literal_eval(label)
                group = self.names[int(frame), int(side), family, variant]
                self.committed.add(group)
                self.receipt.write(canonical({"group": group, "variants": int(count)}) + "\n")
                self.receipt.flush()
                if time.time() >= self.deadline:
                    raise BudgetReached
        return len(text)

    def flush(self):
        sys.__stdout__.flush()


def worker(task_index, lane, lane_count):
    root = runtime()
    request = load_request()
    task = request["tasks"][task_index]
    coin, kind = task["coin"], task["partition"]
    if not re.fullmatch(r"[A-Z0-9]+USDT", coin) or kind not in {"observed", "clean", "funding_zero"}:
        raise ValueError("Invalid unit")
    add_paths(root)
    import grid_run as grid
    import inputs_coverage
    from projected_fills import ProjectedBook
    from reused_sort import ReusedPools
    grid.ROOT = inputs_coverage.ROOT = root
    allowed = frozenset(request["families"])
    grid.gated_ids = lambda: allowed
    grid.Execution = ProjectedBook
    grid.prepared_pools = ReusedPools()
    original = grid.signals.signal_set
    keys = {tuple(key) for key in task.get("variants", [])}
    skip = set(request["skip"])
    names = {}
    planned = set()

    def selected(bars, days, side, context, funding):
        frame = bars.attrs["frame_minutes"]
        if task["frame"] is not None and (frame, side) != (task["frame"], task["side"]):
            return
        for family, variant, entries, exits in original(bars, days, side, context, funding):
            if family not in allowed or keys and (family, variant) not in keys:
                continue
            mask = np.packbits(exits.fillna(False).to_numpy()).tobytes()
            group = hashlib.sha256(struct.pack(">ii", frame, side) + mask).hexdigest()
            if int(group[:8], 16) % lane_count != lane:
                continue
            planned.add(group)
            if group not in skip:
                names[frame, side, family, variant] = group
                yield family, variant, entries, exits

    grid.signals.signal_set = selected
    target = Path(os.environ["S5_OUTPUT"]) / f"task{task_index}_lane{lane}"
    target.mkdir()
    complete = True
    with (target / "groups.jsonl").open("x", encoding="ascii") as receipt:
        # A committed group is safe to collect even when the unit needs another job.
        print(canonical({"identity": request["identity"]}), file=receipt, flush=True)
        output = Committed(names, receipt, float(os.environ["S5_SOFT_DEADLINE"]))
        try:
            with redirect_stdout(output):
                grid.partition(coin, kind == "clean", target, zero_funding=kind == "funding_zero", disk_checked=True)
        except BudgetReached:
            complete = False
    dbpath, = target.glob("*.sqlite")
    with sqlite3.connect(dbpath) as db:
        if db.execute("SELECT value FROM version WHERE key='source'").fetchone() != (request["identity"],):
            raise ValueError("Result identity mismatch")
        # Hash all substantive tables in a stable order. The outer manifest hashes
        # the complete SQLite file after these fields have been committed.
        digests = {table: hash_rows(db.execute(f"SELECT * FROM {table} ORDER BY {ordering}"))
                   for table, ordering in (("fixed", "family,k,side,frame,h,wf"),
                                           ("picked", "family,side,wf,fold"),
                                           ("selection", "family,side,wf"))}
        db.execute("INSERT INTO version VALUES('logical_sha256',?)", (fingerprint(digests),))
        proof = None
        if request["mode"] == "proof":
            rows = list(db.execute("SELECT * FROM fixed WHERE wf='A' ORDER BY family,k,h,wf"))
            proof = {"rows": len(rows), "sha256": hash_rows(rows)}
            proof["matched"] = (complete and len(rows) == task["base_row_count"]
                                and proof["sha256"] == task["base_rows_sha256"])
    if complete and planned - skip != output.committed:
        raise ValueError("Completed group accounting mismatch")
    result = {"identity": request["identity"], "task": task_index, "lane": lane,
              "complete": complete, "committed": sorted(output.committed),
              "tables": digests, "database_sha256": file_hash(dbpath), "proof": proof}
    write_json(target / "receipt.json", {**result, "payload_sha256": fingerprint(result)})
    print(f"{coin}: {len(output.committed)} groups; proof {proof}", flush=True)


def main():
    root = runtime()
    request = load_request()
    if platform.python_version() != "3.13.14" or np.__version__ != "2.5.1":
        raise ValueError("Pinned runtime differs")
    prepare_source(root, request["identity"])
    out = Path(os.environ["S5_OUTPUT"])
    out.mkdir()
    manifest = {"identity": request["identity"], "request": fingerprint(request),
                "mode": request["mode"], "run_id": os.environ["GITHUB_RUN_ID"],
                "started": datetime.now(timezone.utc).isoformat(), "status": "incomplete"}
    try:
        manifest["inputs"] = build(root, request)
        receipts = []
        lanes = int(request.get("lanes", 1))
        if not 1 <= lanes <= 4 or request["mode"] == "proof" and lanes != 1:
            raise ValueError("Unsupported lane count")
        for i, task in enumerate(request["tasks"]):
            children = [subprocess.Popen([sys.executable, "-B", __file__, str(i), str(lane), str(lanes)])
                        for lane in range(lanes)]
            if any(code != 0 for code in [proc.wait() for proc in children]):
                raise RuntimeError("Calculation worker failed")
            receipts.extend(json.loads(path.read_text(encoding="ascii"))
                            for path in sorted(out.glob(f"task{i}_lane*/receipt.json")))
        if request["mode"] == "proof":
            if len(receipts) != 2 or not all(item["proof"]["matched"] for item in receipts):
                raise ValueError("Proof base rows require a local difference review")
            manifest["status"] = "strict"
        else:
            manifest["status"] = "complete" if all(item["complete"] for item in receipts) else "partial"
    except Exception as error:
        manifest["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        manifest["finished"] = datetime.now(timezone.utc).isoformat()
        manifest["files"] = {p.relative_to(out).as_posix(): file_hash(p)
                             for p in sorted(out.rglob("*")) if p.is_file()}
        write_json(out / "manifest.json", {**manifest, "payload_sha256": fingerprint(manifest)})


if __name__ == "__main__":
    if len(sys.argv) > 1:
        worker(*(int(x) for x in sys.argv[1:]))
    else:
        main()
