"""Locked persistent allocations. Uncommitted/ambiguous progress fails closed.

The public smoke entrypoint uses one fixed repository ledger. Deleting the
ledger cannot resume an existing checkpoint; changing output cannot reuse an
experiment allocation. A running marker survives crashes without a refund.
"""
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import uuid

from training.config import PROJECT_ROOT

SMOKE_LEDGER = PROJECT_ROOT / "reports/frequency_film/smoke_budget.json"


def atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
            name = stream.name
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        # Persist directory entries as well as file contents.
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if name and os.path.exists(name):
            os.unlink(name)


def checkpoint_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class BudgetLedger:
    def __init__(self, path, mode):
        if mode not in ("smoke", "execute"):
            raise ValueError("unknown execution mode")
        self.path, self.mode = Path(path).resolve(), mode
        self.record = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = self.path.with_suffix(self.path.suffix + ".lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.existed = self.path.exists()
            self.anchor = self.path.with_suffix(self.path.suffix + ".identity")
            if self.anchor.exists() and not self.existed:
                raise ValueError("budget ledger missing; existing allocation cannot be reset")
            self.value = (json.loads(self.path.read_text()) if self.existed else
                          {"version": 1, "id": uuid.uuid4().hex, "mode": self.mode, "runs": {}})
            if (self.value.get("version") != 1 or self.value.get("mode") != self.mode or
                    not isinstance(self.value.get("runs"), dict)):
                raise ValueError("invalid budget ledger")
            if self.existed and (not self.anchor.exists() or self.anchor.read_text() != self.value["id"]):
                raise ValueError("budget ledger identity missing/reset")
            return self
        except BaseException:
            self.lock.close()
            raise

    def __exit__(self, *args):
        self.lock.close()

    def attach(self, experiment, output, max_steps, max_seconds, *, resume=None, checkpoint=None):
        if (type(max_steps) is not int or max_steps < 1 or
                type(max_seconds) not in (int, float) or not math.isfinite(max_seconds) or max_seconds <= 0):
            raise ValueError("budget requires positive finite steps/seconds")
        if self.mode == "smoke":
            if experiment not in ("geometry_residual", "frequency_film") or max_steps > 50 or max_seconds > 300:
                raise ValueError("smoke allocations are B/C only, at most 50 steps/300 seconds each")
        self.key = experiment
        expected = {"output_dir": str(Path(output).resolve()), "max_steps": max_steps, "max_seconds": max_seconds}
        old = self.value["runs"].get(experiment)
        if resume is not None:
            if not self.existed or old is None:
                raise ValueError("resume budget ledger missing or reset")
            if old.get("status") != "ready":
                raise ValueError("unsafe budget boundary after interruption; automatic refund/resume is forbidden")
            self.record = old
            if (any(old.get(k) != v for k, v in expected.items()) or resume != self.snapshot() or
                    checkpoint is None or old.get("checkpoint_sha256") != checkpoint_hash(checkpoint)):
                raise ValueError("budget/checkpoint mismatch or stale boundary")
        elif old is not None:
            raise ValueError("existing budget allocation requires resume; new output cannot reset it")
        else:
            self.record = {**expected, "run_id": uuid.uuid4().hex, "steps": 0, "seconds": 0.,
                           "consumed": 0, "generation": 0, "status": "ready", "overrun_seconds": 0.}
            self.value["runs"][experiment] = self.record
        return self

    def snapshot(self):
        return {"ledger_id": self.value["id"], "ledger_path": str(self.path), "mode": self.mode,
                "experiment": self.key,
                **{k: copy.deepcopy(v) for k, v in self.record.items()
                   if k not in ("status", "checkpoint_sha256")}}

    def stop_reason(self):
        if self.record["steps"] >= self.record["max_steps"]:
            return "step_budget"
        if self.record["seconds"] >= self.record["max_seconds"]:
            return "time_budget"
        return None

    def begin(self):
        if not self.anchor.exists():
            with self.anchor.open("x") as stream:
                stream.write(self.value["id"])
                stream.flush()
                os.fsync(stream.fileno())
        self.record["status"] = "running"
        self.record["generation"] += 1
        atomic_json(self.value, self.path)

    def consume(self, seconds, updated):
        self.record["steps"] += int(updated)
        self.record["consumed"] += 1
        self.record["seconds"] += seconds
        self.record["overrun_seconds"] = max(0., self.record["seconds"] - self.record["max_seconds"])
        atomic_json(self.value, self.path)

    def commit(self, checkpoint):
        self.record["checkpoint_sha256"] = checkpoint_hash(checkpoint)
        self.record["status"] = "ready"
        atomic_json(self.value, self.path)
