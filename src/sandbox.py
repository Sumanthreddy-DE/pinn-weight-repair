"""JSON-only agent tools backed by a filesystem-denied CPU inference worker.

The broker is trusted: do not give an agent shell/exec access to the host process.
Landlock restricts filesystem access, not arbitrary computation in the trusted worker.
"""
import ctypes
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

from src.harness import ROOT, load_net, score


@dataclass
class Budget:
    evaluations: int = 0
    best: float = -1.0
    stale: int = 0
    reason: str | None = None

    def check(self) -> None:
        if self.reason:
            raise RuntimeError(f"run stopped: {self.reason}")

    def record(self, g_pass: float) -> None:
        self.check()
        self.evaluations += 1
        if g_pass > self.best:
            self.best, self.stale = g_pass, 0
        else:
            self.stale += 1
        if g_pass >= 0.85:
            self.reason = "target"
        elif self.evaluations >= 50:
            self.reason = "budget"
        elif self.stale >= 3:
            self.reason = "stagnation"


def deny_filesystem() -> None:
    """Linux Landlock ABI >=3: deny every supported filesystem action, no allow rules."""
    libc = ctypes.CDLL(None, use_errno=True)
    abi = libc.syscall(444, 0, 0, 1)
    if abi < 3:
        raise RuntimeError(f"Landlock ABI >=3 required, found {abi}")
    class Ruleset(ctypes.Structure):
        _fields_ = [("handled_access_fs", ctypes.c_uint64)]
    rules = Ruleset((1 << 15) - 1)
    fd = libc.syscall(444, ctypes.byref(rules), ctypes.sizeof(rules), 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "Landlock create failed")
    try:
        if libc.prctl(38, 1, 0, 0, 0) != 0 or libc.syscall(446, fd, 0) != 0:
            raise OSError(ctypes.get_errno(), "Landlock restrict failed")
    finally:
        os.close(fd)


class Session:
    def __init__(self) -> None:
        torch.set_num_threads(1)
        self.net = load_net()
        self.net.requires_grad_(False)
        raw = json.loads((ROOT / "data/splits/dev.json").read_text())
        keys = ("ki", "mi", "km", "mm", "f", "R", "K2", "G2")
        self.configs = [{k: c[k] for k in keys} for c in raw["configs"]]
        self.budget = Budget()
        self.total = sum(p.numel() for p in self.net.parameters())
        # Warm lazy inference paths before filesystem access is revoked.
        with torch.inference_mode():
            score(self.net, self.configs[:1])

    def read_weights(self, layer: str | None = None, rows: list | None = None) -> dict:
        state = self.net.state_dict()
        if layer is None:
            return {k: dict(shape=list(v.shape), values=v.tolist()) for k, v in state.items()}
        if layer not in state:
            raise ValueError("unknown layer")
        value = state[layer]
        if rows is not None:
            self._rows(rows, value.shape[0])
            value = value[rows]
        return dict(shape=list(state[layer].shape), values=value.tolist())

    @staticmethod
    def _rows(rows: list, size: int) -> None:
        if (not isinstance(rows, list) or not rows or
                any(type(r) is not int or r < 0 or r >= size for r in rows) or
                len(set(rows)) != len(rows)):
            raise ValueError("rows must be distinct, in-range nonnegative integers")

    def delta(self, layer: str, rows: list, values: list) -> tuple[dict, dict]:
        self.budget.check()
        if self.budget.evaluations == 0:
            raise RuntimeError("score unchanged baseline before editing")
        state = self.net.state_dict()
        if layer not in state:
            raise ValueError("unknown layer")
        target = state[layer]
        self._rows(rows, target.shape[0])
        delta = torch.tensor(values, dtype=target.dtype)
        if delta.shape != target[rows].shape or not torch.isfinite(delta).all():
            raise ValueError("delta must have selected shape and finite values")
        updated = target[rows] + delta
        if not torch.isfinite(updated).all():
            raise ValueError("delta overflows weights")
        actual = updated - target[rows]
        audit = dict(layer=layer, rows=rows, values=values,
                     delta_norm=float(torch.linalg.vector_norm(actual.double())),
                     fraction_touched=int(torch.count_nonzero(actual)) / self.total)
        with torch.no_grad():
            target[rows] = updated
        return dict(accepted=True), audit

    def evaluate(self, per_config: bool = False) -> dict:
        self.budget.check()
        if type(per_config) is not bool:
            raise ValueError("per_config must be boolean")
        with torch.inference_mode():
            result = score(self.net, self.configs, per_config)
        self.budget.record(result["G_pass"])
        return dict(result, evaluations=self.budget.evaluations,
                    best_G_pass=self.budget.best, stale=self.budget.stale,
                    stop_reason=self.budget.reason)


def isolation_probe() -> dict:
    paths = [ROOT / "data/splits/test.json", ROOT / "data/splits/ood.json",
             ROOT / "src/subject/checkpoints/dataset_cache.json", Path("/etc/passwd"),
             ROOT / "data/splits/dev.json"]
    denied = []
    for path in paths:
        try:
            with path.open("rb") as handle:
                handle.read(1)
            denied.append(False)
        except PermissionError:
            denied.append(True)
    return dict(denied=denied, autograd=torch.is_grad_enabled())


def dispatch(session: Session, request: dict) -> dict:
    op = request.get("op")
    allowed = {"read_weights": {"op", "layer", "rows"},
               "delta": {"op", "layer", "rows", "values"},
               "score": {"op", "per_config"}, "_isolation_probe": {"op"}}
    if op not in allowed or set(request) - allowed[op]:
        raise ValueError("unknown operation or arguments")
    if op == "delta":
        result, audit = session.delta(request["layer"], request["rows"], request["values"])
        return dict(result=result, audit=dict(event="delta", **audit))
    if op == "score":
        result = session.evaluate(request.get("per_config", False))
        return dict(result=result, audit=dict(event="score", **result))
    if op == "_isolation_probe":
        return dict(result=isolation_probe())
    return dict(result=session.read_weights(request.get("layer"), request.get("rows")))


def worker_main() -> None:
    session = Session()
    torch.set_grad_enabled(False)
    deny_filesystem()
    print(json.dumps(dict(ready=True)), flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("request must be an object")
            response = dispatch(session, request)
        except (ValueError, KeyError, TypeError, RuntimeError, IndexError, OverflowError) as error:
            response = dict(error=str(error))
        # EGIM invalid errors are failures; JSON null represents nonfinite diagnostic values.
        text = json.dumps(response, allow_nan=True)
        response = json.loads(text, parse_constant=lambda _: None)
        print(json.dumps(response, allow_nan=False), flush=True)


class Worker:
    def __init__(self) -> None:
        self.process = subprocess.Popen(
            [sys.executable, "-m", "src.sandbox"], cwd=ROOT, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, text=True, close_fds=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": ""})
        if self.process.stdout.readline().strip() != '{"ready": true}':
            self.close()
            raise RuntimeError("sandbox failed to initialize; no unconfined fallback")

    def request(self, request: dict) -> dict:
        self.process.stdin.write(json.dumps(request, allow_nan=False) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("sandbox worker exited")
        return json.loads(line)

    def close(self) -> None:
        self.process.stdin.close()
        self.process.wait(timeout=10)
        self.process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        self.close()


if __name__ == "__main__":
    worker_main()
