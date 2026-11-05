"""Trusted broker: newline-delimited JSON tools on stdin/stdout, durable audit on disk.

Run: python scripts/agent_sandbox.py --log data/run-1.jsonl
Expose this process's JSON tools only, never a host shell, to the repair agent.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.harness import ROOT, load_net
from src.sandbox import Worker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    log_path = args.log.resolve()
    if not log_path.is_relative_to(ROOT) or log_path.is_relative_to(ROOT / "src/subject"):
        raise ValueError("log must be inside repo, outside src/subject")
    checkpoint = log_path.with_suffix(".pt")
    if checkpoint == log_path:
        raise ValueError("audit log and checkpoint paths must differ; use .jsonl for log")
    if checkpoint.exists():
        raise FileExistsError(checkpoint)
    with log_path.open("x") as log, Worker() as worker:
        def record(event: dict) -> None:
            log.write(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), **event),
                                 allow_nan=False) + "\n")
            log.flush()
            os.fsync(log.fileno())
        record(dict(event="start", protocol=1, max_evaluations=50, target=0.85,
                    patience=3, dev_sha256=hashlib.sha256(
                        (ROOT / "data/splits/dev.json").read_bytes()).hexdigest()))
        for line in sys.stdin:
            try:
                def reject_constant(value: str):
                    raise ValueError(f"nonfinite JSON number: {value}")
                request = json.loads(line, parse_constant=reject_constant)
                if not isinstance(request, dict) or request.get("op") not in ("read_weights", "delta", "score"):
                    raise ValueError("allowed operations: read_weights, delta, score")
                # Also reject numeric overflow (e.g. 1e999) before forwarding/logging.
                json.dumps(request, allow_nan=False)
                response = worker.request(request)
                if "audit" in response:
                    record(response["audit"])
                if "error" in response:
                    record(dict(event="rejected", request=request, error=response["error"]))
                result = response.get("result", response)
            except (ValueError, TypeError) as error:
                result = dict(error=str(error))
                record(dict(event="rejected", error=str(error)))
            print(json.dumps(result, allow_nan=False), flush=True)
        weights = worker.request(dict(op="read_weights"))["result"]
        net = load_net()
        net.load_state_dict({k: torch.tensor(v["values"], dtype=net.state_dict()[k].dtype)
                             for k, v in weights.items()})
        # Export outside worker; held-out scoring is a later trusted-host operation.
        with checkpoint.open("xb") as output:
            torch.save(dict(model_state_dict=net.state_dict(), norm_params=net.norm_params), output)
        record(dict(event="end", checkpoint=str(checkpoint.relative_to(ROOT)),
                    checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()))


if __name__ == "__main__":
    main()
