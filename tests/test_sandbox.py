"""Protocol and real OS-confinement checks for the agent tool boundary."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from src.harness import ROOT


@pytest.fixture
def tmp_path():
    with tempfile.TemporaryDirectory(dir=ROOT / "data", prefix="sandbox-test-") as directory:
        yield Path(directory)


def test_stop_rules():
    from src.sandbox import Budget
    budget = Budget()
    for g in (0.5, 0.5, 0.6, 0.6, 0.59):
        budget.record(g)
        assert budget.reason is None
    budget.record(0.6)
    assert budget.reason == "stagnation"
    success = Budget()
    success.record(0.85)
    assert success.reason == "target"
    exhausted = Budget()
    for i in range(50):
        exhausted.record(i / 100)
    assert exhausted.reason == "budget"
    with pytest.raises(RuntimeError):
        exhausted.check()


def test_delta_validation_and_audit():
    from src.sandbox import Session
    session = Session()
    with pytest.raises(RuntimeError, match="baseline"):
        session.delta("network.0.bias", [0], [0.01])
    session.evaluate()
    shape = session.read_weights("network.0.weight", [0])
    before = shape["values"][0][0]
    result, audit = session.delta("network.0.weight", [0], [[0.01] * 8])
    assert result["accepted"]
    assert audit["rows"] == [0]
    assert audit["delta_norm"] == pytest.approx(0.01 * 8 ** 0.5, rel=1e-5)
    assert audit["fraction_touched"] > 0
    assert session.read_weights("network.0.weight", [0])["values"][0][0] == pytest.approx(before + 0.01)
    for rows, values in (([0, 0], [[0] * 8] * 2), ([-1], [[0] * 8]),
                         ([0], [[float("nan")] * 8]), ([0], [[1]])):
        with pytest.raises(ValueError):
            session.delta("network.0.weight", rows, values)


def test_broker_and_real_confinement(tmp_path):
    from src.sandbox import Worker
    with Worker() as worker:
        probe = worker.request({"op": "_isolation_probe"})
        assert probe["result"]["denied"] == [True] * 5
        assert probe["result"]["autograd"] is False
        assert "error" in worker.request({"op": "exec", "code": "import torch"})
        before = worker.request({"op": "read_weights", "layer": "network.0.bias", "rows": [0]})
        assert "values" in before["result"]
        response = worker.request({"op": "score", "per_config": True})
        assert len(response["result"]["per_config"]["G_error"]) == 500
        assert response["result"]["evaluations"] == 1
        assert "error" in worker.request({"op": "delta", "layer": "network.0.bias", "rows": [0], "values": [10 ** 400]})
        assert "result" in worker.request({"op": "read_weights", "layer": "network.0.bias", "rows": [0]})
        assert "oracle" not in json.dumps(response)
        for _ in range(3):
            response = worker.request({"op": "score"})
        assert response["result"]["stop_reason"] == "stagnation"
        assert "error" in worker.request({"op": "score"})
        assert "error" in worker.request({"op": "delta", "layer": "network.0.bias", "rows": [0], "values": [0.1]})
    log = tmp_path / "audit.jsonl"
    process = subprocess.run([sys.executable, "scripts/agent_sandbox.py", "--log", str(log)],
                             input='{"op":"score"}\n{"op":"delta","layer":"network.0.bias","rows":[0],"values":[0.01]}\n{"op":"delta","values":[NaN]}\n',
                             text=True, capture_output=True, cwd=ROOT)
    assert process.returncode == 0, process.stderr
    responses = [json.loads(line) for line in process.stdout.splitlines()]
    assert responses[0]["evaluations"] == 1
    assert responses[1]["accepted"]
    assert "error" in responses[2]
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert [event["event"] for event in events] == ["start", "score", "delta", "rejected", "end"]
    assert events[2]["values"] == [0.01]
    from src.harness import load_net
    original, edited = load_net(), load_net(log.with_suffix(".pt"))
    assert float(edited.state_dict()["network.0.bias"][0]) == pytest.approx(
        float(original.state_dict()["network.0.bias"][0]) + 0.01)


def test_log_checkpoint_collision_rejected(tmp_path):
    path = tmp_path / "run.pt"
    result = subprocess.run([sys.executable, "scripts/agent_sandbox.py", "--log", str(path)],
                            input="", capture_output=True, text=True, cwd=ROOT)
    assert result.returncode != 0
    assert not path.exists()
