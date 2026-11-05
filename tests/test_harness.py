"""Locks for the frozen subject, thesis sampler, and evaluation contract."""
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_provenance():
    subject = ROOT / "src/subject"
    rows = re.findall(
        r"^\| `([^`]+)` .*\| `([0-9a-f]{32})` \|$",
        (subject / "PROVENANCE.md").read_text(), re.M,
    )
    assert len(rows) == 9
    for name, expected in rows:
        assert hashlib.md5((subject / name).read_bytes()).hexdigest() == expected, name


def test_thesis_score():
    from src.harness import load_net, sample_configs, score
    result = score(load_net(), sample_configs(500, 42), per_config=True)
    assert result["K_pass"] == pytest.approx(0.816, abs=0.001)
    assert result["G_pass"] == pytest.approx(0.564, abs=0.001)
    assert result["both"] == pytest.approx(0.548, abs=0.001)
    assert len(result["per_config"]["G_error"]) == 500


def test_disjoint_splits():
    from src.harness import sample_configs
    def materials(configs):
        return {tuple(round(c[k], 10) for k in ("ki", "mi", "km", "mm", "f", "R"))
                for c in configs}
    assert not materials(sample_configs(500, 42)) & materials(sample_configs(500, 7))


def test_ood_union_and_frozen_labels():
    from src.harness import sample_configs
    for name, n, seed, box in (("test", 500, 42, "train"),
                              ("dev", 500, 7, "train"), ("ood", 200, 11, "ood")):
        split = json.loads((ROOT / f"data/splits/{name}.json").read_text())
        assert split["configs"] == sample_configs(n, seed, box)
        assert len(split["oracle_params"]) == n
        assert np.asarray(split["oracle_errors"]).shape == (n, 2)
        assert split["targets"] == [[c["K2"], c["G2"]] for c in split["configs"]]
    ood = sample_configs(200, 11, "ood")
    assert all(0.5 <= c["f"] <= 0.6 or 25 <= c["mi"] <= 40 for c in ood)
    assert any(c["f"] > 0.5 for c in ood)
    assert any(c["mi"] > 25 for c in ood)


def test_invalid_reconstruction_counts_as_failure():
    from src.harness import sample_configs, score
    class InvalidNet:
        def predict(self, *args):
            return [float("nan")] * 4
    result = score(InvalidNet(), sample_configs(1, 42))
    assert result["K_pass"] == result["G_pass"] == result["both"] == 0
