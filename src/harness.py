"""Frozen CPU evaluation: thesis sampler, EGIM reconstruction, and bounded oracle.

Errors are relative fractions; pass means strictly less than 0.05.
The sampler and oracle are extracted from scripts/probe_mt_gap.py.
"""
import importlib.util
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
import torch

ROOT = Path(__file__).resolve().parents[1]
SUBJECT = ROOT / "src/subject"
LO = np.array([1.0, 0.01, 0.01, 0.0])
HI = np.array([500.0, 5.0, 5.0, 1.0])
THRESHOLD = 0.05


def load(name, path):
    """Load immutable subject code by path without writing bytecode beside it."""
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.dont_write_bytecode = previous


@lru_cache(maxsize=1)
def load_subject():
    return tuple(load(name, SUBJECT / filename) for name, filename in (
        ("tl2", "three_layer_interphase.py"),
        ("tl1", "three_layer_interphase_single_step.py"),
        ("egim", "extended_interface.py"), ("pinn", "pinn.py")))


def load_net(path=None):
    ckpt = torch.load(path or SUBJECT / "checkpoints/pinn_best.pt",
                      map_location="cpu", weights_only=False)
    pinn = load_subject()[3]
    net = pinn.PINN(hidden_dims=(256, 256, 256), norm_params=ckpt["norm_params"])
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()
    return net


def sample_configs(n, seed, box="train"):
    """Thesis draw order preserved; OOD alternates the two out-of-box axes."""
    if box not in ("train", "ood") or n <= 0:
        raise ValueError("positive n and box in {'train', 'ood'} required")
    tl2, tl1, _, _ = load_subject()
    rng = np.random.RandomState(seed)
    configs, attempts = [], 0
    while len(configs) < n and attempts < 5 * n:
        attempts += 1
        ki, mi = rng.uniform(0.5, 50.0), rng.uniform(0.2, 25.0)
        km, mm = rng.uniform(10.0, 30.0), rng.uniform(5.0, 15.0)
        f, sz = rng.uniform(0.1, 0.5), rng.uniform(0.001, 0.01)
        if box == "ood":
            if len(configs) % 2 == 0:
                f = rng.uniform(0.5, 0.6)
            else:
                mi = rng.uniform(25, 40)
        R = ((3 * f) / (4 * np.pi)) ** (1 / 3) * sz
        p1 = rng.uniform(0.10, 0.50)
        p2 = rng.uniform(p1 + 0.05, min(p1 + 0.35, 0.85))
        p3 = rng.uniform(p2 + 0.05, min(p2 + 0.35, 0.95))
        if p3 >= 1.0:
            continue
        w1 = rng.uniform(0.30, 0.95)
        w2 = rng.uniform(0.10, w1 - 0.05)
        w3 = rng.uniform(0.02, w2 - 0.02)
        if w3 < 0.01:
            continue
        try:
            args = (ki, mi, km, mm, p1, p2, p3, f)
            K2, G2 = tl2.compute_3layer_properties(*args, interp_weights=(w1, w2, w3))
            if K2 <= 0 or G2 <= 0 or not np.isfinite(K2 + G2):
                continue
            K1, G1 = tl1.compute_3layer_properties(*args, interp_weights=(w1, w2, w3))
        except (ValueError, ZeroDivisionError, FloatingPointError):
            continue
        configs.append(dict(ki=ki, mi=mi, km=km, mm=mm, f=f, R=R,
                            K1=K1, G1=G1, K2=K2, G2=G2))
    if len(configs) != n:
        raise RuntimeError(f"Only {len(configs)}/{n} valid configs in {attempts} attempts")
    return configs


def forward(config, params):
    return load_subject()[2].compute_effective_properties(
        config["ki"], config["mi"], config["km"], config["mm"],
        *map(float, params), config["f"], config["R"])


def reconstruction_errors(config, params, target_keys=("K2", "G2")):
    try:
        values = np.asarray(forward(config, params))
    except (ValueError, ZeroDivisionError, FloatingPointError):
        return np.full(2, np.inf)
    targets = np.array([config[key] for key in target_keys])
    errors = np.abs(values - targets) / targets
    return np.where(np.isfinite(errors), errors, np.inf)


def score(net, configs, per_config=False, *, target_keys=("K2", "G2")):
    params = [net.predict(c[target_keys[0]], c[target_keys[1]], c["ki"], c["mi"],
                          c["km"], c["mm"], c["f"], c["R"]) for c in configs]
    errors = np.array([reconstruction_errors(c, p, target_keys) for c, p in zip(configs, params)])
    passed = errors < THRESHOLD
    result = dict(K_pass=float(passed[:, 0].mean()), G_pass=float(passed[:, 1].mean()),
                  both=float(passed.all(axis=1).mean()))
    if per_config:
        result["per_config"] = dict(K_error=errors[:, 0].tolist(),
                                     G_error=errors[:, 1].tolist(),
                                     params=np.asarray(params).tolist())
    return result


def oracle_fit(configs, warm_params=None, seed=0, *, target_keys=("K2", "G2")):
    """Return best labels plus all starts for auditing parameter non-uniqueness."""
    if warm_params is None:
        warm_params = score(load_net(), configs, True, target_keys=target_keys)["per_config"]["params"]
    if len(warm_params) != len(configs):
        raise ValueError("one warm start required per config")
    rng = np.random.RandomState(seed)
    params, errors, starts = [], [], []
    for config, p0 in zip(configs, warm_params):
        def loss(z):
            err = reconstruction_errors(config, LO + (HI - LO) * z, target_keys)
            return float(np.sum(err ** 2)) if np.isfinite(err).all() else 1e6
        z0s = [np.clip((np.array(p0, float) - LO) / (HI - LO), 0, 1)]
        z0s += [rng.rand(4) for _ in range(3)]
        fits = [minimize(loss, z0, method="L-BFGS-B", bounds=[(0, 1)] * 4) for z0 in z0s]
        best = min(fits, key=lambda fit: fit.fun)
        p = LO + (HI - LO) * best.x
        params.append(p.tolist())
        errors.append(reconstruction_errors(config, p, target_keys).tolist())
        starts.append([dict(params=(LO + (HI - LO) * fit.x).tolist(),
                            errors=reconstruction_errors(config, LO + (HI - LO) * fit.x,
                                                         target_keys).tolist()) for fit in fits])
    return dict(params=params, errors=errors, starts=starts)


def training_inputs():
    """The 50k cached EGIM inputs, in the requested seven-column metric order."""
    cache = json.loads((SUBJECT / "checkpoints/dataset_cache.json").read_text())
    return np.column_stack([cache[k] for k in
                            ("K_eff", "G_eff", "kappa_inc", "mu_inc", "kappa_mat", "mu_mat", "f")])


def write_splits():
    destination = ROOT / "data/splits"
    destination.mkdir(parents=True, exist_ok=True)
    net = load_net()
    for name, n, seed, box in (("test", 500, 42, "train"),
                              ("dev", 500, 7, "train"), ("ood", 200, 11, "ood")):
        configs = sample_configs(n, seed, box)
        warm = score(net, configs, True)["per_config"]["params"]
        oracle = oracle_fit(configs, warm)
        payload = dict(seed=seed, box=box, oracle_seed=0, error_units="relative fraction",
                       configs=configs, targets=[[c["K2"], c["G2"]] for c in configs],
                       oracle_params=oracle["params"], oracle_errors=oracle["errors"],
                       oracle_starts=oracle["starts"])
        (destination / f"{name}.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        print(f"{name}: {n} configs, oracle G pass {np.mean(np.array(oracle['errors'])[:, 1] < THRESHOLD):.3f}", flush=True)


if __name__ == "__main__":
    write_splits()
