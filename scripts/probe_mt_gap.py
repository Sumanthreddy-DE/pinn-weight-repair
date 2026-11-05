"""Probe: does single- vs two-step MT explain the G_eff gap?

Run from repo root: python scripts/probe_mt_gap.py
Expected (2026-11-05): net vs two-step K pass 81.6% / G pass 56.4%; oracle G 91.4%;
218 net G fails, 175 oracle-reachable. Subject files: src/subject/PROVENANCE.md.
"""
import sys, time, importlib.util
from pathlib import Path
sys.dont_write_bytecode = True
import numpy as np, torch
from scipy.optimize import minimize

S = Path(__file__).resolve().parent.parent / "src" / "subject"

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

tl2 = load("tl2", S / "three_layer_interphase.py")              # two-step (fixed 2026-02-24)
tl1 = load("tl1", S / "three_layer_interphase_single_step.py")  # single-step (pre-fix)
egim = load("egim", S / "extended_interface.py")
pinn = load("pinn", S / "pinn.py")

ck = torch.load(S / "checkpoints" / "pinn_best.pt", map_location="cpu", weights_only=False)
model = pinn.PINN(hidden_dims=(256, 256, 256), norm_params=ck.get("norm_params"))
model.load_state_dict(ck["model_state_dict"]); model.eval()

# Same sampler as evaluate_csa_500_test.py (seed 42, validity judged by two-step targets)
rng = np.random.RandomState(42); cfgs = []; att = 0
while len(cfgs) < 500 and att < 2500:
    att += 1
    ki, mi = rng.uniform(0.5, 50.0), rng.uniform(0.2, 25.0)
    km, mm = rng.uniform(10.0, 30.0), rng.uniform(5.0, 15.0)
    f = rng.uniform(0.1, 0.5); sz = rng.uniform(0.001, 0.01)
    R = ((3 * f) / (4 * np.pi)) ** (1 / 3) * sz
    p1 = rng.uniform(0.10, 0.50); p2 = rng.uniform(p1 + 0.05, min(p1 + 0.35, 0.85))
    p3 = rng.uniform(p2 + 0.05, min(p2 + 0.35, 0.95))
    if p3 >= 1.0: continue
    w1 = rng.uniform(0.30, 0.95); w2 = rng.uniform(0.10, w1 - 0.05); w3 = rng.uniform(0.02, w2 - 0.02)
    if w3 < 0.01: continue
    try:
        K2, G2 = tl2.compute_3layer_properties(ki, mi, km, mm, p1, p2, p3, f, interp_weights=(w1, w2, w3))
        if K2 <= 0 or G2 <= 0 or np.isnan(K2) or np.isnan(G2): continue
        K1, G1 = tl1.compute_3layer_properties(ki, mi, km, mm, p1, p2, p3, f, interp_weights=(w1, w2, w3))
    except Exception:
        continue
    cfgs.append(dict(ki=ki, mi=mi, km=km, mm=mm, f=f, R=R, K1=K1, G1=G1, K2=K2, G2=G2))
print(f"configs: {len(cfgs)} from {att} attempts")
dK = np.array([abs(c["K1"] - c["K2"]) / c["K2"] * 100 for c in cfgs])
dG = np.array([abs(c["G1"] - c["G2"]) / c["G2"] * 100 for c in cfgs])
print(f"single vs two-step: K diff max {dK.max():.2e}%  G diff median {np.median(dG):.1f}%  p90 {np.percentile(dG,90):.1f}%")

def fwd(c, p):
    return egim.compute_effective_properties(c["ki"], c["mi"], c["km"], c["mm"], *map(float, p), c["f"], c["R"])

def net_eval(Kk, Gk):
    eK, eG, P = [], [], []
    for c in cfgs:
        p = model.predict(c[Kk], c[Gk], c["ki"], c["mi"], c["km"], c["mm"], c["f"], c["R"]); P.append(p)
        try: K, G = fwd(c, p)
        except Exception: K, G = np.nan, np.nan
        eK.append(abs(K - c[Kk]) / c[Kk] * 100); eG.append(abs(G - c[Gk]) / c[Gk] * 100)
    return np.array(eK), np.array(eG), P

def rep(tag, eK, eG):
    v = ~np.isnan(eK) & ~np.isnan(eG)
    print(f"{tag:34s} K pass {np.mean(eK[v]<5)*100:5.1f}% med {np.median(eK[v]):5.2f}% | "
          f"G pass {np.mean(eG[v]<5)*100:5.1f}% med {np.median(eG[v]):5.2f}% | both {np.mean((eK[v]<5)&(eG[v]<5))*100:5.1f}%")

t = time.time()
eK2, eG2, P2 = net_eval("K2", "G2"); rep("net vs two-step targets (thesis)", eK2, eG2)
eK1, eG1, P1 = net_eval("K1", "G1"); rep("net vs single-step targets", eK1, eG1)
print(f"net eval {time.time()-t:.1f}s")

# Oracle: best EGIM fit within training param box, warm-started from net + 3 random starts
LO = np.array([1.0, 0.01, 0.01, 0.0]); HI = np.array([500.0, 5.0, 5.0, 1.0])
def oracle(Kk, Gk, P, seed=0):
    r = np.random.RandomState(seed); eK, eG = [], []
    for c, p0 in zip(cfgs, P):
        def loss(z):
            try: K, G = fwd(c, LO + (HI - LO) * z)
            except Exception: return 1e6
            if not np.isfinite(K + G): return 1e6
            return ((K - c[Kk]) / c[Kk]) ** 2 + ((G - c[Gk]) / c[Gk]) ** 2
        z0s = [np.clip((np.array(p0, float) - LO) / (HI - LO), 0, 1)] + [r.rand(4) for _ in range(3)]
        best = min((minimize(loss, z0, method="L-BFGS-B", bounds=[(0, 1)] * 4) for z0 in z0s), key=lambda s: s.fun)
        K, G = fwd(c, LO + (HI - LO) * best.x)
        eK.append(abs(K - c[Kk]) / c[Kk] * 100); eG.append(abs(G - c[Gk]) / c[Gk] * 100)
    return np.array(eK), np.array(eG)

t = time.time()
oK2, oG2 = oracle("K2", "G2", P2); rep("ORACLE fit, two-step targets", oK2, oG2)
oK1, oG1 = oracle("K1", "G1", P1); rep("ORACLE fit, single-step targets", oK1, oG1)
print(f"oracle {time.time()-t:.1f}s")
# Net failures on two-step G that the oracle can reach = what weight repair could in principle fix
fail = eG2 >= 5
print(f"net G fails (two-step): {fail.sum()}; oracle-reachable among them: {(fail & (oG2 < 5)).sum()}")
