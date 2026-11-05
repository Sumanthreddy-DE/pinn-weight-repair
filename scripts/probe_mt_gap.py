"""Positive control: single- vs two-step MT, using the frozen harness."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.harness import load_net, oracle_fit, sample_configs, score


def rep(tag, errors):
    eK, eG = np.asarray(errors).T * 100
    print(f"{tag:34s} K pass {np.mean(eK<5)*100:5.1f}% med {np.median(eK):5.2f}% | "
          f"G pass {np.mean(eG<5)*100:5.1f}% med {np.median(eG):5.2f}% | both {np.mean((eK<5)&(eG<5))*100:5.1f}%")


def main():
    configs, net = sample_configs(500, 42), load_net()
    print(f"configs: {len(configs)}")
    dK = [abs(c["K1"] - c["K2"]) / c["K2"] * 100 for c in configs]
    dG = [abs(c["G1"] - c["G2"]) / c["G2"] * 100 for c in configs]
    print(f"single vs two-step: K diff max {max(dK):.2e}%  G diff median {np.median(dG):.1f}%  p90 {np.percentile(dG,90):.1f}%")
    t = time.time()
    results = []
    for keys, tag in ((("K2", "G2"), "two-step targets (thesis)"),
                      (("K1", "G1"), "single-step targets")):
        detail = score(net, configs, True, target_keys=keys)["per_config"]
        errors = np.column_stack([detail["K_error"], detail["G_error"]])
        rep("net vs " + tag, errors)
        results.append((keys, detail, errors))
    print(f"net eval {time.time()-t:.1f}s")
    t = time.time()
    oracles = []
    for (keys, detail, _), tag in zip(results, ("two-step targets", "single-step targets")):
        oracle = oracle_fit(configs, detail["params"], target_keys=keys)
        rep("ORACLE fit, " + tag, oracle["errors"])
        oracles.append(np.array(oracle["errors"]))
    print(f"oracle {time.time()-t:.1f}s")
    fail = results[0][2][:, 1] >= 0.05
    print(f"net G fails (two-step): {fail.sum()}; oracle-reachable among them: {(fail & (oracles[0][:, 1] < 0.05)).sum()}")


if __name__ == "__main__":
    main()
