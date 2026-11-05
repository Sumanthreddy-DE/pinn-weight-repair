"""Gate 2 diagnostics. Run from the repo root; prints reproducible Markdown."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.harness import HI, LO, ROOT, THRESHOLD, load_net, oracle_fit, score, training_inputs


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "---|" * len(headers)] +
                     ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def binned(values, edges, labels, fail):
    indices = np.digitize(values, edges, right=False)
    rows = []
    for i, label in enumerate(labels):
        mask = indices == i
        n = int(mask.sum())
        count = int(fail[mask].sum())
        rows.append([label, n, count, f"{100 * count / n:.1f}%" if n else "n/a"])
    return table(["Bin", "n", "G fails", "G fail rate"], rows)


def diagnose():
    split = json.loads((ROOT / "data/splits/test.json").read_text())
    configs = split["configs"]
    net = score(load_net(), configs, True)["per_config"]
    fail = np.array(net["G_error"]) >= THRESHOLD
    reachable = fail & (np.array(split["oracle_errors"])[:, 1] < THRESHOLD)
    assert fail.sum() == 218 and reachable.sum() == 175
    print("### Gate 2 — reproducible CPU diagnosis (test seed 42, n=500)\n")
    print("#### a) Failure regions\n")
    sr = np.array([c["mi"] / c["mm"] for c in configs])
    print(binned(sr, [0.5, 1, 2, 5], ["SR <0.5", "SR [0.5,1)", "SR [1,2)",
                                               "SR [2,5)", "SR >=5"], fail))
    print("\nFive equal-width f bins over [0.1,0.5] (width 0.08; left-closed).\n")
    print(binned(np.array([c["f"] for c in configs]), [0.18, 0.26, 0.34, 0.42],
                 ["f [0.10,0.18)", "f [0.18,0.26)", "f [0.26,0.34)",
                  "f [0.34,0.42)", "f [0.42,0.50]"], fail))
    training = training_inputs()
    assert training.shape == (50000, 7)
    query = np.array([[c[k] for k in ("K2", "G2", "ki", "mi", "km", "mm", "f")]
                      for c in configs])
    mean, std = training.mean(axis=0), training.std(axis=0)
    assert np.all(std > 0) and np.isfinite(training).all()
    tree = cKDTree((training - mean) / std)
    control, _ = tree.query(((training - mean) / std)[:1])
    assert control[0] == 0  # Known-hit control for the nearest-neighbour measurement.
    distance, _ = tree.query((query - mean) / std)
    print("\n#### b) Nearest-neighbour distance to the 50,000 cached training inputs\n")
    print("Euclidean distance in seven columns (K_target, G_target, kappa_inc, mu_inc, "
          "kappa_mat, mu_mat, f); z-scores use training-only mean and population std. R excluded as requested.\n")
    rows = []
    for label, mask in (("G pass", ~fail), ("G fail", fail)):
        quantiles = np.percentile(distance[mask], [10, 25, 50, 75, 90])
        rows.append([label, int(mask.sum()), *[f"{q:.4f}" for q in quantiles],
                     f"{distance[mask].mean():.4f}"])
    print(table(["Group", "n", "p10", "p25", "median", "p75", "p90", "mean"], rows))
    u = mannwhitneyu(distance[fail], distance[~fail], alternative="greater")
    auc = u.statistic / (fail.sum() * (~fail).sum())
    rho = spearmanr(distance, np.array(net["G_error"]))
    print(f"\nP(distance_fail > distance_pass), ties half-weighted = {auc:.4f}; "
          f"one-sided Mann–Whitney p = {u.pvalue:.4g}. "
          f"Spearman(distance, G relative error) = {rho.statistic:.4f} (p={rho.pvalue:.4g}).")
    # Persist every distance in test order, rather than burying 500 rows in the log.
    metric = dict(columns=["K_target", "G_target", "kappa_inc", "mu_inc", "kappa_mat", "mu_mat", "f"],
                  training_mean=mean.tolist(), training_std=std.tolist(),
                  distances=distance.tolist(), G_pass=(~fail).tolist())
    (ROOT / "data/splits/test_nn_distances.json").write_text(
        json.dumps(metric, indent=2, allow_nan=False) + "\n")
    print("\nAll 500 distances (test order) and standardization constants: `data/splits/test_nn_distances.json`.\n")
    params = np.array(net["params"])
    oracle = np.array(split["oracle_params"])
    normalized = np.abs(params[reachable] - oracle[reachable]) / (HI - LO)
    print("#### c) Output-head differences on the 175 oracle-reachable G failures\n")
    print(table(["Head", "Box width", "Median abs(net − oracle) / width"],
                [[head, f"{width:g}", f"{med:.6f}"] for head, width, med in
                 zip(("k_bar", "lambda_bar", "mu_bar", "alpha"), HI - LO,
                     np.median(normalized, axis=0))]))
    selected = [c for c, mask in zip(configs, reachable) if mask]
    second = oracle_fit(selected, params[reachable], seed=1)
    second_params = np.array(second["params"])
    second_errors = np.array(second["errors"])
    first_errors = np.array(split["oracle_errors"])[reachable]
    separation = np.max(np.abs(second_params - oracle[reachable]) / (HI - LO), axis=1)
    same_g = (first_errors[:, 1] < THRESHOLD) & (second_errors[:, 1] < THRESHOLD)
    same_both = (first_errors < THRESHOLD).all(axis=1) & (second_errors < THRESHOLD).all(axis=1)
    different = separation > 0.01
    print("\nSecond independent four-start oracle: seed 1, same net warm starts + three new random starts. "
          "Different params = max head separation >1% of that head's box width. "
          "Same <5% means both fits pass the stated property threshold; it does not imply identical residuals.\n")
    print(table(["Comparison (denominator 175)", "Count", "Rate"], [
        ["Both fits G <5%", int(same_g.sum()), f"{same_g.mean():.1%}"],
        ["Different params, both fits G <5%", int((different & same_g).sum()),
         f"{(different & same_g).mean():.1%}"],
        ["Both fits K and G <5%", int(same_both.sum()), f"{same_both.mean():.1%}"],
        ["Different params, both fits K and G <5%", int((different & same_both).sum()),
         f"{(different & same_both).mean():.1%}"],
    ]))
    print("\n**cause = no single cause**\n")
    print("Failures are farther from training inputs, but distributions overlap; mu_bar has the "
          "largest median head discrepancy, but half the reachable cases admit different passing parameters. "
          "These observational diagnostics cannot establish that changing loss weights fixes G. "
          "Parameter discrepancies are not unique ground truth; finite multi-start failures also "
          "do not prove an EGIM model-form limit. Read the distance and head tables together before selecting a later intervention.")


if __name__ == "__main__":
    diagnose()
