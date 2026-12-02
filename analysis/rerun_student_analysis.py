"""Reanalyze an authorized student-level CSV; no study records are bundled."""
from pathlib import Path
import argparse
import csv
import json
import warnings
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statistical_core import exact_u, effects, descriptive, ancova, self_tests

KEYS = ["pre", "post", "gain", "sus", "narrative", "character", "visual", "creativity"]
SEED = 20260909
N_BOOT = 50000


def analyze(records):
    assert len(records) == 30
    assert all(r["group"] in ("A1", "B1") for r in records)
    assert all(sum(r["group"] == g for r in records) == 15 for g in ("A1", "B1"))
    for r in records:
        for k in [k for k in KEYS if k != "gain"]:
            assert np.isfinite(r[k])
            assert (0 <= r[k] <= 100) if k in ("pre", "post", "sus") else (1 <= r[k] <= 5)
        r["gain"] = r["post"] - r["pre"]
    results = []
    for key in KEYS:
        x, y = [np.array([r[key] for r in records if r["group"] == g]) for g in ("A1", "B1")]
        u, point = exact_u(x, y), effects(x, y)
        with warnings.catch_warnings(record=True) as caught:
            ci = stats.bootstrap((x, y), effects, vectorized=True, method="BCa",
                                 n_resamples=N_BOOT, batch=1000, rng=np.random.default_rng(SEED))
        assert not caught, [str(w.message) for w in caught]
        assert np.all(np.isfinite([ci.confidence_interval.low, ci.confidence_interval.high]))
        results.append({"metric": key, "A1": descriptive(x), "B1": descriptive(y), **u,
                        "mean_difference": float(point[0]), "delta": float(point[1]),
                        "mean_difference_ci95": [float(ci.confidence_interval.low[0]), float(ci.confidence_interval.high[0])],
                        "delta_ci95": [float(ci.confidence_interval.low[1]), float(ci.confidence_interval.high[1])],
                        "p_holm": None})
    for result, p in zip(results[1:], multipletests([r["p_exact"] for r in results[1:]], method="holm")[1]):
        result["p_holm"] = float(p)
    return {"results": results, "ancova": ancova(records), "seed": SEED, "bootstrap_resamples": N_BOOT}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() == args.input.resolve():
        raise ValueError("Output must not overwrite input.")
    self_tests()
    with args.input.open(encoding="utf-8-sig", newline="") as handle:
        records = [{"group": row["group"], **{k: float(row[k]) for k in KEYS if k != "gain"}}
                   for row in csv.DictReader(handle)]
    result = analyze(records)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print("Analysis completed; only aggregate results written.")


if __name__ == "__main__":
    main()
