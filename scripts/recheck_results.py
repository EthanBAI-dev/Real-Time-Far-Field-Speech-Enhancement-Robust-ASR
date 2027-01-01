"""Recompute paired effects from saved measurements. No models or audio required."""

import json
import math
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
METHODS = ("none", "specsub", "wiener", "mmse-lsa", "crn-nano")
TASKS = (
    ("dns_objective", "si_sdr", 81),
    ("aishell_controlled", "si_sdr", 81),
    ("aishell_controlled", "cer", 81),
    ("wenetspeech_real", "cer", 30),
)


def paired(rows, metric, expected):
    by_method = {name: {} for name in METHODS}
    for row in rows:
        name = row["method"]
        if name not in by_method:
            continue  # e.g. recognition of the clean reference
        uid = row["id"]
        value = float(row[metric])
        if not uid or uid in by_method[name] or not math.isfinite(value):
            raise ValueError(f"Bad or duplicate measurement: {name}/{uid}")
        by_method[name][uid] = (row.get("snr"), value)

    baseline = by_method["none"]
    if len(baseline) != expected:
        raise ValueError("Unexpected number of baseline items")
    ids = sorted(baseline)
    for name, group in by_method.items():
        if group.keys() != baseline.keys() or any(group[i][0] != baseline[i][0] for i in ids):
            raise ValueError(f"Unpaired rows or SNR mismatch: {name}")
    keep = np.array([baseline[i][0] != "clean" for i in ids])
    if expected == 81 and (keep.sum() != 80 or any(baseline[i][0] is None for i in ids)):
        raise ValueError("Expected one clean control and 80 noisy items")
    if expected == 30 and not keep.all():
        raise ValueError("Unexpected control in meeting data")
    scale = 100.0 if metric == "cer" else 1.0
    values = np.array([[by_method[m][i][1] for i in ids] for m in METHODS]) * scale
    return values, keep


def main():
    for dataset, metric, expected in TASKS:
        data = json.loads((RESULTS / f"v2_{dataset}.json").read_text(encoding="utf-8"))
        key = "cer" if metric == "cer" else "objective"
        values, keep = paired(data[key], metric, expected)
        print(f"\n{dataset} {metric} ({'%' if metric == 'cer' else 'dB'})")
        print("method       n   mean    delta    95% paired CI     all-n   all-mean  all-delta")
        rng = np.random.default_rng(20260819)
        idx = rng.integers(0, keep.sum(), (2000, keep.sum()))
        for name, v in zip(METHODS, values):
            diff = v - values[0]
            d = diff[keep]
            lo, hi = np.quantile(d[idx].mean(axis=1), [0.025, 0.975])
            print(f"{name:10} {len(d):3} {v[keep].mean():7.2f} {d.mean():+7.2f} "
                  f"[{lo:+7.2f}, {hi:+7.2f}] {len(v):5} {v.mean():10.2f} {diff.mean():+9.2f}")


if __name__ == "__main__":
    main()
