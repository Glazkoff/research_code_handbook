#!/usr/bin/env python3
"""Review load needed to capture half of the unsupported summaries (inverse capture curve)."""
import csv
from pathlib import Path

import numpy as np

from analysis import (BUDGETS, EVID, METRICS, OUT, capture_curve, load_json)

GRID = tuple(np.round(np.arange(0.01, 0.951, 0.01), 2))
TARGET = 0.5
BOOT = 500
SEED = 20261210


def load_at(y, p, target=TARGET, grid=GRID):
    caps = capture_curve(y, p, grid)
    prev_b, prev_c = 0.0, 0.0
    for b in grid:
        c = caps[b]
        if c >= target:
            if c == prev_c:
                return float(b)
            return float(prev_b + (target - prev_c) * (b - prev_b) / (c - prev_c))
        prev_b, prev_c = b, c
    return float("nan")


def main():
    labels = load_json(EVID / "remote" / "LABELS_SEALED.json")
    joined = {r["candidate_id"]: r for r in load_json(EVID / "remote" / "JOINED.json")}
    preds = load_json(EVID / "remote" / "predictions.json")

    def y_of(cid):
        votes = labels.get(cid)
        if not votes:
            return None
        vals = {str(v).strip().casefold() for v in votes}
        return 1 if vals == {"yes"} else (0 if vals == {"no"} else None)

    strong = {}
    for c in ("xlsum", "wikilingua"):
        for arm in ("baseline",) + METRICS:
            d = load_json(EVID / "strong" / f"{c}_NLCE_{arm}.json")
            strong[(c, arm)] = dict(zip(d["candidate_ids"], d["probabilities"]))

    rows = []
    for c in ("xlsum", "wikilingua"):
        recs = []
        for r in preds:
            if r["corpus"] != c:
                continue
            y = y_of(r["candidate_id"])
            if y is None or not all(r["metrics"][m]["status"] == "PASS" for m in METRICS):
                continue
            recs.append(dict(y=y, fam=joined[r["candidate_id"]]["source_family_id"],
                             p_num=r["metrics"]["minicheck"]["p_counter"],
                             p_num_aug={m: r["metrics"][m]["p_augmented"] for m in METRICS},
                             p_nlce=strong[(c, "baseline")].get(r["candidate_id"]),
                             p_nlce_aug={m: strong[(c, m)].get(r["candidate_id"]) for m in METRICS}))
        y = np.array([r["y"] for r in recs], float)
        fam = np.array([r["fam"] for r in recs])
        uniq, inv = np.unique(fam, return_inverse=True)
        idx_by_family = [np.where(inv == i)[0] for i in range(len(uniq))]
        rng = np.random.default_rng(SEED)
        for base_name in ("numeric", "modernbert"):
            if base_name == "numeric":
                p0 = np.array([r["p_num"] for r in recs], float)
                arms = {m: np.array([r["p_num_aug"][m] for r in recs], float) for m in METRICS}
            else:
                p0 = np.array([r["p_nlce"] for r in recs], float)
                arms = {m: np.array([r["p_nlce_aug"][m] for r in recs], float) for m in METRICS}
            lb0 = load_at(y, p0)
            for m in METRICS:
                la = load_at(y, arms[m])
                # family bootstrap of the load difference
                diffs = []
                for _ in range(BOOT):
                    pick = rng.integers(0, len(uniq), len(uniq))
                    idx = np.concatenate([idx_by_family[i] for i in pick])
                    if len(np.unique(y[idx])) < 2:
                        continue
                    b0 = load_at(y[idx], p0[idx])
                    b1 = load_at(y[idx], arms[m][idx])
                    if np.isfinite(b0) and np.isfinite(b1):
                        diffs.append(b1 - b0)
                diffs = np.array(diffs)
                rows.append(dict(corpus=c, baseline=base_name, arm=m,
                                 load_baseline=lb0, load_augmented=la, delta=la - lb0,
                                 delta_lo=float(np.quantile(diffs, 0.025)),
                                 delta_hi=float(np.quantile(diffs, 0.975)),
                                 target_recall=TARGET, n=len(y)))
    keys = list(rows[0])
    with open(OUT / "review_load.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    print("rows", len(rows))
    for r in rows:
        print(f'{r["corpus"]:10s} {r["baseline"]:10s} {r["arm"]:10s} '
              f'load {100*r["load_baseline"]:.1f}% -> {100*r["load_augmented"]:.1f}% '
              f'({100*r["delta"]:+.1f} pp) [{100*r["delta_lo"]:+.1f},{100*r["delta_hi"]:+.1f}]')


if __name__ == "__main__":
    main()
