#!/usr/bin/env python3
"""A19 transfer decision leg and generator heterogeneity on the same locked predictions.

Inputs
  evidence/remote/{predictions.json,LABELS_SEALED.json,JOINED.json}
  evidence/strong/{train}_NLCE_{arm}.json   (each file carries predictions for both corpora)

Outputs
  results/transfer_capture.csv
  results/generator_slices.csv
"""
import csv
import json
from pathlib import Path

import numpy as np

from analysis import (BUDGETS, EVID, METRICS, OUT, auc, capture_curve,
                      family_bootstrap, load_json, logloss)

TARGETS = ("xlsum", "wikilingua")
TRAINS = ("xlsum", "wikilingua")


def main():
    labels = load_json(EVID / "remote" / "LABELS_SEALED.json")
    joined = {r["candidate_id"]: r for r in load_json(EVID / "remote" / "JOINED.json")}
    preds = load_json(EVID / "remote" / "predictions.json")

    def y_of(cid):
        votes = labels.get(cid)
        if not votes:
            return None
        vals = {str(v).strip().casefold() for v in votes}
        if vals == {"yes"}:
            return 1
        if vals == {"no"}:
            return 0
        return None

    # ---- transfer matrix
    rows = []
    for train in TRAINS:
        arms = {}
        for arm in ("baseline",) + METRICS:
            d = load_json(EVID / "strong" / f"{train}_NLCE_{arm}.json")
            arms[arm] = dict(zip(d["candidate_ids"], d["probabilities"]))
        for target in TARGETS:
            idx = [cid for cid, r in joined.items()
                   if r["corpus"] == target and r["split"] == "test" and y_of(cid) is not None]
            y = np.array([y_of(c) for c in idx], float)
            fam = np.array([joined[c]["source_family_id"] for c in idx])
            p0 = np.array([arms["baseline"][c] for c in idx], float)
            for m in METRICS:
                p1 = np.array([arms[m][c] for c in idx], float)
                capb, capa = capture_curve(y, p0), capture_curve(y, p1)
                boot = family_bootstrap(y, p0, p1, fam)
                unsupported = float((1 - y).sum())
                n = len(y)
                for b in BUDGETS:
                    k = min(n, max(1, int(round(b * n))))
                    rows.append(dict(
                        train=train, target=target, regime=("within" if train == target else "transfer"),
                        arm=m, budget=b,
                        logloss_base=logloss(y, p0), logloss_aug=logloss(y, p1),
                        gain=logloss(y, p0) - logloss(y, p1),
                        gain_lo=boot["logloss_gain"]["lo"], gain_hi=boot["logloss_gain"]["hi"],
                        auc_base=auc(y, p0), auc_aug=auc(y, p1),
                        capture_baseline=capb[b], capture_augmented=capa[b],
                        delta=capa[b] - capb[b], delta_lo=boot[b]["lo"], delta_hi=boot[b]["hi"],
                        precision_baseline=capb[b] * unsupported / k,
                        precision_augmented=capa[b] * unsupported / k,
                    ))
    keys = list(rows[0])
    with open(OUT / "transfer_capture.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})

    # ---- generator slices (within-corpus, strong and numeric baselines)
    gen_rows = []
    by_corpus = {c: [r for r in preds if r["corpus"] == c] for c in TARGETS}
    strong = {}
    for c in TARGETS:
        for arm in ("baseline",) + METRICS:
            d = load_json(EVID / "strong" / f"{c}_NLCE_{arm}.json")
            strong[(c, arm)] = dict(zip(d["candidate_ids"], d["probabilities"]))
    for c in TARGETS:
        recs = []
        for r in by_corpus[c]:
            y = y_of(r["candidate_id"])
            if y is None:
                continue
            if not all(r["metrics"][m]["status"] == "PASS" for m in METRICS):
                continue
            recs.append(dict(cid=r["candidate_id"], y=y,
                             gen=joined[r["candidate_id"]]["generator_id"],
                             fam=joined[r["candidate_id"]]["source_family_id"],
                             p_num=r["metrics"]["minicheck"]["p_counter"],
                             p_num_aug={m: r["metrics"][m]["p_augmented"] for m in METRICS},
                             p_nlce=strong[(c, "baseline")].get(r["candidate_id"]),
                             p_nlce_aug={m: strong[(c, m)].get(r["candidate_id"]) for m in METRICS}))
        for base_name in ("numeric", "modernbert"):
            for m in METRICS:
                for gen in sorted({r["gen"] for r in recs}):
                    sub = [r for r in recs if r["gen"] == gen]
                    y = np.array([r["y"] for r in sub], float)
                    fam = np.array([r["fam"] for r in sub])
                    if base_name == "numeric":
                        p0 = np.array([r["p_num"] for r in sub], float)
                        p1 = np.array([r["p_num_aug"][m] for r in sub], float)
                    else:
                        p0 = np.array([r["p_nlce"] for r in sub], float)
                        p1 = np.array([r["p_nlce_aug"][m] for r in sub], float)
                    if not np.isfinite(p0).all() or not np.isfinite(p1).all():
                        continue
                    boot = family_bootstrap(y, p0, p1, fam, n=400)
                    capb, capa = capture_curve(y, p0), capture_curve(y, p1)
                    gen_rows.append(dict(
                        corpus=c, baseline=base_name, arm=m, generator=gen, n=len(sub),
                        auc_base=auc(y, p0), auc_aug=auc(y, p1),
                        capture_baseline_20=capb[0.20], capture_augmented_20=capa[0.20],
                        delta_capture_20=capa[0.20] - capb[0.20],
                        delta_capture_20_lo=boot[0.20]["lo"], delta_capture_20_hi=boot[0.20]["hi"],
                    ))
    keys = list(gen_rows[0])
    with open(OUT / "generator_slices.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in gen_rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})

    print("transfer rows", len(rows), "generator rows", len(gen_rows))
    for r in rows:
        if r["regime"] == "transfer" and abs(r["budget"] - 0.2) < 1e-9:
            print(f'{r["train"]:10s}->{r["target"]:10s} {r["arm"]:10s} '
                  f'LL {r["logloss_base"]:.3f}->{r["logloss_aug"]:.3f} '
                  f'prec {100*r["precision_baseline"]:.0f}->{100*r["precision_augmented"]:.0f} '
                  f'cap {100*r["delta"]:+.1f} [{100*r["delta_lo"]:+.1f},{100*r["delta_hi"]:+.1f}]')


if __name__ == "__main__":
    main()
