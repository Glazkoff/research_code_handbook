#!/usr/bin/env python3
"""A19 decision-capture, log-loss decomposition and permutation placebo on TEST.

Inputs
  evidence/remote/predictions.json    locked numeric-baseline predictions (sha matches PREDICTION_LOCK)
  evidence/remote/LABELS_SEALED.json  SEAHORSE attribution votes (test labels opened at evaluation)
  evidence/remote/JOINED.json         candidate -> corpus / source_family_id
  evidence/strong/{corpus}_NLCE_*.json  modernbert-stack per-candidate probabilities (strong controls)

Outputs (results/)
  validation.json, decision_capture.csv, decomposition.csv, placebo.csv
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
EVID = ROOT / "evidence"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

BUDGETS = (0.05, 0.10, 0.20, 0.30, 0.40)
METRICS = ("minicheck", "alignscore", "factcg")
NBINS = 10
BOOT = 1000
PERM = 500
SEED = 20261210


def load_json(p):
    with open(p) as f:
        return json.load(f)


def parse_label(votes):
    vals = set()
    for v in votes:
        s = str(v).strip().casefold()
        if s == "yes":
            vals.add(1)
        elif s == "no":
            vals.add(0)
        elif s in ("", "nan", "none", "n/a", "unsure"):
            pass
        else:
            raise ValueError(f"unknown attribution response {v!r}")
    return next(iter(vals)) if len(vals) == 1 else None


def logloss(y, p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    y = np.asarray(y, float)
    return float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p))))


def brier(y, p):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def capture_curve(y, p, budgets=BUDGETS):
    """Review the lowest predicted-support candidates first; return share of unsupported found."""
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    unsupported = 1.0 - y
    total = unsupported.sum()
    if total == 0:
        return {b: float("nan") for b in budgets}
    cum = np.cumsum(unsupported[order])
    n = len(y)
    return {b: float(cum[min(n, max(1, int(round(b * n)))) - 1] / total) for b in budgets}


def auc(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), float)
    ps = p[order]
    i = 0
    while i < len(ps):
        j = i
        while j + 1 < len(ps) and ps[j + 1] == ps[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def binned_decomposition(y, p, nbins=NBINS):
    """Kull-Flach split of binned log loss into calibration + refinement, plus Brier split."""
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    edges = np.quantile(p, np.linspace(0, 1, nbins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    bins = np.digitize(p, edges[1:-1])
    pi = y.mean()
    cal = ref = rel = res = 0.0
    for k in range(nbins):
        m = bins == k
        if not m.any():
            continue
        w = m.sum() / len(y)
        o = y[m].mean()
        pb = p[m].mean()
        if o > 0:
            cal += w * o * np.log(o / pb)
        if o < 1:
            cal += w * (1 - o) * np.log((1 - o) / (1 - pb))
        if 0 < o < 1:
            ref += w * (-o * np.log(o) - (1 - o) * np.log(1 - o))
        rel += w * (pb - o) ** 2
        res += w * (o - pi) ** 2
    ll_actual = logloss(y, p)
    return dict(
        logloss=ll_actual,
        binned_logloss=cal + ref,
        calibration=cal,
        refinement=ref,
        within_bin_residual=ll_actual - (cal + ref),
        brier=brier(y, p),
        reliability=rel,
        resolution=res,
        uncertainty=float(pi * (1 - pi)),
        brier_recomposed=rel - res + pi * (1 - pi),
        base_rate=float(pi),
    )


def family_bootstrap(y, p_base, p_aug, fam, budgets=BUDGETS, n=BOOT, seed=SEED):
    """Paired family-clustered bootstrap of capture difference (aug - base) and log-loss gain."""
    y = np.asarray(y, float)
    fam = np.asarray(fam)
    p_base = np.asarray(p_base, float)
    p_aug = np.asarray(p_aug, float)
    uniq, inv = np.unique(fam, return_inverse=True)
    idx_by_family = [np.where(inv == i)[0] for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    cap_delta = {b: [] for b in budgets}
    ll_gain = []
    for _ in range(n):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([idx_by_family[i] for i in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        cb = capture_curve(y[idx], p_base[idx], budgets)
        ca = capture_curve(y[idx], p_aug[idx], budgets)
        for b in budgets:
            cap_delta[b].append(ca[b] - cb[b])
        ll_gain.append(logloss(y[idx], p_base[idx]) - logloss(y[idx], p_aug[idx]))
    out = {}
    for b in budgets:
        arr = np.array(cap_delta[b])
        out[b] = dict(mean=float(arr.mean()), lo=float(np.quantile(arr, 0.025)),
                      hi=float(np.quantile(arr, 0.975)), n=len(arr))
    arr = np.array(ll_gain)
    out["logloss_gain"] = dict(mean=float(arr.mean()), lo=float(np.quantile(arr, 0.025)),
                               hi=float(np.quantile(arr, 0.975)), n=len(arr))
    return out


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def _platt(x, y):
    """In-sample Platt scaling (Newton). Returns (a, b) for sigmoid(a*x+b)."""
    a, b = 1.0, 0.0
    for _ in range(60):
        z = a * x + b
        p = _sigmoid(z)
        w = p * (1 - p)
        g = np.array([np.sum((p - y) * x), np.sum(p - y)])
        H = np.array([[np.sum(w * x * x), np.sum(w * x)],
                      [np.sum(w * x), np.sum(w)]])
        step = np.linalg.solve(H + 1e-9 * np.eye(2), g)
        a -= step[0]
        b -= step[1]
        if np.max(np.abs(step)) < 1e-9:
            break
    return float(a), float(b)


def permutation_placebo(y, p_base, p_aug, fam, budgets=BUDGETS, n=PERM, seed=SEED):
    """Two permutation nulls: global shuffle and within-source-family shuffle.

    Global shuffle keeps the score marginal but destroys every candidate pairing; its
    log-loss null is not centred at zero because confident permuted scores lose calibration.
    The additional recalibrated null applies in-sample Platt scaling to the permuted score,
    i.e. the best monotone forecast with no per-candidate information.
    """
    y = np.asarray(y, float)
    p_base = np.asarray(p_base, float)
    p_aug = np.asarray(p_aug, float)
    fam = np.asarray(fam)
    rng = np.random.default_rng(seed)
    obs_ll = logloss(y, p_base) - logloss(y, p_aug)
    cap_base = capture_curve(y, p_base, budgets)
    obs_cap = capture_curve(y, p_aug, budgets)
    uniq, inv = np.unique(fam, return_inverse=True)
    fam_idx = [np.where(inv == i)[0] for i in range(len(uniq))]
    multi = [idx for idx in fam_idx if len(idx) > 1]

    res = dict(observed_logloss_gain=obs_ll,
               global_nulls={}, within_family_nulls={}, recalibrated_null={})
    for kind in ("global", "within_family"):
        res[f"{kind}_nulls"]["logloss"] = []
        for b in budgets:
            res[f"{kind}_nulls"][f"cap_{int(b*100)}"] = []
    for _ in range(n):
        pp_global = rng.permutation(p_aug)
        pp_family = p_aug.copy()
        for idx in multi:
            pp_family[idx] = p_aug[rng.permutation(idx)]
        for kind, pp in (("global", pp_global), ("within_family", pp_family)):
            res[f"{kind}_nulls"]["logloss"].append(logloss(y, p_base) - logloss(y, pp))
            c = capture_curve(y, pp, budgets)
            for b in budgets:
                res[f"{kind}_nulls"][f"cap_{int(b*100)}"].append(c[b] - cap_base[b])
        xg = _logit(pp_global)
        a, b = _platt(xg, y)
        p_cal = _sigmoid(a * xg + b)
        res["recalibrated_null"].setdefault("logloss", []).append(logloss(y, p_base) - logloss(y, p_cal))
    out = dict(observed_logloss_gain=obs_ll, observed_capture={b: obs_cap[b] - cap_base[b] for b in budgets})
    for kind in ("global", "within_family"):
        arr = np.array(res[f"{kind}_nulls"]["logloss"])
        out[f"{kind}_null_logloss"] = dict(lo=float(np.quantile(arr, 0.025)),
                                           hi=float(np.quantile(arr, 0.975)),
                                           mean=float(arr.mean()))
        out[f"{kind}_null_capture"] = {}
        for b in budgets:
            a2 = np.array(res[f"{kind}_nulls"][f"cap_{int(b*100)}"])
            out[f"{kind}_null_capture"][b] = dict(lo=float(np.quantile(a2, 0.025)),
                                                  hi=float(np.quantile(a2, 0.975)),
                                                  mean=float(a2.mean()))
    arr = np.array(res["recalibrated_null"]["logloss"])
    out["recalibrated_null_logloss"] = dict(lo=float(np.quantile(arr, 0.025)),
                                            hi=float(np.quantile(arr, 0.975)),
                                            mean=float(arr.mean()))
    return out


def main():
    preds = load_json(EVID / "remote" / "predictions.json")
    labels = load_json(EVID / "remote" / "LABELS_SEALED.json")
    joined = {r["candidate_id"]: r for r in load_json(EVID / "remote" / "JOINED.json")}
    lock = load_json(EVID / "remote" / "PREDICTION_LOCK.json")
    strong = {}
    for corpus in ("xlsum", "wikilingua"):
        for arm in ("baseline",) + METRICS:
            d = load_json(EVID / "strong" / f"{corpus}_NLCE_{arm}.json")
            strong[(corpus, arm)] = dict(zip(d["candidate_ids"], d["probabilities"]))

    rows = {c: [] for c in ("xlsum", "wikilingua")}
    counts = {c: dict(total=0, label_missing=0, label_conflict=0,
                      score_incomplete=0, eligible=0) for c in rows}
    for r in preds:
        c = r["corpus"]
        counts[c]["total"] += 1
        votes = labels.get(r["candidate_id"])
        if votes is None:
            counts[c]["label_missing"] += 1
            continue
        y = parse_label(votes)
        if y is None:
            known = {str(v).strip().casefold() for v in votes} - {"", "nan", "none", "n/a", "unsure"}
            counts[c]["label_conflict" if len(known) > 1 else "label_missing"] += 1
            continue
        if not all(r["metrics"][m]["status"] == "PASS" for m in METRICS):
            counts[c]["score_incomplete"] += 1
            continue
        rows[c].append(dict(
            cid=r["candidate_id"], y=int(y), fam=joined[r["candidate_id"]]["source_family_id"],
            p_num={m: r["metrics"][m]["p_counter"] for m in METRICS},
            p_num_aug={m: r["metrics"][m]["p_augmented"] for m in METRICS},
            p_nlce_base=strong[(c, "baseline")].get(r["candidate_id"]),
            p_nlce_aug={m: strong[(c, m)].get(r["candidate_id"]) for m in METRICS},
        ))
        counts[c]["eligible"] += 1

    validation = dict(lock=lock, source_counts=counts, corpora={}, deltas={})
    for c, recs in rows.items():
        y = np.array([r["y"] for r in recs], float)
        fam = np.array([r["fam"] for r in recs])
        p_num = np.array([r["p_num"]["minicheck"] for r in recs], float)
        p_nlce = np.array([r["p_nlce_base"] if r["p_nlce_base"] is not None else np.nan for r in recs], float)
        ok = np.isfinite(p_nlce)
        validation["corpora"][c] = dict(
            n=len(recs), families=int(len(np.unique(fam))), base_rate=float((1 - y).mean()),
            nlce_present=int(ok.sum()),
            logloss_numeric=logloss(y, p_num), auc_numeric=auc(y, p_num),
            logloss_nlce=logloss(y[ok], p_nlce[ok]), auc_nlce=auc(y[ok], p_nlce[ok]),
        )

    cap_rows, dec_rows, placebo_rows = [], [], []
    for c, recs in rows.items():
        y = np.array([r["y"] for r in recs], float)
        fam = np.array([r["fam"] for r in recs])
        for base_name in ("numeric", "modernbert"):
            if base_name == "numeric":
                p0 = np.array([r["p_num"]["minicheck"] for r in recs], float)
            else:
                p0 = np.array([r["p_nlce_base"] if r["p_nlce_base"] is not None else np.nan
                               for r in recs], float)
            cap0 = capture_curve(y, p0)
            d0 = binned_decomposition(y, p0)
            dec_rows.append(dict(corpus=c, baseline=base_name, arm="baseline",
                                 logloss=logloss(y, p0), brier=brier(y, p0), auc=auc(y, p0),
                                 **{f"capture_{int(b*100)}": cap0[b] for b in BUDGETS},
                                 **{f"decomp_{k}": v for k, v in d0.items()}))
            for m in METRICS:
                if base_name == "numeric":
                    p1 = np.array([r["p_num_aug"][m] for r in recs], float)
                else:
                    p1 = np.array([r["p_nlce_aug"][m] if r["p_nlce_aug"][m] is not None else np.nan
                                   for r in recs], float)
                ok = np.isfinite(p0) & np.isfinite(p1)
                yy, ff, pb, pa = y[ok], fam[ok], p0[ok], p1[ok]
                capb, capa = capture_curve(yy, pb), capture_curve(yy, pa)
                boot = family_bootstrap(yy, pb, pa, ff)
                d = binned_decomposition(yy, pa)
                dec_rows.append(dict(corpus=c, baseline=base_name, arm=m,
                                     logloss=logloss(yy, pa), brier=brier(yy, pa), auc=auc(yy, pa),
                                     logloss_gain=logloss(yy, pb) - logloss(yy, pa),
                                     gain_lo=boot["logloss_gain"]["lo"],
                                     gain_hi=boot["logloss_gain"]["hi"],
                                     d_calibration=d["calibration"] - d0["calibration"],
                                     d_refinement=d["refinement"] - d0["refinement"],
                                     d_reliability=d["reliability"] - d0["reliability"],
                                     d_resolution=d["resolution"] - d0["resolution"],
                                     **{f"capture_{int(b*100)}": capa[b] for b in BUDGETS},
                                     **{f"decomp_{k}": v for k, v in d.items()}))
                unsupported = float((1 - yy).sum())
                n_sub = len(yy)
                for b in BUDGETS:
                    k = min(n_sub, max(1, int(round(b * n_sub))))
                    prec_b = capb[b] * unsupported / k
                    prec_a = capa[b] * unsupported / k
                    cap_rows.append(dict(corpus=c, baseline=base_name, arm=m, budget=b,
                                         capture_baseline=capb[b], capture_augmented=capa[b],
                                         delta=capa[b] - capb[b],
                                         delta_lo=boot[b]["lo"], delta_hi=boot[b]["hi"],
                                         precision_baseline=prec_b, precision_augmented=prec_a,
                                         delta_precision=prec_a - prec_b))
                key = "numeric" if base_name == "numeric" else "nlce"
                validation["deltas"].setdefault(c, {}).setdefault(m, {})[key] = dict(
                    gain=float(logloss(yy, pb) - logloss(yy, pa)),
                    lo=boot["logloss_gain"]["lo"], hi=boot["logloss_gain"]["hi"],
                    base=float(logloss(yy, pb)), aug=float(logloss(yy, pa)))
                pl = permutation_placebo(yy, pb, pa, ff)
                row = dict(
                    corpus=c, arm=(m if base_name == "numeric" else f"nlce_{m}"),
                    observed_ll_gain=pl["observed_logloss_gain"],
                    global_null_ll_lo=pl["global_null_logloss"]["lo"],
                    global_null_ll_hi=pl["global_null_logloss"]["hi"],
                    family_null_ll_lo=pl["within_family_null_logloss"]["lo"],
                    family_null_ll_hi=pl["within_family_null_logloss"]["hi"],
                    recal_null_ll_lo=pl["recalibrated_null_logloss"]["lo"],
                    recal_null_ll_hi=pl["recalibrated_null_logloss"]["hi"])
                for b in BUDGETS:
                    t = int(b * 100)
                    row[f"obs_cap_{t}"] = pl["observed_capture"][b]
                    row[f"global_null_cap_lo_{t}"] = pl["global_null_capture"][b]["lo"]
                    row[f"global_null_cap_hi_{t}"] = pl["global_null_capture"][b]["hi"]
                    row[f"family_null_cap_lo_{t}"] = pl["within_family_null_capture"][b]["lo"]
                    row[f"family_null_cap_hi_{t}"] = pl["within_family_null_capture"][b]["hi"]
                placebo_rows.append(row)

    def write_csv(rs, path):
        keys = []
        for r in rs:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rs:
                w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})

    write_csv(cap_rows, OUT / "decision_capture.csv")
    write_csv(dec_rows, OUT / "decomposition.csv")
    write_csv(placebo_rows, OUT / "placebo.csv")
    with open(OUT / "validation.json", "w") as f:
        json.dump(validation, f, indent=2, ensure_ascii=False)

    print(json.dumps({c: d for c, d in validation["corpora"].items()}, indent=1))
    for base in ("numeric", "modernbert"):
        print(f"\ncapture deltas (aug - base), {base} baseline:")
        for r in cap_rows:
            if r["baseline"] == base:
                print(f'{r["corpus"]:10s} {r["arm"]:10s} {int(r["budget"]*100):2d}% '
                      f'base={r["capture_baseline"]:.3f} aug={r["capture_augmented"]:.3f} '
                      f'd={r["delta"]*100:+.1f}pp [{r["delta_lo"]*100:+.1f},{r["delta_hi"]*100:+.1f}]')


if __name__ == "__main__":
    main()
