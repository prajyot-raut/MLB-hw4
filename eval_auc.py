"""Local, leak-free proxy for the handout's three tests, using 2025 data only.

Keep this file OUT of the submission repo. It reuses the helpers and defaults
from make_vectors.py (which is not modified by it).

    python eval_auc.py                                   # current make_vectors.py settings
    python eval_auc.py --sweep                           # staged comparison of new ideas
    python eval_auc.py --set cold_method=knn cold_w=0.6  # try a specific combination

Settings you can --set (names mirror the constants in make_vectors.py):
    cf_dim, cold_w, cold_method (ngram|knn|ridge), knn_k, knn_tau, ridge_alpha,
    cf_block, profile (count|logvalue|sqrtshare|recency), cf_weighting (count|recency)

For each fold the vectors are REBUILT from holdings of earlier quarters only:
  fold A: train Q1+Q2 2025, evaluate at 2025-09-30
  fold B: train Q1+Q2+Q3,   evaluate at 2025-12-31
Test 1 / Test 2 / Test 3 follow the handout, with the 2025 stand-ins described
in the earlier message (no corporate-action filter, only two folds). Differences
of ~0.01 are within noise; prefer changes that help on both folds.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import make_vectors as mv

ROOT = mv.ROOT
QUARTERS = ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]
FOLDS = [(QUARTERS[:2], QUARTERS[2]), (QUARTERS[:3], QUARTERS[3])]


def defaults():
    return {"cf_dim": mv.CF_DIM, "cold_w": mv.COLD_CF_WEIGHT, "cold_method": mv.COLD_METHOD,
            "knn_k": mv.KNN_K, "knn_tau": mv.KNN_TAU, "cf_block": mv.CF_BLOCK_WEIGHT,
            "profile": mv.PROFILE_WEIGHT, "ridge_alpha": mv.RIDGE_ALPHA,
            "cf_weighting": mv.CF_WEIGHTING}


def build_vectors(companies, managers, holdings, embeddings, P):
    """Same construction as make_vectors.main, using only the given holdings."""
    mv.CF_DIM, mv.SEM_DIM = int(P["cf_dim"]), mv.K - int(P["cf_dim"])  # read by mv.stable_svd
    CF_DIM, SEM_DIM = mv.CF_DIM, mv.SEM_DIM
    manager_index = {v: i for i, v in enumerate(managers.manager_id)}
    stock_index = {v: i for i, v in enumerate(companies.stock_id)}

    counts = mv.profile_matrix(holdings, manager_index, stock_index, P["cf_weighting"])
    df = (counts > 0).sum(axis=0)
    idf = np.log(1.0 + (len(manager_index) - df + 0.5) / (df + 0.5))
    lengths = counts.sum(axis=1)
    avg_len = max(float(lengths.mean()), 1e-12)
    denom = np.maximum(counts + 1.2 * lengths[:, None] / avg_len, 1e-12)  # no 0/0 for empty managers
    matrix = (2.2 * counts / denom) * idf[None, :]
    centered = matrix - 0.25 * matrix.mean(axis=0, keepdims=True)
    u, singular, vt = mv.stable_svd(centered)
    roots = np.sqrt(np.maximum(singular[:CF_DIM], 1e-12))
    manager_cf = mv.unit_rows(u[:, :CF_DIM] * roots[None, :])
    stock_cf = mv.unit_rows(vt[:CF_DIM].T * roots[None, :])

    historical = companies.status.ne("ipo_2026").to_numpy()
    ref = embeddings[historical]
    sem_mean = ref.mean(axis=0)
    _, _, svt = np.linalg.svd(ref - sem_mean, full_matrices=False)
    comps = svt[:SEM_DIM].copy()
    for j in range(SEM_DIM):
        if comps[j, int(np.argmax(np.abs(comps[j])))] < 0:
            comps[j] *= -1.0
    stock_sem = (embeddings - sem_mean) @ comps.T
    weights = mv.profile_matrix(holdings, manager_index, stock_index, P["profile"])
    profile = (weights @ embeddings) / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    manager_sem = (profile - sem_mean) @ comps.T

    observed = counts.sum(axis=0) > 0
    stock_cf = mv.fill_cold_cf(stock_cf, observed, historical, companies, embeddings,
                               P["cold_method"], P["knn_k"], P["knn_tau"], P["ridge_alpha"])
    stock_cf = mv.unit_rows(stock_cf)
    stock_cf[~observed] *= P["cold_w"]
    manager_cf = manager_cf * P["cf_block"]
    stock_cf = stock_cf * P["cf_block"]
    return (np.concatenate([stock_cf, mv.unit_rows(stock_sem)], axis=1),
            np.concatenate([manager_cf, mv.unit_rows(manager_sem)], axis=1))


def load():
    companies = pd.read_csv(ROOT / "data/companies.csv", dtype={"stock_id": str}).fillna("")
    managers = pd.read_csv(ROOT / "data/manager_info.csv", dtype={"manager_id": str})
    holdings = pd.read_csv(ROOT / "data/holdings.csv", dtype={"manager_id": str, "stock_id": str})
    filings = pd.read_csv(ROOT / "data/filings.csv", dtype=str)
    return companies, managers, holdings, filings, mv.load_embeddings(companies)


def evaluate(data, P):
    companies, managers, holdings, filings, embeddings = data
    mi = {m: i for i, m in enumerate(managers.manager_id)}
    si = {s: i for i, s in enumerate(companies.stock_id)}
    n_m, n_s = len(mi), len(si)

    def held(quarter):
        sub = holdings[holdings.quarter_end == quarter]
        out = np.zeros((n_m, n_s), dtype=bool)
        out[sub.manager_id.map(mi).to_numpy(), sub.stock_id.map(si).to_numpy()] = True
        return out

    def filers(quarter):
        ids = set(filings.loc[filings.quarter_end == quarter, "manager_id"])
        return np.array([m in ids for m in managers.manager_id])

    t1_all, fold_t1, fold_t2, fold_t3 = [], [], [], []
    for train_q, eval_q in FOLDS:
        last_train = train_q[-1]
        sub = holdings[holdings.quarter_end.isin(train_q)]
        stock_vec, manager_vec = build_vectors(companies, managers, sub, embeddings, P)
        S = mv.unit_rows(manager_vec) @ mv.unit_rows(stock_vec).T
        Y, ok = held(eval_q), filers(eval_q)

        # ---------- Tests 1 and 2: new listings ----------
        new = ((companies.status == "ipo_2025H2") & (companies.listing_date > last_train)
               & (companies.listing_date <= eval_q)).to_numpy()
        listings = [j for j in np.flatnonzero(new)
                    if Y[ok, j].sum() >= 3 and (~Y[ok, j]).sum() > 0]
        aucs = [roc_auc_score(Y[ok, j], S[ok, j]) for j in listings]
        t1_all += aucs
        fold_t1.append(np.mean(aucs))

        Yo, So = Y[ok][:, listings], S[ok][:, listings]
        exclusive = Yo & (Yo.sum(axis=1, keepdims=True) == 1)
        pair_scores = []
        for a in range(len(listings)):
            for b in range(a + 1, len(listings)):
                ia, jb = np.flatnonzero(exclusive[:, a]), np.flatnonzero(exclusive[:, b])
                if len(ia) == 0 or len(jb) == 0:
                    continue
                diff = (So[ia, a][:, None] + So[jb, b][None, :]
                        - So[ia, b][:, None] - So[jb, a][None, :])
                pair_scores.append(np.mean((diff > 0) + 0.5 * (diff == 0)))
        fold_t2.append(np.mean(pair_scores) if pair_scores else np.nan)

        # ---------- Test 3: new holdings of existing investors ----------
        prev = held(last_train)
        trading = ((companies.status == "established")
                   | ((companies.status == "ipo_2025H2") & (companies.listing_date <= last_train))).to_numpy()
        popularity = prev.sum(axis=0)
        new_holders = ((~prev) & Y)[ok].sum(axis=0)
        cands = np.flatnonzero(trading & (new_holders >= 3))
        groups = pd.qcut(pd.Series(popularity[cands]).rank(method="first"), 4, labels=False).to_numpy()
        per_investor = []
        for m in np.flatnonzero(ok):
            vals = []
            for g in range(4):
                idx = cands[groups == g]
                idx = idx[~prev[m, idx]]
                if len(idx) < 3:
                    continue
                y = Y[m, idx]
                if y.sum() == 0 or y.sum() == len(y):
                    continue
                vals.append(roc_auc_score(y, S[m, idx]))
            if vals:
                per_investor.append(np.mean(vals))
        fold_t3.append(np.mean(per_investor))

    return {"T1": float(np.mean(t1_all)), "n": len(t1_all),
            "T2": float(np.nanmean(fold_t2)), "T3": float(np.mean(fold_t3)),
            "T1_folds": [round(float(x), 3) for x in fold_t1],
            "T3_folds": [round(float(x), 3) for x in fold_t3]}


def show(label, r):
    mean = (r["T1"] + r["T2"] + r["T3"]) / 3
    print(f"{label:46s} T1={r['T1']:.3f} {r['T1_folds']}  T2={r['T2']:.3f}  "
          f"T3={r['T3']:.3f} {r['T3_folds']}  mean={mean:.3f}", flush=True)
    return mean


def parse_value(text):
    try:
        number = float(text)
        return int(number) if number.is_integer() and "." not in text else number
    except ValueError:
        return text


def sweep_plan():
    base = defaults()
    plan = [("current", {})]
    for w in (0.15, 0.3, 0.6, 1.0):
        plan.append((f"knn k=10 tau=0.05 cold_w={w}", {"cold_method": "knn", "knn_k": 10, "knn_tau": 0.05, "cold_w": w}))
    for k, tau in ((5, 0.05), (20, 0.05), (10, 0.1), (10, 0.02)):
        plan.append((f"knn k={k} tau={tau} cold_w=0.6",
                     {"cold_method": "knn", "knn_k": k, "knn_tau": tau, "cold_w": 0.6}))
    for a in (0.5, 0.75, 1.5, 2.0):
        plan.append((f"cf_block={a}", {"cf_block": a}))
    for mode in ("logvalue", "sqrtshare", "recency"):
        plan.append((f"profile={mode}", {"profile": mode}))
    return [(label, {**base, **over}) for label, over in plan]


def sweep2_plan():
    base = defaults()
    plan = [("current", {})]
    for alpha in (0.1, 1.0, 10.0):
        for w in (0.15, 0.3, 0.6, 1.0):
            plan.append((f"ridge alpha={alpha} cold_w={w}",
                         {"cold_method": "ridge", "ridge_alpha": alpha, "cold_w": w}))
    for dim in (6, 8, 12):
        plan.append((f"ridge alpha=1 cold_w=0.6 cf_dim={dim}",
                     {"cold_method": "ridge", "ridge_alpha": 1.0, "cold_w": 0.6, "cf_dim": dim}))
    plan.append(("cf_weighting=recency", {"cf_weighting": "recency"}))
    return [(label, {**base, **over}) for label, over in plan]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", action="store_true", help="staged comparison of new options")
    parser.add_argument("--sweep2", action="store_true", help="ridge cold-start, CF rank, recency")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override settings, e.g. cold_method=knn cold_w=0.6 profile=logvalue")
    args = parser.parse_args()
    data = load()
    if args.sweep or args.sweep2:
        results = []
        for label, P in (sweep_plan() if args.sweep else sweep2_plan()):
            results.append((show(label, evaluate(data, P)), label))
        print("\nbest by mean of the three tests:")
        for mean, label in sorted(results, reverse=True)[:5]:
            print(f"  {mean:.3f}  {label}")
        return
    P = defaults()
    for item in args.set:
        key, value = item.split("=", 1)
        if key not in P:
            raise SystemExit(f"unknown setting {key!r}; choose from {sorted(P)}")
        P[key] = parse_value(value)
    show(", ".join(f"{k}={v}" for k, v in P.items() if k in {s.split('=')[0] for s in args.set}) or "current", evaluate(data, P))


if __name__ == "__main__":
    main()