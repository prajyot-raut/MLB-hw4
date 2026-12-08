"""Local, leak-free proxy for the handout's three tests, using 2025 data only.

Keep this file OUT of the submission repo (it is for your own checking). It only
imports helpers and constants from make_vectors.py; make_vectors.py is unchanged.

    python eval_auc.py            # score the settings currently in make_vectors.py
    python eval_auc.py --sweep    # compare several CF_DIM / COLD_CF_WEIGHT settings

For each fold the vectors are REBUILT from holdings of earlier quarters only
(build_vectors below mirrors make_vectors.main, but takes a holdings subset):
  fold A: train Q1+Q2 2025, evaluate at 2025-09-30
  fold B: train Q1+Q2+Q3,   evaluate at 2025-12-31
The final stocks.csv / managers.csv are NOT used (they saw all of 2025).

Test 1: IPOs listed after the last training quarter-end and on/before the eval
        quarter-end, held by >= 3 filers; mean AUC over listings.
Test 2: same listings; investors that held exactly one of them; share of
        crossed-vs-matched comparisons the matched pair wins.
Test 3: investors rank stocks trading at the training quarter-end that they did
        not hold; outcome = held at the eval quarter-end; stocks with < 3 new
        holders dropped; 4 popularity groups; AUC per group, then averaged.
Differences from the official tests: 2025 instead of 2026, no corporate-action
filter, only two folds. Compare settings; don't over-read the third decimal.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity

import make_vectors as mv

ROOT = mv.ROOT
QUARTERS = ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]
FOLDS = [(QUARTERS[:2], QUARTERS[2]), (QUARTERS[:3], QUARTERS[3])]


def build_vectors(companies, managers, holdings, embeddings):
    """Same construction as make_vectors.main, using only the given holdings."""
    K, CF_DIM, SEM_DIM = mv.K, mv.CF_DIM, mv.SEM_DIM
    manager_ids = managers.manager_id.tolist()
    stock_ids = companies.stock_id.tolist()
    manager_index = {v: i for i, v in enumerate(manager_ids)}
    stock_index = {v: i for i, v in enumerate(stock_ids)}

    counts = np.zeros((len(manager_ids), len(stock_ids)))
    rows = holdings.manager_id.map(manager_index).to_numpy()
    cols = holdings.stock_id.map(stock_index).to_numpy()
    np.add.at(counts, (rows, cols), 1.0)

    df = (counts > 0).sum(axis=0)
    idf = np.log(1.0 + (len(manager_ids) - df + 0.5) / (df + 0.5))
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
    profile = (counts @ embeddings) / np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    manager_sem = (profile - sem_mean) @ comps.T

    observed = counts.sum(axis=0) > 0
    texts = (companies.ticker.astype(str) + " " + companies.company_name.astype(str)).tolist()
    tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=1,
                            lowercase=True, sublinear_tf=True)
    tfidf.fit([t for t, h in zip(texts, historical) if h])
    feats = tfidf.transform(texts)
    hist_ids = np.flatnonzero(historical)
    sims_all = cosine_similarity(feats, feats[historical])
    cand = np.intersect1d(np.flatnonzero(observed), hist_ids)
    prior = stock_cf[observed].mean(axis=0)
    for j in np.flatnonzero(~observed):
        sims = sims_all[j, np.searchsorted(hist_ids, cand)]
        nearest = int(np.argmax(sims))
        stock_cf[j] = prior if sims[nearest] <= 1e-12 else stock_cf[cand[nearest]]
    stock_cf = mv.unit_rows(stock_cf)
    stock_cf[~observed] *= mv.COLD_CF_WEIGHT

    return (np.concatenate([stock_cf, mv.unit_rows(stock_sem)], axis=1),
            np.concatenate([manager_cf, mv.unit_rows(manager_sem)], axis=1))


def load():
    companies = pd.read_csv(ROOT / "data/companies.csv", dtype={"stock_id": str}).fillna("")
    managers = pd.read_csv(ROOT / "data/manager_info.csv", dtype={"manager_id": str})
    holdings = pd.read_csv(ROOT / "data/holdings.csv", dtype={"manager_id": str, "stock_id": str})
    filings = pd.read_csv(ROOT / "data/filings.csv", dtype=str)
    return companies, managers, holdings, filings, mv.load_embeddings(companies)


def evaluate(data):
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

    t1_all, fold_t2, fold_t3 = [], [], []
    for train_q, eval_q in FOLDS:
        last_train = train_q[-1]
        sub = holdings[holdings.quarter_end.isin(train_q)]
        stock_vec, manager_vec = build_vectors(companies, managers, sub, embeddings)
        S = mv.unit_rows(manager_vec) @ mv.unit_rows(stock_vec).T
        Y, ok = held(eval_q), filers(eval_q)

        # ---------- Tests 1 and 2: new listings ----------
        new = ((companies.status == "ipo_2025H2") & (companies.listing_date > last_train)
               & (companies.listing_date <= eval_q)).to_numpy()
        listings = [j for j in np.flatnonzero(new)
                    if Y[ok, j].sum() >= 3 and (~Y[ok, j]).sum() > 0]
        for j in listings:
            t1_all.append(roc_auc_score(Y[ok, j], S[ok, j]))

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
            aucs = []
            for g in range(4):
                idx = cands[groups == g]
                idx = idx[~prev[m, idx]]
                if len(idx) < 3:
                    continue
                y = Y[m, idx]
                if y.sum() == 0 or y.sum() == len(y):
                    continue
                aucs.append(roc_auc_score(y, S[m, idx]))
            if aucs:
                per_investor.append(np.mean(aucs))
        fold_t3.append(np.mean(per_investor))

    return {"T1": float(np.mean(t1_all)), "n_listings": len(t1_all),
            "T2": float(np.nanmean(fold_t2)), "T3": float(np.mean(fold_t3)),
            "T3_folds": [round(x, 3) for x in fold_t3]}


def show(label, r):
    avg = (r["T1"] + r["T2"] + r["T3"]) / 3
    print(f"{label:34s} T1={r['T1']:.3f} (n={r['n_listings']})  T2={r['T2']:.3f}  "
          f"T3={r['T3']:.3f} {r['T3_folds']}  mean={avg:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", action="store_true", help="compare several settings")
    args = parser.parse_args()
    data = load()
    if not args.sweep:
        show(f"current (CF_DIM={mv.CF_DIM}, cold={mv.COLD_CF_WEIGHT})", evaluate(data))
        return
    for cf_dim in (2, 3, 4, 6):
        for cold in (1.0, 0.5, 0.15, 0.0):
            mv.CF_DIM, mv.SEM_DIM, mv.COLD_CF_WEIGHT = cf_dim, mv.K - cf_dim, cold
            show(f"CF_DIM={cf_dim} cold={cold}", evaluate(data))


if __name__ == "__main__":
    main()
