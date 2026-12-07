"""Build 16-dimensional shared stock/manager vectors from the supplied files.

Run from this directory: python make_vectors.py
Only the supplied data files are read; output is stocks.csv and managers.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parent
K = 16


def main():
    companies = pd.read_csv(ROOT / "data/companies.csv", dtype={"stock_id": str})
    managers = pd.read_csv(ROOT / "data/manager_info.csv", dtype={"manager_id": str})
    holdings = pd.read_csv(ROOT / "data/holdings.csv", dtype={"manager_id": str, "stock_id": str})

    manager_ids = managers.manager_id.tolist()
    stock_ids = companies.stock_id.tolist()
    mi = {x: i for i, x in enumerate(manager_ids)}
    si = {x: i for i, x in enumerate(stock_ids)}

    # Each reported position is one positive interaction. Quarter weights favor
    # the latest publicly available observation at the assignment cutoff.
    quarter_weight = {
        "2025-03-31": 0.55,
        "2025-06-30": 0.70,
        "2025-09-30": 0.85,
        "2025-12-31": 1.00,
    }
    matrix = np.zeros((len(manager_ids), len(stock_ids)), dtype=np.float64)
    for row in holdings.itertuples(index=False):
        matrix[mi[row.manager_id], si[row.stock_id]] += quarter_weight[row.quarter_end]

    # Center each stock column around its manager mean. This reduces the
    # dominance of universally popular holdings before rank-16 SVD.
    prevalence = matrix.mean(axis=0)
    centered = matrix - prevalence[None, :]
    U, singular, Vt = np.linalg.svd(centered, full_matrices=False)
    n = min(K, len(singular))
    root_s = np.sqrt(np.maximum(singular[:n], 1e-12))
    manager_vec = U[:, :n] * root_s[None, :]
    stock_vec = Vt[:n, :].T * root_s[None, :]
    if n < K:
        manager_vec = np.pad(manager_vec, ((0, 0), (0, K - n)))
        stock_vec = np.pad(stock_vec, ((0, 0), (0, K - n)))

    # A stock with no holdings has no factor estimate. Infer a cold-start
    # vector from nearest company names/tickers among stocks with observations.
    observed = matrix.sum(axis=0) > 0
    texts = (companies["ticker"].fillna("") + " " + companies["company_name"].fillna("")).tolist()
    tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=1,
                            lowercase=True, sublinear_tf=True)
    text_features = tfidf.fit_transform(texts)
    text_sim = cosine_similarity(text_features)
    for j in np.flatnonzero(~observed):
        candidates = np.flatnonzero(observed)
        sims = text_sim[j, candidates]
        top = np.argsort(sims)[-8:]
        weights = np.maximum(sims[top], 0.0) ** 2
        if weights.sum() <= 1e-12:
            # Deterministic global prior for names with no lexical overlap.
            weights = np.ones(len(top), dtype=np.float64)
        weights /= weights.sum()
        stock_vec[j] = weights @ stock_vec[candidates[top]]

    # Avoid undefined cosine for any degenerate row while preserving direction
    # of nonzero estimates. This is only a numerical safeguard.
    for arr in (manager_vec, stock_vec):
        norms = np.linalg.norm(arr, axis=1)
        zero = norms < 1e-12
        arr[zero, 0] = 1.0

    def write(path, id_col, ids, values):
        out = pd.DataFrame(values, columns=[f"d{i}" for i in range(1, K + 1)])
        out.insert(0, id_col, ids)
        out.to_csv(ROOT / path, index=False, float_format="%.12g")

    write("stocks.csv", "stock_id", stock_ids, stock_vec)
    write("managers.csv", "manager_id", manager_ids, manager_vec)


if __name__ == "__main__":
    main()
