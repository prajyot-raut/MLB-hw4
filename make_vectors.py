"""Rebuild the assignment's shared 16-D stock and manager vectors.

Run from this folder with: python make_vectors.py
Inputs are the supplied CSV files and external.parquet (built once by
fetch_external.py: EDGAR business text embedded locally with three approved
models at the handout's exact revisions). No network access is needed here.

The settings below default to the configuration that scored best in local
2025 holdouts; eval_auc.py --sweep compares alternatives.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parent
K = 16
CF_DIM = 4              # collaborative (holdings) coordinates
SEM_DIM = K - CF_DIM    # semantic (text) coordinates
# Listings with no holdings history get an estimated collaborative block, which
# is noisy. It is shrunk by this factor so their cosine is driven mostly by the
# semantic block. (Only the 2026 listings are affected; they are not candidates
# in Test 3.)
COLD_CF_WEIGHT = 0.15
# How a listing without holdings gets its collaborative block:
#   "ngram": copy the stock whose ticker + name is the closest character match
#   "knn"  : similarity-weighted average of the collaborative vectors of the
#            KNN_K most text-similar observed stocks (softmax temperature KNN_TAU)
#   "ridge": ridge regression from the text embedding to the collaborative
#            vector, fitted on observed stocks (penalty RIDGE_ALPHA)
COLD_METHOD = "ngram"
KNN_K = 10
KNN_TAU = 0.05
RIDGE_ALPHA = 1.0
# Quarter weights used in the holdings matrix behind the collaborative block:
# "count" (each reported quarter counts 1) or "recency" (quarters weighted 1,2,3,4)
CF_WEIGHTING = "count"
# Multiplies the whole collaborative block (managers and stocks) relative to the
# semantic block; 1.0 = equal weight.
CF_BLOCK_WEIGHT = 1.0
# Weights used when averaging a manager's holdings text embeddings:
#   "count" (quarters held), "logvalue", "sqrtshare", or "recency"
PROFILE_WEIGHT = "count"

MODELS = {
    "bge": ("BAAI/bge-base-en-v1.5", "70e8c52057794ed37381f7da00a03097927500a7"),
    "gte": ("thenlper/gte-base", "7cb59c7765dcf58720e0e63bdbbf8c10cbba8668"),
    "mpn": ("sentence-transformers/all-mpnet-base-v2", "5681fe04da6e48e851d5dd1af673670cdb299753"),
}


def unit_rows(values):
    values = np.asarray(values, dtype=np.float64).copy()
    norms = np.linalg.norm(values, axis=1)
    nonzero = norms > 1e-12
    values[nonzero] /= norms[nonzero, None]
    values[~nonzero, 0] = 1.0
    return values


def stable_svd(matrix):
    """SVD with a stable sign convention for reproducible vector tables."""
    u, singular, vt = np.linalg.svd(matrix, full_matrices=False)
    k = min(CF_DIM, len(singular))
    signs = np.ones(k)
    for j in range(k):
        pivot = int(np.argmax(np.abs(vt[j])))
        if vt[j, pivot] < 0:
            signs[j] = -1.0
    u[:, :k] *= signs[None, :]
    vt[:k] *= signs[:, None]
    return u, singular, vt


def load_embeddings(companies):
    external = pd.read_parquet(ROOT / "external.parquet")
    if external["stock_id"].duplicated().any():
        raise ValueError("external.parquet has duplicate stock ids")
    if set(external["stock_id"]) != set(companies["stock_id"]):
        raise ValueError("external.parquet stock ids do not match companies.csv")
    external = external.set_index("stock_id").loc[companies.stock_id]
    parts = []
    for key, (repo, revision) in MODELS.items():
        if set(external[f"{key}_repo"]) != {repo} or set(external[f"{key}_revision"]) != {revision}:
            raise ValueError(f"external.parquet does not contain approved model {repo} at {revision}")
        cols = [c for c in external.columns if c.startswith(f"{key}_") and c[len(key) + 1:].isdigit()]
        block = external[sorted(cols)].to_numpy(dtype=np.float64)
        if not np.isfinite(block).all():
            raise ValueError(f"non-finite {key} features in external.parquet")
        norms = np.linalg.norm(block, axis=1)
        if (norms < 1e-6).any():
            raise ValueError(f"{key} embeddings in external.parquet contain a zero vector")
        # Re-normalise to unit length (cosine only depends on direction), so every
        # model contributes equally to the averaged embedding below.
        parts.append(block / norms[:, None])
    # Concatenating unit vectors and dividing by sqrt(#models) = average cosine
    # over the models; the result is again unit length.
    return np.hstack(parts) / np.sqrt(len(parts))


def profile_matrix(holdings, manager_index, stock_index, mode):
    """Manager x stock weights used to average a manager's holdings embeddings."""
    out = np.zeros((len(manager_index), len(stock_index)), dtype=np.float64)
    rows = holdings.manager_id.map(manager_index).to_numpy()
    cols = holdings.stock_id.map(stock_index).to_numpy()
    values = holdings.value_usd.to_numpy(dtype=np.float64)
    if mode == "count":
        weights = np.ones(len(holdings))
    elif mode == "logvalue":
        weights = np.log1p(np.maximum(values, 0.0))
    elif mode == "sqrtshare":
        totals = holdings.groupby(["manager_id", "quarter_end"]).value_usd.transform("sum")
        weights = np.sqrt(np.maximum(values, 0.0) / np.maximum(totals.to_numpy(dtype=np.float64), 1.0))
    elif mode == "recency":
        order = {q: i + 1 for i, q in enumerate(sorted(holdings.quarter_end.unique()))}
        weights = holdings.quarter_end.map(order).to_numpy(dtype=np.float64)
    else:
        raise ValueError(f"unknown profile weighting {mode!r}")
    np.add.at(out, (rows, cols), weights)
    return out


def fill_cold_cf(stock_cf, observed, historical, companies, embeddings, method, knn_k, knn_tau,
                 ridge_alpha=1.0):
    """Give stocks with no holdings a collaborative block (rows of unit length)."""
    stock_cf = stock_cf.copy()
    prior = stock_cf[observed].mean(axis=0)
    cold = np.flatnonzero(~observed)
    if method == "ngram":
        texts = (companies.ticker.astype(str) + " " + companies.company_name.astype(str)).tolist()
        tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=1,
                                lowercase=True, sublinear_tf=True)
        tfidf.fit([text for text, is_historical in zip(texts, historical) if is_historical])
        features = tfidf.transform(texts)
        observed_ids = np.flatnonzero(observed)
        similarities = cosine_similarity(features, features[historical])
        historical_ids = np.flatnonzero(historical)
        candidate_ids = np.intersect1d(observed_ids, historical_ids)
        for j in cold:
            sims = similarities[j, np.searchsorted(historical_ids, candidate_ids)]
            nearest = int(np.argmax(sims))
            if sims[nearest] <= 1e-12:
                stock_cf[j] = prior
            else:
                stock_cf[j] = stock_cf[candidate_ids[nearest]]
    elif method == "knn":
        observed_ids = np.flatnonzero(observed)
        k = min(int(knn_k), len(observed_ids))
        for j in cold:
            sims = embeddings[observed_ids] @ embeddings[j]
            top = np.argsort(-sims, kind="stable")[:k]
            weights = np.exp((sims[top] - sims[top].max()) / knn_tau)
            weights /= weights.sum()
            vector = weights @ stock_cf[observed_ids[top]]
            stock_cf[j] = vector if np.linalg.norm(vector) > 1e-12 else prior
    elif method == "ridge":
        # Minimise ||Y - X W||^2 + alpha ||W||^2 over observed stocks (X: centred
        # text embeddings, Y: their collaborative vectors), solved in dual form.
        observed_ids = np.flatnonzero(observed)
        features = embeddings[observed_ids]
        feature_mean = features.mean(axis=0)
        centred = features - feature_mean
        targets = stock_cf[observed_ids]
        target_mean = targets.mean(axis=0)
        gram = centred @ centred.T
        coefficients = np.linalg.solve(gram + ridge_alpha * np.eye(len(observed_ids)),
                                       targets - target_mean)
        for j in cold:
            vector = target_mean + ((embeddings[j] - feature_mean) @ centred.T) @ coefficients
            stock_cf[j] = vector if np.linalg.norm(vector) > 1e-12 else prior
    else:
        raise ValueError(f"unknown cold-start method {method!r}")
    return stock_cf


def main():
    companies = pd.read_csv(ROOT / "data/companies.csv", dtype={"stock_id": str}).fillna("")
    managers = pd.read_csv(ROOT / "data/manager_info.csv", dtype={"manager_id": str})
    holdings = pd.read_csv(ROOT / "data/holdings.csv", dtype={"manager_id": str, "stock_id": str})
    embeddings = load_embeddings(companies)

    manager_ids = managers.manager_id.tolist()
    stock_ids = companies.stock_id.tolist()
    manager_index = {value: i for i, value in enumerate(manager_ids)}
    stock_index = {value: i for i, value in enumerate(stock_ids)}

    # Count reported quarters (also the base for the BM25 weighting).
    interaction_counts = profile_matrix(holdings, manager_index, stock_index, CF_WEIGHTING)

    # BM25 term weighting discounts broadly held stocks and normalizes manager
    # portfolio lengths. These settings were selected on 2025 time holdouts.
    document_frequency = (interaction_counts > 0).sum(axis=0)
    idf = np.log(1.0 + (len(manager_ids) - document_frequency + 0.5) /
                 (document_frequency + 0.5))
    row_lengths = interaction_counts.sum(axis=1)
    average_length = max(float(row_lengths.mean()), 1e-12)
    denominator = interaction_counts + 1.2 * row_lengths[:, None] / average_length
    matrix = (2.2 * interaction_counts / denominator) * idf[None, :]
    centered = matrix - 0.25 * matrix.mean(axis=0, keepdims=True)
    u, singular, vt = stable_svd(centered)
    roots = np.sqrt(np.maximum(singular[:CF_DIM], 1e-12))
    manager_cf = unit_rows(u[:, :CF_DIM] * roots[None, :])
    stock_cf = unit_rows(vt[:CF_DIM].T * roots[None, :])

    # Fit the semantic PCA basis only on companies already listed by the cutoff.
    historical = companies.status.ne("ipo_2026").to_numpy()
    reference_embeddings = embeddings[historical]
    semantic_mean = reference_embeddings.mean(axis=0)
    _, _, semantic_vt = np.linalg.svd(reference_embeddings - semantic_mean, full_matrices=False)
    semantic_components = semantic_vt[:SEM_DIM].copy()
    # PCA signs are arbitrary; choose one convention to make reruns stable.
    for j in range(SEM_DIM):
        pivot = int(np.argmax(np.abs(semantic_components[j])))
        if semantic_components[j, pivot] < 0:
            semantic_components[j] *= -1.0
    stock_sem = (embeddings - semantic_mean) @ semantic_components.T

    # A manager's semantic profile is the weighted mean text embedding of its
    # reported holdings (weights: PROFILE_WEIGHT).
    profile_weights = profile_matrix(holdings, manager_index, stock_index, PROFILE_WEIGHT)
    row_totals = profile_weights.sum(axis=1, keepdims=True)
    manager_profile = (profile_weights @ embeddings) / np.maximum(row_totals, 1e-12)
    manager_sem = (manager_profile - semantic_mean) @ semantic_components.T

    # Collaborative block for listings without holdings, then shrunk.
    observed = interaction_counts.sum(axis=0) > 0
    stock_cf = fill_cold_cf(stock_cf, observed, historical, companies, embeddings,
                            COLD_METHOD, KNN_K, KNN_TAU, RIDGE_ALPHA)
    stock_cf = unit_rows(stock_cf)
    stock_cf[~observed] *= COLD_CF_WEIGHT
    manager_cf = manager_cf * CF_BLOCK_WEIGHT
    stock_cf = stock_cf * CF_BLOCK_WEIGHT

    manager_vectors = np.concatenate([manager_cf, unit_rows(manager_sem)], axis=1)
    stock_vectors = np.concatenate([stock_cf, unit_rows(stock_sem)], axis=1)

    def write(path, id_col, ids, values):
        table = pd.DataFrame(values, columns=[f"d{i}" for i in range(1, K + 1)])
        table.insert(0, id_col, ids)
        table.to_csv(ROOT / path, index=False, float_format="%.12g")

    write("stocks.csv", "stock_id", stock_ids, stock_vectors)
    write("managers.csv", "manager_id", manager_ids, manager_vectors)


if __name__ == "__main__":
    main()