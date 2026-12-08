"""Rebuild the assignment's shared 16-D stock and manager vectors.

Run from this folder with: python make_vectors.py
Inputs are the supplied CSV files and external.parquet (built once by
fetch_external.py: EDGAR business text embedded locally with three approved
models at the handout's exact revisions). No network access is needed here.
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
# Listings with no holdings history get a name-matched copy of another stock's
# collaborative coordinates, which is noisy. Their CF block is shrunk by this
# factor so the cosine for them is driven mostly by the semantic block.
# (Only the 2026 listings are affected; they are not candidates in Test 3.)
COLD_CF_WEIGHT = 0.15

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


def main():
    companies = pd.read_csv(ROOT / "data/companies.csv", dtype={"stock_id": str}).fillna("")
    managers = pd.read_csv(ROOT / "data/manager_info.csv", dtype={"manager_id": str})
    holdings = pd.read_csv(ROOT / "data/holdings.csv", dtype={"manager_id": str, "stock_id": str})
    embeddings = load_embeddings(companies)

    manager_ids = managers.manager_id.tolist()
    stock_ids = companies.stock_id.tolist()
    manager_index = {value: i for i, value in enumerate(manager_ids)}
    stock_index = {value: i for i, value in enumerate(stock_ids)}

    # Count reported quarters, retaining counts for semantic manager profiles.
    interaction_counts = np.zeros((len(manager_ids), len(stock_ids)), dtype=np.float64)
    for row in holdings.itertuples(index=False):
        interaction_counts[manager_index[row.manager_id], stock_index[row.stock_id]] += 1.0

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

    # A manager's semantic profile is the mean text embedding of its reported
    # holdings, using the same quarter-count matrix available at the cutoff.
    row_totals = interaction_counts.sum(axis=1, keepdims=True)
    manager_profile = (interaction_counts @ embeddings) / np.maximum(row_totals, 1.0)
    manager_sem = (manager_profile - semantic_mean) @ semantic_components.T

    # Cold-start collaborative coordinates copy the nearest historical stock
    # by character n-gram similarity, then are shrunk (see COLD_CF_WEIGHT).
    observed = interaction_counts.sum(axis=0) > 0
    texts = (companies.ticker.astype(str) + " " + companies.company_name.astype(str)).tolist()
    tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=1,
                            lowercase=True, sublinear_tf=True)
    tfidf.fit([text for text, is_historical in zip(texts, historical) if is_historical])
    features = tfidf.transform(texts)
    observed_ids = np.flatnonzero(observed)
    similarities = cosine_similarity(features, features[historical])
    historical_ids = np.flatnonzero(historical)
    candidate_ids = np.intersect1d(observed_ids, historical_ids)
    prior = stock_cf[observed].mean(axis=0)
    for j in np.flatnonzero(~observed):
        sims = similarities[j, np.searchsorted(historical_ids, candidate_ids)]
        nearest = int(np.argmax(sims))
        if sims[nearest] <= 1e-12:
            stock_cf[j] = prior
        else:
            stock_cf[j] = stock_cf[candidate_ids[nearest]]
    stock_cf = unit_rows(stock_cf)
    stock_cf[~observed] *= COLD_CF_WEIGHT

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
