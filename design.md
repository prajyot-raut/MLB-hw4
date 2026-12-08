# Design

## Data and cutoff

I use the four supplied CSVs and `external.parquet` (built once by `fetch_external.py`). Holdings are the 2025 quarters, all public before the 2 March 2026 cutoff; no 2026 holdings are used. Each reported quarter is a positive interaction, and a missing position counts as zero, which the factorization reads as weak negative evidence even though it can also reflect reporting limits or unobserved interest.

Text comes from SEC EDGAR, fetched with my own User-Agent at under 5 requests per second (the fetch date is in the `fetched_on` column of `external.parquet`). For each company I take:

- established stocks: the latest 10-K filed on or before 2 March 2026;
- 2025H2 and 2026 listings: the latest prospectus-type filing (S-1, F-1, 424B and similar) filed strictly before the listing date, so no post-IPO information enters;
- the first ~2,200 characters of the business/overview section, prefixed by the company name and the SEC industry (SIC) description.

If no filing could be parsed, the input falls back to name plus SIC description. No model was ever asked what it knows about a named company.

## Shared 16-dimensional space

The vectors have two blocks: 4 collaborative coordinates and 12 semantic coordinates, each block unit-normalized before concatenation.

**Collaborative block.** Let X_ui count the quarters in which manager u reported stock i, df_i be the number of reporting managers, M = 200, L_u the row sum and L̄ its mean. BM25 weighting gives

W_ui = log(1 + (M − df_i + 0.5)/(df_i + 0.5)) · 2.2 X_ui / (X_ui + 1.2 L_u / L̄).

I partially center the columns, Z = W − 0.25 μ_W, and take a rank-4 SVD, minimizing ‖Z − U₄Σ₄V₄ᵀ‖²_F. Managers use U₄Σ₄^½ and observed stocks V₄Σ₄^½.

**Semantic block.** Each company's text is embedded locally with three approved models at the handout's exact revisions: BGE-base-en-v1.5, gte-base and all-mpnet-base-v2. Each embedding is unit-normalized, and the three are concatenated and divided by √3, which equals the average cosine across models. PCA is fitted only on established stocks and 2025H2 listings (never on 2026 listings) and keeps 12 components. A stock uses its own projected text vector. A manager uses the projection of the quarter-count-weighted mean embedding of the stocks it reported.

## Cold start

A 2026 listing has no holdings. Its semantic block comes from its own pre-IPO prospectus text. Its collaborative block copies the factor vector of the observed stock with the closest character n-gram (2–5) match on ticker plus company name, or the mean observed vector if nothing overlaps. That copy is noisy, so I scale the block by 0.15; the cosine for new listings is then driven mostly by their text. This scaling touches only the 2026 listings, which are not candidates in Test 3.

## Model selection and 16 dimensions

I built local time-ordered proxies for the three tests from 2025 data only. In each fold the vectors were rebuilt from earlier quarters alone, including the PCA and every other fitted step: (A) train on Q1–Q2, evaluate at the September report; (B) train on Q1–Q3, evaluate at the December report. For the setup I submit, the proxies gave:

- Test 1: mean AUC 0.704 over 22 listed 2025H2 IPOs;
- Test 2: 0.709;
- Test 3: 0.634 (0.628 and 0.639 in the two folds).

I compared collaborative ranks of 2, 3, 4, 6, 8 and 12 (the rest of the 16 coordinates being semantic), cold-start shrink factors from 0 to 1, a text-neighbour average and a ridge regression from text to collaborative vectors for new listings, the relative weight of the two blocks, value-based and recency-based weighting of managers' holdings, and recency-weighted holdings in the factorization. Rank 4 with a 0.15 shrink had the best mean across the three tests, and no alternative improved it beyond noise. Test 3 hardly changed with the rank, so the choice of 4 mainly protects Test 1 and Test 2 without hurting Test 3.

## Limits

These are historical proxies, not official 2026 scores. They use two folds, only 22 scorable cold-start IPOs, and no corporate-action filter, so differences of about 0.01 are noise. The shrink factor trades off Test 1 and Test 2: a larger value raised Test 2 in some runs but lowered Test 1. The business-section extraction is heuristic, and some companies may fall back to name and SIC text. The vectors measure portfolio affinity, not stated investor intent, and 16 dimensions cannot hold niche strategies.

## Reproduce

`python make_vectors.py` rebuilds `stocks.csv` and `managers.csv` offline from the supplied files and `external.parquet`. The code is deterministic and uses no random numbers. `fetch_external.py` documents how the parquet was built from EDGAR and the approved models.
