# Design

## Data and cutoff

I use the four supplied CSVs and `external.parquet`. Holdings are public through 31 December 2025, within the 2 March 2026 cutoff. Each reported quarter is a positive interaction; a missing position contributes zero and is treated as negative evidence by the factorization, though it can also reflect reporting limits or unobserved interest. I use no 2026 holdings or post-IPO company information.

## Shared 16-dimensional space

Let (X_{ui}) count the quarters in which manager (u) reported stock (i), (df_i) be its number of reporting managers, and (L_u) manager (u)'s row sum. I apply BM25 weighting:

\[
W_{ui}=\log\left(1+\frac{M-df_i+0.5}{df_i+0.5}\right)\frac{2.2X_{ui}}{X_{ui}+1.2L_u/\bar L}.
\]

I partially center the columns, (Z=W-0.25\mu_W), and take a rank-4 SVD. The factorization minimizes \(\|Z-U_4\Sigma_4V_4^T\|_F^2\), yielding four collaborative coordinates for managers and observed stocks.

For the other twelve coordinates, I locally encoded each company name alone with approved [BGE-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5/tree/70e8c52057794ed37381f7da00a03097927500a7), revision `70e8c52057794ed37381f7da00a03097927500a7`, using CLS pooling. The 768-number outputs are stored in `external.parquet`, so `make_vectors.py` rebuilds the tables offline. I fit PCA on established stocks and 2025 H2 listings only. Stock semantic vectors use their 12 projected components; manager semantic vectors use the projection of the quarter-count-weighted mean embedding of their holdings. I unit-normalize each block and concatenate them: four collaborative plus twelve semantic dimensions.

## Cold start and model selection

For an unobserved listing, the semantic block uses its own BGE name embedding. The collaborative block copies the factor vector of the observed stock with the closest character n-gram match on ticker plus company name; if there is no overlap, I use the observed-stock mean vector. I compared BGE/GTE combinations, name input formats, co-holding transforms, and factor ranks on time-ordered 2025 holdouts. BM25 weighting with BGE name-only features performed best among the tested choices. Company names remain a weak industry signal.

## Historical checks and limits

The selected setup scored mean per-listing AUC **0.635** across 22 scorable 2025 H2 IPOs, and **0.662** over 5,627 exclusive-holder matching comparisons. Two Test-3-like new-holding holdouts (through June predicting September; through September predicting December) scored **0.632** and **0.607**, averaging **0.620**. The checks lack the official 2026 labels and the corporate-action filter; two quarters and 22 cold-start IPOs make the estimates noisy. The vectors measure portfolio affinity, not stated intent.

Run `python make_vectors.py` to reproduce `stocks.csv` and `managers.csv` from the supplied files and `external.parquet`.
