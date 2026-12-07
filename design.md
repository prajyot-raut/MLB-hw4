# Design

## Data and cutoff

The model reads only the four supplied CSV files. Holdings are observed through 31 December 2025, and all four quarter-end reports were public by the 2 March 2026 cutoff. A position in a quarter counts as a positive investor–stock interaction; a missing position is treated as unknown/negative evidence for this reconstruction, even though it can mean a holding was not reportable or was absent from this stock universe. Quarter weights (0.55, 0.70, 0.85, 1.00 from March to December) give more influence to recent positions. No external descriptions, post-cutoff information, or pretrained models are used.

## Shared space

I build a manager-by-stock matrix (X), summing the quarter weights for each reported position. To reduce the effect of stocks held by nearly everyone, I subtract each stock's average interaction from its column, producing (X_c). A rank-16 singular value decomposition (X_c=U\Sigma V^T) gives manager vectors (U_{16}\Sigma_{16}^{1/2}) and observed-stock vectors (V_{16}\Sigma_{16}^{1/2}). Their dot products approximate centered co-holding strength; the evaluation uses cosine similarity, which removes vector scale. The rank is fixed at the required 16 dimensions.

## Cold-start listings

The 2026 listings have no holdings in the permitted data. For each stock without any observed position, I form a character n-gram TF-IDF representation of its ticker and company name. I take its eight closest stocks with holdings and average their SVD vectors, weighting by squared text cosine similarity. If there is no lexical overlap, I use the mean vector of those neighbors. This deterministic rule makes the output reproducible offline, but company-name resemblance is only a weak proxy for business similarity. No extra data file is needed.

## Reproducibility and limits

Run `python make_vectors.py` to create `stocks.csv` and `managers.csv`. The construction is deterministic and uses no random sampling. The SVD captures historical co-holding structure, not stated investment intent; column centering may also suppress useful popularity information. Treating missing positions as negative evidence is imperfect, and the name-based cold start is especially weak for new companies whose names reveal little about their industry. These limits matter most for the 2026 listings and for interpreting any score as investor interest.
