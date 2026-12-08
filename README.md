# HW 4: Who Should Be in the Room

This repository builds shared 16-dimensional vectors for 197 stocks and 200 investors, using holdings data and company text. See `HW4_handout.md` for the assignment and `SUBMISSION.md` for required deliverables.

## Reproduce

Install dependencies with `pip install -r requirements.txt`, then run:

```bash
python make_vectors.py
python check_tables.py stocks.csv managers.csv
```

Vector generation runs offline from `data/` and `external.parquet`. The latter was built by `fetch_external.py` and is the only extra data file in the repo.
See `design.md` for the modeling approach and `answers.md` for responses.
