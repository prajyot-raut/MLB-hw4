"""Build external.parquet: business-description text from SEC EDGAR, embedded locally.

Run ONCE (needs internet + the approved models):

    python fetch_external.py --agent "Your Name your.email@example.com"

What it does, per company in data/companies.csv:
  * established stocks : latest 10-K filed on or before 2026-03-02
  * 2025H2 / 2026 IPOs : latest prospectus-type filing (S-1, F-1, 424B*, ...)
                         filed STRICTLY BEFORE the listing date
  * takes the "Business / Overview / Prospectus summary" opening (~2,200 chars),
    prefixes the company name and SEC industry description (SIC),
  * embeds the text with three approved models at the handout's exact revisions
    (BGE, GTE, MPNet), unit-normalised,
  * saves everything to external.parquet (the one extra data file).

make_vectors.py then rebuilds stocks.csv / managers.csv offline from that file.
SEC fair-access rules: your own User-Agent, < 10 requests/second (this uses ~5/s).
Downloads are cached in --cache (kept OUTSIDE the repo so it is never committed).
"""
import argparse
import datetime as dt
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent

ESTABLISHED_CUTOFF = "2026-03-02"  # handout cutoff for established stocks
ESTABLISHED_FORMS = {"10-K", "10-K405", "20-F", "40-F"}
IPO_FORMS = {
    "424B4", "424B1", "424B3", "424B5", "S-1", "S-1/A", "F-1", "F-1/A",
    "F-10", "S-11", "S-11/A", "10-12B", "10-12B/A", "10-12G", "10-12G/A",
}
EXCERPT_CHARS = 2200

# Approved models, exact revisions from the handout. (key, repo, revision, max_seq_len)
MODELS = [
    ("bge", "BAAI/bge-base-en-v1.5", "70e8c52057794ed37381f7da00a03097927500a7", 512),
    ("gte", "thenlper/gte-base", "7cb59c7765dcf58720e0e63bdbbf8c10cbba8668", 512),
    ("mpn", "sentence-transformers/all-mpnet-base-v2", "5681fe04da6e48e851d5dd1af673670cdb299753", 384),
]


class Edgar:
    def __init__(self, agent, cache):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": agent, "Accept-Encoding": "gzip, deflate"})
        self.cache = Path(cache).expanduser()
        self.cache.mkdir(parents=True, exist_ok=True)
        self.last = 0.0

    def get(self, url, key):
        path = self.cache / key
        if path.exists():
            return path.read_bytes()
        data = None
        for attempt in range(4):
            wait = 0.2 - (time.time() - self.last)  # <= 5 requests / second
            if wait > 0:
                time.sleep(wait)
            try:
                resp = self.session.get(url, timeout=60)
            except requests.RequestException:
                time.sleep(2 * (attempt + 1))
                continue
            self.last = time.time()
            if resp.status_code == 200:
                data = resp.content
                break
            if resp.status_code == 404:
                return None
            time.sleep(5 * (attempt + 1))  # 429 / 5xx: back off
        if data is None:
            return None
        path.write_bytes(data)
        return data


def pick_filing(submissions, forms, cutoff, strict):
    recent = submissions["filings"]["recent"]
    best = None
    for acc, date, form, doc in zip(recent["accessionNumber"], recent["filingDate"],
                                    recent["form"], recent["primaryDocument"]):
        if form not in forms or not doc:
            continue
        ok = date < cutoff if strict else date <= cutoff
        if ok and (best is None or date > best[0]):
            best = (date, form, acc, doc)
    return best


def _score(window):
    if len(window) < 800:
        return -1.0
    letters = sum(ch.isalpha() for ch in window) / len(window)
    sentences = len(re.findall(r"[a-z]\. [A-Z]", window))
    return letters + 0.02 * min(sentences, 20)


PAT_10K = re.compile(r"item\s*1\.?\s*(?:[-\u2013\u2014:]\s*)?business", re.I)
PAT_PROSPECTUS = re.compile(
    r"(prospectus summary|our company|company overview|overview|about us|our business)", re.I)


def extract_excerpt(raw, form):
    try:
        soup = BeautifulSoup(raw, "lxml")
    except Exception:
        soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(["script", "style", "table", "head", "ix:header"]):
        tag.decompose()
    text = re.sub(r"\s+", " ", soup.get_text(" ")).strip()
    patterns = [PAT_10K, PAT_PROSPECTUS] if form in ESTABLISHED_FORMS else [PAT_PROSPECTUS, PAT_10K]
    best, best_score = "", -1.0
    for pattern in patterns:
        for count, match in enumerate(pattern.finditer(text)):
            if count >= 80:
                break
            window = text[match.end(): match.end() + EXCERPT_CHARS].strip()
            score = _score(window)
            if score > best_score:
                best, best_score = window, score
        if best_score > 0.6:
            break
    if best_score < 0:  # nothing found: take a block from early in the document
        start = len(text) // 20
        best = text[start: start + EXCERPT_CHARS]
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", required=True, help='e.g. "Jane Doe jane@uni.edu" (SEC requires this)')
    parser.add_argument("--cache", default="~/edgar_cache_hw4")
    args = parser.parse_args()
    if "@" not in args.agent:
        raise SystemExit("--agent must contain your name and email address")

    companies = pd.read_csv(ROOT / "data/companies.csv", dtype=str).fillna("")
    edgar = Edgar(args.agent, args.cache)

    records = []
    for row in companies.itertuples(index=False):
        cik = int(row.sec_cik)
        sub_raw = edgar.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", f"sub_{cik}.json")
        sic, sic_desc, filing, excerpt, url, source = "", "", None, "", "", "name_only"
        if sub_raw is not None:
            sub = json.loads(sub_raw)
            sic, sic_desc = str(sub.get("sic", "")), str(sub.get("sicDescription", ""))
            source = "name_sic_only" if sic_desc else "name_only"
            if row.status == "established":
                filing = pick_filing(sub, ESTABLISHED_FORMS, ESTABLISHED_CUTOFF, strict=False)
            else:
                filing = pick_filing(sub, IPO_FORMS, row.listing_date, strict=True)
            if filing is not None:
                date, form, acc, doc = filing
                url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{doc}"
                raw = edgar.get(url, f"doc_{acc}_{doc.replace('/', '_')}")
                if raw is not None:
                    excerpt = extract_excerpt(raw, form)
                    if len(excerpt) >= 300:
                        source = "filing"
        parts = [row.company_name.strip() + "."]
        if sic_desc:
            parts.append(f"Industry: {sic_desc}.")
        if source == "filing":
            parts.append(excerpt)
        records.append({
            "stock_id": row.stock_id,
            "text_source": source,
            "form": filing[1] if filing else "",
            "filing_date": filing[0] if filing else "",
            "source_url": url if source == "filing" else "",
            "sic": sic,
            "sic_description": sic_desc,
            "text_input": " ".join(parts),
        })
        print(f"{row.stock_id} {row.ticker:6s} {source:14s} {filing[1] if filing else '-'}", flush=True)

    table = pd.DataFrame(records)
    print("\ntext sources by status:")
    print(pd.crosstab(companies.status.values, table.text_source.values))

    # ---- embed locally with the approved models at the pinned revisions ----
    import torch
    from sentence_transformers import SentenceTransformer

    torch.manual_seed(0)
    texts = table.text_input.tolist()
    for key, repo, revision, max_len in MODELS:
        print(f"embedding with {repo} @ {revision[:8]} ...", flush=True)
        model = SentenceTransformer(repo, revision=revision, device="cpu")
        model.max_seq_length = max_len
        vectors = model.encode(texts, batch_size=16, normalize_embeddings=True,
                               show_progress_bar=False).astype(np.float32)
        cols = pd.DataFrame(vectors, columns=[f"{key}_{j:04d}" for j in range(vectors.shape[1])])
        table[f"{key}_repo"] = repo
        table[f"{key}_revision"] = revision
        table = pd.concat([table, cols], axis=1)

    table["fetched_on"] = dt.date.today().isoformat()
    table.to_parquet(ROOT / "external.parquet", index=False)
    print("wrote external.parquet", table.shape)


if __name__ == "__main__":
    main()
