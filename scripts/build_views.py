"""Build the processed passage views used by Milestone 2.

Writes data/processed/passages_v1_processed.parquet   (120-word passages, = corpus v1 IDs)
       data/processed/passages_60w_processed.parquet  (60-word passages, for the granularity experiment)

Each row: passage_id, document_id, file, pdf_page, publisher_group, text_v1 (extracted text after NFKC and
tatweel removal), clean_text, retrieval_text, tfidf_text, words_clean, plus per-operation change counts.

Usage: python scripts/build_views.py            (run from the repository root; ~2-4 min)
"""
import collections
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import bayan_preprocess as bp  # noqa: E402

DATA = os.path.join(ROOT, "data", "corpus_v1")
OUT = os.path.join(ROOT, "data", "processed")


def group(doc_id: str) -> str:
    return ("WHO" if doc_id.startswith("who") else "UNESCO" if "unes" in doc_id
            else "WIPO" if doc_id.startswith("wipo") else "ITU")


def main():
    os.makedirs(OUT, exist_ok=True)
    manifest = pd.read_csv(os.path.join(DATA, "manifest_v1.csv"))
    accepted = set(manifest.loc[manifest.screening_status == "ACCEPT", "file"])
    kept = collections.defaultdict(set)
    with open(os.path.join(DATA, "page_scores_v1.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["keep"] and r["file"] in accepted:
                kept[r["file"]].add(r["page"])

    raw = None
    for words, name in [(120, "passages_v1_processed.parquet"), (60, "passages_60w_processed.parquet")]:
        rows, raw = bp.build_corpus(os.path.join(DATA, "pdf"), kept, raw, passage_words=words)
        P = pd.DataFrame(rows)
        P["document_id"] = P.file.str[6:-4]
        P["publisher_group"] = P.document_id.map(group)
        P["retrieval_text"] = P.clean_text.map(bp.normalize_for_retrieval)
        P["tfidf_text"] = P.clean_text.map(lambda t: " ".join(bp.tfidf_tokens(t)))
        P["words_clean"] = P.clean_text.str.split().map(len)
        P.to_parquet(os.path.join(OUT, name), index=False)
        print(f"{name}: {len(P)} passages")

    v1 = pd.read_json(os.path.join(DATA, "passages_v1.jsonl"), lines=True).set_index("passage_id").text
    P120 = pd.read_parquet(os.path.join(OUT, "passages_v1_processed.parquet")).set_index("passage_id")
    same = P120.text_v1.reindex(v1.index).eq(v1).sum()
    print(f"120-word view identical to corpus v1: {same} of {len(v1)}")
    assert same == len(v1), "rebuild does not match corpus v1"


if __name__ == "__main__":
    main()
