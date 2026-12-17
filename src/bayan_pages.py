"""Printed page numbers for citations.

Passages are keyed by their position in the PDF file (pdf_page, 1-based), which is what the evaluation uses. Readers,
however, look for the number printed on the page, which differs once a document has covers and front matter (in the
WHO early-warning guide, file page 151 is printed as 135). This module maps every (document, pdf_page) to its printed
page number:

    pdf_label     the PDF's own page labels (/PageLabels), set by the publisher: 21 of the 24 documents
    text_offset   no labels: the page numbers found at the top or bottom of the extracted page text give one constant
                  offset for the document (used when at least 80 % of the pages with a number agree)
    pdf_index     neither: the position in the file

    python src/bayan_pages.py      # writes data/corpus_v1/page_labels_v1.csv (no OCR: text layer and PDF metadata)
"""
from __future__ import annotations

import collections
import os
import re
from typing import Dict, Tuple

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELS_CSV = os.path.join(REPO_ROOT, "data", "corpus_v1", "page_labels_v1.csv")
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def _edge_numbers(text: str):
    lines = [l.strip() for l in (text or "").translate(_DIGITS).splitlines() if l.strip()]
    out = []
    for l in lines[:2] + lines[-2:]:
        out += [int(n) for n in re.findall(r"(?<![\d.,])(\d{1,3})(?![\d.,])", l)]
    return out


def build_page_labels(passages: pd.DataFrame, pdf_dir: str) -> pd.DataFrame:
    from pypdf import PdfReader
    rows = []
    for doc, g in passages.groupby("document_id"):
        reader = PdfReader(os.path.join(pdf_dir, g.file.iloc[0]))
        pages = sorted({int(p) for p in g.pdf_page})
        if "/PageLabels" in reader.trailer["/Root"]:
            labels = reader.page_labels
            rows += [(doc, p, labels[p - 1], "pdf_label") for p in pages]
            continue
        nums = {p: _edge_numbers(reader.pages[p - 1].extract_text()) for p in pages}
        offs = collections.Counter(p - n for p, ns in nums.items() for n in set(ns))
        with_num = sum(1 for ns in nums.values() if ns)
        offset, votes = offs.most_common(1)[0] if offs else (0, 0)
        if with_num and votes / with_num >= 0.8:
            rows += [(doc, p, str(p - offset) if p - offset > 0 else str(p),
                      "text_offset" if p - offset > 0 else "pdf_index") for p in pages]
        else:
            rows += [(doc, p, str(p), "pdf_index") for p in pages]
    return pd.DataFrame(rows, columns=["document_id", "pdf_page", "printed_page", "source"])


def load_page_labels(path: str = LABELS_CSV) -> Dict[Tuple[str, int], str]:
    if not os.path.exists(path):
        return {}
    d = pd.read_csv(path, dtype={"printed_page": str})
    return {(r.document_id, int(r.pdf_page)): r.printed_page for r in d.itertuples()}


if __name__ == "__main__":
    P = pd.read_parquet(os.path.join(REPO_ROOT, "data", "processed", "passages_v1_processed.parquet"),
                        columns=["document_id", "file", "pdf_page"])
    out = build_page_labels(P, os.path.join(REPO_ROOT, "data", "corpus_v1", "pdf"))
    out.to_csv(LABELS_CSV, index=False)
    print(out.groupby("source").document_id.nunique().to_dict(), "documents;", len(out), "pages →", LABELS_CSV)
