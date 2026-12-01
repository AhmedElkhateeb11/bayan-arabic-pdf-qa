"""Evaluation for Bayan: retrieval ranking metrics, answer overlap (EM / token-F1), citation accuracy,
and abstention. All functions are pure and work on plain Python lists so they can be unit-checked.

Retrieval relevance is binary: a passage is relevant if its ID is in the question's supporting_passage_ids
(passage level) or its "document_id:pdf_page" is in supporting_pages (page level, used when passage
boundaries differ, e.g. the 60-word experiment).
"""
from __future__ import annotations

import collections
import math
import re
from typing import Dict, Iterable, List, Optional, Sequence

from bayan_preprocess import normalize_for_retrieval

ABSTAIN_TEXT = "لا تتوفر في الوثائق معلومات كافية للإجابة عن هذا السؤال"


# ------------------------------------------------------------------ retrieval
def recall_at_k(ranked: Sequence[str], gold: Iterable[str], k: int) -> float:
    """1 if any relevant item is in the top k (the usual 'hit rate' for QA retrieval)."""
    g = set(gold)
    return float(any(r in g for r in ranked[:k]))


def full_recall_at_k(ranked: Sequence[str], gold: Iterable[str], k: int) -> float:
    """Share of the relevant items found in the top k (matters for multi-passage questions)."""
    g = set(gold)
    return len(g & set(ranked[:k])) / len(g) if g else 0.0


def precision_at_k(ranked: Sequence[str], gold: Iterable[str], k: int) -> float:
    g = set(gold)
    return sum(r in g for r in ranked[:k]) / k


def mrr_at_k(ranked: Sequence[str], gold: Iterable[str], k: int) -> float:
    g = set(gold)
    for i, r in enumerate(ranked[:k], 1):
        if r in g:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], gold: Iterable[str], k: int) -> float:
    g = set(gold)
    dcg = sum(1.0 / math.log2(i + 1) for i, r in enumerate(ranked[:k], 1) if r in g)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(g), k) + 1))
    return dcg / ideal if ideal else 0.0


def dedupe(seq: Sequence[str]) -> List[str]:
    """Keep the first occurrence of each item (page-level ranking from a passage ranking)."""
    seen, out = set(), []
    for s in seq:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def retrieval_scores(runs: Dict[str, List[str]], gold: Dict[str, List[str]],
                     ks=(1, 5, 10)) -> Dict[str, float]:
    """Mean metrics over the questions in `gold` (answerable questions only).
    runs: {question_id: ranked IDs}; gold: {question_id: relevant IDs}."""
    acc = collections.defaultdict(list)
    for qid, g in gold.items():
        ranked = runs[qid]
        for k in ks:
            acc[f"Recall@{k}"].append(recall_at_k(ranked, g, k))
        acc["FullRecall@10"].append(full_recall_at_k(ranked, g, 10))
        acc["P@5"].append(precision_at_k(ranked, g, 5))
        acc["MRR@10"].append(mrr_at_k(ranked, g, 10))
        acc["nDCG@10"].append(ndcg_at_k(ranked, g, 10))
    out = {m: sum(v) / len(v) for m, v in acc.items()}
    out["n"] = len(gold)
    return out


# ------------------------------------------------------------------ answers
_ARTICLE = re.compile(r"^(?:وال|بال|كال|فال|لل|ال)(?=\w{2,})")


def normalize_answer(text: str) -> List[str]:
    """Tokens for answer comparison: the retrieval normalisation (diacritics, alef/ya/ta-marbuta, digits,
    punctuation) plus removal of the definite article, as in Arabic SQuAD-style evaluation (ARCD, MLQA)."""
    return [_ARTICLE.sub("", t) for t in normalize_for_retrieval(text).split()]


def exact_match(pred: str, golds: Sequence[str]) -> float:
    p = normalize_answer(pred)
    return float(any(p == normalize_answer(g) for g in golds if g))


def token_f1(pred: str, golds: Sequence[str]) -> float:
    """Maximum token-overlap F1 between the prediction and any gold string."""
    p = normalize_answer(pred)
    best = 0.0
    for g in golds:
        gt = normalize_answer(g)
        common = collections.Counter(p) & collections.Counter(gt)
        same = sum(common.values())
        if not p or not gt or same == 0:
            continue
        prec, rec = same / len(p), same / len(gt)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def answer_recall(pred: str, golds: Sequence[str]) -> float:
    """Share of the gold span's tokens that appear in the prediction (max over golds). Generated answers are
    full sentences, so recall of the short gold span is a fairer 'did it contain the answer' signal than EM."""
    p = collections.Counter(normalize_answer(pred))
    best = 0.0
    for g in golds:
        gt = collections.Counter(normalize_answer(g))
        if gt:
            best = max(best, sum((p & gt).values()) / sum(gt.values()))
    return best


def is_abstention(text: str) -> bool:
    """True when the answer is (or starts with) the fixed abstention sentence, tolerant of spelling variants."""
    t = " ".join(normalize_for_retrieval(text).split())
    a = " ".join(normalize_for_retrieval(ABSTAIN_TEXT).split())
    return t.startswith(a[:30]) or a in t


def abstention_scores(abstained: Dict[str, bool], answerable: Dict[str, bool]) -> Dict[str, float]:
    """Abstention treated as detecting unanswerable questions: positive class = unanswerable."""
    tp = sum(abstained[q] and not answerable[q] for q in answerable)
    fp = sum(abstained[q] and answerable[q] for q in answerable)
    fn = sum((not abstained[q]) and (not answerable[q]) for q in answerable)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"abstain_precision": prec, "abstain_recall": rec, "abstain_F1": f1,
            "false_abstention_rate": fp / max(1, sum(answerable.values()))}


def citation_correct(cited_pages: Iterable[str], gold_pages: Iterable[str]) -> Optional[float]:
    """1 if at least one cited 'document_id:page' is a supporting page, 0 if none is, None if nothing cited."""
    c = set(cited_pages)
    if not c:
        return None
    return float(bool(c & set(gold_pages)))
