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


# Number words after normalize_answer (ة -> ه, article removed). Feminine/masculine and case forms map to
# the same value. Used only by the numeral-aware scores; the original scores are unchanged.
_UNITS = {"واحد": 1, "واحده": 1, "اثنان": 2, "اثنين": 2, "اثنتان": 2, "اثنتين": 2, "ثلاث": 3, "ثلاثه": 3,
          "اربع": 4, "اربعه": 4, "خمس": 5, "خمسه": 5, "ست": 6, "سته": 6, "سبع": 7, "سبعه": 7, "ثمان": 8,
          "ثماني": 8, "ثمانيه": 8, "تسع": 9, "تسعه": 9}
_TENS = {"عشر": 10, "عشره": 10, "عشرون": 20, "عشرين": 20, "ثلاثون": 30, "ثلاثين": 30, "اربعون": 40,
         "اربعين": 40, "خمسون": 50, "خمسين": 50, "ستون": 60, "ستين": 60, "سبعون": 70, "سبعين": 70,
         "ثمانون": 80, "ثمانين": 80, "تسعون": 90, "تسعين": 90}
_BIG = {"مايه": 100, "مييه": 100, "ميه": 100, "مائه": 100, "مئه": 100, "الف": 1000}


def _num_value(tok: str):
    for table in (_UNITS, _TENS, _BIG):
        if tok in table:
            return table[tok]
    return None


def numerals_to_digits(tokens: List[str]) -> List[str]:
    """Replace runs of Arabic number words with one digit token: 'خمسه عشر' -> '15', 'خمسه وعشرون' -> '25',
    'سته' -> '6'. A run may join words with a leading و ('وعشرون')."""
    out: List[str] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        v = _num_value(t)
        if v is None:
            out.append(t)
            i += 1
            continue
        total, j = v, i + 1
        while j < len(tokens):
            nxt = tokens[j][1:] if tokens[j].startswith("و") and _num_value(tokens[j][1:]) is not None else tokens[j]
            w = _num_value(nxt)
            if w is None:
                break
            if w == 10 and total < 10:          # خمسه عشر = 15
                total += 10
            elif w in (100, 1000) and total < w:
                total *= w
            else:
                total += w
            j += 1
        out.append(str(total))
        i = j
    return out


def normalize_answer_num(text: str) -> List[str]:
    """normalize_answer plus number words written as digits, so '6 اشهر' and 'سته اشهر' match."""
    return numerals_to_digits(normalize_answer(text))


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


def _overlap_scores(p: List[str], gt: List[str]):
    common = collections.Counter(p) & collections.Counter(gt)
    same = sum(common.values())
    if not p or not gt or same == 0:
        return 0.0, 0.0
    prec, rec = same / len(p), same / len(gt)
    return 2 * prec * rec / (prec + rec), rec


def token_f1_num(pred: str, golds: Sequence[str]) -> float:
    """token_f1 with numeral normalisation (normalize_answer_num)."""
    p = normalize_answer_num(pred)
    return max([_overlap_scores(p, normalize_answer_num(g))[0] for g in golds if g] or [0.0])


def answer_recall_num(pred: str, golds: Sequence[str]) -> float:
    """answer_recall with numeral normalisation."""
    p = collections.Counter(normalize_answer_num(pred))
    best = 0.0
    for g in golds:
        gt = collections.Counter(normalize_answer_num(g))
        if gt:
            best = max(best, sum((p & gt).values()) / sum(gt.values()))
    return best


def exact_match_num(pred: str, golds: Sequence[str]) -> float:
    p = normalize_answer_num(pred)
    return float(any(p == normalize_answer_num(g) for g in golds if g))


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
