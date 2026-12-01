"""Independent checks of the drafted evaluation set before human verification.

Usage: python scripts/validate_eval.py EVAL.jsonl [QUOTA.csv] [--review-out FLAGGED.csv]

Hard errors (the question cannot be used as is):
  missing fields, unknown question type, span not an exact substring of its passage, unknown passage ID,
  supporting page not matching the passage, answerable question without spans, unanswerable question with spans.
Warnings (a reviewer should look first):
  question copies > 4 consecutive words from its passage, near-duplicate question, supporting passage has many
  damaged words, reference answer > 40 words, unanswerable question with < 3 search terms, unanswerable question
  whose words strongly match some passage (the corpus may contain the answer), document quota not met.
"""
import argparse
import collections
import json
import os
import re
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import bayan_preprocess as bp  # noqa: E402
from bayan_eval import ABSTAIN_TEXT, is_abstention  # noqa: E402

TYPES = {"factoid", "explanation", "numeric", "list", "multi_passage", "unanswerable"}
REQUIRED = ["question_id", "question", "question_type", "answerable", "reference_answer", "answer_spans",
            "supporting_passage_ids", "supporting_pages"]


def words(t):
    return bp.normalize_for_retrieval(t).split()


def longest_copy(q, p):
    """Longest run of consecutive (normalised) words shared by question and passage."""
    a, b = words(q), words(p)
    best, prev = 0, [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def as_list(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return []
    if isinstance(v, str):
        v = v.strip()
        if v.startswith("["):
            try:
                return json.loads(v)
            except json.JSONDecodeError:
                pass
        return [x.strip() for x in re.split(r"\s*\|\s*", v) if x.strip()]
    return list(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_jsonl")
    ap.add_argument("quota_csv", nargs="?")
    ap.add_argument("--review-out")
    args = ap.parse_args()

    passages = pd.read_parquet(os.path.join(ROOT, "data", "processed", "passages_v1_processed.parquet"))
    text = dict(zip(passages.passage_id, passages.text_v1))
    page_of = {r.passage_id: f"{r.document_id}:{r.pdf_page}" for r in passages.itertuples()}
    damage = {}
    for pid, t in text.items():
        n, bad = bp.damaged_word_rate(t)
        damage[pid] = bad / n if n else 0.0

    Q = [json.loads(l) for l in open(args.eval_jsonl, encoding="utf-8") if l.strip()]
    errors, warns = collections.defaultdict(list), collections.defaultdict(list)

    # lexical index for the 'unanswerable but maybe answerable' check
    from bayan_retrieval import BM25Retriever
    bm = BM25Retriever([t.split() for t in passages.tfidf_text], bp.tfidf_tokens)

    norm_q = {}
    for q in Q:
        qid = q.get("question_id", "?")
        for f in REQUIRED:
            if f not in q:
                errors[qid].append(f"missing field {f}")
        qt = q.get("question_type")
        if qt not in TYPES:
            errors[qid].append(f"unknown type {qt}")
        spans = as_list(q.get("answer_spans"))
        sup = as_list(q.get("supporting_passage_ids"))
        pages = as_list(q.get("supporting_pages"))
        answerable = bool(q.get("answerable"))
        for pid in sup:
            if pid not in text:
                errors[qid].append(f"unknown passage {pid}")
        for pg in pages:
            if sup and pg not in {page_of.get(p) for p in sup}:
                warns[qid].append(f"page {pg} not the page of any supporting passage")
        if answerable:
            if not spans:
                errors[qid].append("answerable but no answer_spans")
            for s in spans:
                pid, st = (s.get("passage_id"), s.get("text", "")) if isinstance(s, dict) else (None, str(s))
                if pid not in text:
                    errors[qid].append(f"span passage {pid} unknown")
                elif st not in text[pid]:
                    errors[qid].append(f"span not found verbatim in {pid}: «{st[:40]}»")
            for pid in sup:
                if pid in text:
                    c = longest_copy(q["question"], text[pid])
                    if c > 4:
                        warns[qid].append(f"question copies {c} consecutive words from {pid}")
                    if damage[pid] > 0.05:
                        warns[qid].append(f"supporting passage {pid} has {damage[pid]:.0%} damaged words")
            if len(str(q.get("reference_answer", "")).split()) > 40:
                warns[qid].append("reference answer > 40 words")
            if is_abstention(str(q.get("reference_answer", ""))):
                errors[qid].append("answerable but reference answer is the abstention sentence")
        else:
            if spans or sup:
                errors[qid].append("unanswerable but has spans or supporting passages")
            if len(as_list(q.get("search_terms_checked"))) < 3:
                warns[qid].append("unanswerable with fewer than 3 search terms logged")
            hit = bm.search([q["question"]], 1)[0][0]
            qw = set(bp.tfidf_tokens(q["question"]))
            pw = set(passages.tfidf_text[hit[0]].split())
            if qw and len(qw & pw) / len(qw) >= 0.8:
                warns[qid].append(f"unanswerable, but {passages.passage_id[hit[0]]} contains "
                                  f"{len(qw & pw)}/{len(qw)} of its key words — check the corpus does not answer it")
        norm_q[qid] = set(words(q.get("question", "")))

    ids = list(norm_q)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            A, B = norm_q[a], norm_q[b]
            if A and B and len(A & B) / len(A | B) >= 0.7:
                warns[a].append(f"near-duplicate of {b}")
                warns[b].append(f"near-duplicate of {a}")

    types = collections.Counter(q.get("question_type") for q in Q)
    print(f"questions: {len(Q)} | types: {dict(types)}")
    print(f"answerable: {sum(bool(q.get('answerable')) for q in Q)} | unanswerable: {sum(not q.get('answerable') for q in Q)}")
    if args.quota_csv:
        quota = pd.read_csv(args.quota_csv).set_index("document_id").answerable_questions
        got = collections.Counter()
        for q in Q:
            sup = as_list(q.get("supporting_passage_ids"))
            if q.get("answerable") and sup:
                got[sup[0].rsplit("_p", 1)[0]] += 1
        short = {d: (int(n), got[d]) for d, n in quota.items() if got[d] < n}
        print(f"documents below quota: {len(short)} {short if short else ''}")
    print(f"questions with errors: {len(errors)} | with warnings only: {len(set(warns) - set(errors))} "
          f"| clean: {len(Q) - len(set(errors) | set(warns))}")
    for kind, d in [("ERROR", errors), ("WARN", warns)]:
        c = collections.Counter(re.sub(r"\b(\w+_p\d{4}_\d+|Q\d+)\b|«.*»|\d+%|\d+/\d+|\d+", "#", m)
                                for v in d.values() for m in v)
        for msg, n in c.most_common():
            print(f"  {kind:5s} {n:4d} × {msg}")

    if args.review_out:
        rows = []
        for q in Q:
            qid = q.get("question_id")
            rows.append({**{k: (" | ".join(map(lambda x: x if isinstance(x, str) else json.dumps(x, ensure_ascii=False), v))
                               if isinstance(v, list) else v) for k, v in q.items()},
                         "auto_errors": " ; ".join(errors.get(qid, [])),
                         "auto_warnings": " ; ".join(warns.get(qid, [])),
                         "verified_by": "", "verdict": "", "corrected_question": "", "corrected_answer": "",
                         "reviewer_notes": ""})
        pd.DataFrame(rows).to_csv(args.review_out, index=False, encoding="utf-8-sig")
        print("review sheet:", args.review_out)


if __name__ == "__main__":
    main()
