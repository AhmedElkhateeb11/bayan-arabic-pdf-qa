"""Apply the team's verification verdicts and freeze the evaluation set.

Usage: python scripts/freeze_eval.py data/eval/bayan_eval_v1.jsonl Bayan_eval_v1_verification.xlsx \
           data/eval/bayan_eval_v1_verified.jsonl

  accept -> kept as drafted
  edit   -> corrected_question / corrected_answer replace the drafted text (evidence unchanged)
  reject -> dropped
  blank  -> the script stops: every question must have a verdict before the set is frozen
Each kept question gets verification_status = "verified", verified_by, and the reviewer note.
Run scripts/validate_eval.py on the output afterwards.
"""
import collections
import json
import sys

import pandas as pd


def main(src, xlsx, out):
    Q = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
    R = pd.read_excel(xlsx, sheet_name="Review", dtype=str).fillna("").set_index("question_id")
    missing = [q["question_id"] for q in Q if R.at[q["question_id"], "verdict"].strip().lower()
               not in {"accept", "edit", "reject"}]
    if missing:
        sys.exit(f"{len(missing)} questions have no verdict yet, e.g. {missing[:10]}")
    kept, tally = [], collections.Counter()
    for q in Q:
        r = R.loc[q["question_id"]]
        v = r.verdict.strip().lower()
        tally[(q["question_type"], v)] += 1
        if v == "reject":
            continue
        if v == "edit":
            if r.corrected_question.strip():
                q["question"] = r.corrected_question.strip()
            if r.corrected_answer.strip():
                q["reference_answer"] = r.corrected_answer.strip()
            if not (r.corrected_question.strip() or r.corrected_answer.strip()):
                print(f"warning: {q['question_id']} marked edit but nothing corrected")
        q["verification_status"] = "verified" if v == "accept" else "verified_edited"
        q["verified_by"] = r.get("checked_by", "") or r.assigned_to
        q["reviewer_notes"] = r.reviewer_notes
        kept.append(q)
    with open(out, "w", encoding="utf-8") as f:
        for q in kept:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    t = pd.Series(tally).unstack(fill_value=0)
    print(t.assign(kept=t.get("accept", 0) + t.get("edit", 0)).to_string())
    print(f"kept {len(kept)} of {len(Q)} -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
