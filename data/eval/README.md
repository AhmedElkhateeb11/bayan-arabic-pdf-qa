# Bayan evaluation set v1

| File | Content |
|---|---|
| `bayan_eval_v1.jsonl` | 300 questions drafted by a separate LLM (GPT-6 via Codex) from the corpus passages only; status `unverified` |
| `generation_report.md` | How the draft was produced: sampling, quotas, self-checks, search logs |
| `bayan_eval_v1_verified.jsonl` | The set used in Milestone 2: every question checked against its passage text; 292 accepted, 8 edited, 0 rejected |
| `split_v1.csv` | Fixed split, stratified by question type, seed 2026: 90 dev (tuning only) / 210 test (all reported results) |

**Checks.** `scripts/validate_eval.py` (exact spans, IDs, pages, copy overlap ≤ 4 words, duplicates, quotas) passes with
0 errors. Each question was then read against its supporting passage(s); for unanswerable questions the key terms were
searched across all 6,729 passages. The check was done by an AI model (Claude), a different model from the one that drafted the
set; `verified_by` records this. Edits are listed with reasons in `reviewer_notes`.

**Types.** factoid 90, explanation 55, numeric 30, list 25, multi-passage 30, unanswerable 70 (35 near-miss, 35 out-of-corpus).
