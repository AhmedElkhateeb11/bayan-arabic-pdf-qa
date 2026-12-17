# %% [markdown]
# # Bayan (بيان) — final evaluation
#
# **Course:** Natural Language Processing — Egypt University of Informatics · **Instructor:** Dr. Mona Abdelazim
# **Team:** Ahmed ElKhateeb (23-101063) · Ahmed Sherif (23-101272)
#
# Milestone 2 evaluated retrieval and retrieval-augmented answering. Its error analysis found answers that were only
# citation markers such as `[1]`, answers that drifted into Chinese or English, free-form refusals that were not
# scored as abstentions, and correct numeric answers scored 0 because the reference wrote the number as a word. This
# notebook evaluates the **final system** — the one the demo runs — after the fixes, on the **same test split**:
#
# 1. **Reproduce Milestone 2**: re-score the saved Milestone 2 answers and check every number against the report;
#    add numeral-aware scores beside the original ones.
# 2. **Same retrieval**: re-run the final system's retrieval (BM25, multilingual-e5, GATE, RRF, bge reranker) and
#    compare it with Milestone 2's.
# 3. **Final answer generator (prompt v2.1)**: answer first, then cite; Arabic only; CJK tokens blocked while
#    decoding; one repair pass for empty, citation-only, Chinese or English output; free-form refusals parsed as
#    abstentions. Run on **dev first** (sanity check), then once on **test**, with three answer models:
#    **Qwen2.5-3B** (Milestone 2's model: the effect of the generator fixes alone), **Qwen2.5-7B** (a larger model of
#    the same family) and **Qwen3.5-4B**, the final system's answer model, chosen on dev in `06_Model_Comparison`
#    (Qwen3.5-9B and ALLaM-7B were also compared there). The 7B and 4B models need a GPU with ≥ 20 GB.
# 4. **Before/after table**, and a re-check of the 99 Milestone 2 failures.
#
# **Leakage note.** The generator fixes were motivated by test-set failures found in Milestone 2's error analysis. They
# are generic — output format and language, not content — and contain nothing from the evaluation set (the prompt's
# worked example was written by us). Every later choice was made on dev only: the retrieval fixes (rejected,
# `05_Retrieval_Fixes`) and the answer model (`06_Model_Comparison`). No setting is tuned here: the test set is run
# once, after the dev check.
#
# **Runtime.** Colab → *Runtime → Change runtime type → GPU* (L4 or A100 recommended: all three models run; a T4 runs
# the 3B model only). About 30–40 minutes on an L4 the first time; a re-run reads every answer from the Drive cache in
# seconds. Answers are written to the same cache the demo uses, so a test question asked in the demo with these
# settings returns exactly the evaluated answer.

# %% [markdown]
# ## 0. Setup

# %%
import json, os, shutil, subprocess, sys, time

IN_COLAB = "google.colab" in sys.modules
MOCK = bool(int(os.environ.get("BAYAN_MOCK", "0")))  # offline test with stand-in models (no GPU, no downloads)

# The final answer model (Qwen3.5) needs a recent transformers. Upgrading needs one restart, then Run all again.
from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
if "qwen3_5" not in CONFIG_MAPPING_NAMES and not MOCK:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers"], check=True)
    print("transformers was upgraded for Qwen3.5. The session restarts now — afterwards choose Runtime → Run all.")
    if IN_COLAB:
        os.kill(os.getpid(), 9)

if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    CACHE = "/content/drive/MyDrive/bayan_cache"
    os.makedirs(CACHE, exist_ok=True)
    os.environ["BAYAN_CACHE"] = CACHE
    REPO = "/content/bayan-arabic-pdf-qa"
    if os.path.isdir(f"{REPO}/.git"):
        subprocess.run(["git", "-C", REPO, "pull", "-q"], check=True)
    else:
        subprocess.run(["git", "clone", "-q", "--depth", "1",
                        "https://github.com/AhmedElkhateeb11/bayan-arabic-pdf-qa.git", REPO], check=True)
    PKGS = ["bm25s==0.2.14", "pymupdf==1.28.2", "wordfreq==3.1.1", "pypdf==6.21.2"]
    WHEELS = f"{CACHE}/wheels"
    os.makedirs(WHEELS, exist_ok=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--find-links", WHEELS, *PKGS], check=True)
else:
    REPO = next(p for p in [os.environ.get("BAYAN_ROOT", ""), os.getcwd(), os.path.dirname(os.getcwd())]
                if p and os.path.exists(os.path.join(p, "src", "bayan_pipeline.py")))
os.chdir(REPO)
sys.path.insert(0, os.path.join(REPO, "src"))

import nltk
import bayan_cache as bc
NLTK_DIR = os.path.join(bc.default_root(), "nltk_data")
os.makedirs(NLTK_DIR, exist_ok=True)
os.environ["NLTK_DATA"] = NLTK_DIR
nltk.data.path.insert(0, NLTK_DIR)  # registered first: newer NLTK only downloads into folders on its path
nltk.download("stopwords", download_dir=NLTK_DIR, quiet=True)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
import bayan_eval as be
import bayan_rag as rag
import bayan_pipeline as bpl

pd.set_option("display.max_colwidth", 90)
OUT = os.path.join(REPO, "results", "final")
os.makedirs(OUT, exist_ok=True)
print("repo:", REPO, "| cache:", bc.default_root(), "| mock:", MOCK)
print(subprocess.run(["git", "log", "-1", "--format=%h %ad %s", "--date=short"], capture_output=True, text=True).stdout)

# %% [markdown]
# ## 1. Evaluation set and the Milestone 2 split
# 300 verified questions (230 answerable, 70 unanswerable), split once in Milestone 2 into dev (90) and test (210),
# stratified by question type with seed 2026. The split is read from `data/eval/split_v1.csv`, so it is identical.

# %%
E = pd.DataFrame([json.loads(l) for l in open("data/eval/bayan_eval_v1_verified.jsonl", encoding="utf-8") if l.strip()])
E["answerable"] = E.answerable.astype(bool)
E["supporting_passage_ids"] = E.supporting_passage_ids.map(lambda v: list(v or []))
E["supporting_pages"] = E.supporting_pages.map(lambda v: list(v or []))
E = E.merge(pd.read_csv("data/eval/split_v1.csv"), on="question_id", how="left")
DEV = E[E.split == "dev"].reset_index(drop=True)
TEST = E[E.split == "test"].reset_index(drop=True)
assert (len(DEV), len(TEST)) == (90, 210) and (TEST.answerable.sum(), (~TEST.answerable).sum()) == (161, 49)
display(pd.crosstab(E.question_type, E.split, margins=True))

# %% [markdown]
# ## 2. Reproducing the Milestone 2 answer scores
# The saved Milestone 2 answers (`results/milestone2/answers_test.jsonl`, 5 configurations × 210 test questions) are
# re-scored from their raw text with the original metrics; every per-question score must equal the saved one, and
# the means must equal the numbers in the Milestone 2 report. **Numeral-aware** scores are added beside them: Arabic
# number words and Eastern Arabic digits are mapped to digits before comparing (“ستة أشهر” = “6 أشهر”); for answers
# without numbers the two scores are identical.

# %%
GOLD = E.set_index("question_id")


def score_rows(df):
    """Adds the answer metrics to rows with question_id, answer, abstained and cited (pages)."""
    out = []
    for r in df.itertuples():
        g = GOLD.loc[r.question_id]
        golds = [g.reference_answer]
        ok = bool(g.answerable)
        out.append({"EM": be.exact_match(r.answer, golds) if ok else np.nan,
                    "F1": be.token_f1(r.answer, golds) if ok else np.nan,
                    "answer_recall": be.answer_recall(r.answer, golds) if ok else np.nan,
                    "F1_num": be.token_f1_num(r.answer, golds) if ok else np.nan,
                    "recall_num": be.answer_recall_num(r.answer, golds) if ok else np.nan,
                    "citation_ok": (be.citation_correct(r.cited, g.supporting_pages) if ok and not r.abstained
                                    else np.nan)})
    s = pd.DataFrame(out, index=df.index)
    s["citation_ok"] = s.citation_ok.astype(float)
    return s


def summary(g):
    a = g[g.answerable]
    ab = be.abstention_scores(dict(zip(g.question_id, g.abstained)), dict(zip(g.question_id, g.answerable)))
    row = {"F1": a.F1.mean(), "F1 (numeral-aware)": a.F1_num.mean(), "answer recall": a.answer_recall.mean(),
           "recall (numeral-aware)": a.recall_num.mean(), "citation accuracy": a[~a.abstained].citation_ok.mean(),
           "abstention F1": ab["abstain_F1"], "false abstention": ab["false_abstention_rate"]}
    if "problem" in g:
        for p, name in [("empty", "citation-only / empty"), ("cjk", "Chinese/CJK"), ("latin", "mostly English")]:
            row[name] = int((g.problem == p).sum())
    return pd.Series(row)


M2 = pd.read_json("results/milestone2/answers_test.jsonl", lines=True, dtype={"question_id": str})
M2["cited"] = M2.cited.map(lambda v: list(v or []))
M2_SAVED = M2[["EM", "F1", "answer_recall", "citation_ok"]].copy()
M2 = pd.concat([M2.drop(columns=["EM", "F1", "answer_recall", "citation_ok"]), score_rows(M2)], axis=1)
for col in ["EM", "F1", "answer_recall", "citation_ok"]:
    assert np.allclose(M2[col].astype(float), M2_SAVED[col].astype(float), equal_nan=True), col

M2_TABLE = M2.groupby("config", sort=False).apply(summary)
REPORTED = {  # Milestone 2 report, Table E5 (test set)
    "G0 closed-book": (0.064, 0.076), "RAG-BM25 k=5": (0.203, 0.331), "RAG-Hybrid k=3": (0.255, 0.394),
    "RAG-Hybrid k=5": (0.259, 0.383), "RAG-Hybrid k=5 + threshold": (0.237, 0.347)}
for cfg, (f1, rec) in REPORTED.items():
    assert abs(M2_TABLE.loc[cfg, "F1"] - f1) < 5e-4 and abs(M2_TABLE.loc[cfg, "answer recall"] - rec) < 5e-4, cfg
assert abs(M2_TABLE.loc["RAG-Hybrid k=5", "abstention F1"] - 0.913) < 5e-4
assert abs(M2_TABLE.loc["RAG-Hybrid k=5", "false abstention"] - 0.043) < 5e-4
print("Milestone 2 answer scores reproduced exactly (per question and the reported means).")
display(M2_TABLE.style.format("{:.3f}"))
M2_TABLE.to_csv(os.path.join(OUT, "m2_reproduction_numeral_aware.csv"))

# %% [markdown]
# Numeral-aware scoring changes little (F1 +0.005 for RAG-Hybrid k = 5): few reference answers are numbers, and
# Milestone 2's low lexical scores come mostly from sentence-style answers, not from number formats.

# %% [markdown]
# ## 3. The final system
# `BayanQA` (`src/bayan_pipeline.py`) is the single code path used by both the demo and this evaluation. Models are
# loaded from the Drive cache (downloaded once); passage embeddings are Milestone 2's cached embeddings.

# %%
qa = bpl.BayanQA(llm=bpl.LLM_3B)
GPU_GB = qa.hw["gpu_gb"]
MODELS = [bpl.LLM_3B] + ([bpl.LLM_7B, bpl.LLM_FINAL] if (GPU_GB >= 20 or MOCK) else [])
BATCH = 16 if GPU_GB >= 40 else 8 if GPU_GB >= 20 else 4
print(json.dumps(qa.info(), ensure_ascii=False))
print("answer models to evaluate:", MODELS, "| batch:", BATCH)
if len(MODELS) == 1:
    print("This GPU has < 20 GB: only the 3B model is evaluated. Use an L4 or A100 runtime for the 7B and final models.")

# %% [markdown]
# ## 4. Retrieval: same as Milestone 2?
# The final system's retrieval is re-run on the test questions and scored on the 161 answerable ones. It should match
# Milestone 2 (M1 BM25 and M5 Hybrid + reranker); tiny differences can come from a different GPU type when encoding
# queries.

# %%
t0 = time.time()
RANK = {r: qa.retrieve(TEST.question.tolist(), r) for r in ("bm25", "hybrid")}
print(f"retrieval for {len(TEST)} test questions: {time.time() - t0:.0f}s (cached after the first run)")
ans_mask = TEST.answerable.values
gold_pid = {q: g for q, g, a in zip(TEST.question_id, TEST.supporting_passage_ids, ans_mask) if a}
M2_RET = pd.DataFrame({"M1 BM25 (baseline)": [0.522, 0.689, 0.764, 0.594, 0.598],
                       "M5 Hybrid + reranker": [0.758, 0.894, 0.925, 0.815, 0.805]},
                      index=["Recall@1", "Recall@5", "Recall@10", "MRR@10", "nDCG@10"]).T
rows = []
for name, r in [("M1 BM25 (baseline)", RANK["bm25"]), ("M5 Hybrid + reranker", RANK["hybrid"])]:
    runs = {q: [qa.pid[i] for i, _ in rk] for q, rk, a in zip(TEST.question_id, r, ans_mask) if a}
    s = be.retrieval_scores(runs, gold_pid)
    rows.append(pd.Series({m: s[m] for m in M2_RET.columns}, name=name))
RET = pd.concat({"final run": pd.DataFrame(rows), "Milestone 2": M2_RET}, axis=1)
display(RET.style.format("{:.3f}"))
RET.to_csv(os.path.join(OUT, "retrieval_check.csv"))
if not MOCK:
    diff = (pd.DataFrame(rows) - M2_RET).abs().max().max()
    print(f"largest difference from Milestone 2: {diff:.3f}", "(identical)" if diff < 5e-4 else "")

# %% [markdown]
# ## 5. Answering with the final generator — dev first, then test
# RAG-Hybrid with k = 5 passages (Milestone 2's best answering configuration) and prompt v2. For every answer the
# record keeps the first output, the problem that triggered a repair (if any) and the final output, so the effect of
# each fix is visible. Problems are counted on the **final** outputs: `citation-only / empty` (no Arabic answer
# text), `Chinese/CJK`, and `mostly English` (≥ 3 Latin words not found in the passages).


# %%
def run_split(df, model, split):
    qa.load_llm(model)
    t = time.time()
    res = qa.ask_batch(df.question.tolist(), k=5, retriever="hybrid", batch_size=BATCH)
    took = time.time() - t
    n_cached = sum(r["from_cache"] for r in res)
    rows = pd.DataFrame({
        "config": f"Final · RAG-Hybrid k=5 · {model.split('/')[-1]} · prompt {rag.PROMPT_VERSION}", "model": model, "split": split,
        "question_id": df.question_id.values, "question": df.question.values,
        "question_type": df.question_type.values, "answerable": df.answerable.values,
        "first_output": [r["first_output"] for r in res], "first_problem": [r["problem"] for r in res],
        "raw_output": [r["raw_output"] for r in res], "answer": [r["answer"] for r in res],
        "abstained": [r["abstained"] for r in res], "cited": [r["cited_pages"] for r in res],
        "retrieved_pages": [[f"{p['document_id']}:{p['page']}" for p in r["passages"]] for r in res],
        "problem": [rag.output_problem(r["raw_output"], [p["text"] for p in r["passages"]]) for r in res]})
    rows = pd.concat([rows, score_rows(rows)], axis=1)
    print(f"{model} · {split}: {len(df)} questions in {took:.0f}s ({n_cached} from the cache); "
          f"repaired {rows.first_problem.notna().sum()}, problems left {rows.problem.notna().sum()}")
    return rows


DEV_RUNS = {m: run_split(DEV, m, "dev") for m in MODELS}
DEV_TABLE = pd.DataFrame({DEV_RUNS[m].config[0]: summary(DEV_RUNS[m]) for m in MODELS}).T
display(DEV_TABLE.style.format("{:.3f}", subset=DEV_TABLE.columns[:7]).format("{:.0f}", subset=DEV_TABLE.columns[7:]))
for m in MODELS:
    left = DEV_RUNS[m][DEV_RUNS[m].problem.notna()]
    print(f"dev sanity check · {m}: {len(left)} problem outputs left after repair")
    if len(left):
        display(left[["question_id", "problem", "raw_output"]])

# %% [markdown]
# The dev check passes when no problem outputs are left. Only then is the test set run, once per model (the larger
# model first, as it is already loaded).

# %%
TEST_RUNS = {m: run_split(TEST, m, "test") for m in reversed(MODELS)}
TEST_RUNS = {m: TEST_RUNS[m] for m in MODELS}
FINAL = pd.concat(TEST_RUNS.values(), ignore_index=True)

# %% [markdown]
# ## 6. Before and after (test set, 210 questions)

# %%
m2_best = M2[M2.config == "RAG-Hybrid k=5"].copy()
top5 = {q: [qa.clean[i] for i, _ in r[:5]] for q, r in zip(TEST.question_id, RANK["hybrid"])}
m2_best["problem"] = [rag.output_problem(t, top5[q]) for q, t in zip(m2_best.question_id, m2_best.raw_output)]
m2_best["config"] = "Milestone 2 · RAG-Hybrid k=5 · Qwen2.5-3B-Instruct · prompt v1"
ALL = pd.concat([m2_best, FINAL], ignore_index=True)
TABLE = ALL.groupby("config", sort=False).apply(summary)
display(TABLE.style.format("{:.3f}", subset=TABLE.columns[:7]).format("{:.0f}", subset=TABLE.columns[7:]))
TABLE.to_csv(os.path.join(OUT, "before_after_test.csv"))

BY_TYPE = ALL[ALL.answerable].pivot_table(index="question_type", columns="config", values="F1_num", aggfunc="mean")
print("numeral-aware F1 by question type (answerable test questions):")
display(BY_TYPE.style.format("{:.3f}"))
BY_TYPE.to_csv(os.path.join(OUT, "f1_by_type_test.csv"))

# %%
short = {c: c.split(" · ")[0] + (" · " + c.split(" · ")[2] if c.startswith("Final") else "") for c in TABLE.index}
fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
TABLE.rename(index=short)[["F1 (numeral-aware)", "recall (numeral-aware)", "citation accuracy"]].plot.barh(
    ax=axes[0], color=["#1f5fad", "#9bb7d4", "#2c7a6e"])
axes[0].set_xlim(0, 1); axes[0].set_title("Answer quality (answerable test questions)"); axes[0].invert_yaxis()
TABLE.rename(index=short)[["citation-only / empty", "Chinese/CJK", "mostly English"]].plot.barh(
    ax=axes[1], color=["#b8893f", "#c44e52", "#9a9a9a"], stacked=True)
axes[1].set_title("Problem outputs (count of 210)"); axes[1].invert_yaxis(); axes[1].set_yticklabels([])
plt.tight_layout(); plt.savefig(os.path.join(OUT, "before_after_test.png"), dpi=160); plt.show()

# %% [markdown]
# ## 7. The 99 Milestone 2 failures, re-checked
# Milestone 2's error analysis (`data/eval/error_analysis_v1.csv`) assigned each failure of RAG-Hybrid k = 5 to one of
# nine categories. For each, the final system's answer is checked automatically:
#
# - **A** (citation-only / empty) and **B** (language drift): fixed when the final output has no format or language
#   problem; the table also shows whether the answer is now correct.
# - **H** (false abstention): fixed when the system now answers; **I** (answered an unanswerable question): fixed when
#   it now abstains.
# - **C–G** (retrieval miss, wrong evidence, incomplete list, off-target, metric artefact): an answer counts as correct
#   when its answer recall reaches 0.5 (Milestone 2's failure threshold); the numeral-aware score is shown too.
#   These are content errors the fixes were not designed for, so a sample is printed below for reading.

# %%
EA = pd.read_csv("data/eval/error_analysis_v1.csv", dtype={"question_id": str})
BEST_MODEL = MODELS[-1]
fin = TEST_RUNS[BEST_MODEL].set_index("question_id")
fin3 = TEST_RUNS[MODELS[0]].set_index("question_id")


def recheck(r, f):
    correct = bool(f.answer_recall >= 0.5) if GOLD.loc[r.question_id].answerable else None
    if r.category in ("A", "B"):
        fixed = bool(pd.isna(f.problem))
    elif r.category == "H":
        fixed = not f.abstained
    elif r.category == "I":
        fixed = bool(f.abstained)
    else:
        fixed = bool(correct)
    return fixed, correct


rows = []
for r in EA.itertuples():
    f, f3 = fin.loc[r.question_id], fin3.loc[r.question_id]
    fixed, correct = recheck(r, f)
    fixed3, _ = recheck(r, f3)
    rows.append({"question_id": r.question_id, "category": r.category, "category_name": r.category_name,
                 "expected": r.expected_answer, "m2_answer": r.actual_output, "final_answer": f.raw_output,
                 "final_abstained": f.abstained, "final_problem": f.problem, "final_recall": f.answer_recall,
                 "final_recall_num": f.recall_num, "fixed_3b": fixed3, "fixed": fixed, "correct_now": correct})
RE = pd.DataFrame(rows)
RE.to_csv(os.path.join(OUT, "m2_failures_recheck.csv"), index=False)
CAT = RE.groupby(["category", "category_name"]).agg(
    n=("fixed", "size"), fixed_3B=("fixed_3b", "sum"), fixed=("fixed", "sum"),
    correct_now=("correct_now", lambda s: int((s == True).sum())))  # noqa: E712 (None = unanswerable)
CAT.loc[("all", ""), :] = CAT.sum()
CAT = CAT.astype(int).rename(columns={"fixed": f"fixed ({BEST_MODEL.split('/')[-1]})",
                                      "fixed_3B": f"fixed ({MODELS[0].split('/')[-1]})"})
display(CAT)
CAT.to_csv(os.path.join(OUT, "m2_failures_by_category.csv"))

# %%
print(f"A sample of the content failures (categories C–I) with the {BEST_MODEL.split('/')[-1]} answer, for reading:")
sample = (RE[RE.category.isin(list("CDEFGHI"))].sample(frac=1, random_state=2026)
          .groupby("category").head(2).sort_values("category"))
for r in sample.itertuples():
    print(f"\n[{r.category}] {r.question_id} · {r.category_name}\n  expected:  {r.expected}\n"
          f"  M2:        {r.m2_answer}\n  final:     {r.final_answer}\n  fixed: {r.fixed} · recall {r.final_recall:.2f}")

# %% [markdown]
# ## 8. Saved results
# Everything is written to `results/final/` and, on Colab, copied to `MyDrive/bayan_results/final/` (the runtime's
# disk is erased when the session ends). Download that folder — or this notebook with its outputs
# (*File → Download → .ipynb*) — to put the results into the report and the repository.

# %%
for split, runs in [("dev", DEV_RUNS), ("test", TEST_RUNS)]:
    for m, df in runs.items():
        df.to_json(os.path.join(OUT, f"answers_{split}_{m.split('/')[-1]}.jsonl"), orient="records", lines=True,
                   force_ascii=False)
DEV_TABLE.to_csv(os.path.join(OUT, "final_dev.csv"))
with open(os.path.join(OUT, "run_info.json"), "w") as f:
    json.dump({**qa.info(), "models": MODELS, "batch": BATCH, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}, f,
              indent=1)
if IN_COLAB:
    dest = "/content/drive/MyDrive/bayan_results/final"
    shutil.copytree(OUT, dest, dirs_exist_ok=True)
    print("copied to", dest)
print(sorted(os.listdir(OUT)))
