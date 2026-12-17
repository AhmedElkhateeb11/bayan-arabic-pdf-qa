# %% [markdown]
# # Bayan (بيان) — retrieval fixes, checked on the dev split
#
# **Course:** Natural Language Processing — Egypt University of Informatics · **Instructor:** Dr. Mona Abdelazim
# **Team:** Ahmed ElKhateeb (23-101063) · Ahmed Sherif (23-101272)
#
# Milestone 2's error analysis found 16 test failures caused by retrieval: the supporting page was not among the 5
# passages given to the answer model. Seven were **multi-passage questions** (two or three facts on different pages,
# while the top 5 held pages about one part only), eight were single-page misses where other pages on the same topic
# ranked higher, and one was an incomplete relevance label. Two fixes target these:
#
# 1. **Question splitting.** The answer model splits a multi-part question into two or three short sub-questions
#    (a simple question is left as it is). Each sub-question is retrieved with the same M5 pipeline (BM25 + e5 + GATE,
#    RRF, bge reranker) and the rankings of the question and its sub-questions are fused with RRF (k = 20, equal
#    weights). Splits are cached, so a question is always searched the same way afterwards.
# 2. **Per-page cap.** At most 2 passages from the same PDF page stay near the top of the ranking; further passages of
#    that page move down, so the 5 passages given to the model cover more pages.
#
# **Protocol.** Only the **dev split** (90 questions, 69 answerable) is used here; the test questions are not loaded.
# Four settings are compared on retrieval metrics: M5 unchanged, M5 + cap, M5 + splitting, M5 + both. The decision
# rule is fixed before the results:
#
# > A fix is adopted only if, on the 69 answerable dev questions, **Full-Recall@5** (the share of a question's
# > supporting passages found in the top 5) improves over M5 **and Recall@5 does not fall**. If several settings qualify, the one with the highest
# > Full-Recall@5 is chosen, then the highest Recall@5, then the simpler one.
#
# If a fix is adopted, the final evaluation notebook is re-run once with it on test. With 69 answerable dev questions
# (9 multi-passage), one question is 1.4 points of Recall@5, so small differences are noise.
#
# **Runtime:** a GPU runtime (L4 recommended); about 10 minutes, the models are loaded from the Drive cache.

# %% [markdown]
# ## 0. Setup

# %%
import json, os, shutil, subprocess, sys, time

IN_COLAB = "google.colab" in sys.modules
MOCK = bool(int(os.environ.get("BAYAN_MOCK", "0")))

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
nltk.data.path.insert(0, NLTK_DIR)
nltk.download("stopwords", download_dir=NLTK_DIR, quiet=True)

import numpy as np
import pandas as pd
from IPython.display import display
import bayan_eval as be
import bayan_rag as rag
import bayan_pipeline as bpl

pd.set_option("display.max_colwidth", 120)
OUT = os.path.join(REPO, "results", "final")
os.makedirs(OUT, exist_ok=True)
print("repo:", REPO, "| cache:", bc.default_root(), "| mock:", MOCK)
print(subprocess.run(["git", "log", "-1", "--format=%h %ad %s", "--date=short"], capture_output=True, text=True).stdout)

# %% [markdown]
# ## 1. Dev questions only

# %%
E = pd.DataFrame([json.loads(l) for l in open("data/eval/bayan_eval_v1_verified.jsonl", encoding="utf-8") if l.strip()])
E["answerable"] = E.answerable.astype(bool)
E["supporting_passage_ids"] = E.supporting_passage_ids.map(lambda v: list(v or []))
E = E.merge(pd.read_csv("data/eval/split_v1.csv"), on="question_id", how="left")
DEV = E[E.split == "dev"].reset_index(drop=True)
del E  # the test questions are not used in this notebook
assert len(DEV) == 90 and DEV.answerable.sum() == 69
print(DEV.question_type.value_counts().to_dict())

# %% [markdown]
# ## 2. The system, with the larger answer model for splitting
# Qwen2.5-7B on a GPU with ≥ 20 GB (L4, A100), else Qwen2.5-3B. Splits are cached and reused by the demo and the
# final evaluation.

# %%
qa = bpl.BayanQA(llm=bpl.pick_llm(bpl.gpu_info()["gpu_gb"]), split=False, page_cap=None)
print(json.dumps(qa.info(), ensure_ascii=False))

# %% [markdown]
# ## 3. Which dev questions get split?

# %%
t0 = time.time()
SUBS = qa.split_questions(DEV.question.tolist())
print(f"split {len(DEV)} questions in {time.time() - t0:.0f}s")
DEV["subquestions"] = SUBS
DEV["n_sub"] = DEV.subquestions.map(len)
display(pd.crosstab(DEV.question_type, DEV.n_sub > 0, margins=True).rename(columns={True: "split", False: "simple"}))
for r in DEV[DEV.n_sub > 0].itertuples():
    print(f"\n{r.question_id} [{r.question_type}] {r.question}")
    for s in r.subquestions:
        print("   →", s)

# %% [markdown]
# ## 4. Retrieval metrics on the answerable dev questions
# Recall@k: at least one supporting passage is in the top k. **Full-Recall@k**: the share of a question's supporting
# passages found in the top k (Milestone 2's definition) — what a multi-passage question needs, since the answer needs
# every part. MRR@10 and nDCG@10 as in Milestone 2.

# %%
SETTINGS = {"M5 (Milestone 2)": dict(split=False, page_cap=None),
            "M5 + per-page cap": dict(split=False, page_cap=bpl.PAGE_CAP),
            "M5 + question splitting": dict(split=True, page_cap=None),
            "M5 + splitting + cap": dict(split=True, page_cap=bpl.PAGE_CAP)}
A = DEV[DEV.answerable].reset_index(drop=True)
RANKS, ROWS, PERQ = {}, [], {}
for name, cfg in SETTINGS.items():
    t = time.time()
    RANKS[name] = qa.retrieve(DEV.question.tolist(), "hybrid", **cfg)
    rk = [RANKS[name][i] for i in DEV.index[DEV.answerable]]
    per = []
    for r, gold, typ in zip(rk, A.supporting_passage_ids, A.question_type):
        ids = [qa.pid[i] for i, _ in r]
        per.append({"type": typ, "Recall@1": be.recall_at_k(ids, gold, 1), "Recall@5": be.recall_at_k(ids, gold, 5),
                    "Recall@10": be.recall_at_k(ids, gold, 10), "Full-Recall@5": be.full_recall_at_k(ids, gold, 5),
                    "Full-Recall@10": be.full_recall_at_k(ids, gold, 10), "MRR@10": be.mrr_at_k(ids, gold, 10),
                    "nDCG@10": be.ndcg_at_k(ids, gold, 10)})
    PERQ[name] = pd.DataFrame(per)
    ROWS.append(PERQ[name].drop(columns="type").mean().rename(name))
    print(f"{name}: {time.time() - t:.0f}s")
RES = pd.DataFrame(ROWS)
display(RES.style.format("{:.3f}").highlight_max(axis=0, color="#cfe8d5"))

BY_TYPE = pd.concat({n: d.groupby("type")[["Recall@5", "Full-Recall@5"]].mean() for n, d in PERQ.items()}, axis=1)
print("by question type (answerable dev questions):")
display(BY_TYPE.style.format("{:.3f}"))

# %% [markdown]
# ## 5. Decision (rule fixed in the introduction)

# %%
base = RES.loc["M5 (Milestone 2)"]
qualify = [n for n in RES.index[1:] if RES.loc[n, "Full-Recall@5"] > base["Full-Recall@5"] + 1e-9
           and RES.loc[n, "Recall@5"] >= base["Recall@5"] - 1e-9]
order = list(SETTINGS)
if qualify:
    chosen = sorted(qualify, key=lambda n: (-RES.loc[n, "Full-Recall@5"], -RES.loc[n, "Recall@5"], order.index(n)))[0]
else:
    chosen = "M5 (Milestone 2)"
cfg = SETTINGS[chosen]
SETTING = "+".join(x for x, on in (("split", cfg["split"]), ("cap", cfg["page_cap"])) if on) or "r1"
print("qualifying settings:", qualify or "none")
print(f"DECISION: {chosen}  →  BAYAN_RETRIEVAL={SETTING}  (cache tag {bpl.retrieval_tag(**cfg)})")
print("Δ vs M5:", {m: round(RES.loc[chosen, m] - base[m], 3) for m in ["Recall@1", "Recall@5", "Full-Recall@5", "MRR@10"]})

# %% [markdown]
# ## 6. Which dev questions changed?
# Answerable dev questions whose Recall@5 or Full-Recall@5 differs between M5 and each fix.

# %%
for name in list(SETTINGS)[1:]:
    d = PERQ[name][["Recall@5", "Full-Recall@5"]] - PERQ["M5 (Milestone 2)"][["Recall@5", "Full-Recall@5"]]
    gained = A.question_id[(d > 0).any(axis=1)].tolist()
    lost = A.question_id[(d < 0).any(axis=1)].tolist()
    print(f"{name}: better on {len(gained)} {gained} · worse on {len(lost)} {lost}")

# %% [markdown]
# ## 7. Saved results

# %%
RES.to_csv(os.path.join(OUT, "retrieval_fixes_dev.csv"))
BY_TYPE.to_csv(os.path.join(OUT, "retrieval_fixes_dev_by_type.csv"))
DEV[["question_id", "question_type", "question", "subquestions"]].to_json(
    os.path.join(OUT, "subquestions_dev.jsonl"), orient="records", lines=True, force_ascii=False)
with open(os.path.join(OUT, "retrieval_fixes_decision.json"), "w") as f:
    json.dump({"chosen": chosen, "BAYAN_RETRIEVAL": SETTING, "tag": bpl.retrieval_tag(**cfg), "qualifying": qualify,
               "split_model": qa.llm, "dev_metrics": RES.round(4).to_dict(orient="index")}, f, ensure_ascii=False,
              indent=1)
if IN_COLAB:
    shutil.copytree(OUT, "/content/drive/MyDrive/bayan_results/final", dirs_exist_ok=True)
    print("copied to /content/drive/MyDrive/bayan_results/final")
print(sorted(f for f in os.listdir(OUT) if "retrieval_fixes" in f or "subquestions" in f))
