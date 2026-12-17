# %% [markdown]
# # Bayan (بيان) — answer model comparison on the dev split
#
# **Course:** Natural Language Processing — Egypt University of Informatics · **Instructor:** Dr. Mona Abdelazim
# **Team:** Ahmed ElKhateeb (23-101063) · Ahmed Sherif (23-101272)
#
# Testing the demo showed answer errors where retrieval had done its job — the evidence was among the 5 passages —
# but the answer model declined to answer, reversed a comparison, or slipped into English. This notebook checks whether
# a newer or Arabic-centred answer model does better, with everything else fixed (M5 retrieval, k = 5, prompt v2.1,
# CJK tokens blocked, repair pass):
#
# | Model | Size | Why it is a candidate |
# |---|---|---|
# | Qwen/Qwen2.5-7B-Instruct | 7.6B | the current answer model |
# | Qwen/Qwen3.5-9B | 9B (its vision encoder is not loaded on the GPU) | newer generation of the same family; thinking mode off |
# | Qwen/Qwen3.5-4B | 4B | newer generation, half the size of the current model |
# | humain-ai/ALLaM-7B-Instruct-preview | 7B | trained for Arabic (SDAIA / HUMAIN) |
#
# **Protocol.** Only the **dev split** (90 questions: 69 answerable, 21 unanswerable); the test questions are not
# loaded. Retrieval is Milestone 2's M5, read from the cache, so only the answer model changes. The decision rule is
# fixed before the results:
#
# > A candidate replaces Qwen2.5-7B only if, on dev: (1) numeral-aware **answer recall** is at least **0.03** higher;
# > (2) **abstention F1** is at most 0.03 lower and the **false-abstention rate** at most 0.03 higher; (3) numeral-aware
# > **F1** is at most 0.02 lower (better answers, not just longer ones); (4) **no** citation-only, Chinese or English
# > outputs are left; (5) one question takes at most **15 s** on this GPU; (6) it fits on the GPU **together with** the
# > retrieval models (peak memory + 2.5 GB within the card). If several qualify, the one with the highest answer recall.
#
# Five questions asked in the demo (not in the evaluation set) are answered by every model at the end, for reading
# only; they are not part of the decision.
#
# **Runtime:** L4 or A100 GPU (≥ 20 GB). About 30–45 minutes the first time (three models are downloaded, ~43 GB;
# they are **not** saved to Drive unless chosen later). The current model's answers come from the Drive cache.

# %% [markdown]
# ## 0. Setup

# %%
import json, os, shutil, subprocess, sys, time

IN_COLAB = "google.colab" in sys.modules
MOCK = bool(int(os.environ.get("BAYAN_MOCK", "0")))

# Qwen3.5 needs a recent transformers; Colab's may be older. Upgrading needs one restart, then Run all again.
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
    PKGS = ["bm25s==0.2.14", "pymupdf==1.28.2", "wordfreq==3.1.1", "pypdf==6.21.2",
            "sentencepiece==0.2.2"]  # 0.2.3 needs protobuf ≥ 7.36 (Colab has 6.33): ALLaM's tokenizer would not load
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
import transformers
from IPython.display import display
import bayan_eval as be
import bayan_rag as rag
import bayan_pipeline as bpl

pd.set_option("display.max_colwidth", 140)
OUT = os.path.join(REPO, "results", "final")
os.makedirs(OUT, exist_ok=True)
print("repo:", REPO, "| cache:", bc.default_root(), "| transformers", transformers.__version__, "| mock:", MOCK)
print(subprocess.run(["git", "log", "-1", "--format=%h %ad %s", "--date=short"], capture_output=True, text=True).stdout)

# %% [markdown]
# ## 1. Dev questions and scoring (as in the final evaluation)

# %%
E = pd.DataFrame([json.loads(l) for l in open("data/eval/bayan_eval_v1_verified.jsonl", encoding="utf-8") if l.strip()])
E["answerable"] = E.answerable.astype(bool)
E["supporting_pages"] = E.supporting_pages.map(lambda v: list(v or []))
E = E.merge(pd.read_csv("data/eval/split_v1.csv"), on="question_id", how="left")
DEV = E[E.split == "dev"].reset_index(drop=True)
del E  # the test questions are not used in this notebook
assert len(DEV) == 90 and DEV.answerable.sum() == 69
GOLD = DEV.set_index("question_id")


def score_rows(df):
    out = []
    for r in df.itertuples():
        g = GOLD.loc[r.question_id]
        golds, ok = [g.reference_answer], bool(g.answerable)
        out.append({"F1": be.token_f1(r.answer, golds) if ok else np.nan,
                    "F1_num": be.token_f1_num(r.answer, golds) if ok else np.nan,
                    "answer_recall": be.answer_recall(r.answer, golds) if ok else np.nan,
                    "recall_num": be.answer_recall_num(r.answer, golds) if ok else np.nan,
                    "citation_ok": (float(be.citation_correct(r.cited, g.supporting_pages)) if ok and not r.abstained
                                    and be.citation_correct(r.cited, g.supporting_pages) is not None else np.nan)})
    return pd.DataFrame(out, index=df.index)


def summary(g):
    a = g[g.answerable]
    ab = be.abstention_scores(dict(zip(g.question_id, g.abstained)), dict(zip(g.question_id, g.answerable)))
    return pd.Series({"answer recall (num)": a.recall_num.mean(), "F1 (num)": a.F1_num.mean(),
                      "F1": a.F1.mean(), "citation accuracy": a[~a.abstained].citation_ok.mean(),
                      "abstention F1": ab["abstain_F1"], "false abstention": ab["false_abstention_rate"],
                      "problem outputs": int(g.problem.notna().sum()), "repaired": int(g.first_problem.notna().sum())})


# %% [markdown]
# ## 2. The system with the current model; retrieval models in CPU memory
# The dev rankings were computed and cached by the final evaluation run, so e5, GATE and the reranker are not needed
# on the GPU here; this leaves the whole GPU to the answer model being tested.

# %%
CURRENT = bpl.LLM_7B
CANDIDATES = [CURRENT, "Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-4B", "humain-ai/ALLaM-7B-Instruct-preview"]
qa = bpl.BayanQA(llm=CURRENT, split=False, page_cap=None, retrieval_device="cpu")
GPU_GB = qa.hw["gpu_gb"]
print(json.dumps(qa.info(), ensure_ascii=False))
assert GPU_GB >= 20 or MOCK, "This comparison needs an L4 or A100 GPU (≥ 20 GB): Runtime → Change runtime type."
t0 = time.time()
qa.retrieve(DEV.question.tolist(), "hybrid")
print(f"dev rankings: {time.time() - t0:.1f}s (from the cache when it is fast)")

DEMO_QS = [  # asked in the demo; for reading only, not part of the decision
    ("ما الفئات الثلاث التي يذكرها كتيب «ما هي الملكية الفكرية؟» ضمن المستفيدين من الحقوق المرتبطة بحق المؤلف؟",
     "فنانو الأداء ومنتجو التسجيلات الصوتية وهيئات البث (WIPO 450، ص 20)"),
    ("شركة سجّلت علامة تجارية وحصلت على براءة. قارن مدة الحماية المعتادة لكل منهما، وأيهما يقبل التجديد بلا حد زمني؟",
     "العلامة 10 سنوات تُجدَّد بلا حد؛ البراءة 20 سنة لا تُجدَّد"),
    ("في نشاط «التحرك خطوة إلى الأمام» للتدريب على التواصل الجيد، ماذا يفعل المتسابق وزملاؤه إذا أخطأ في الإجابة؟",
     "يرجع خطوة إلى الخلف ويحاول باقي أفراد فريقه الإجابة"),
    ("ما خوارزمية التشفير التي يستخدمها نظام Osiris الهولندي لحماية بلاغات السل؟",
     "غير موجودة في الوثائق: يجب الامتناع"),
    ("ما قواعد احتساب التسلل شبه الآلي في مباريات كأس العالم لكرة القدم ٢٠٢٢؟",
     "خارج الوثائق: يجب الامتناع"),
]

# %% [markdown]
# ## 3. Answering the dev questions with each model

# %%
import torch

RUNS, INFO, DEMO = {}, {}, {}
for m in CANDIDATES:
    short = m.split("/")[-1]
    try:
        t = time.time()
        qa.load_llm(m, keep_on_drive=(m == CURRENT))
        load_s = time.time() - t
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        bs = 4 if "9B" in m else 8
        t = time.time()
        res = qa.ask_batch(DEV.question.tolist(), k=5, retriever="hybrid", batch_size=bs)
        gen_s = time.time() - t
        t = time.time()   # one question on its own, not from the cache: what a demo user waits
        qa.ask(DEMO_QS[0][0], use_cache=False)
        one_s = time.time() - t
        peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        rows = pd.DataFrame({
            "model": short, "question_id": DEV.question_id, "question_type": DEV.question_type,
            "answerable": DEV.answerable, "answer": [r["answer"] for r in res],
            "abstained": [r["abstained"] for r in res], "cited": [r["cited_pages"] for r in res],
            "raw_output": [r["raw_output"] for r in res], "first_output": [r["first_output"] for r in res],
            "first_problem": [r["problem"] for r in res],
            "problem": [rag.output_problem(r["raw_output"], [p["text"] for p in r["passages"]]) for r in res],
            "from_cache": [r["from_cache"] for r in res]})
        RUNS[short] = pd.concat([rows, score_rows(rows)], axis=1)
        DEMO[short] = [qa.ask(q)["raw_output"] for q, _ in DEMO_QS]
        INFO[short] = {"status": "ok", "load_s": round(load_s), "dev_s": round(gen_s),
                       "cached": int(rows.from_cache.sum()), "one_question_s": round(one_s, 1),
                       "peak_gpu_gb": round(peak, 1)}
        print(f"{short}: loaded in {load_s:.0f}s, 90 dev questions in {gen_s:.0f}s "
              f"({INFO[short]['cached']} from the cache), one question {one_s:.1f}s, peak GPU {peak:.1f} GB")
    except Exception as e:
        INFO[short] = {"status": f"failed: {type(e).__name__}: {str(e)[:300]}"}
        print(f"{short}: FAILED — {INFO[short]['status']}")
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

# %% [markdown]
# ## 4. Results and decision (rule fixed in the introduction)

# %%
TABLE = pd.DataFrame({k: summary(v) for k, v in RUNS.items()}).T
TABLE = TABLE.join(pd.DataFrame(INFO).T[["one_question_s", "peak_gpu_gb"]], how="left")
display(TABLE.style.format("{:.3f}", subset=TABLE.columns[:6])
        .format("{:.0f}", subset=["problem outputs", "repaired"]).format("{:.1f}", subset=["one_question_s", "peak_gpu_gb"]))
failed = {k: v["status"] for k, v in INFO.items() if v["status"] != "ok"}
if failed:
    print("not evaluated:", failed)

cur = TABLE.loc[CURRENT.split("/")[-1]]
GPU_TOTAL = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 99
checks = {}
for name, r in TABLE.drop(index=cur.name).iterrows():
    checks[name] = {
        "recall +0.03": r["answer recall (num)"] >= cur["answer recall (num)"] + 0.03,
        "abstention F1 −0.03": r["abstention F1"] >= cur["abstention F1"] - 0.03,
        "false abst. +0.03": r["false abstention"] <= cur["false abstention"] + 0.03,
        "F1 −0.02": r["F1 (num)"] >= cur["F1 (num)"] - 0.02,
        "no problem outputs": r["problem outputs"] == 0,
        "≤ 15 s": r["one_question_s"] <= 15,
        "fits with retrieval": r["peak_gpu_gb"] + 2.5 <= GPU_TOTAL - 0.5}
CHECKS = pd.DataFrame(checks).T
display(CHECKS)
qualify = [n for n, c in checks.items() if all(c.values())]
chosen = max(qualify, key=lambda n: TABLE.loc[n, "answer recall (num)"]) if qualify else cur.name
print("qualifying:", qualify or "none")
print("DECISION:", chosen, "(keep the current model)" if chosen == cur.name else "(replaces the current model)")

# %%
print("numeral-aware answer recall by question type (answerable dev questions):")
display(pd.DataFrame({k: v[v.answerable].groupby("question_type").recall_num.mean() for k, v in RUNS.items()})
        .style.format("{:.3f}"))

# %% [markdown]
# ## 5. The demo questions, side by side (for reading only)

# %%
for i, (q, expected) in enumerate(DEMO_QS):
    print(f"\n### {q}\n    expected: {expected}")
    for name, outs in DEMO.items():
        print(f"  {name:28} {outs[i][:260]}")

# %% [markdown]
# ## 6. Saved results

# %%
TABLE.to_csv(os.path.join(OUT, "model_comparison_dev.csv"))
CHECKS.to_csv(os.path.join(OUT, "model_comparison_checks.csv"))
pd.concat(RUNS.values()).to_json(os.path.join(OUT, "model_comparison_dev_answers.jsonl"), orient="records",
                                 lines=True, force_ascii=False)
with open(os.path.join(OUT, "model_comparison_decision.json"), "w") as f:
    json.dump({"chosen": chosen, "current": cur.name, "qualifying": qualify, "info": INFO,
               "demo_answers": {k: dict(zip([q for q, _ in DEMO_QS], v)) for k, v in DEMO.items()},
               "transformers": transformers.__version__}, f, ensure_ascii=False, indent=1)
if IN_COLAB:
    shutil.copytree(OUT, "/content/drive/MyDrive/bayan_results/final", dirs_exist_ok=True)
    print("copied to /content/drive/MyDrive/bayan_results/final")
print(sorted(f for f in os.listdir(OUT) if f.startswith("model_comparison")))
