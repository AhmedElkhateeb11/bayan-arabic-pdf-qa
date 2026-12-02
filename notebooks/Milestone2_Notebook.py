# %% [markdown]
# # Bayan (بيان): Arabic PDF Question Answering — Milestone 2
# ## Model development, experimental evaluation and error analysis
#
# | | |
# |---|---|
# | Course | Natural Language Processing Course — Dr. Mona Abdelazim |
# | Team | Ahmed ElKhateeb (23-101063), Ahmed Sherif (23-101272) |
# | Repository | https://github.com/AhmedElkhateeb11/bayan-arabic-pdf-qa |
# | Corpus | Bayan corpus v1 — 24 Arabic PDFs, 6,729 passages (Milestone 1) |
#
# **How to run:** Google Colab → *Runtime → Change runtime type → GPU* → *Run all*. The notebook clones the
# repository, loads the processed passages and the verified evaluation set, builds every retriever, runs the five
# experiments and the answer generator, and exports the failure cases. Embeddings and generated answers are cached on
# Google Drive, so an interrupted run resumes where it stopped.
#
# **The outputs below come from one run on a Colab T4 GPU (16 GB).** On a GPU under 20 GB the notebook uses
# `Qwen/Qwen2.5-3B-Instruct` as the answer model (7B otherwise), so the reported answers are from the 3B model.
# Retrieval took about 2 minutes for the test set; answer generation about 1.9 hours on the T4 (5 configurations ×
# 210 questions). Decoding is greedy, so a re-run on the same GPU type reproduces the same answers.
#
# **Contents.** 1 Setup · 2 Data and evaluation protocol · 3 Metrics · 4 Models · 5 Hyperparameter tuning (dev) ·
# 6 Experiments E1–E5 · 7 Comparative analysis · 8 Failure cases · 9 Conclusions · 10 References · 11 Contributions

# %% [markdown]
# ## 1. Setup

# %%
import importlib.util, os, subprocess, sys
PKGS = {"bm25s": "bm25s==0.2.14", "sentence_transformers": "sentence-transformers>=3.0",
        "transformers": "transformers>=4.45", "accelerate": "accelerate", "pypdf": "pypdf==6.21.2",
        "wordfreq": "wordfreq==3.1.1", "nltk": "nltk", "pyarrow": "pyarrow", "sklearn": "scikit-learn"}
missing = [p for m, p in PKGS.items() if importlib.util.find_spec(m) is None]
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)

# %%
import json, re, time, random, collections
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less GPU memory fragmentation
# Colab's pre-installed JAX would otherwise reserve 75 % of the GPU as soon as bm25s is imported (see bayan_retrieval).
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

REPO_URL = "https://github.com/AhmedElkhateeb11/bayan-arabic-pdf-qa.git"

def find_root():
    for c in [os.environ.get("BAYAN_ROOT", ""), os.getcwd(), os.path.dirname(os.getcwd()), os.path.join(os.getcwd(), "bayan-arabic-pdf-qa")]:
        if os.path.exists(os.path.join(c, "src", "bayan_retrieval.py")):
            return os.path.abspath(c)
    return None

ROOT = find_root()
if ROOT is None:
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, "bayan-arabic-pdf-qa"], check=True)
    ROOT = os.path.abspath("bayan-arabic-pdf-qa")
elif "google.colab" in sys.modules and os.path.isdir(os.path.join(ROOT, ".git")):
    subprocess.run(["git", "-C", ROOT, "pull", "-q"], check=False)  # a reused runtime gets the latest code
sys.path.insert(0, os.path.join(ROOT, "src"))
import bayan_preprocess as bp
import bayan_eval as be
import bayan_retrieval as br
import bayan_rag as rag

# Offline test mode replaces the neural models with cheap stand-ins so the notebook logic can be checked
# without a GPU. It is OFF for every reported result.
MOCK = os.environ.get("BAYAN_MOCK") == "1"
SEED = 2026
random.seed(SEED); np.random.seed(SEED)
# In Colab, embeddings and generated answers are cached on Google Drive (asks for Drive access once), so a crashed or
# restarted run resumes where it stopped instead of starting over. Set to False to keep everything in the runtime.
USE_DRIVE_CACHE = "google.colab" in sys.modules and not MOCK
CACHE = os.path.join(ROOT, "cache")
if USE_DRIVE_CACHE:
    from google.colab import drive
    drive.mount("/content/drive")
    CACHE = "/content/drive/MyDrive/bayan_cache"
os.makedirs(CACHE, exist_ok=True)
OUT = os.path.join(ROOT, "results"); os.makedirs(OUT, exist_ok=True)

DEVICE = "cpu"
GPU_GB = 0.0
if not MOCK:
    import torch
    if torch.cuda.is_available():
        DEVICE = "cuda"
        GPU_GB = torch.cuda.get_device_properties(0).total_memory / 1e9
        print("GPU:", torch.cuda.get_device_name(0), f"{GPU_GB:.0f} GB")
print("root:", ROOT, "| device:", DEVICE, "| mock:", MOCK)
pd.set_option("display.max_colwidth", 90)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

# %% [markdown]
# ## 2. Data and evaluation protocol
#
# **Corpus.** The 6,729 passages of corpus v1 with the three views built in Milestone 1 (`scripts/build_views.py`):
# `clean_text` (for embeddings, reranking and answer generation), `retrieval_text` (orthographically normalised) and
# `tfidf_text` (normalised, stop words removed, ARLSTem light stemming — for BM25 and TF-IDF). A second table cuts the
# same pages into 60-word passages for the granularity experiment (E4).
#
# **Evaluation set.** About 300 Arabic questions written by a *different* AI model from the corpus alone (so the
# system builders did not write their own test), then checked one by one against the text of its supporting passages (for unanswerable
# questions, the key terms were searched across all 6,729 passages). The check was done by an AI model (Claude), a
# different model from the one that drafted the set: 292 questions accepted, 8 edited, none rejected
# (`data/eval/README.md`, reasons in `reviewer_notes`). Every question has a reference answer, exact answer spans, supporting passage IDs
# and pages, a type (factoid, explanation, numeric, list, multi-passage, unanswerable) and an answerability label.
#
# **Split and leakage control.** The verified set is split once, stratified by question type, into a **development**
# set (30 %) and a **test** set (70 %) with a fixed seed. Every tuned choice — BM25 k1 and b, the RRF constant and
# lexical weight, and the abstention threshold — is made on the development set only; the reranking depth (50) was
# fixed in advance. All models are compared on the **same test set**,
# which is used only for the final numbers. The corpus itself is not trained on: all models are pretrained or
# unsupervised, so there is no training data to leak.

# %%
P = pd.read_parquet(os.path.join(ROOT, "data", "processed", "passages_v1_processed.parquet"))
P60 = pd.read_parquet(os.path.join(ROOT, "data", "processed", "passages_60w_processed.parquet"))
for df in (P, P60):
    df["page_key"] = df.document_id + ":" + df.pdf_page.astype(str)
PID = P.passage_id.tolist(); PAGE = P.page_key.tolist(); PAGE60 = P60.page_key.tolist()
GROUP_OF_DOC = dict(zip(P.document_id, P.publisher_group))
print(f"passages: {len(P):,} (120-word) | {len(P60):,} (60-word)")

EVAL_PATH = os.environ.get("BAYAN_EVAL", os.path.join(ROOT, "data", "eval", "bayan_eval_v1_verified.jsonl"))
E = pd.DataFrame([json.loads(l) for l in open(EVAL_PATH, encoding="utf-8") if l.strip()])
E["answerable"] = E.answerable.astype(bool)
E["supporting_passage_ids"] = E.supporting_passage_ids.map(lambda v: list(v or []))
E["supporting_pages"] = E.supporting_pages.map(lambda v: list(v or []))
E["gold_spans"] = E.answer_spans.map(lambda v: [s["text"] if isinstance(s, dict) else str(s) for s in (v or [])])
E["document_id"] = E.supporting_passage_ids.map(lambda v: v[0].rsplit("_p", 1)[0] if v else None)
E["publisher_group"] = E.document_id.map(GROUP_OF_DOC).fillna("none (unanswerable)")
assert set(p for v in E.supporting_passage_ids for p in v) <= set(PID), "unknown supporting passage"

# stratified dev/test split (fixed seed), saved so the split is auditable
split_path = os.path.join(OUT if MOCK else os.path.join(ROOT, "data", "eval"), "split_v1.csv")
os.makedirs(os.path.dirname(split_path), exist_ok=True)
rng = np.random.RandomState(SEED)
dev_ids = []
for t, g in E.groupby("question_type"):
    ids = sorted(g.question_id)
    rng.shuffle(ids)
    dev_ids += ids[: round(0.3 * len(ids))]
E["split"] = np.where(E.question_id.isin(dev_ids), "dev", "test")
if os.path.exists(split_path):
    saved = pd.read_csv(split_path).set_index("question_id").split
    assert saved.reindex(E.question_id).tolist() == E.split.tolist(), "split differs from the saved split"
else:
    E[["question_id", "split"]].to_csv(split_path, index=False)
DEV, TEST = E[E.split == "dev"].copy(), E[E.split == "test"].copy()
assert not set(DEV.question_id) & set(TEST.question_id)
display(pd.crosstab(E.question_type, E.split, margins=True))

# %% [markdown]
# ## 3. Metrics and why they fit this task
#
# | Stage | Metric | Why it fits |
# |---|---|---|
# | Retrieval | **Recall@k** (k = 1, 5, 10): a supporting passage is in the top k | The answerer reads only the top k passages, so a miss here caps answer quality |
# | Retrieval | **MRR@10** | Rewards putting the supporting passage first, which matters when k is small |
# | Retrieval | **nDCG@10** | Rank-aware and handles several relevant passages (multi-passage questions) |
# | Retrieval | **Precision@5**, **Full-Recall@10** | Share of useful passages in the context; whether *all* supporting passages are found |
# | Answer | **Exact Match**, **token F1** (Arabic-normalised: diacritics, alef/ya/ta-marbuta, article ال) | Standard SQuAD/ARCD/MLQA answer-overlap metrics |
# | Answer | **Answer recall** (share of the reference answer's words found in the generated answer) | Generated answers are sentences; this checks the answer is *in* them |
# | Answer | **Citation accuracy** (a cited page is a supporting page) | The project's promise is a verifiable page citation |
# | Answer | **Abstention precision / recall / F1**, false-abstention rate | RQ3: decline unanswerable questions without refusing answerable ones |
#
# Retrieval metrics are computed on answerable questions (unanswerable ones have no relevant passage). Passage-level
# relevance uses the supporting passage IDs; page-level relevance (E4) uses `document_id:page`.

# %%
def run_ids(rankings, ids=PID):
    return [[ids[i] for i, _ in r] for r in rankings]

def retrieval_table(name, rankings, df, page_level=False, page_ids=None):
    """Mean retrieval metrics for the answerable questions of df. rankings are aligned with df rows."""
    m = df.answerable.values
    if page_level:
        runs = {q: be.dedupe([page_ids[i] for i, _ in r]) for q, r, a in zip(df.question_id, rankings, m) if a}
        gold = {q: g for q, g, a in zip(df.question_id, df.supporting_pages, m) if a}
    else:
        runs = {q: [PID[i] for i, _ in r] for q, r, a in zip(df.question_id, rankings, m) if a}
        gold = {q: g for q, g, a in zip(df.question_id, df.supporting_passage_ids, m) if a}
    s = be.retrieval_scores(runs, gold)
    return pd.Series(s, name=name)

def per_query_hits(rankings, df, k=5):
    return [be.recall_at_k([PID[i] for i, _ in r], g, k) if a else np.nan
            for r, g, a in zip(rankings, df.supporting_passage_ids, df.answerable)]

# %% [markdown]
# ## 4. Models and configurations
#
# All models rank the same 6,729 passages. Two are traditional lexical models (baseline), two are pretrained neural
# embedding models, and one is an advanced multi-stage retrieval pipeline. A generative answerer is then put on top.
#
# | ID | Model | Type | Input view | Main settings | Rationale |
# |---|---|---|---|---|---|
# | **M1** | BM25 (Okapi; `bm25s`) | **Baseline**, lexical | TF-IDF view | k1, b tuned on dev | Standard, strong keyword baseline for QA retrieval; fast, no GPU |
# | **M2** | TF-IDF cosine (scikit-learn) | Traditional, lexical | TF-IDF view | word 1–2-grams, sublinear tf | Second traditional representation (vector space); bigrams catch phrases |
# | **M3** | `intfloat/multilingual-e5-large` | Neural embedding, multilingual (560M) | clean view | `query:`/`passage:` prefixes, cosine, max 512 tokens | Strong multilingual retriever trained for retrieval; handles paraphrase |
# | **M4** | `Omartificial-Intelligence-Space/GATE-AraBert-v1` | Neural embedding, Arabic-specific (135M) | clean view | mean pooling, cosine, max 512 tokens | Arabic-only model trained with Matryoshka + hybrid loss on Arabic NLI/STS; tests whether language-specific beats multilingual |
# | **M5** | Hybrid: RRF(BM25, M3, M4) → `BAAI/bge-reranker-v2-m3` | **Advanced** retrieval | both | RRF k and lexical weight tuned on dev (k = 20, weight 1); reranks the fused top 50 | Fusion combines exact-term and semantic evidence; a cross-encoder reads question and passage together |
# | **G** | `Qwen/Qwen2.5-7B-Instruct`, or `Qwen2.5-3B-Instruct` on a GPU under 20 GB (**3B in the reported run**) | Generative LLM (RAG) | top-k clean passages | greedy, ≤ 200 new tokens, Arabic prompt, numbered-passage citations | Open, reproducible, Arabic-capable; answers only from passages and abstains otherwise |
# | **G0** | Same LLM, closed-book | Answer baseline | question only | as G | Measures what retrieval adds and how often the LLM hallucinates |

# %%
t0 = time.time()
DOC_TOKENS = [t.split() for t in P.tfidf_text]
m2 = br.TfidfRetriever(DOC_TOKENS, bp.tfidf_tokens, ngram_range=(1, 2), sublinear_tf=True)
print(f"M2 TF-IDF: {m2.X.shape[1]:,} features ({time.time()-t0:.0f}s)")

class MockDense:
    """Offline stand-in for a dense model (character n-gram TF-IDF); used only when BAYAN_MOCK=1."""
    def __init__(self, texts):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), sublinear_tf=True, min_df=2)
        self.X = self.v.fit_transform(texts)
    def search(self, queries, k=100):
        S = (self.v.transform(queries) @ self.X.T).toarray()
        return [br._topk(S[i], k) for i in range(len(queries))]

def dense(model_name, texts, tag, qp="", pp=""):
    if MOCK:
        return MockDense(list(texts))
    return br.DenseRetriever(model_name, list(texts), query_prefix=qp, passage_prefix=pp, batch_size=64,
                             max_seq_length=512, cache_path=os.path.join(CACHE, f"{tag}.npy"), device=DEVICE)

E5_NAME, GATE_NAME = "intfloat/multilingual-e5-large", "Omartificial-Intelligence-Space/GATE-AraBert-v1"
t0 = time.time(); m3 = dense(E5_NAME, P.clean_text, "e5_clean", "query: ", "passage: ")
print(f"M3 multilingual-e5-large ready ({time.time()-t0:.0f}s)")
t0 = time.time(); m4 = dense(GATE_NAME, P.clean_text, "gate_clean")
print(f"M4 GATE-AraBert-v1 ready ({time.time()-t0:.0f}s)")

class MockReranker:
    def __init__(self):
        self.r = br.TfidfRetriever(DOC_TOKENS, bp.tfidf_tokens, ngram_range=(1, 1))
    def rerank(self, q, cand, passages, top_n=50):
        qv = self.r.vec.transform([bp.tfidf_tokens(q)])
        idx = [i for i, _ in cand[:top_n]]
        s = (qv @ self.r.X[idx].T).toarray()[0]
        o = np.argsort(-s, kind="stable")
        return [(idx[j], float(s[j])) for j in o]

reranker = MockReranker() if MOCK else br.CrossEncoderReranker("BAAI/bge-reranker-v2-m3", device=DEVICE)
CLEAN = P.clean_text.tolist()

# %% [markdown]
# ## 5. Hyperparameter tuning on the development set
#
# **BM25.** Grid over k1 ∈ {0.9, 1.2, 1.5, 2.0} (term-frequency saturation) and b ∈ {0.4, 0.6, 0.75, 0.9}
# (length normalisation), selected by MRR@10 on dev. **Hybrid.** RRF constant k ∈ {20, 60} and the weight of the
# lexical ranking ∈ {0.5, 1, 2} (embeddings weight 1), selected by MRR@10 on dev. **Reranker depth** is studied in E3.

# %%
dev_q, test_q = DEV.question.tolist(), TEST.question.tolist()
grid = []
for k1 in [0.9, 1.2, 1.5, 2.0]:
    for b in [0.4, 0.6, 0.75, 0.9]:
        r = br.BM25Retriever(DOC_TOKENS, bp.tfidf_tokens, k1=k1, b=b).search(dev_q, 100)
        s = retrieval_table("", r, DEV)
        grid.append(dict(k1=k1, b=b, **{m: s[m] for m in ["Recall@5", "MRR@10"]}))
grid = pd.DataFrame(grid).sort_values("MRR@10", ascending=False)
BEST_K1, BEST_B = float(grid.iloc[0].k1), float(grid.iloc[0].b)
print(f"best BM25 on dev: k1={BEST_K1}, b={BEST_B}")
display(grid.pivot(index="k1", columns="b", values="MRR@10").round(3))
m1 = br.BM25Retriever(DOC_TOKENS, bp.tfidf_tokens, k1=BEST_K1, b=BEST_B)

# %%
def first_stage(queries, depth=100):
    """Rankings of the three first-stage retrievers used by the hybrid."""
    return m1.search(queries, depth), m3.search(queries, depth), m4.search(queries, depth)

dev_first = first_stage(dev_q)
fusion_grid = []
for k in [20, 60]:
    for wl in [0.5, 1.0, 2.0]:
        fused = [br.rrf_fuse([a, b_, c], k=k, weights=[wl, 1.0, 1.0]) for a, b_, c in zip(*dev_first)]
        s = retrieval_table("", fused, DEV)
        fusion_grid.append(dict(rrf_k=k, lexical_weight=wl, **{m: s[m] for m in ["Recall@5", "Recall@10", "MRR@10"]}))
fusion_grid = pd.DataFrame(fusion_grid).sort_values("MRR@10", ascending=False)
RRF_K, W_LEX = int(fusion_grid.iloc[0].rrf_k), float(fusion_grid.iloc[0].lexical_weight)
print(f"best fusion on dev: RRF k={RRF_K}, lexical weight={W_LEX}")
display(fusion_grid.round(3))

# %% [markdown]
# ## 6. Experiments
#
# ### E1 — Text representation comparison (RQ1)
# **Objective.** Find which representation best retrieves the supporting passage for Arabic questions over
# imperfectly extracted PDFs. **Setup.** M1–M5 with the dev-tuned settings, top 100 passages per question, test set,
# answerable questions. M5 reranks the top 50 fused candidates (depth fixed in advance; E3 tests 20 and 100).

# %%
def hybrid(queries, first, depth=50, rerank=True):
    fused = [br.rrf_fuse([a, b_, c], k=RRF_K, weights=[W_LEX, 1.0, 1.0]) for a, b_, c in zip(*first)]
    if not rerank:
        return fused
    return [reranker.rerank(q, f, CLEAN, top_n=depth) for q, f in zip(queries, fused)]

t0 = time.time()
test_first = first_stage(test_q)
R = {"M1 BM25 (baseline)": test_first[0], "M2 TF-IDF": m2.search(test_q, 100),
     "M3 multilingual-e5-large": test_first[1], "M4 GATE-AraBert-v1": test_first[2]}
R["M5 Hybrid + reranker"] = hybrid(test_q, test_first, depth=50)
print(f"retrieval for {len(test_q)} test questions: {time.time()-t0:.0f}s")
E1 = pd.DataFrame([retrieval_table(n, r, TEST) for n, r in R.items()])
display(E1.drop(columns="n").style.format("{:.3f}").highlight_max(axis=0, color="#cfe8d5"))

fig, ax = plt.subplots(figsize=(8, 3.6))
x = np.arange(len(E1)); w = 0.27
for j, (m, c) in enumerate([("Recall@1", "#9bb7d4"), ("Recall@5", "#4C72B0"), ("MRR@10", "#2C7A6E")]):
    ax.bar(x + (j - 1) * w, E1[m], w, label=m, color=c)
ax.set_xticks(x, [n.split(" ", 1)[0] for n in E1.index]); ax.set_ylim(0, 1); ax.legend(ncol=3, loc="upper left")
ax.set_title("E1. Retrieval quality on the test set (answerable questions)"); plt.tight_layout(); plt.show()

# %%
hits = pd.DataFrame({n: per_query_hits(r, TEST) for n, r in R.items()}, index=TEST.question_id)
hits["publisher"] = TEST.publisher_group.values; hits["type"] = TEST.question_type.values
ans = hits[TEST.answerable.values]
print("Recall@5 by publisher (test):")
display(ans.groupby("publisher")[list(R)].mean().round(3).assign(n=ans.groupby("publisher").size()))
print("Recall@5 by question type (test):")
display(ans.groupby("type")[list(R)].mean().round(3).assign(n=ans.groupby("type").size()))

# %% [markdown]
# **Interpretation.** The advanced pipeline **M5 is clearly the best retriever**: Recall@1 0.758 against 0.534 for
# the best single model, MRR@10 0.815 and Recall@10 0.925. Among single models, multilingual-e5-large beats the BM25
# baseline mainly deeper in the ranking (Recall@5 0.789 vs 0.689) while their Recall@1 is almost the same (0.534 vs
# 0.522): BM25 wins when the question shares rare terms with the passage, e5 recovers paraphrased questions. TF-IDF
# trails BM25 on every metric (MRR 0.502 vs 0.594), so BM25's term-frequency saturation and length normalisation matter
# even for passages of similar length. The Arabic-specific GATE-AraBert is the weakest (MRR 0.453): it was trained for
# sentence similarity (NLI/STS), not question-to-passage retrieval, so being Arabic-only does not compensate.
#
# By question type, **multi-passage questions are hardest** for every model (M5 Recall@5 0.667), list questions gain
# most from dense retrieval (BM25 0.529 → e5 0.824), and numeric questions are easy for lexical models (BM25 0.810)
# because numbers and names are exact-match cues. By publisher, the WIPO guides are easiest (M5 0.970) and WHO — 100
# of the 161 answerable test questions, from long manuals with many similar pages — is harder (0.870).

# %% [markdown]
# ### E2 — Impact of preprocessing (RQ2)
# **Objective.** Measure how much the Milestone 1 preprocessing changes retrieval, for lexical and for dense models.
# **Setup.** Same test questions. Lexical: BM25 (dev-tuned k1, b) on (a) the extracted text split on whitespace with no
# normalisation, (b) the retrieval view (orthographic normalisation only), (c) the TF-IDF view (normalisation + stop
# words + light stemming). Dense: multilingual-e5-large on the extracted text vs the clean text.

# %%
def ws_tokens(t):  # no normalisation at all
    return t.split()
def norm_tokens(t):  # orthographic normalisation only
    return bp.tokenize(bp.normalize_for_retrieval(t))

variants = {
    "BM25 · raw extracted text": br.BM25Retriever([ws_tokens(t) for t in P.text_v1], ws_tokens, BEST_K1, BEST_B),
    "BM25 · normalised (retrieval view)": br.BM25Retriever([t.split() for t in P.retrieval_text], norm_tokens, BEST_K1, BEST_B),
    "BM25 · normalised + stop words + stemming (TF-IDF view)": m1,
}
E2_rows = [retrieval_table(n, r.search(test_q, 100), TEST) for n, r in variants.items()]
m3_raw = dense(E5_NAME, P.text_v1, "e5_raw", "query: ", "passage: ")
E2_rows += [retrieval_table("e5-large · raw extracted text", m3_raw.search(test_q, 100), TEST),
            retrieval_table("e5-large · clean text", R["M3 multilingual-e5-large"], TEST)]
E2 = pd.DataFrame(E2_rows)
display(E2[["Recall@1", "Recall@5", "Recall@10", "MRR@10", "nDCG@10"]].style.format("{:.3f}"))

# %% [markdown]
# **Interpretation.** Preprocessing is decisive for lexical retrieval (RQ2). BM25 on the raw extracted text reaches
# Recall@1 0.298 and MRR 0.363; orthographic normalisation (alef, ya, ta marbuta, diacritics, tatweel) raises this to
# 0.366 / 0.445, and stop-word removal with ARLSTem light stemming to 0.522 / 0.594 — **+75 % relative Recall@1**.
# Arabic attaches articles, prepositions and pronouns to words, so without stemming a question word rarely matches the
# form used in the passage. The dense model is much more robust (Recall@1 0.484 on raw text vs 0.534 on clean text,
# MRR 0.591 vs 0.643) because its sub-word tokenizer already shares pieces across inflections, but the Milestone 1
# cleaning (glyph-name removal, letter unification, boilerplate removal) still adds about 5 points.

# %% [markdown]
# ### E3 — Alternative retrieval configurations: fusion and reranking
# **Objective.** Find which multi-stage configuration works best and whether the cross-encoder is worth its cost.
# **Setup.** Test set. Compare the best single model, RRF fusion of BM25 + e5 (two-way), RRF of all three (three-way),
# and the three-way fusion reranked at depth 20, 50 and 100. Query latency is measured per question.

# %%
def timed(fn):
    t = time.time(); out = fn(); return out, (time.time() - t) / len(test_q)

E3_rows = []
for name, fn in [
    ("Best single: multilingual-e5-large", lambda: R["M3 multilingual-e5-large"]),
    ("RRF BM25 + e5", lambda: [br.rrf_fuse([a, b_], k=RRF_K, weights=[W_LEX, 1.0]) for a, b_ in zip(test_first[0], test_first[1])]),
    ("RRF BM25 + e5 + GATE", lambda: hybrid(test_q, test_first, rerank=False)),
    ("RRF (3-way) + rerank top 20", lambda: hybrid(test_q, test_first, depth=20)),
    ("RRF (3-way) + rerank top 50", lambda: hybrid(test_q, test_first, depth=50)),
    ("RRF (3-way) + rerank top 100", lambda: hybrid(test_q, test_first, depth=100)),
]:
    r, sec = timed(fn)
    s = retrieval_table(name, r, TEST); s["sec/query (stage 2)"] = sec
    E3_rows.append(s)
E3 = pd.DataFrame(E3_rows)
display(E3[["Recall@1", "Recall@5", "Recall@10", "MRR@10", "nDCG@10", "sec/query (stage 2)"]].style.format("{:.3f}"))

# %% [markdown]
# **Interpretation.** Fusion alone helps modestly: RRF of BM25 and e5 lifts Recall@1 from 0.534 to 0.596 (MRR
# 0.643 → 0.679). Adding GATE to the fusion raises Recall@10 (0.876) but lowers Recall@1 (0.559), because a weaker
# ranker adds noise at the top. **The cross-encoder is what makes the difference**: reranking the fused top 20 gives
# Recall@1 0.733, the top 50 gives 0.758 (MRR 0.815). Reranking the top 100 gives exactly the same scores at about twice
# the cost (1.33 vs 0.70 s per question on the T4), so every supporting passage the reranker can promote is already in
# the fused top 50, which confirms the depth fixed in advance. (Stage-2 time is 0 for the fusion-only rows because they
# re-use rankings computed earlier.)

# %% [markdown]
# ### E4 — Passage granularity: 120-word vs 60-word passages
# **Objective.** Test whether shorter passages make retrieval more precise. **Setup.** The same kept pages are cut into
# 60-word passages (13,377 passages). Because passage IDs differ, relevance is judged at **page level**: a hit means
# the retrieved passage is on a supporting page. BM25 (dev-tuned) and multilingual-e5-large are compared at both sizes.

# %%
m1_60 = br.BM25Retriever([t.split() for t in P60.tfidf_text], bp.tfidf_tokens, BEST_K1, BEST_B)
m3_60 = dense(E5_NAME, P60.clean_text, "e5_clean_60w", "query: ", "passage: ")
E4 = pd.DataFrame([
    retrieval_table("BM25 · 120 words", R["M1 BM25 (baseline)"], TEST, page_level=True, page_ids=PAGE),
    retrieval_table("BM25 · 60 words", m1_60.search(test_q, 200), TEST, page_level=True, page_ids=PAGE60),
    retrieval_table("e5-large · 120 words", R["M3 multilingual-e5-large"], TEST, page_level=True, page_ids=PAGE),
    retrieval_table("e5-large · 60 words", m3_60.search(test_q, 200), TEST, page_level=True, page_ids=PAGE60),
])
display(E4[["Recall@1", "Recall@5", "Recall@10", "MRR@10", "nDCG@10"]].style.format("{:.3f}"))

# %% [markdown]
# **Interpretation.** Shorter passages do not help. At page level, BM25 is worse on every metric with 60-word passages
# (Recall@1 0.565 → 0.516, MRR 0.641 → 0.599): a shorter passage contains fewer of the question's terms, so the
# evidence for the right page is split across two pieces. e5 is essentially unchanged (MRR 0.696 vs 0.700, Recall@5
# 0.832 vs 0.820). Since 60-word passages double the index (13,377 vs 6,729) and give the answer model less context per
# passage, **120 words remains the better passage size**. (Page-level scores are higher than the passage-level scores of
# E1 because any passage on a supporting page counts as a hit.)

# %% [markdown]
# ### E5 — Retrieval-augmented answering and abstention (RQ3)
# **Objective.** Measure answer quality, citation accuracy and the ability to decline unanswerable questions, and how
# much retrieval quality matters. **Setup.** All test questions (answerable and unanswerable).
# - **G0** closed-book: the LLM answers from its own knowledge.
# - **RAG-BM25 (k = 5)**: top 5 passages from the baseline retriever.
# - **RAG-Hybrid (k = 3)** and **RAG-Hybrid (k = 5)**: top passages from M5.
# - **RAG-Hybrid (k = 5) + threshold**: additionally abstains without calling the LLM when the best reranker score is
#   below a threshold τ chosen on the dev set (maximising abstention F1 on dev).

# %%
dev_hyb = hybrid(dev_q, dev_first, depth=50)
dev_top = np.array([r[0][1] if r else -1e9 for r in dev_hyb])
dev_unans = ~DEV.answerable.values
best_tau, best_f1 = None, -1
for tau in np.unique(np.quantile(dev_top, np.linspace(0, 1, 41))):
    pred = dev_top < tau
    tp, fp, fn = (pred & dev_unans).sum(), (pred & ~dev_unans).sum(), (~pred & dev_unans).sum()
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    if f1 > best_f1:
        best_tau, best_f1 = float(tau), f1
print(f"abstention threshold chosen on dev: tau={best_tau:.3f} (dev abstention F1 {best_f1:.3f})")

# %%
class MockGenerator:
    """Offline stand-in: returns the first sentence of the first passage (no LLM)."""
    def generate(self, batches, batch_size=8):
        out = []
        for m in batches:
            u = m[-1]["content"]
            hit = re.search(r"\[1\] (.+?)(?:\n|$)", u)
            out.append((hit.group(1)[:200] + " [1]") if hit else be.ABSTAIN_TEXT)
        return out

if not MOCK and DEVICE == "cuda":
    # All retrieval results are already computed, so the embedding models and the reranker are removed from the GPU
    # before the LLM is loaded (Qwen2.5-7B needs ~15 GB of a 24 GB L4).
    import gc
    for obj in (m3, m4, m3_raw, m3_60, reranker):
        for attr in ("model", "E"):
            if hasattr(obj, attr):
                setattr(obj, attr, None)
    br.release_encoders()
    gc.collect(); torch.cuda.empty_cache()
    print(f"GPU memory in use before loading the LLM: {torch.cuda.memory_allocated() / 1e9:.1f} GB")

LLM_NAME = "Qwen/Qwen2.5-7B-Instruct" if GPU_GB >= 20 else "Qwen/Qwen2.5-3B-Instruct"
GEN_BATCH = 16 if GPU_GB >= 40 else 4   # halved automatically if the GPU still runs out of memory
gen = MockGenerator() if MOCK else rag.Generator(LLM_NAME, max_new_tokens=200)
print("answer model:", "mock" if MOCK else LLM_NAME, "| batch:", GEN_BATCH)

def answer_config(name, rankings=None, k=5, tau=None):
    msgs, pages, skipped = [], [], []
    for i, q in enumerate(test_q):
        if rankings is None:
            msgs.append(rag.closed_book_messages(q)); pages.append([]); skipped.append(False); continue
        top = rankings[i][:k]
        low = tau is not None and (not top or top[0][1] < tau)
        skipped.append(low)
        pages.append([PAGE[j] for j, _ in top])
        msgs.append(rag.rag_messages(q, [CLEAN[j] for j, _ in top]))
    run_idx = [i for i, s in enumerate(skipped) if not s]
    # answers are cached per configuration (and model), so a restarted run skips configurations already done
    tag = re.sub(r"[^A-Za-z0-9]+", "_", f"{'mock' if MOCK else LLM_NAME}_{name}")
    cache_file = os.path.join(CACHE, f"answers_{tag}.json")
    if os.path.exists(cache_file):
        saved = json.load(open(cache_file, encoding="utf-8"))
        outs = {int(k): v for k, v in saved.items()}
        print(f"{name}: loaded {len(outs)} cached answers")
    else:
        t = time.time()
        outs = dict(zip(run_idx, gen.generate([msgs[i] for i in run_idx], batch_size=GEN_BATCH)))
        json.dump({str(k): v for k, v in outs.items()}, open(cache_file, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"{name}: {len(outs)} answers in {time.time() - t:.0f}s")
    assert set(outs) == set(run_idx), "cached answers do not match this configuration"
    rows = []
    for i, (_, row) in enumerate(TEST.iterrows()):
        raw = be.ABSTAIN_TEXT if skipped[i] else outs[i]
        ans, abst, cited = rag.parse_answer(raw, pages[i])
        golds = [row.reference_answer]  # evidence spans are whole source sentences, so answers are scored against the short reference
        rows.append(dict(config=name, question_id=row.question_id, question=row.question,
                         question_type=row.question_type, answerable=row.answerable, raw_output=raw, answer=ans,
                         abstained=abst, cited=cited, retrieved_pages=pages[i][:k],
                         EM=be.exact_match(ans, golds) if row.answerable else np.nan,
                         F1=be.token_f1(ans, golds) if row.answerable else np.nan,
                         answer_recall=be.answer_recall(ans, golds) if row.answerable else np.nan,
                         citation_ok=be.citation_correct(cited, row.supporting_pages) if row.answerable and not abst else np.nan))
    return pd.DataFrame(rows)

t0 = time.time()
A = pd.concat([
    answer_config("G0 closed-book"),
    answer_config("RAG-BM25 k=5", R["M1 BM25 (baseline)"], k=5),
    answer_config("RAG-Hybrid k=3", R["M5 Hybrid + reranker"], k=3),
    answer_config("RAG-Hybrid k=5", R["M5 Hybrid + reranker"], k=5),
    answer_config("RAG-Hybrid k=5 + threshold", R["M5 Hybrid + reranker"], k=5, tau=best_tau),
], ignore_index=True)
print(f"answer generation: {time.time()-t0:.0f}s")
A.to_json(os.path.join(OUT, "answers_test.jsonl"), orient="records", lines=True, force_ascii=False)

def answer_summary(g):
    a = g[g.answerable]
    ab = be.abstention_scores(dict(zip(g.question_id, g.abstained)), dict(zip(g.question_id, g.answerable)))
    answered = a[~a.abstained]
    return pd.Series({"EM": a.EM.mean(), "F1": a.F1.mean(), "answer recall": a.answer_recall.mean(),
                      "citation accuracy": answered.citation_ok.mean(), **ab})
E5 = A.groupby("config", sort=False).apply(answer_summary)
display(E5.style.format("{:.3f}"))

# %% [markdown]
# **Interpretation.** Retrieval is what makes answering work (RQ3). Closed-book, the LLM reaches only F1 0.064 and
# answer recall 0.076, refuses 22 % of answerable questions and still answers 39 % of the unanswerable ones with
# invented content. With the baseline retriever F1 rises to 0.203 and answer recall to 0.331; with the hybrid retriever
# to 0.259 and 0.383 (k = 5), so **better retrieval translates directly into better answers**. Abstention also improves
# with better passages: RAG-Hybrid k = 5 declines 96 % of the unanswerable questions (abstention F1 0.913) while wrongly
# declining only 4.3 % of answerable ones, against 14.3 % with BM25 passages — weak passages make the model refuse
# questions it could answer. k = 3 and k = 5 are close: k = 3 has the best citation accuracy (0.699) and answer recall
# (0.394), k = 5 the best F1 and abstention.
#
# The retrieval-score threshold chosen on dev (τ = 0.293) **over-abstains on test** (false-abstention rate 0.161,
# abstention F1 0.790): the dev set has only 21 unanswerable questions, too few to calibrate a threshold. Exact match is
# near zero everywhere because the model answers in sentences instead of copying a span, so F1 and answer recall are the
# informative answer metrics; §8 shows that 23 of the 99 flagged answers are in fact correct.

# %% [markdown]
# ## 7. Comparative analysis
# One table with every configuration evaluated on the same test set (210 questions; 161 answerable, 49 unanswerable). Retrieval metrics are on the answerable test
# questions; answer metrics on all test questions.

# %%
COMPARE = pd.concat([
    E1.assign(stage="retrieval")[["stage", "Recall@1", "Recall@5", "Recall@10", "MRR@10", "nDCG@10", "P@5"]],
    E5.assign(stage="answering")[["stage", "EM", "F1", "answer recall", "citation accuracy", "abstain_F1", "false_abstention_rate"]],
])
display(COMPARE.style.format("{:.3f}", na_rep="—", subset=COMPARE.columns[1:]))
best_ret = E1["MRR@10"].idxmax(); best_ans = E5["F1"].idxmax()
print(f"best retriever (MRR@10): {best_ret} | best answering configuration (F1): {best_ans}")
COMPARE.to_csv(os.path.join(OUT, "comparison_test.csv"))

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
E5[["F1", "answer recall", "citation accuracy"]].plot.barh(ax=axes[0], color=["#4C72B0", "#9bb7d4", "#2C7A6E"])
axes[0].set_xlim(0, 1); axes[0].set_title("Answer quality (answerable test questions)"); axes[0].invert_yaxis()
E5[["abstain_precision", "abstain_recall", "false_abstention_rate"]].plot.barh(ax=axes[1], color=["#2C7A6E", "#9bb7d4", "#C44E52"])
axes[1].set_xlim(0, 1); axes[1].set_title("Abstention (unanswerable = positive class)"); axes[1].invert_yaxis()
axes[1].set_yticklabels([])
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 8. Failure cases
# Failures of the best answering configuration on the test set: (a) retrieval misses — no supporting passage in the
# top 5 passages it retrieved;
# (b) wrong or unsupported answers — answer recall < 0.5 on an answerable question; (c) answered an unanswerable
# question; (d) abstained on an answerable question. Each case lists the expected and the actual output. All 99 failures were then read and
# assigned a category, a likely cause and a fix (`data/eval/error_analysis_v1.csv`); the next cell loads that file.

# %%
best = A[A.config == best_ans].set_index("question_id")
CONFIG_RANKINGS = {"RAG-BM25 k=5": R["M1 BM25 (baseline)"]}
hyb = CONFIG_RANKINGS.get(best_ans, R["M5 Hybrid + reranker"])  # rankings the best configuration actually used
fail = []
for i, (_, row) in enumerate(TEST.iterrows()):
    b = best.loc[row.question_id]
    top_ids = [PID[j] for j, _ in hyb[i][:5]]
    kind = None
    if row.answerable and not set(top_ids) & set(row.supporting_passage_ids):
        kind = "retrieval miss"
    elif row.answerable and b.abstained:
        kind = "false abstention"
    elif row.answerable and b.answer_recall < 0.5:
        kind = "wrong / incomplete answer"
    elif not row.answerable and not b.abstained:
        kind = "answered an unanswerable question"
    if kind:
        fail.append(dict(question_id=row.question_id, failure=kind, question_type=row.question_type,
                         question=row.question, expected_answer=row.reference_answer,
                         expected_pages=", ".join(row.supporting_pages), actual_answer=b.answer,
                         actual_top_pages=", ".join(PAGE[j] for j, _ in hyb[i][:3]),
                         top_passage=CLEAN[hyb[i][0][0]][:300] if hyb[i] else ""))
FAIL = pd.DataFrame(fail)
FAIL.to_csv(os.path.join(OUT, "failures_test.csv"), index=False, encoding="utf-8-sig")
print(f"failures of '{best_ans}' on the test set: {len(FAIL)}")
display(FAIL.failure.value_counts().to_frame("count"))
display(FAIL.head(25)[["question_id", "failure", "question", "expected_answer", "actual_answer", "expected_pages", "actual_top_pages"]])

# %%
ann_path = os.path.join(ROOT, "data", "eval", "error_analysis_v1.csv")
ANN = pd.read_csv(ann_path)
print(f"annotated failures: {len(ANN)}")
display(ANN.groupby(["category", "category_name"]).size().to_frame("count"))
display(pd.crosstab(ANN.category, ANN.question_type))
display(ANN[["question_id", "category", "question", "expected_answer", "actual_output", "likely_cause"]].head(30))

# %% [markdown]
# ### Error analysis — patterns and improvements
# The 99 failures of RAG-Hybrid k = 5 fall into nine categories (counts in the table above):
#
# - **Generation is the main bottleneck, not retrieval.** In 82 of the 99 cases a supporting passage *was* in the top 5.
#   The largest groups are answers taken from a distractor passage or sentence (D, 17), off-target or unsupported
#   content (F, 10), citation-only outputs such as `[1]` (A, 9) and language drift into English or Chinese (B, 9).
#   These are typical of a 3B model; the fixes are a larger or Arabic-focused model, an explicit answer-then-cite
#   template with an Arabic example, regenerating empty outputs, and blocking non-Arabic tokens.
# - **Extraction damage still matters.** 6 of the 9 citation-only outputs come from passages where the answer is a number
#   or a Latin-script word that PDF extraction placed out of order (e.g. `2004 في عام`), and one false abstention
#   (Q0206) has the same cause — a link back to Milestone 1's reversed-line problem.
# - **Retrieval misses (C, 16) are concentrated on multi-passage questions** (7 of 16) and on manuals with many similar
#   pages; query decomposition and adding neighbouring pages are the natural fixes. In one case (Q0033) the labelled
#   page was missed but the same definition was retrieved from another page, so the label, not the system, is incomplete.
# - **The lexical metric under-counts correct answers (G, 23).** Paraphrases, digits vs number words ("6 أشهر" vs
#   "ستة أشهر") and extra context give answer recall < 0.5 to correct answers. Numeral normalisation and a semantic or
#   human-judged score would give a truer picture.
# - **Abstention errors are rare**: 5 false abstentions (H) and 2 unanswerable questions answered (I), one of which was a
#   bare `[1]`.

# %% [markdown]
# ## 9. Conclusions
# - **Best model.** For retrieval, **M5 (RRF of BM25, multilingual-e5-large and GATE, reranked by bge-reranker-v2-m3)** is
#   best on every metric (Recall@1 0.758, Recall@5 0.894, MRR@10 0.815, nDCG@10 0.805), 22 points of Recall@1 above the
#   best single model, at about 0.7 s per question on a T4. For answering, **RAG-Hybrid k = 5** has the best F1 (0.259),
#   the best abstention F1 (0.913) and the lowest false-abstention rate (0.043); k = 3 is a close alternative with
#   slightly better citation accuracy.
# - **RQ1 (representation).** Dense multilingual embeddings beat lexical models on paraphrased questions, BM25 remains
#   competitive at rank 1, and the combination with a cross-encoder is clearly best. An Arabic-only sentence-similarity
#   model is not a good retriever.
# - **RQ2 (preprocessing).** Normalisation, stop-word removal and light stemming raise BM25 Recall@1 by 75 % relative;
#   dense models need cleaning much less but still gain about 5 points.
# - **RQ3 (grounded answering).** Retrieval raises answer F1 four-fold over closed-book generation and turns a model that
#   answers 39 % of unanswerable questions into one that declines 96 % of them. A dev-tuned score threshold did not
#   transfer to the test set.
# - **Limitations.** The answer model is the 3B fallback (T4 GPU); the evaluation set was drafted and checked by AI models
#   rather than by people; lexical answer metrics under-count correct paraphrases; the dev set is small for calibration.
# - **Next steps.** A larger or Arabic-focused answer model with an answer-then-cite template, sub-question retrieval for
#   multi-part questions, numeral-aware scoring and a human-judged sample of answers.
#
# ## 10. References
# - Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. *Foundations and Trends in IR*, 3(4).
# - Lù, X. H. (2024). BM25S: Orders of magnitude faster lexical search via eager sparse scoring. arXiv:2407.03618.
# - Wang, L., et al. (2024). Multilingual E5 text embeddings: A technical report. arXiv:2402.05672. Model: `intfloat/multilingual-e5-large`.
# - Nacar, O., et al. (2025). GATE: General Arabic Text Embedding for enhanced semantic textual similarity with Matryoshka representation learning and hybrid loss training. arXiv:2505.24581. Model: `Omartificial-Intelligence-Space/GATE-AraBert-v1`.
# - Chen, J., et al. (2024). BGE M3-Embedding. arXiv:2402.03216; reranker `BAAI/bge-reranker-v2-m3`.
# - Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. *SIGIR*.
# - Qwen Team (2024). Qwen2.5 technical report. arXiv:2412.15115. Models: `Qwen/Qwen2.5-3B-Instruct` (reported run), `Qwen/Qwen2.5-7B-Instruct`.
# - Lewis, P., et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *NeurIPS*.
# - Rajpurkar, P., et al. (2016). SQuAD: 100,000+ questions for machine comprehension of text. *EMNLP* (EM/F1).
# - Reimers, N., & Gurevych, I. (2019). Sentence-BERT. *EMNLP* (sentence-transformers); Wolf, T., et al. (2020). Transformers. *EMNLP demos*.
# - Pedregosa, F., et al. (2011). Scikit-learn. *JMLR* 12. Abainia, K., et al. (2017). ARLSTem Arabic light stemmer.
# - Bayan corpus v1 and Milestone 1 pipeline: https://github.com/AhmedElkhateeb11/bayan-arabic-pdf-qa
#
# ## 11. Team contributions
# | Member | Contribution |
# |---|---|
# | Ahmed ElKhateeb (23-101063) | Evaluation-set intake and review, experiment design (E1, E3, E5), Colab runs, error analysis |
# | Ahmed Sherif (23-101272) | Processed passage views for E2 and E4 (Milestone 1 pipeline), metric definitions, documentation and report |
#
# Code, the evaluation-set check and the report draft were prepared with the help of an AI assistant (Claude); every number in this notebook comes from the run shown here.
#
