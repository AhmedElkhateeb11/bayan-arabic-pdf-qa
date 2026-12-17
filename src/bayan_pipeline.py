"""Bayan question answering — the final system, shared by the demo app and the final evaluation.

    qa = BayanQA()                      # GPU: hybrid retrieval + reranker + Qwen3.5-4B (prompt v2.1, CJK blocked, repair)
    r = qa.ask("ما مدة حماية حق المؤلف؟")  # dict: answer, abstained, citations, passages, timings, from_cache
    png = qa.render_page(r["citations"][0]["document_id"], r["citations"][0]["page"])

Modes
    full    all models on the GPU; new questions are answered and cached
    cached  no GPU: questions already in the cache are answered from it; new ones get BM25 passages, no answer
Every answer is cached (bayan_cache) under the normalised question and every setting that changes it, so the
same question returns the identical answer in any later session, on any device using the same Drive.
"""
from __future__ import annotations

import os
import pickle
import re
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

import bayan_pages
import bayan_preprocess as bp
import bayan_rag as rag
import bayan_retrieval as br
from bayan_cache import REPO_ROOT, BayanCache, make_key

E5 = "intfloat/multilingual-e5-large"
GATE = "Omartificial-Intelligence-Space/GATE-AraBert-v1"
RERANKER = "BAAI/bge-reranker-v2-m3"
LLM_7B = "Qwen/Qwen2.5-7B-Instruct"
LLM_3B = "Qwen/Qwen2.5-3B-Instruct"
LLM_FINAL = "Qwen/Qwen3.5-4B"        # the final answer model, chosen on the dev split (06_Model_Comparison)
BM25_K1, BM25_B = 1.2, 0.9          # tuned on the dev split in Milestone 2
RRF_K, RRF_WEIGHTS = 20, (1.0, 1.0, 1.0)
FIRST_DEPTH, RERANK_DEPTH = 100, 50
RETRIEVAL_VERSION = "r1"            # Milestone 2's M5: BM25 + e5 + GATE, RRF, bge reranker (top 50)
RETRIEVERS = ("hybrid", "bm25")
# Retrieval fixes after the M2 error analysis (hybrid retriever only), chosen on the dev split (05 notebook):
#   split  — multi-part questions are split into sub-questions by the answer model; each is retrieved with M5 and
#            the rankings (original question + sub-questions) are fused with RRF (k = 20, equal weights);
#   cap    — at most PAGE_CAP passages from the same PDF page near the top; the others move further down.
DEFAULT_SPLIT = False
DEFAULT_PAGE_CAP: Optional[int] = None
PAGE_CAP = 2


def retrieval_tag(split: bool, page_cap: Optional[int]) -> str:
    """Names the retrieval settings in cache keys: 'r1' is Milestone 2's M5 unchanged."""
    if not split and not page_cap:
        return RETRIEVAL_VERSION
    return RETRIEVAL_VERSION + ("+split-" + rag.DECOMP_VERSION if split else "") + (f"+cap{page_cap}" if page_cap else "")


def cap_per_page(ranking, page_of, cap: int):
    """Keeps the order but lets at most `cap` passages of one page stay in place; the rest move to the end."""
    seen: Dict[str, int] = {}
    kept, moved = [], []
    for idx, score in ranking:
        p = page_of[idx]
        if seen.get(p, 0) < cap:
            seen[p] = seen.get(p, 0) + 1
            kept.append((idx, score))
        else:
            moved.append((idx, score))
    return kept + moved


def pick_llm(gpu_gb: float) -> str:
    """The final answer model (Qwen3.5-4B) on GPUs with at least 20 GB (L4, A100); on smaller GPUs (T4) the
    Qwen2.5-3B model, which Milestone 2 ran on a T4 and the final evaluation also scores."""
    return LLM_FINAL if gpu_gb >= 20 else LLM_3B


def gpu_info() -> Dict[str, object]:
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            return {"device": "cuda", "gpu": torch.cuda.get_device_name(0), "gpu_gb": p.total_memory / 1e9}
    except Exception:
        pass
    return {"device": "cpu", "gpu": None, "gpu_gb": 0.0}


def norm_question(q: str) -> str:
    return " ".join(bp.normalize_for_retrieval(q or "").split())


# ---------------------------------------------------------------- offline stand-ins (BAYAN_MOCK=1, tests only)
class MockDense:
    def __init__(self, texts):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), sublinear_tf=True, min_df=2)
        self.X = self.v.fit_transform(texts)

    def search(self, queries, k=100):
        S = (self.v.transform(list(queries)) @ self.X.T).toarray()
        return [br._topk(S[i], k) for i in range(len(S))]


class MockReranker:
    def __init__(self, doc_tokens):
        self.r = br.TfidfRetriever(doc_tokens, bp.tfidf_tokens, ngram_range=(1, 1))

    def rerank(self, q, cand, passages, top_n=50):
        qv = self.r.vec.transform([bp.tfidf_tokens(q)])
        idx = [i for i, _ in cand[:top_n]]
        s = (qv @ self.r.X[idx].T).toarray()[0]
        o = np.argsort(-s, kind="stable")
        return [(idx[j], float(s[j])) for j in o]


class MockGenerator:
    """Returns the first sentence of passage [1] with a citation; a citation-only reply for questions containing
    'اختبار' so the repair pass can be tested."""
    model_name = "mock"

    _SPLIT_AT = re.compile(r"[،,]?\s+و(?=(?:ما|ماذا|كيف|هل|متى|من|أين|لماذا|كم|أي)\s)")

    def generate(self, batches, batch_size=8):
        out = []
        for m in batches:
            u = m[-1]["content"]
            if m[0]["content"] == rag.DECOMP_SYSTEM:      # question splitting: split at "… وما/وكيف …"
                q = u.replace("السؤال:", "").strip().rstrip("؟?")
                parts = [x.strip() for x in self._SPLIT_AT.split(q) if x.strip()]
                out.append("\n".join(x + "؟" for x in parts) if len(parts) > 1 else rag.DECOMP_SIMPLE)
                continue
            if "اختبار" in u and "تنبيه" not in u:
                out.append("[1]")
                continue
            hit = re.search(r"\[1\] (.+?)(?:\n|$)", u)
            out.append((hit.group(1)[:160] + " [1]") if hit else rag.ABSTAIN_TEXT)
        return out


# ---------------------------------------------------------------- the system
class BayanQA:
    def __init__(self, cache: Optional[BayanCache] = None, mode: Optional[str] = None, llm: Optional[str] = None,
                 mock: Optional[bool] = None, split: Optional[bool] = None, page_cap: Optional[int] = -1,
                 retrieval_device: Optional[str] = None, log=print):
        """split / page_cap: retrieval fixes for the hybrid retriever (None for page_cap = no cap; -1 = default).
        retrieval_device: 'cpu' keeps e5, GATE and the reranker off the GPU (model comparison: rankings cached)."""
        self.log = log
        env_ret = os.environ.get("BAYAN_RETRIEVAL")  # e.g. "r1", "split", "cap", "split+cap"
        if env_ret:
            split = "split" in env_ret if split is None else split
            page_cap = (PAGE_CAP if "cap" in env_ret else None) if page_cap == -1 else page_cap
        self.split = DEFAULT_SPLIT if split is None else bool(split)
        self.page_cap = DEFAULT_PAGE_CAP if page_cap == -1 else page_cap
        self.cache = cache or BayanCache()
        self.mock = bool(int(os.environ.get("BAYAN_MOCK", "0"))) if mock is None else mock
        self.hw = gpu_info()
        self.mode = mode or ("full" if (self.hw["device"] == "cuda" or self.mock) else "cached")
        self.llm = "mock" if self.mock else (llm or pick_llm(self.hw["gpu_gb"]))
        t0 = time.time()

        P = pd.read_parquet(os.path.join(REPO_ROOT, "data", "processed", "passages_v1_processed.parquet"))
        self.P = P
        self.pid = P.passage_id.tolist()
        self.clean = P.clean_text.tolist()
        m = pd.read_csv(os.path.join(REPO_ROOT, "data", "corpus_v1", "manifest_v1.csv"))
        m = m[m.document_id.isin(set(P.document_id))]
        self.titles = dict(zip(m.document_id, m.title))
        self.publishers = dict(zip(m.document_id, m.publisher))
        self.pdf_file = dict(zip(P.document_id, P.file))
        self.page_of = (P.document_id + ":" + P.pdf_page.astype(str)).tolist()
        self.printed = bayan_pages.load_page_labels()   # (document, pdf_page) → number printed on the page

        self.bm25 = self._bm25()
        self.e5 = self.gate = self.reranker = self.gen = None
        if self.mode == "full":
            if self.mock:
                toks = [t.split() for t in P.tfidf_text]
                self.e5, self.gate, self.reranker = MockDense(self.clean), MockDense(self.clean), MockReranker(toks)
                self.gen = MockGenerator()
            else:
                dev = retrieval_device or self.hw["device"]
                self.log("loading multilingual-e5-large …")
                self.e5 = br.DenseRetriever(self.cache.model_dir(E5, log=self.log), self.clean, "query: ", "passage: ",
                                            cache_path=self.cache.path("e5_clean.npy"), device=dev)
                self.log("loading GATE-AraBert-v1 …")
                self.gate = br.DenseRetriever(self.cache.model_dir(GATE, log=self.log), self.clean,
                                              cache_path=self.cache.path("gate_clean.npy"), device=dev)
                self.log("loading bge-reranker-v2-m3 …")
                self.reranker = br.CrossEncoderReranker(self.cache.model_dir(RERANKER, log=self.log), device=dev)
                self.log(f"loading {self.llm} …")
                self.gen = rag.Generator(self.llm, model_path=self.cache.model_dir(self.llm, log=self.log), max_new_tokens=200,
                                         suppress_cjk=True,
                                         cjk_cache=self.cache.path("tokens", self.llm.replace("/", "__") + "__cjk.json"))
        self.load_seconds = time.time() - t0
        self.log(f"Bayan ready in {self.load_seconds:.0f}s — mode {self.mode}, answer model {self.llm}, cache {self.cache.root}")

    def load_llm(self, name: str, keep_on_drive: bool = True) -> None:
        """Swap the answer model (the final evaluation runs 3B, then 7B, in one session). Retrieval models stay.
        keep_on_drive=False: a model only being tried is not copied to the Drive cache."""
        if name == self.llm or self.mode != "full":
            return
        self.gen = None
        if not self.mock:
            import gc
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
            self.log(f"loading {name} …")
            self.gen = rag.Generator(name, model_path=self.cache.model_dir(name, keep_on_drive=keep_on_drive,
                                                                           log=self.log),
                                     max_new_tokens=200, suppress_cjk=True,
                                     cjk_cache=self.cache.path("tokens", name.replace("/", "__") + "__cjk.json"))
            self.llm = name
        else:
            self.gen, self.llm = MockGenerator(), "mock:" + name.split("/")[-1]

    # ---------------------------------------------------------------- pieces
    def _bm25(self):
        path = self.cache.path("indexes", f"bm25_k{BM25_K1}_b{BM25_B}_{len(self.pid)}.pkl")
        if os.path.exists(path):
            try:
                with open(path, "rb") as f:
                    return pickle.load(f)
            except Exception:
                pass
        r = br.BM25Retriever([t.split() for t in self.P.tfidf_text], bp.tfidf_tokens, BM25_K1, BM25_B)
        try:
            with open(path, "wb") as f:
                pickle.dump(r, f)
        except Exception:
            pass
        return r

    def info(self) -> Dict[str, object]:
        return {"mode": self.mode, "answer_model": self.llm, "prompt": rag.PROMPT_VERSION,
                "retrieval": retrieval_tag(self.split, self.page_cap), **self.hw,
                "cache_root": self.cache.root, "cached_answers": self.cache.count("answers"),
                "passages": len(self.pid), "documents": len(self.titles), "load_seconds": round(self.load_seconds, 1)}

    def _tag(self) -> str:
        return "mock" if self.mock else "real"

    def split_questions(self, questions: Sequence[str]) -> List[List[str]]:
        """Sub-questions per question ([] = simple question), written by the answer model and cached, so a question
        is always searched the same way afterwards (whichever model splits it first, the split is reused)."""
        keys = [make_key("subq", norm_question(q), rag.DECOMP_VERSION, self._tag()) for q in questions]
        out: List[Optional[List[str]]] = [None] * len(questions)
        for i, k in enumerate(keys):
            hit = self.cache.get("subq", k)
            if hit:
                out[i] = list(hit["subquestions"])
        todo = [i for i, r in enumerate(out) if r is None]
        if todo and self.gen is not None:
            raw = self.gen.generate([rag.decomp_messages(questions[i]) for i in todo], batch_size=8)
            for i, text in zip(todo, raw):
                out[i] = rag.parse_subquestions(text, questions[i])
                self.cache.put("subq", keys[i], {"question": questions[i], "subquestions": out[i], "raw": text,
                                                 "model": self.llm, "version": rag.DECOMP_VERSION})
        return [r or [] for r in out]

    def retrieve(self, questions: Sequence[str], retriever: str = "hybrid", split: Optional[bool] = None,
                 page_cap: Optional[int] = -1) -> List[List[tuple]]:
        """Top passages per question, best first, as (passage index, score). Hybrid = M5: RRF of BM25, e5 and GATE
        (top 100 each), the fused top 50 reranked by the cross-encoder; then, when switched on, the retrieval
        fixes: sub-question rankings fused with the question's own (RRF) and the per-page cap."""
        split = self.split if split is None else split
        page_cap = self.page_cap if page_cap == -1 else page_cap
        base = self._ranked(questions, retriever)
        if retriever != "hybrid" or self.mode != "full" or not (split or page_cap):
            return base
        subs_all = self.split_questions(questions) if split else [[] for _ in questions]
        flat = list(dict.fromkeys(s for subs in subs_all for s in subs))
        sub_rank = dict(zip(flat, self._ranked(flat, "hybrid"))) if flat else {}
        out = []
        for r, subs in zip(base, subs_all):
            if subs:
                r = br.rrf_fuse([r] + [sub_rank[x] for x in subs], k=RRF_K, depth=RERANK_DEPTH)
            if page_cap:
                r = cap_per_page(r, self.page_of, page_cap)
            out.append([(int(a), float(b)) for a, b in r])
        return out

    def _ranked(self, questions: Sequence[str], retriever: str = "hybrid") -> List[List[tuple]]:
        """M5 (or BM25) ranking per query string, cached."""
        assert retriever in RETRIEVERS
        keys = [make_key("ret", norm_question(q), retriever, RETRIEVAL_VERSION, self._tag()) for q in questions]
        out: List[Optional[list]] = [None] * len(questions)
        for i, k in enumerate(keys):
            hit = self.cache.get("retrieval", k)
            if hit:
                out[i] = [tuple(x) for x in hit["ranking"]]
        todo = [i for i, r in enumerate(out) if r is None]
        if todo:
            qs = [questions[i] for i in todo]
            lex = self.bm25.search(qs, FIRST_DEPTH)
            if retriever == "bm25" or self.mode != "full":
                res = [r[:RERANK_DEPTH] for r in lex]
            else:
                d1, d2 = self.e5.search(qs, FIRST_DEPTH), self.gate.search(qs, FIRST_DEPTH)
                res = []
                for q, a, b, c in zip(qs, lex, d1, d2):
                    fused = br.rrf_fuse([a, b, c], k=RRF_K, weights=list(RRF_WEIGHTS), depth=FIRST_DEPTH)
                    res.append(self.reranker.rerank(q, fused, self.clean, top_n=RERANK_DEPTH))
            for i, r in zip(todo, res):
                out[i] = [(int(a), float(b)) for a, b in r]
                if self.mode == "full" or retriever == "bm25":
                    self.cache.put("retrieval", keys[i], {"question": questions[i], "retriever": retriever,
                                                          "ranking": out[i]})
        return out  # type: ignore[return-value]

    def printed_page(self, document_id: str, page: int) -> str:
        """The page number printed in the document (what a reader looks for); `page` is the position in the file."""
        return self.printed.get((document_id, int(page)), str(page))

    def _with_printed_pages(self, res: Optional[dict]) -> Optional[dict]:
        """Adds printed page numbers to citations and passages, also of answers cached before they existed."""
        if res:
            for item in (res.get("citations") or []) + (res.get("passages") or []):
                item["printed_page"] = self.printed_page(item["document_id"], item["page"])
        return res

    def _passage(self, n: int, idx: int, score: float) -> Dict[str, object]:
        doc = self.P.document_id[idx]
        return {"n": n, "passage_id": self.pid[idx], "document_id": doc, "page": int(self.P.pdf_page[idx]),
                "title": self.titles.get(doc, doc), "publisher": self.publishers.get(doc, ""),
                "score": round(float(score), 4), "text": self.clean[idx]}

    # ---------------------------------------------------------------- answering
    def retrieval_setting(self, retriever: str) -> str:
        return retrieval_tag(self.split, self.page_cap) if retriever == "hybrid" else RETRIEVAL_VERSION

    def answer_key(self, question: str, retriever: str, k: int, llm: Optional[str] = None) -> str:
        return make_key("ans", norm_question(question), retriever, k, llm or self.llm, rag.PROMPT_VERSION,
                        self.retrieval_setting(retriever))

    def ask(self, question: str, k: int = 5, retriever: str = "hybrid", use_cache: bool = True,
            cache_models: Optional[Sequence[str]] = None) -> Dict[str, object]:
        return self.ask_batch([question], k=k, retriever=retriever, use_cache=use_cache, cache_models=cache_models)[0]

    def ask_batch(self, questions: Sequence[str], k: int = 5, retriever: str = "hybrid", use_cache: bool = True,
                  batch_size: int = 4, cache_models: Optional[Sequence[str]] = None) -> List[Dict[str, object]]:
        """Answer questions, reusing cached answers. ``cache_models`` is the order in which cached answers of
        answer models are looked up: by default only the model loaded now (what the evaluation needs); the demo
        looks up the final model's answers first, so a question answered once shows the same answer on any GPU,
        or with none."""
        if cache_models is None:
            cache_models = [self.llm] if self.mode == "full" else [LLM_FINAL, LLM_3B]
        akeys = [self.answer_key(q, retriever, k) for q in questions]
        results: List[Optional[dict]] = [None] * len(questions)
        if use_cache:
            for i, q in enumerate(questions):
                for model in cache_models:
                    hit = self.cache.get("answers", self.answer_key(q, retriever, k, model))
                    if hit:
                        hit["from_cache"] = True
                        results[i] = hit
                        break
        todo = [i for i, r in enumerate(results) if r is None]
        if not todo:
            return [self._with_printed_pages(r) for r in results]  # type: ignore[misc]

        t0 = time.time()
        rankings = self.retrieve([questions[i] for i in todo], retriever)
        subs_all = (self.split_questions([questions[i] for i in todo])
                    if (self.split and retriever == "hybrid" and self.mode == "full") else [[] for _ in todo])
        t_ret = (time.time() - t0) / len(todo)
        tops = [r[:k] for r in rankings]
        passages = [[self._passage(n, idx, s) for n, (idx, s) in enumerate(top, 1)] for top in tops]

        if self.mode != "full":
            for i, ps in zip(todo, passages):
                results[i] = {"question": questions[i], "answer": None, "abstained": False, "status": "no_gpu",
                              "citations": [], "passages": ps, "retriever": "bm25", "k": k, "model": None,
                              "from_cache": False, "timings": {"retrieval_s": round(t_ret, 2), "generation_s": 0}}
            return [self._with_printed_pages(r) for r in results]  # type: ignore[misc]

        t1 = time.time()
        texts = [[p["text"] for p in ps] for ps in passages]
        final, first, problems = rag.generate_v2(self.gen, [questions[i] for i in todo], texts, batch_size=batch_size)
        t_gen = (time.time() - t1) / len(todo)
        for j, i in enumerate(todo):
            ps = passages[j]
            pages = [f"{p['document_id']}:{p['page']}" for p in ps]
            answer, abstained, cited_pages = rag.parse_answer(final[j], pages, detect_refusal=True)
            nums = []
            for m in rag._CITE.finditer(final[j]):
                nums += [int(x) for x in re.split(r"[،,]", m.group(1)) if x.strip().isdigit()]
            nums = [n for n in dict.fromkeys(nums) if 1 <= n <= len(ps)]
            res = {"question": questions[i], "answer": answer, "abstained": bool(abstained), "status": "ok",
                   "raw_output": final[j], "first_output": first[j], "problem": problems[j],
                   "repaired": problems[j] is not None,
                   "citations": [] if abstained else [{k_: ps[n - 1][k_] for k_ in
                                                       ("n", "passage_id", "document_id", "page", "title", "publisher")}
                                                      for n in nums],
                   "cited_pages": [] if abstained else cited_pages, "passages": ps, "retriever": retriever, "k": k,
                   "retrieval": self.retrieval_setting(retriever), "subquestions": subs_all[j],
                   "model": self.llm, "prompt": rag.PROMPT_VERSION, "from_cache": False,
                   "timings": {"retrieval_s": round(t_ret, 2), "generation_s": round(t_gen, 2)},
                   "created": time.strftime("%Y-%m-%d %H:%M:%S")}
            self.cache.put("answers", akeys[i], res)
            results[i] = res
        return [self._with_printed_pages(r) for r in results]  # type: ignore[misc]

    # ---------------------------------------------------------------- PDF pages
    def pdf_path(self, document_id: str) -> str:
        return os.path.join(REPO_ROOT, "data", "corpus_v1", "pdf", self.pdf_file[document_id])

    def render_page(self, document_id: str, page: int, zoom: float = 1.6) -> str:
        """PNG of one PDF page (rendering only — the system's text always comes from pypdf, never from images)."""
        out = self.cache.path("pages", f"{document_id}_p{int(page):04d}.png")
        if not os.path.exists(out):
            try:
                import pymupdf
            except ImportError:
                import fitz as pymupdf  # older PyMuPDF
            with pymupdf.open(self.pdf_path(document_id)) as doc:
                pix = doc[int(page) - 1].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
                pix.save(out)
        return out
