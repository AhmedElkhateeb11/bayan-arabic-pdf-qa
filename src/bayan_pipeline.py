"""Bayan question answering — the final system, shared by the demo app and the final evaluation.

    qa = BayanQA()                      # GPU: hybrid retrieval + reranker + Qwen (prompt v2, CJK blocked, repair pass)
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

import bayan_preprocess as bp
import bayan_rag as rag
import bayan_retrieval as br
from bayan_cache import REPO_ROOT, BayanCache, make_key

E5 = "intfloat/multilingual-e5-large"
GATE = "Omartificial-Intelligence-Space/GATE-AraBert-v1"
RERANKER = "BAAI/bge-reranker-v2-m3"
LLM_7B = "Qwen/Qwen2.5-7B-Instruct"
LLM_3B = "Qwen/Qwen2.5-3B-Instruct"
BM25_K1, BM25_B = 1.2, 0.9          # tuned on the dev split in Milestone 2
RRF_K, RRF_WEIGHTS = 20, (1.0, 1.0, 1.0)
FIRST_DEPTH, RERANK_DEPTH = 100, 50
RETRIEVAL_VERSION = "r1"
RETRIEVERS = ("hybrid", "bm25")


def pick_llm(gpu_gb: float) -> str:
    """Qwen2.5-7B on GPUs with at least 20 GB (L4, A100), 3B otherwise (T4), as in Milestone 2."""
    return LLM_7B if gpu_gb >= 20 else LLM_3B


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

    def generate(self, batches, batch_size=8):
        out = []
        for m in batches:
            u = m[-1]["content"]
            if "اختبار" in u and "تنبيه" not in u:
                out.append("[1]")
                continue
            hit = re.search(r"\[1\] (.+?)(?:\n|$)", u)
            out.append((hit.group(1)[:160] + " [1]") if hit else rag.ABSTAIN_TEXT)
        return out


# ---------------------------------------------------------------- the system
class BayanQA:
    def __init__(self, cache: Optional[BayanCache] = None, mode: Optional[str] = None, llm: Optional[str] = None,
                 mock: Optional[bool] = None, log=print):
        self.log = log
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

        self.bm25 = self._bm25()
        self.e5 = self.gate = self.reranker = self.gen = None
        if self.mode == "full":
            if self.mock:
                toks = [t.split() for t in P.tfidf_text]
                self.e5, self.gate, self.reranker = MockDense(self.clean), MockDense(self.clean), MockReranker(toks)
                self.gen = MockGenerator()
            else:
                dev = self.hw["device"]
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

    def load_llm(self, name: str) -> None:
        """Swap the answer model (the final evaluation runs 3B, then 7B, in one session). Retrieval models stay."""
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
            self.gen = rag.Generator(name, model_path=self.cache.model_dir(name, log=self.log), max_new_tokens=200,
                                     suppress_cjk=True,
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
        return {"mode": self.mode, "answer_model": self.llm, "prompt": rag.PROMPT_VERSION, **self.hw,
                "cache_root": self.cache.root, "cached_answers": self.cache.count("answers"),
                "passages": len(self.pid), "documents": len(self.titles), "load_seconds": round(self.load_seconds, 1)}

    def _tag(self) -> str:
        return "mock" if self.mock else "real"

    def retrieve(self, questions: Sequence[str], retriever: str = "hybrid") -> List[List[tuple]]:
        """Top passages per question, best first, as (passage index, score). Hybrid: RRF of BM25, e5 and GATE
        (top 100 each), then the fused top 50 reranked by the cross-encoder. Results are cached per question."""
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

    def _passage(self, n: int, idx: int, score: float) -> Dict[str, object]:
        doc = self.P.document_id[idx]
        return {"n": n, "passage_id": self.pid[idx], "document_id": doc, "page": int(self.P.pdf_page[idx]),
                "title": self.titles.get(doc, doc), "publisher": self.publishers.get(doc, ""),
                "score": round(float(score), 4), "text": self.clean[idx]}

    # ---------------------------------------------------------------- answering
    def answer_key(self, question: str, retriever: str, k: int, llm: Optional[str] = None) -> str:
        return make_key("ans", norm_question(question), retriever, k, llm or self.llm, rag.PROMPT_VERSION,
                        RETRIEVAL_VERSION)

    def ask(self, question: str, k: int = 5, retriever: str = "hybrid", use_cache: bool = True,
            cache_models: Optional[Sequence[str]] = None) -> Dict[str, object]:
        return self.ask_batch([question], k=k, retriever=retriever, use_cache=use_cache, cache_models=cache_models)[0]

    def ask_batch(self, questions: Sequence[str], k: int = 5, retriever: str = "hybrid", use_cache: bool = True,
                  batch_size: int = 4, cache_models: Optional[Sequence[str]] = None) -> List[Dict[str, object]]:
        """Answer questions, reusing cached answers. ``cache_models`` is the order in which cached answers of
        answer models are looked up: by default only the model loaded now (what the evaluation needs); the demo
        passes (7B, 3B), so a question answered once shows the same answer on any GPU, or with none."""
        if cache_models is None:
            cache_models = [self.llm] if self.mode == "full" else [LLM_7B, LLM_3B]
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
            return results  # type: ignore[return-value]

        t0 = time.time()
        rankings = self.retrieve([questions[i] for i in todo], retriever)
        t_ret = (time.time() - t0) / len(todo)
        tops = [r[:k] for r in rankings]
        passages = [[self._passage(n, idx, s) for n, (idx, s) in enumerate(top, 1)] for top in tops]

        if self.mode != "full":
            for i, ps in zip(todo, passages):
                results[i] = {"question": questions[i], "answer": None, "abstained": False, "status": "no_gpu",
                              "citations": [], "passages": ps, "retriever": "bm25", "k": k, "model": None,
                              "from_cache": False, "timings": {"retrieval_s": round(t_ret, 2), "generation_s": 0}}
            return results  # type: ignore[return-value]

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
                   "model": self.llm, "prompt": rag.PROMPT_VERSION, "from_cache": False,
                   "timings": {"retrieval_s": round(t_ret, 2), "generation_s": round(t_gen, 2)},
                   "created": time.strftime("%Y-%m-%d %H:%M:%S")}
            self.cache.put("answers", akeys[i], res)
            results[i] = res
        return results  # type: ignore[return-value]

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
