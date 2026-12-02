"""Retrievers for Bayan. Every retriever returns, for each query, a list of (passage_index, score) pairs,
best first. Passage indices refer to the row order of the processed passage table.

  BM25Retriever      lexical baseline (bm25s) on the TF-IDF view (normalised, stop words removed, light-stemmed)
  TfidfRetriever     TF-IDF cosine (scikit-learn) on the same view
  DenseRetriever     sentence-transformers bi-encoder on the clean view (GPU in Colab)
  rrf_fuse           reciprocal-rank fusion of several rankings
  CrossEncoderReranker  re-scores (query, passage) pairs with a cross-encoder
"""
from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# bm25s runs a small JAX operation when it is imported. On Colab, JAX is pre-installed with GPU support and would
# then reserve 75 % of the GPU for itself, leaving too little for the embedding models and the LLM. BM25 does not
# need the GPU, so JAX is kept on the CPU. This must happen before bm25s (and therefore jax) is first imported.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np

Ranking = List[Tuple[int, float]]
_ENCODERS: Dict[Tuple[str, Optional[str], int], object] = {}  # one loaded copy per embedding model


def release_encoders():
    """Drop the shared embedding models (call before loading a large LLM)."""
    _ENCODERS.clear()
    _free_cuda()


def _free_cuda():
    try:
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        pass


def _topk(scores: np.ndarray, k: int) -> Ranking:
    k = min(k, scores.shape[0])
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx], kind="stable")]
    return [(int(i), float(scores[i])) for i in idx]


# ------------------------------------------------------------------ lexical
class BM25Retriever:
    """Okapi BM25 over pre-tokenised documents. `tokenizer` maps a query string to tokens and must match
    how the documents were tokenised (here: bayan_preprocess.tfidf_tokens)."""

    def __init__(self, doc_tokens: Sequence[Sequence[str]], tokenizer: Callable[[str], List[str]],
                 k1: float = 1.5, b: float = 0.75):
        import bm25s
        self.tokenizer, self.k1, self.b = tokenizer, k1, b
        self.model = bm25s.BM25(k1=k1, b=b)
        self.model.index([list(t) for t in doc_tokens], show_progress=False)
        self.n = len(doc_tokens)

    def search(self, queries: Sequence[str], k: int = 100) -> List[Ranking]:
        out = []
        for q in queries:
            toks = self.tokenizer(q)
            scores = self.model.get_scores(toks) if toks else np.zeros(self.n)
            out.append(_topk(np.asarray(scores, dtype=np.float32), k))
        return out


class TfidfRetriever:
    """TF-IDF with sublinear term frequency and word uni+bigrams; cosine similarity (rows are L2-normalised)."""

    def __init__(self, doc_tokens: Sequence[Sequence[str]], tokenizer: Callable[[str], List[str]],
                 ngram_range=(1, 2), min_df: int = 1, sublinear_tf: bool = True):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.tokenizer = tokenizer
        self.vec = TfidfVectorizer(analyzer="word", tokenizer=lambda x: x, preprocessor=lambda x: x,
                                   token_pattern=None, lowercase=False, ngram_range=ngram_range,
                                   min_df=min_df, sublinear_tf=sublinear_tf)
        self.X = self.vec.fit_transform([list(t) for t in doc_tokens])

    def search(self, queries: Sequence[str], k: int = 100) -> List[Ranking]:
        Q = self.vec.transform([self.tokenizer(q) for q in queries])
        S = (Q @ self.X.T).toarray()
        return [_topk(S[i], k) for i in range(S.shape[0])]


# ------------------------------------------------------------------ dense
class DenseRetriever:
    """Bi-encoder retrieval with sentence-transformers. Passage embeddings are cached to `cache_path`
    (.npy) so the corpus is encoded once per model."""

    def __init__(self, model_name: str, passages: Sequence[str], query_prefix: str = "",
                 passage_prefix: str = "", batch_size: int = 64, max_seq_length: int = 512,
                 cache_path: Optional[str] = None, device: Optional[str] = None):
        from sentence_transformers import SentenceTransformer
        self.model_name, self.query_prefix = model_name, query_prefix
        key = (model_name, device, max_seq_length)
        if key not in _ENCODERS:  # retrievers built on the same model (e.g. raw vs clean text) share one copy
            m = SentenceTransformer(model_name, device=device)
            m.max_seq_length = max_seq_length
            if device != "cpu":
                try:
                    m.half()
                except Exception:
                    pass
            _ENCODERS[key] = m
        self.model = _ENCODERS[key]
        if cache_path and os.path.exists(cache_path):
            self.E = np.load(cache_path)
            assert self.E.shape[0] == len(passages), "cached embeddings do not match the passage table"
        else:
            texts = [passage_prefix + p for p in passages]
            while True:
                try:
                    self.E = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                               convert_to_numpy=True, show_progress_bar=True).astype(np.float32)
                    break
                except RuntimeError as e:  # torch.cuda.OutOfMemoryError is a RuntimeError
                    if "out of memory" not in str(e).lower() or batch_size <= 4:
                        raise
                    _free_cuda()
                    batch_size //= 2
                    print(f"GPU out of memory: encoding batch reduced to {batch_size}")
            if cache_path:
                os.makedirs(os.path.dirname(cache_path), exist_ok=True)
                np.save(cache_path, self.E)

    def search(self, queries: Sequence[str], k: int = 100) -> List[Ranking]:
        Q = self.model.encode([self.query_prefix + q for q in queries], normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
        S = Q @ self.E.T
        return [_topk(S[i], k) for i in range(S.shape[0])]


# ------------------------------------------------------------------ fusion and reranking
def rrf_fuse(rankings: Sequence[Ranking], k: int = 60, weights: Optional[Sequence[float]] = None,
             depth: int = 100) -> Ranking:
    """Reciprocal-rank fusion (Cormack et al., 2009): score(d) = sum_i w_i / (k + rank_i(d))."""
    weights = weights or [1.0] * len(rankings)
    acc: Dict[int, float] = {}
    for w, ranking in zip(weights, rankings):
        for r, (idx, _) in enumerate(ranking, 1):
            acc[idx] = acc.get(idx, 0.0) + w / (k + r)
    return sorted(acc.items(), key=lambda x: -x[1])[:depth]


class CrossEncoderReranker:
    """Re-scores the top candidates of a first-stage ranking with a cross-encoder (query and passage read
    together), which is slower but more accurate than a bi-encoder."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", max_length: int = 512,
                 batch_size: int = 32, device: Optional[str] = None):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name, max_length=max_length, device=device)
        if device != "cpu":
            try:
                self.model.model.half()
            except Exception:
                pass
        self.batch_size = batch_size

    def rerank(self, query: str, candidates: Ranking, passages: Sequence[str], top_n: int = 50) -> Ranking:
        cand = candidates[:top_n]
        if not cand:
            return []
        pairs = [(query, passages[i]) for i, _ in cand]
        while True:
            try:
                scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
                break
            except RuntimeError as e:
                if "out of memory" not in str(e).lower() or self.batch_size <= 2:
                    raise
                _free_cuda()
                self.batch_size //= 2
                print(f"GPU out of memory: reranking batch reduced to {self.batch_size}")
        order = np.argsort(-np.asarray(scores), kind="stable")
        return [(cand[j][0], float(scores[j])) for j in order]
