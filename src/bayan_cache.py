"""Persistent cache for Bayan (Google Drive in Colab, a local folder elsewhere).

Layout under the cache root (default: MyDrive/bayan_cache when Drive is mounted, else <repo>/cache):

    e5_clean.npy, gate_clean.npy, ...   passage embeddings (same names as the Milestone 2 run, so they are reused)
    models/<org>__<name>/                model weights, copied to the local disk before loading
    indexes/                             pickled BM25 index
    retrieval/<kk>/<key>.json            rankings per question + retriever + settings
    answers/<kk>/<key>.json              final answers per question + settings + model + prompt version
    pages/<document_id>_p<page>.png      rendered PDF pages
    tokens/<model>__cjk.json             vocabulary ids blocked during decoding
    wheels/, nltk_data/                  Python packages and NLTK stop words

Keys are SHA-1 hashes of the normalised question and every setting that changes the result, so a changed
prompt, model or retriever never returns a stale answer, and the same question always returns the same answer.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from typing import Any, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DRIVE_ROOT = "/content/drive/MyDrive/bayan_cache"
LOCAL_MODELS = "/content/bayan_models" if os.path.isdir("/content") else os.path.join(REPO_ROOT, "cache", "_models_local")


def default_root() -> str:
    env = os.environ.get("BAYAN_CACHE")
    if env:
        return env
    if os.path.isdir("/content/drive/MyDrive"):
        return DRIVE_ROOT
    return os.path.join(REPO_ROOT, "cache")


def make_key(*parts: Any) -> str:
    return hashlib.sha1(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def free_gb(path: str) -> float:
    try:
        return shutil.disk_usage(path).free / 1e9
    except OSError:
        return 0.0


class BayanCache:
    def __init__(self, root: Optional[str] = None, read_only: bool = False):
        self.root = root or default_root()
        self.read_only = read_only
        os.makedirs(self.root, exist_ok=True)

    def path(self, *parts: str) -> str:
        p = os.path.join(self.root, *parts)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p

    # ---------------------------------------------------------------- small JSON records
    def _rec(self, kind: str, key: str) -> str:
        return self.path(kind, key[:2], key + ".json")

    def get(self, kind: str, key: str) -> Optional[dict]:
        p = os.path.join(self.root, kind, key[:2], key + ".json")
        if not os.path.exists(p):
            return None
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return None

    def put(self, kind: str, key: str, value: dict) -> None:
        if self.read_only:
            return
        p = self._rec(kind, key)
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False)
        os.replace(tmp, p)

    def count(self, kind: str) -> int:
        d = os.path.join(self.root, kind)
        if not os.path.isdir(d):
            return 0
        return sum(len(fs) for _, _, fs in os.walk(d))

    # ---------------------------------------------------------------- model weights
    def model_dir(self, repo_id: str, keep_on_drive: bool = True, min_free_gb: float = 2.0, log=print) -> str:
        """Local folder with the model's files. Order: an existing local copy; a copy on the cache (Drive) copied
        to the local disk; otherwise a download from the Hugging Face Hub, which is then also saved to the cache
        when there is room. Loading always happens from the local disk (fast); the cache only keeps a copy."""
        name = repo_id.replace("/", "__")
        local = os.path.join(LOCAL_MODELS, name)
        cached = os.path.join(self.root, "models", name)
        done = ".bayan_complete"
        if os.path.exists(os.path.join(local, done)):
            return local
        if os.path.exists(os.path.join(cached, done)):
            t0 = time.time()
            if os.path.isdir(local):
                shutil.rmtree(local)
            copy_tree_parallel(cached, local)
            log(f"  {repo_id}: copied from the Drive cache ({_dir_gb(local):.1f} GB, {time.time() - t0:.0f}s)")
            return local
        from huggingface_hub import snapshot_download
        log(f"  {repo_id}: not cached yet — downloading from Hugging Face (first run only) …")
        t0 = time.time()
        # safetensors weights + configs/tokenizer files only (skips duplicate .bin weights and ONNX exports)
        light = ["*.json", "*.jinja", "*.safetensors", "*.txt", "*.model", "*.py", "*.tiktoken", "1_Pooling/*", "*.md"]
        snapshot_download(repo_id, local_dir=local, allow_patterns=light, ignore_patterns=["onnx/*", "openvino/*"])
        if not any(f.endswith(".safetensors") for _, _, fs in os.walk(local) for f in fs):
            snapshot_download(repo_id, local_dir=local, allow_patterns=["*.bin"], ignore_patterns=["onnx/*", "openvino/*"])
        open(os.path.join(local, done), "w").close()
        size = _dir_gb(local)
        log(f"  {repo_id}: downloaded {size:.1f} GB in {time.time() - t0:.0f}s")
        room = free_gb(self.root)
        if keep_on_drive and not self.read_only and room <= size + min_free_gb:
            log(f"  {repo_id}: not saved to the cache — only {room:.1f} GB free there")
        if keep_on_drive and not self.read_only and room > size + min_free_gb:
            log(f"  {repo_id}: saving a copy to the cache for later runs …")
            tmp = cached + ".partial"
            if os.path.isdir(tmp):
                shutil.rmtree(tmp)
            copy_tree_parallel(local, tmp)
            if os.path.isdir(cached):
                shutil.rmtree(cached)
            os.replace(tmp, cached)
        return local


def copy_tree_parallel(src: str, dst: str, workers: int = 4, last: str = ".bayan_complete") -> None:
    """Copies a folder with several files in flight (Google Drive reads one large file slowly but several at once
    much faster), largest files first. The completion marker is copied last, so an interrupted copy never looks
    complete."""
    from concurrent.futures import ThreadPoolExecutor
    jobs = []
    for d, _, fs in os.walk(src):
        rel = os.path.relpath(d, src)
        os.makedirs(os.path.join(dst, rel), exist_ok=True)
        jobs += [(os.path.join(d, f), os.path.join(dst, rel, f)) for f in fs]
    marker = [j for j in jobs if os.path.basename(j[0]) == last]
    jobs = sorted((j for j in jobs if j not in marker), key=lambda j: -os.path.getsize(j[0]))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for _ in ex.map(lambda j: shutil.copy2(*j), jobs):
            pass
    for a, b in marker:
        shutil.copy2(a, b)


def _dir_gb(path: str) -> float:
    total = 0
    for d, _, fs in os.walk(path):
        for f in fs:
            try:
                total += os.path.getsize(os.path.join(d, f))
            except OSError:
                pass
    return total / 1e9
