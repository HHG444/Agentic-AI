"""
Embedding helpers.

get_embeddings() returns the class model (sentence-transformers/all-MiniLM-L6-v2, 384 dims)
through langchain-huggingface. If that package or the download is unavailable it falls back to
HashingEmbeddings - a crude, offline, keyword-based stand-in so pipelines still run.
The fallback does NOT understand meaning; use it only to test code flow.
"""
from __future__ import annotations

import hashlib
import math
import re

CLASS_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

try:  # subclass LangChain's interface so vector stores like FAISS accept it
    from langchain_core.embeddings import Embeddings as _Base
except ImportError:
    _Base = object


class HashingEmbeddings(_Base):
    """Offline stand-in with the same two methods LangChain embeddings expose."""

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.model_name = f"offline-hashing-{dim}d (NOT semantic)"

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        words = re.findall(r"[a-z0-9]+", text.lower())
        grams = words + [w[i : i + 3] for w in words for i in range(max(1, len(w) - 2))]
        for g in grams:
            h = int(hashlib.md5(g.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 8) % 2 else -1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if isinstance(texts, str):  # the classic class bug - see notes
            raise TypeError("embed_documents expects a LIST of strings, e.g. [text]")
        return [self._vec(t) for t in texts]


def get_embeddings(model_name: str = CLASS_MODEL, offline_only: bool = False):
    try:
        from langchain_huggingface import HuggingFaceEmbeddings

        kwargs = {"device": "cpu"}
        if offline_only:
            kwargs["local_files_only"] = True  # requires the model already in your HF cache
        emb = HuggingFaceEmbeddings(model_name=model_name, model_kwargs=kwargs)
        emb.embed_query("warm-up")  # forces the download / load now
        emb.model_label = model_name
        return emb
    except Exception as err:  # noqa: BLE001 - we want a friendly fallback for students
        print(f"[embeddings] Could not load {model_name} ({type(err).__name__}: {str(err)[:120]})")
        print("[embeddings] Falling back to offline HashingEmbeddings (keyword-based, not semantic).")
        emb = HashingEmbeddings()
        emb.model_label = emb.model_name
        return emb


def cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)
