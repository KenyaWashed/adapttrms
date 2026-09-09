"""
Retrieval module for RAG-TRM v10.

Two retrievers are provided:
  - BM25Retriever  (default): Uses BM25Okapi from rank_bm25. Best for keyword-rich
    financial text. Requires `pip install rank_bm25`.
  - TFIDFRetriever (fallback): Uses sklearn TF-IDF. No extra dependencies.

Both share the same interface:
    retriever.build(documents)        # list of {"question":str, "answer":str}
    retriever.retrieve(query, k=3)    # → list of dicts with "question","answer","score"
    retriever.save(path)              # persist to disk as pickle
    retriever.load(path)              # class method to load from disk

Factory:
    load_retriever(path)              # auto-detect type and load
    build_retriever(documents, type)  # build a new retriever of given type
"""
from __future__ import annotations

import os
import pickle
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


# ── Abstract base ─────────────────────────────────────────────────────────────

class BaseRetriever(ABC):
    """Common interface for all retrievers."""

    documents: List[Dict[str, Any]]

    @abstractmethod
    def build(self, documents: List[Dict[str, Any]]) -> None:
        """Index the corpus."""

    @abstractmethod
    def retrieve(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        """Return top-k similar documents for `query`."""

    @abstractmethod
    def save(self, path: str) -> None:
        """Persist the index to `path` (pickle)."""

    @classmethod
    @abstractmethod
    def load(cls, path: str) -> "BaseRetriever":
        """Load a persisted retriever from `path`."""


# ── BM25 Retriever ────────────────────────────────────────────────────────────

class BM25Retriever(BaseRetriever):
    """
    BM25-based retriever using rank_bm25.BM25Okapi.

    Particularly effective for financial text because BM25 is a term-frequency
    model that rewards exact keyword matches (ticker symbols, financial terms).

    Requires: pip install rank_bm25>=0.2.2
    """

    def __init__(self) -> None:
        self.documents: List[Dict[str, Any]] = []
        self.bm25: Any = None

    def build(self, documents: List[Dict[str, Any]]) -> None:
        """
        Build BM25 index from a list of document dicts.

        Each document should have at minimum:
          - "question": str  — the query/input text
          - "answer":   str  — the expected output text
        """
        try:
            from rank_bm25 import BM25Okapi
        except ImportError as e:
            raise ImportError(
                "rank_bm25 is required for BM25Retriever. "
                "Install it with: pip install rank_bm25"
            ) from e

        self.documents = list(documents)
        tokenized = [doc["question"].lower().split() for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized)

    def retrieve(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        """Return top-k most relevant documents by BM25 score."""
        if self.bm25 is None:
            raise RuntimeError("Call build() before retrieve().")
        tokens = query.lower().split()
        scores = self.bm25.get_scores(tokens)
        top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        results = []
        for idx in top_idx:
            doc = dict(self.documents[idx])
            doc["score"] = float(scores[idx])
            results.append(doc)
        return results

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {"type": "bm25", "documents": self.documents, "bm25": self.bm25}, f,
                protocol=pickle.HIGHEST_PROTOCOL
            )

    @classmethod
    def load(cls, path: str) -> "BM25Retriever":
        with open(path, "rb") as f:
            data = pickle.load(f)
        obj = cls()
        obj.documents = data["documents"]
        obj.bm25 = data["bm25"]
        return obj


# ── TF-IDF Retriever (fallback) ───────────────────────────────────────────────

class TFIDFRetriever(BaseRetriever):
    """
    TF-IDF based retriever using sklearn.

    Fallback when rank_bm25 is not installed. No extra dependencies required
    (sklearn is already in requirements.txt via scikit-learn).
    """

    def __init__(self) -> None:
        self.documents: List[Dict[str, Any]] = []
        self.vectorizer: Any = None
        self.matrix: Any = None

    def build(self, documents: List[Dict[str, Any]]) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.documents = list(documents)
        texts = [doc["question"] for doc in self.documents]
        self.vectorizer = TfidfVectorizer(
            max_features=50_000,
            ngram_range=(1, 2),  # unigrams + bigrams
            sublinear_tf=True,
        )
        self.matrix = self.vectorizer.fit_transform(texts)

    def retrieve(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        from sklearn.metrics.pairwise import cosine_similarity
        import numpy as np
        if self.vectorizer is None:
            raise RuntimeError("Call build() before retrieve().")
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).flatten()
        top_idx = int(len(scores))
        top_k = int(min(k, top_idx))
        top_idx_arr = scores.argsort()[::-1][:top_k]
        results = []
        for idx in top_idx_arr:
            doc = dict(self.documents[int(idx)])
            doc["score"] = float(scores[int(idx)])
            results.append(doc)
        return results

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {"type": "tfidf", "documents": self.documents,
                 "vectorizer": self.vectorizer, "matrix": self.matrix}, f,
                protocol=pickle.HIGHEST_PROTOCOL
            )

    @classmethod
    def load(cls, path: str) -> "TFIDFRetriever":
        with open(path, "rb") as f:
            data = pickle.load(f)
        obj = cls()
        obj.documents = data["documents"]
        obj.vectorizer = data["vectorizer"]
        obj.matrix = data["matrix"]
        return obj


# ── Factory functions ─────────────────────────────────────────────────────────

def build_retriever(
    documents: List[Dict[str, Any]],
    retriever_type: str = "bm25",
) -> BaseRetriever:
    """
    Build and return a retriever of the given type.

    Args:
        documents:      List of {"question": str, "answer": str, ...} dicts.
        retriever_type: "bm25" (default) or "tfidf".

    Returns:
        Fitted retriever ready to call .retrieve().
    """
    if retriever_type == "bm25":
        try:
            r = BM25Retriever()
        except ImportError:
            print("[Retriever] rank_bm25 not found, falling back to TF-IDF.")
            r = TFIDFRetriever()
    elif retriever_type == "tfidf":
        r = TFIDFRetriever()
    else:
        raise ValueError(f"Unknown retriever_type: {retriever_type!r}. Use 'bm25' or 'tfidf'.")
    r.build(documents)
    return r


def load_retriever(path: str) -> BaseRetriever:
    """
    Load a previously saved retriever from `path`.

    The type (BM25 / TF-IDF) is auto-detected from the pickle header.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Retriever index not found at '{path}'. "
            "Run src/retrieval/index_builder.py first."
        )
    with open(path, "rb") as f:
        header = pickle.load(f)
    rtype = header.get("type", "tfidf")
    if rtype == "bm25":
        return BM25Retriever.load(path)
    return TFIDFRetriever.load(path)


def load_task_retriever(
    task_name: str,
    index_dir: str,
    silent: bool = False,
) -> Optional[BaseRetriever]:
    """
    Load a per-task retriever from `{index_dir}/{task_name}.pkl`.

    Returns None (with a warning) if the index file does not exist,
    allowing graceful degradation to no-RAG mode.
    """
    path = os.path.join(index_dir, f"{task_name}.pkl")
    if not os.path.isfile(path):
        if not silent:
            print(
                f"[RAG] No index found for task '{task_name}' at '{path}'. "
                "RAG will be disabled for this task. "
                "Run: python -m src.retrieval.index_builder"
            )
        return None
    return load_retriever(path)
