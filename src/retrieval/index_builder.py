"""
Build per-task BM25/TF-IDF retrieval indices for RAG-TRM v10.

This script loads the training split of each financial task, extracts
(question, answer) pairs, builds a retrieval index, and saves it to disk.
Run this ONCE before starting RAG training or inference.

Usage
-----
  # Build all finance task indices (default)
  python -m src.retrieval.index_builder

  # Custom paths
  python -m src.retrieval.index_builder \\
      --index_dir /kaggle/working/rag_index \\
      --cache_dir /kaggle/working/cache \\
      --retriever_type bm25

  # Single task
  python -m src.retrieval.index_builder --tasks NER ConvFinQA

Output
------
  {index_dir}/
    NER.pkl
    FPB.pkl
    FiQA_SA.pkl
    Headline.pkl
    ConvFinQA.pkl
    index_meta.json   ← summary: task → num_docs, retriever_type, build_time
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure repo root is on path when run as a module from any directory
_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.retrieval.retriever import BaseRetriever, build_retriever
from src.dataset_readers.task import task_map


# ── Task → HuggingFace dataset config ────────────────────────────────────────

TASK_HF_CONFIG: Dict[str, tuple] = {
    "NER":       ("AdaptLLM/finance-tasks", "NER"),
    "FPB":       ("AdaptLLM/finance-tasks", "FPB"),
    "FiQA_SA":   ("AdaptLLM/finance-tasks", "FiQA_SA"),
    "Headline":  ("AdaptLLM/finance-tasks", "Headline"),
    "ConvFinQA": ("AdaptLLM/finance-tasks", "ConvFinQA"),
}

DEFAULT_TASKS = list(TASK_HF_CONFIG.keys())


# ── Document extraction ───────────────────────────────────────────────────────

def _extract_documents(
    task_name: str,
    cache_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Load training data for `task_name` and extract (question, answer) dicts.

    Falls back to the test split if no train split exists (NER has only 98
    test examples; FPB/Headline/ConvFinQA have dedicated train splits).
    """
    from datasets import load_dataset

    if task_name not in TASK_HF_CONFIG:
        raise ValueError(f"Unknown task: {task_name!r}. Choose from {list(TASK_HF_CONFIG)}")

    task_obj = task_map.cls_dic[task_name]()
    repo, cfg_name = TASK_HF_CONFIG[task_name]

    ds = load_dataset(repo, cfg_name, cache_dir=cache_dir)

    # Prefer train split for index building (more diverse examples)
    if "train" in ds:
        data = list(ds["train"])
        split_used = "train"
    else:
        data = list(ds["test"])
        split_used = "test"
        print(f"  [Warning] No train split for {task_name}; using test split as corpus.")

    documents = []
    for entry in data:
        try:
            question = task_obj.get_question(entry)
            answer   = task_obj.get_answer(entry)
            documents.append({
                "question": question,
                "answer":   answer,
                "task":     task_name,
                "split":    split_used,
            })
        except Exception as exc:
            # Skip malformed entries silently
            continue

    return documents


# ── Index builder ─────────────────────────────────────────────────────────────

def build_task_index(
    task_name:      str,
    index_dir:      str,
    cache_dir:      Optional[str] = None,
    retriever_type: str = "bm25",
    overwrite:      bool = False,
) -> Dict[str, Any]:
    """
    Build and save the retrieval index for one task.

    Returns a metadata dict with task stats.
    """
    save_path = os.path.join(index_dir, f"{task_name}.pkl")

    if os.path.isfile(save_path) and not overwrite:
        print(f"  [Skip] {task_name}: index already exists at {save_path}. "
              "Use --overwrite to rebuild.")
        # Read existing meta
        return {"task": task_name, "path": save_path, "skipped": True}

    t0 = time.time()
    print(f"  [{task_name}] Loading training data...")
    docs = _extract_documents(task_name, cache_dir=cache_dir)
    print(f"  [{task_name}] {len(docs)} examples loaded. Building {retriever_type} index...")

    retriever = build_retriever(docs, retriever_type=retriever_type)
    retriever.save(save_path)

    elapsed = time.time() - t0
    print(f"  [{task_name}] ✓ Saved → {save_path}  ({elapsed:.1f}s)")

    return {
        "task":           task_name,
        "num_docs":       len(docs),
        "retriever_type": retriever_type,
        "build_time_s":   round(elapsed, 2),
        "path":           save_path,
        "skipped":        False,
    }


def build_all_indices(
    tasks:          List[str],
    index_dir:      str,
    cache_dir:      Optional[str] = None,
    retriever_type: str = "bm25",
    overwrite:      bool = False,
) -> None:
    """Build indices for all tasks and write a summary JSON."""
    os.makedirs(index_dir, exist_ok=True)
    print(f"\n{'='*60}")
    print(f"  Building RAG indices — {retriever_type.upper()}")
    print(f"  Index dir : {index_dir}")
    print(f"  Tasks     : {tasks}")
    print(f"{'='*60}\n")

    meta_all = []
    for task_name in tasks:
        meta = build_task_index(
            task_name, index_dir,
            cache_dir=cache_dir,
            retriever_type=retriever_type,
            overwrite=overwrite,
        )
        meta_all.append(meta)

    # Write summary
    meta_path = os.path.join(index_dir, "index_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta_all, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  Index build complete. Summary → {meta_path}")
    for m in meta_all:
        if m.get("skipped"):
            print(f"  {m['task']:12s}: SKIPPED (already exists)")
        else:
            print(f"  {m['task']:12s}: {m['num_docs']:5d} docs  "
                  f"({m['build_time_s']:.1f}s)  → {m['path']}")
    print(f"{'='*60}\n")


# ── Smoke test ────────────────────────────────────────────────────────────────

def smoke_test(index_dir: str, task_name: str = "FPB") -> None:
    """Quick sanity check: load index and run a sample query."""
    from src.retrieval.retriever import load_retriever
    path = os.path.join(index_dir, f"{task_name}.pkl")
    if not os.path.isfile(path):
        print(f"[SmokeTest] Index {path} not found. Skipping.")
        return

    print(f"\n[SmokeTest] Loading {task_name} index from {path}...")
    r = load_retriever(path)
    query = "The company reported strong quarterly earnings growth."
    results = r.retrieve(query, k=3)
    print(f"[SmokeTest] Query: {query!r}")
    print(f"[SmokeTest] Top-3 retrieved:")
    for i, res in enumerate(results, 1):
        q_preview = res["question"][:80].replace("\n", " ")
        a_preview = res["answer"][:30].replace("\n", " ")
        print(f"  [{i}] score={res['score']:.4f}  q={q_preview!r}  a={a_preview!r}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build per-task retrieval indices for RAG-TRM v10."
    )
    p.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS,
                   help="Tasks to index (default: all finance tasks)")
    p.add_argument("--index_dir", default="./rag_index",
                   help="Directory to save index files (default: ./rag_index)")
    p.add_argument("--cache_dir", default=None,
                   help="HuggingFace dataset cache directory")
    p.add_argument("--retriever_type", choices=["bm25", "tfidf"], default="bm25",
                   help="Retriever type (default: bm25)")
    p.add_argument("--overwrite", action="store_true",
                   help="Overwrite existing indices")
    p.add_argument("--smoke_test", action="store_true",
                   help="Run a quick smoke test after building")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    build_all_indices(
        tasks=args.tasks,
        index_dir=args.index_dir,
        cache_dir=args.cache_dir,
        retriever_type=args.retriever_type,
        overwrite=args.overwrite,
    )
    if args.smoke_test:
        smoke_test(args.index_dir, task_name=args.tasks[0])
