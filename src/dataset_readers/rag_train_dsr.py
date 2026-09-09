"""
RAG-augmented Training Dataset Reader for TRM v10.

Extends TrainDatasetReader by prepending top-k retrieved training examples
(from a per-task BM25/TF-IDF index) to each input prompt before tokenisation.

RAG prompt format
-----------------
[Context 1]: <retrieved_question_1> <retrieved_answer_1>
[Context 2]: <retrieved_question_2> <retrieved_answer_2>
[Context k]: <retrieved_question_k> <retrieved_answer_k>

<original_question>
<original_answer>

Supervision is applied ONLY on the original answer tokens (same as non-RAG).

Key design decisions
---------------------
1. Leave-one-out retrieval: the current training example is excluded from
   its own context by checking string similarity (prevents trivial retrieval).
2. Context token budget: the total RAG prefix is hard-capped at
   `rag_max_context_tokens` (default 256) to preserve question/answer space
   within `max_length=1024`.
3. Graceful degradation: if the retriever is None (index not found), the
   reader silently falls back to plain (non-RAG) tokenisation.
"""
from __future__ import annotations

import torch
from typing import Any, Dict, List, Optional

from src.dataset_readers.train_dsr import TrainDatasetReader
from src.retrieval.retriever import BaseRetriever, load_task_retriever


# ── Context builder helpers ───────────────────────────────────────────────────

def _truncate_text(text: str, max_chars: int) -> str:
    """Truncate text to ~max_chars characters (coarse token budget guard)."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + " …"


def _build_rag_prefix(
    results:            List[Dict[str, Any]],
    max_context_tokens: int,
    tokenizer,
    k:                  int,
) -> str:
    """
    Format top-k retrieved results as a RAG prefix string.

    Each context item is truncated so the total prefix stays within
    `max_context_tokens` when tokenised.

    Returns an empty string if `results` is empty.
    """
    if not results:
        return ""

    # Approximate chars per token (GPT-2 avg ~4 chars/token)
    chars_per_item = max(50, (max_context_tokens * 4) // max(1, k))

    lines = []
    for i, r in enumerate(results[:k], 1):
        q = _truncate_text(r["question"].strip(), chars_per_item // 2)
        a = _truncate_text(r["answer"].strip(),   chars_per_item // 2)
        lines.append(f"[Context {i}]: {q}{a}")

    prefix = "\n".join(lines) + "\n\n"

    # Hard cap: re-tokenise and re-decode to enforce token budget
    try:
        token_ids = tokenizer(
            prefix,
            truncation=True,
            max_length=max_context_tokens,
            add_special_tokens=False,
        )["input_ids"]
        prefix = tokenizer.decode(token_ids, skip_special_tokens=True) + "\n\n"
    except Exception:
        pass  # Fall back to char-truncated version

    return prefix


# ── RAG Dataset Reader ────────────────────────────────────────────────────────

class RAGTrainDatasetReader(TrainDatasetReader):
    """
    Training dataset reader with retrieval-augmented prompts.

    Inherits all data loading and tokenisation logic from TrainDatasetReader.
    Only the instance-building methods are overridden to inject RAG context.

    Parameters
    ----------
    retriever : BaseRetriever | None
        A pre-built, task-specific retriever. If None, falls back to plain SFT.
    rag_k : int
        Number of examples to retrieve per query.
    rag_max_context_tokens : int
        Maximum tokens the RAG prefix may consume in the context window.
    All other kwargs are forwarded to TrainDatasetReader.
    """

    def __init__(
        self,
        retriever:               Optional[BaseRetriever],
        rag_k:                   int = 3,
        rag_max_context_tokens:  int = 256,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.retriever               = retriever
        self.rag_k                   = rag_k
        self.rag_max_context_tokens  = rag_max_context_tokens

        if retriever is not None:
            print(
                f"[RAGTrainDSR] task={kwargs.get('task_name','?')}  "
                f"rag_k={rag_k}  ctx_budget={rag_max_context_tokens} tokens  "
                f"retriever={type(retriever).__name__}"
            )
        else:
            print(
                f"[RAGTrainDSR] task={kwargs.get('task_name','?')}  "
                "retriever=None → RAG disabled (falling back to plain SFT)."
            )

    # ── Internal: retrieve & format ──────────────────────────────────────────

    def _get_rag_prefix(self, query: str) -> str:
        """Retrieve and format RAG context for `query`."""
        if self.retriever is None:
            return ""

        try:
            # Retrieve k+1 to allow leave-one-out filtering
            results = self.retriever.retrieve(query, k=self.rag_k + 1)
        except Exception as exc:
            print(f"[RAGTrainDSR] Retrieval error: {exc}")
            return ""

        # Leave-one-out: drop if the retrieved question is (nearly) identical
        # to the current query (exact same text = the example retrieving itself).
        query_prefix = query[:60].lower()
        results = [
            r for r in results
            if r["question"][:60].lower() != query_prefix
        ]

        return _build_rag_prefix(
            results,
            max_context_tokens=self.rag_max_context_tokens,
            tokenizer=self.tokenizer,
            k=self.rag_k,
        )

    # ── Override instance builders ────────────────────────────────────────────

    def _build_completion_instance(self, entry: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        RAG-augmented version of the completion instance builder.
        Prepends retrieved context to the question before tokenising.
        """
        question = self.task.get_question(entry)
        answer   = self.task.get_answer(entry)
        prefix   = self._get_rag_prefix(question)

        aug_question = prefix + question  # RAG prefix + original question

        # Tokenise question portion to find supervision boundary
        q_ids = self.tokenizer(
            aug_question,
            truncation=True,
            max_length=self.max_length - self.generate_max_len,
            add_special_tokens=self.add_bos_token,
        )["input_ids"]

        # Tokenise full sequence (question + answer)
        full_text = aug_question + answer
        qa_ids = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_length,
            add_special_tokens=self.add_bos_token,
        )["input_ids"]

        if self.tokenizer.eos_token_id is not None:
            qa_ids = qa_ids + [self.tokenizer.eos_token_id]
        qa_ids = qa_ids[:self.max_length]

        input_ids = torch.tensor(qa_ids, dtype=torch.long)
        labels    = input_ids.clone()
        q_len     = min(len(q_ids), len(qa_ids))
        labels[:q_len] = self.ignore_index  # supervise only on answer tokens

        return {
            "input_ids":      input_ids,
            "labels":         labels,
            "attention_mask": torch.ones_like(input_ids),
            "task_type_id":   torch.tensor(self.task_type_id, dtype=torch.long),
        }

    def _build_choice_instance(self, entry: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        RAG-augmented version of the choice instance builder.
        Prepends retrieved context to the question before tokenising.
        """
        question = self.task.get_question(entry)
        answer   = self.task.get_answer(entry)
        prefix   = self._get_rag_prefix(question)

        aug_question = prefix + question

        q_ids = self.tokenizer(
            aug_question,
            truncation=True,
            max_length=self.max_length - 32,  # reserve 32 tokens for answer
            add_special_tokens=self.add_bos_token,
        )["input_ids"]

        full_text = aug_question + answer
        qa_ids = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_length,
            add_special_tokens=self.add_bos_token,
        )["input_ids"]

        if self.tokenizer.eos_token_id is not None:
            qa_ids = qa_ids + [self.tokenizer.eos_token_id]
        qa_ids = qa_ids[:self.max_length]

        input_ids = torch.tensor(qa_ids, dtype=torch.long)
        labels    = input_ids.clone()
        q_len     = min(len(q_ids), len(qa_ids))
        labels[:q_len] = self.ignore_index

        return {
            "input_ids":      input_ids,
            "labels":         labels,
            "attention_mask": torch.ones_like(input_ids),
            "task_type_id":   torch.tensor(self.task_type_id, dtype=torch.long),
        }
