"""Context engineering: build the prompt context inside a token budget.

Priority order: system prompt > retrieved documents > recent history >
question. Old history is dropped first, documents are de-duplicated and
truncated, and every document keeps a citation tag like [doc:library].
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .retriever import Document


def estimate_tokens(text: str) -> int:
    """Rough estimate (~4 characters per token) - good enough for budgeting."""
    return max(1, len(text) // 4)


@dataclass
class BuiltContext:
    text: str
    estimated_tokens: int
    included_doc_ids: list[str] = field(default_factory=list)
    dropped_history_turns: int = 0


class ContextBuilder:
    def __init__(self, max_tokens: int = 800):
        self.max_tokens = max_tokens

    def build(
        self,
        system: str,
        documents: list[Document],
        question: str,
        history: list[str] | None = None,
    ) -> BuiltContext:
        history = list(history or [])
        budget = self.max_tokens - estimate_tokens(system) - estimate_tokens(question)

        doc_blocks: list[str] = []
        included: list[str] = []
        seen: set[str] = set()
        for doc in documents:
            if doc.id in seen:
                continue
            seen.add(doc.id)
            block = f"[doc:{doc.id}] {doc.title}: {doc.text}"
            cost = estimate_tokens(block)
            if cost > budget:
                # Truncate an oversized document instead of dropping it fully.
                keep_chars = max(budget * 4, 0)
                if keep_chars < 80:
                    continue
                block = block[:keep_chars].rstrip() + " ..."
                cost = estimate_tokens(block)
            doc_blocks.append(block)
            included.append(doc.id)
            budget -= cost
            if budget <= 0:
                break

        kept_history: list[str] = []
        dropped = 0
        for turn in reversed(history):  # newest first
            cost = estimate_tokens(turn)
            if cost <= budget:
                kept_history.append(turn)
                budget -= cost
            else:
                dropped += 1
        kept_history.reverse()

        sections = []
        if kept_history:
            sections.append("Conversation so far:\n" + "\n".join(kept_history))
        if doc_blocks:
            sections.append("\n".join(doc_blocks))
        text = "\n\n".join(sections) if sections else "(no relevant context found)"
        return BuiltContext(
            text=text,
            estimated_tokens=estimate_tokens(system) + estimate_tokens(text) + estimate_tokens(question),
            included_doc_ids=included,
            dropped_history_turns=dropped,
        )
