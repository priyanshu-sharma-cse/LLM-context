"""A tiny TF-IDF retriever (pure Python, no dependencies).

This is the retrieval half of RAG: given a question, find the most relevant
documents so only useful context is sent to the LLM. TF-IDF is a simple,
explainable baseline; embeddings would be the natural upgrade.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "when", "where",
    "who", "how", "does", "do", "did", "in", "on", "at", "to", "of", "for",
    "and", "or", "i", "me", "my", "it", "this", "that", "can", "will",
}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str


class TfidfRetriever:
    def __init__(self, documents: list[Document]):
        self.documents = documents
        self._doc_tokens = [tokenize(f"{d.title} {d.text}") for d in documents]
        doc_freq: Counter[str] = Counter()
        for tokens in self._doc_tokens:
            doc_freq.update(set(tokens))
        n = max(len(documents), 1)
        self._idf = {t: math.log((n + 1) / (df + 1)) + 1 for t, df in doc_freq.items()}
        self._doc_vectors = [self._vectorize(tokens) for tokens in self._doc_tokens]

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        vector = {t: (1 + math.log(c)) * self._idf.get(t, 1.0) for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vector.values())) or 1.0
        return {t: v / norm for t, v in vector.items()}

    def search(self, query: str, k: int = 3) -> list[tuple[Document, float]]:
        query_vector = self._vectorize(tokenize(query))
        scored = []
        for doc, doc_vector in zip(self.documents, self._doc_vectors):
            score = sum(query_vector.get(t, 0.0) * w for t, w in doc_vector.items())
            if score > 0:
                scored.append((doc, round(score, 4)))
        return sorted(scored, key=lambda item: item[1], reverse=True)[:k]
