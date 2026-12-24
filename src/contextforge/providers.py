"""LLM providers.

`MockLLM` is a deterministic offline stand-in so the whole pipeline
(retrieval -> context -> tool loop -> evaluation) can run and be tested
without an API key. `OpenAICompatibleProvider` talks to any
OpenAI-compatible chat API when LLM_API_KEY is set.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request

from .retriever import tokenize


class MockLLM:
    """Rule-based fake model that follows the same Action/Final protocol."""

    def complete(self, prompt: str) -> str:
        question = self._section(prompt, "Question:", "\n\nWork step by step")
        scratchpad = prompt.split("Scratchpad:", 1)[-1]

        observation = re.findall(r"Observation: (.+)", scratchpad)
        if observation:
            return f"Final: The answer is {observation[-1].strip()}."

        expression = self._find_expression(question)
        if expression:
            return f"Action: calculator({expression})"

        context = self._section(prompt, "Context:", "\n\nAvailable tools:")
        best = self._best_sentence(question, context)
        if best is None:
            return "Final: I do not have enough information in the provided context to answer that."
        sentence, doc_id = best
        return f"Final: {sentence} [doc:{doc_id}]"

    @staticmethod
    def _section(text: str, start: str, end: str) -> str:
        if start not in text:
            return ""
        return text.split(start, 1)[1].split(end, 1)[0].strip()

    @staticmethod
    def _find_expression(question: str) -> str | None:
        match = re.search(r"[-+*/().\d\s]*\d\s*[-+*/]\s*[-+*/().\d\s]*\d", question)
        if not match:
            return None
        expression = match.group(0).strip(" .?")
        return expression if any(op in expression for op in "+-*/") else None

    @staticmethod
    def _best_sentence(question: str, context: str) -> tuple[str, str] | None:
        question_tokens = set(tokenize(question))
        best: tuple[int, str, str] | None = None
        for block in re.findall(r"\[doc:([\w-]+)\] [^:]+: (.+)", context):
            doc_id, text = block
            for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
                overlap = len(question_tokens & set(tokenize(sentence)))
                if best is None or overlap > best[0]:
                    best = (overlap, sentence.strip(), doc_id)
        if best is None or best[0] < 1:
            return None
        return best[1], best[2]


class OpenAICompatibleProvider:
    def __init__(self) -> None:
        self.api_key = os.environ["LLM_API_KEY"]
        self.base_url = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.model = os.environ.get("LLM_MODEL", "gpt-4o-mini")

    def complete(self, prompt: str) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
            }
        ).encode()
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.load(response)
        return data["choices"][0]["message"]["content"]


def default_provider():
    return OpenAICompatibleProvider() if os.environ.get("LLM_API_KEY") else MockLLM()
