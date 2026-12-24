"""Versioned prompt templates.

Keeping prompts in one place (instead of scattering f-strings through the
code) makes them easy to review, version, and A/B test during evaluation.
"""
from __future__ import annotations

import string
from dataclasses import dataclass


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    version: str
    template: str

    def render(self, **variables: str) -> str:
        required = {
            field for _, field, _, _ in string.Formatter().parse(self.template) if field
        }
        missing = required - variables.keys()
        if missing:
            raise KeyError(f"{self.name} v{self.version} missing variables: {sorted(missing)}")
        return self.template.format(**variables)


SYSTEM_PROMPT = PromptTemplate(
    name="system",
    version="1.0",
    template=(
        "You are a helpful assistant. Answer only from the provided context. "
        "If the context does not contain the answer, say you do not have "
        "enough information instead of guessing. Cite sources like [doc:id]."
    ),
)

REACT_PROMPT = PromptTemplate(
    name="react_agent",
    version="1.0",
    template="""{system}

Context:
{context}

Available tools:
{tools}

Question: {question}

Work step by step. If you need a tool, reply with exactly one line:
Action: tool_name(argument)
When you know the answer, reply with exactly one line:
Final: your answer with citations like [doc:id]

Scratchpad:
{scratchpad}""",
)
