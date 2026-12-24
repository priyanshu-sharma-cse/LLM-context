"""ReAct-style agent loop: reason -> act (tool) -> observe -> answer.

Inspired by Yao et al., "ReAct: Synergizing Reasoning and Acting in
Language Models" (arXiv:2210.03629).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .context import ContextBuilder
from .prompts import REACT_PROMPT, SYSTEM_PROMPT
from .retriever import TfidfRetriever
from .tools import ToolRegistry

ACTION_RE = re.compile(r"Action:\s*(\w+)\((.*)\)\s*$", re.MULTILINE)
FINAL_RE = re.compile(r"Final:\s*(.+)", re.DOTALL)


@dataclass
class AgentResult:
    answer: str
    trace: list[str] = field(default_factory=list)
    retrieved_doc_ids: list[str] = field(default_factory=list)
    estimated_context_tokens: int = 0


class Agent:
    def __init__(
        self,
        retriever: TfidfRetriever,
        tools: ToolRegistry,
        provider,
        max_steps: int = 4,
        max_context_tokens: int = 800,
    ):
        self.retriever = retriever
        self.tools = tools
        self.provider = provider
        self.max_steps = max_steps
        self.context_builder = ContextBuilder(max_tokens=max_context_tokens)

    def run(self, question: str, history: list[str] | None = None) -> AgentResult:
        retrieved = [doc for doc, _score in self.retriever.search(question, k=3)]
        context = self.context_builder.build(
            system=SYSTEM_PROMPT.template,
            documents=retrieved,
            question=question,
            history=history,
        )
        trace: list[str] = []
        scratchpad = "(nothing yet)"

        for _step in range(self.max_steps):
            prompt = REACT_PROMPT.render(
                system=SYSTEM_PROMPT.template,
                context=context.text,
                tools=self.tools.describe(),
                question=question,
                scratchpad=scratchpad,
            )
            reply = self.provider.complete(prompt).strip()
            trace.append(reply)

            action = ACTION_RE.search(reply)
            if action:
                name, argument = action.group(1), action.group(2).strip()
                observation = self.tools.call(name, argument)
                trace.append(f"Observation: {observation}")
                scratchpad = "\n".join(trace)
                continue

            final = FINAL_RE.search(reply)
            answer = final.group(1).strip() if final else reply
            return AgentResult(
                answer=answer,
                trace=trace,
                retrieved_doc_ids=context.included_doc_ids,
                estimated_context_tokens=context.estimated_tokens,
            )

        return AgentResult(
            answer="I could not finish within the step limit.",
            trace=trace,
            retrieved_doc_ids=context.included_doc_ids,
            estimated_context_tokens=context.estimated_tokens,
        )
