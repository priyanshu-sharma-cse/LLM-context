"""Run the agent on a few questions. Works offline (mock LLM) by default.

Usage:  python examples/demo.py
Set LLM_API_KEY (and optionally LLM_MODEL / LLM_BASE_URL) to use a real model.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from contextforge import build_agent  # noqa: E402

QUESTIONS = [
    "When does the central library close on weekdays?",
    "Within how many days can I request a full fee refund?",
    "What is 145 * 6 + 30?",
    "Who won yesterday's cricket match?",
]


def main() -> None:
    agent = build_agent()
    for question in QUESTIONS:
        result = agent.run(question)
        print(f"\nQ: {question}")
        print(f"A: {result.answer}")
        print(f"   retrieved={result.retrieved_doc_ids} context_tokens~{result.estimated_context_tokens}")
        for step in result.trace:
            print(f"   trace: {step}")


if __name__ == "__main__":
    main()
