"""Evaluation harness: run fixed test cases and score the answers.

Each case lists strings the answer must contain (`contains_all`) or at
least one of (`contains_any`). The report shows pass rate and latency, so
prompt/context changes can be compared instead of guessed.
"""
from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass
class EvalResult:
    case_id: str
    question: str
    answer: str
    passed: bool
    latency_ms: float
    retrieved_doc_ids: list[str]


def run_evals(agent, cases: list[dict]) -> list[EvalResult]:
    results = []
    for case in cases:
        start = time.perf_counter()
        outcome = agent.run(case["question"])
        latency_ms = (time.perf_counter() - start) * 1000
        answer_lower = outcome.answer.lower()
        contains_all = case.get("contains_all", [])
        contains_any = case.get("contains_any", [])
        passed = all(s.lower() in answer_lower for s in contains_all) and (
            not contains_any or any(s.lower() in answer_lower for s in contains_any)
        )
        results.append(
            EvalResult(
                case_id=case["id"],
                question=case["question"],
                answer=outcome.answer,
                passed=passed,
                latency_ms=round(latency_ms, 2),
                retrieved_doc_ids=outcome.retrieved_doc_ids,
            )
        )
    return results


def markdown_report(results: list[EvalResult]) -> str:
    passed = sum(r.passed for r in results)
    lines = [
        "# Evaluation report",
        "",
        f"**Pass rate: {passed}/{len(results)}**",
        "",
        "| Case | Result | Latency (ms) | Retrieved docs | Answer |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        answer = r.answer.replace("|", "\\|")
        lines.append(
            f"| {r.case_id} | {status} | {r.latency_ms} | {', '.join(r.retrieved_doc_ids) or '-'} | {answer} |"
        )
    return "\n".join(lines) + "\n"
