"""Run the evaluation cases and print a markdown report.

Usage:  python evals/run_evals.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from contextforge import build_agent, markdown_report, run_evals  # noqa: E402


def main() -> None:
    cases_path = os.path.join(os.path.dirname(__file__), "cases.json")
    with open(cases_path, encoding="utf-8") as f:
        cases = json.load(f)
    results = run_evals(build_agent(), cases)
    print(markdown_report(results))
    if not all(r.passed for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
