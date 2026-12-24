import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from contextforge import build_agent  # noqa: E402
from contextforge.context import ContextBuilder  # noqa: E402
from contextforge.prompts import PromptTemplate  # noqa: E402
from contextforge.retriever import TfidfRetriever  # noqa: E402
from contextforge.sample_data import SAMPLE_DOCUMENTS  # noqa: E402
from contextforge.tools import calculator  # noqa: E402


class TestPromptTemplate(unittest.TestCase):
    def test_missing_variable_raises(self):
        template = PromptTemplate(name="t", version="1", template="Hi {name}")
        with self.assertRaises(KeyError):
            template.render()


class TestRetriever(unittest.TestCase):
    def test_finds_library_document(self):
        retriever = TfidfRetriever(SAMPLE_DOCUMENTS)
        top_doc, _score = retriever.search("library closing time", k=1)[0]
        self.assertEqual(top_doc.id, "library")


class TestContextBuilder(unittest.TestCase):
    def test_old_history_is_dropped_first(self):
        builder = ContextBuilder(max_tokens=120)
        history = [f"turn {i} " + "x" * 200 for i in range(5)]
        built = builder.build(
            system="You are helpful.",
            documents=SAMPLE_DOCUMENTS[:1],
            question="Library timings?",
            history=history,
        )
        self.assertGreater(built.dropped_history_turns, 0)
        self.assertIn("library", built.included_doc_ids)


class TestCalculator(unittest.TestCase):
    def test_arithmetic(self):
        self.assertEqual(calculator("145 * 6 + 30"), "900")

    def test_rejects_code_execution(self):
        with self.assertRaises(ValueError):
            calculator("__import__('os').system('echo hi')")


class TestAgent(unittest.TestCase):
    def setUp(self):
        self.agent = build_agent()

    def test_answers_from_context_with_citation(self):
        result = self.agent.run("When does the central library close on weekdays?")
        self.assertIn("10 PM", result.answer)
        self.assertIn("[doc:library]", result.answer)

    def test_uses_calculator_tool(self):
        result = self.agent.run("What is 145 * 6 + 30?")
        self.assertIn("900", result.answer)
        self.assertTrue(any("calculator" in step for step in result.trace))

    def test_admits_unknown(self):
        result = self.agent.run("Who won yesterday's cricket match?")
        self.assertIn("do not have enough information", result.answer)


if __name__ == "__main__":
    unittest.main()
