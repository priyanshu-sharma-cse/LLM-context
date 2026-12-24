"""ContextForge: prompt framework + context engineering + tools + evals."""

from .agent import Agent, AgentResult
from .context import ContextBuilder
from .evaluate import markdown_report, run_evals
from .providers import MockLLM, default_provider
from .retriever import Document, TfidfRetriever
from .sample_data import SAMPLE_DOCUMENTS
from .tools import ToolRegistry, default_tools

__all__ = [
    "Agent",
    "AgentResult",
    "ContextBuilder",
    "Document",
    "MockLLM",
    "SAMPLE_DOCUMENTS",
    "TfidfRetriever",
    "ToolRegistry",
    "default_provider",
    "default_tools",
    "markdown_report",
    "run_evals",
]


def build_agent(provider=None) -> Agent:
    """Wire the sample documents, tools, and provider into one agent."""
    return Agent(
        retriever=TfidfRetriever(SAMPLE_DOCUMENTS),
        tools=default_tools(),
        provider=provider or default_provider(),
    )
