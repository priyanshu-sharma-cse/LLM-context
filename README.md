# LLM Context & Eval Kit (ContextForge)

A small, dependency-free Python project that shows the four building blocks of a practical LLM application: **versioned prompt templates, context engineering with retrieval, tool integration (ReAct-style agent loop), and an evaluation harness** — runnable offline with a mock LLM, and switchable to any OpenAI-compatible API.

## What it does

Ask a question about the sample college-helpdesk documents. The system retrieves the most relevant documents, packs them into a token-budgeted context with citations, lets the model call a calculator tool when the question needs arithmetic, and answers only from the provided context — or admits it does not know.

```
Question
   │
   ▼
TF-IDF retriever ──► top documents
   │
   ▼
Context builder ──► token budget, de-duplication, history trimming, [doc:id] citations
   │
   ▼
ReAct agent loop ──► Action: calculator(...) ──► Observation ──► Final: answer [doc:id]
   │
   ▼
Evaluation harness ──► fixed test cases, pass rate + latency report
```

## Quickstart (no API key, no installs)

```bash
python examples/demo.py        # ask sample questions
python evals/run_evals.py      # run the evaluation suite (6 cases)
python -m unittest discover -s tests -v
```

## Use a real LLM

```bash
export LLM_API_KEY="your-key"
export LLM_MODEL="gpt-4o-mini"              # optional
export LLM_BASE_URL="https://api.openai.com/v1"  # optional, any OpenAI-compatible API
python examples/demo.py
```

## Design decisions

- **Prompts are versioned templates** (`src/contextforge/prompts.py`), not scattered f-strings, so prompt changes can be reviewed and evaluated.
- **Context is budgeted** (`context.py`): system prompt and retrieved documents win over old conversation history, which is dropped first. Every document carries a `[doc:id]` citation tag so answers can be checked.
- **Retrieval is TF-IDF** (`retriever.py`): simple, explainable, zero dependencies. Embeddings + a vector store are the natural upgrade.
- **Tools are sandboxed** (`tools.py`): the calculator parses expressions with `ast` and only allows arithmetic — no arbitrary code execution. Tool errors are returned to the model as observations so it can recover.
- **The agent follows ReAct** (`agent.py`): reason → act → observe → answer, with a step limit and a full trace, inspired by Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models* ([arXiv:2210.03629](https://arxiv.org/abs/2210.03629)).
- **Evaluations are fixed test cases** (`evals/cases.json`): each case checks required content in the answer, including a case where the correct behaviour is to admit the context has no answer (anti-hallucination check). The report shows pass rate, latency, and which documents were retrieved.

## Project structure

```
src/contextforge/
  prompts.py      versioned prompt templates
  retriever.py    TF-IDF retrieval over documents
  context.py      token-budgeted context builder
  tools.py        tool registry + safe calculator
  providers.py    mock LLM (offline) + OpenAI-compatible provider
  agent.py        ReAct-style agent loop
  evaluate.py     evaluation harness + markdown report
  sample_data.py  sample college-helpdesk documents
examples/demo.py  runnable demo
evals/            evaluation cases + runner
tests/            unit tests
```

## Limitations & next steps

- The mock LLM is rule-based; it exists so the pipeline can be tested offline. Real quality comes from plugging in a real model.
- TF-IDF misses synonyms; next step is embedding-based retrieval.
- Token counting is an estimate (~4 chars/token); a real tokenizer would be exact.
- Evaluation checks are string-based; an LLM-as-judge scorer would catch semantic correctness.
