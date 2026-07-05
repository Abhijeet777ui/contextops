# ContextOps

**The deterministic context linter for LLM applications.**

> **Version:** 0.3.3 (Production Ready) | **License:** Sustainable Use License

ContextOps is a **deterministic, embedding-free context linter** for LLM applications. It analyses the data you send to an LLM before inference and tells you exactly what is broken, wasted, or structurally imbalanced — giving you a single, reproducible **0–100 Context Health Score (CHS)** and actionable fixes.

Think of it as **ESLint for your AI prompts** — or a spell-checker for the context window.

## The Core Problem It Solves

Most AI applications blindly stuff data into the prompt window, causing:
- **Wasted spend**: Paying for duplicate tokens that don't improve AI output.
- **Silent regressions**: A small search-logic change floods the prompt with near-duplicates.
- **Structural drift**: Retrieved docs slowly take over the prompt, hiding instructions.
- **Lost-in-the-Middle**: The model ignores the actual instruction buried under retrieval noise.
- **No visibility**: Developers have zero way to measure context quality in automated testing.

ContextOps gives you this visibility with **zero LLM calls, zero embeddings, zero API keys**, and a guaranteed performance of <2 seconds for payloads up to 5,000 tokens.

## Core Philosophy

1. **Deterministic**: The same input always produces the exact same score. No randomness.
2. **Embedding-free**: Zero dependency on ML models, GPUs, or inference APIs. The entire engine is pure Python math.
3. **CI-safe**: Guaranteed `<10s` for 50k-token payloads. Works offline. Exit-code driven for automated pipelines.
4. **Structurally-scoped**: It measures architectural bloat — not semantic quality, not reasoning correctness, not output truth.

## Installation

```bash
pip install contextops
```

Verify installation and see a live demo with the Roast Engine:
```bash
contextops demo
```

## How to Get Context (The JSON File)

Capture your prompt context before it gets sent to the AI and save it as a JSON file.

### Format A — Structured Dict (Recommended)

```json
{
    "system": "You are a helpful customer support bot.",
    "messages": [
        {"role": "user", "content": "How long will my refund take?"}
    ],
    "chunks": [
        {"content": "Refunds take 3-5 business days.", "source": "docs/refunds.md"}
    ],
    "memory": ["The user asked about a refund yesterday."],
    "tools": [{"name": "search_api", "output": "Tool response text here"}]
}
```

### Format B — OpenAI Message List

```json
[
    {"role": "system", "content": "You are a helpful bot."},
    {"role": "user", "content": "Hello"}
]
```

## The Scoring Engine — How It Works

The engine computes: **`Score = max(0, min(100, round(100 − total_penalty)))`**

The four penalty dimensions are:
- **Redundancy (0-30 pts):** Lexical duplication across context items.
- **Density (0-30 pts):** Token waste from structural/format bloat.
- **Structure (0-20 pts):** Distribution imbalance across context types.
- **Concentration (0-20 pts):** Over-reliance on a single document/source.

## CLI Commands and Flags

```bash
# Analyse a context file
contextops inspect context.json

# With roast commentary
contextops inspect context.json --roast

# CI mode. Exits with code 1 if score < 70
contextops check context.json --min-score 70

# Compare two context analysis snapshots
contextops diff before.json after.json

# Run a deterministic stability report
contextops stability

# Generate a GitHub shields.io markdown badge
contextops badge
```

## Python API Reference

```python
from contextops.api.inspect import inspect_context

result = inspect_context(
    {"system": "You are a helpful assistant.", "messages": []},
    model="gpt-4o",
    archetype="rag"
)

print(f"Score: {result.score}/100")
print(f"Wasted tokens: {result.token_breakdown.wasted_tokens}")
```

## LangChain Integration

ContextOps integrates via an explicit, opt-in callback:

```bash
pip install contextops langchain-core
```

```python
from contextops import ContextOps

# Block execution on bad quality
chain = chain.with_config({
    "callbacks": [ContextOps.auto(mode="block", min_score=75)]
})

result = chain.invoke({"question": "What is the refund policy?"})
```

## Archetype Profiles

Archetypes intelligently suppress irrelevant warnings for specific use cases: `rag`, `agent`, `chatbot`, `toolchain`, or `general`.

```bash
contextops inspect context.json --profile agent
```

## ContextBench & The Leaderboard

**ContextBench** is the benchmark suite for evaluating the structural integrity of LLM context windows, featuring 1,500 real-world enterprise RAG payloads. 

The **[ContextBench Leaderboard](https://Abhijeet777ui.github.io/contextops/)** evaluates LLM context optimization architectures based on **50% Quality + 35% Compression + 15% Latency**, with a strict **Quality Floor Gate** (score ≥ 78). Submit your automated optimization logic via GitHub Actions by opening an issue!

## Telemetry System

ContextOps includes opt-in, local-only telemetry.

```bash
# Check if telemetry is active
contextops telemetry status

# Show 30-day trends
contextops telemetry trends
```

## The Roast Engine

Enable with `--roast` to get brutally honest, score-band commentary on your context quality.

## Stability Contract

ContextOps guarantees exact mathematical determinism: the same input will always produce the identical score, breakdown, and findings. See `STABILITY.md` for our formal contract.
