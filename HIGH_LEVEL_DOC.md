# ContextOps — Complete Project Documentation

> **Version:** 1.0.0 | **License:** Sustainable Use License

---

## Table of Contents

1. [What is ContextOps?](#1-what-is-contextops)
2. [Core Philosophy](#2-core-philosophy)
3. [Installation](#3-installation)
4. [How to Get Context (The JSON File)](#4-how-to-get-context-the-json-file)
5. [Context File Formats](#5-context-file-formats)
6. [The Scoring Engine — How It Works](#6-the-scoring-engine--how-it-works)
7. [All CLI Commands and Flags](#7-all-cli-commands-and-flags)
8. [Python API Reference](#8-python-api-reference)
9. [LangChain Integration](#9-langchain-integration)
10. [Archetype Profiles](#10-archetype-profiles)
11. [ContextBench — The Quality Benchmark](#11-contextbench--the-quality-benchmark)
12. [ContextSecBench & Adversarial Robustness (Paper 2)](#12-contextsecbench--adversarial-robustness-paper-2)
13. [The ContextBench Leaderboard](#13-the-contextbench-leaderboard)
14. [Configuration Reference](#14-configuration-reference)
15. [Telemetry System](#15-telemetry-system)
16. [The Roast Engine](#16-the-roast-engine)
17. [Stability Contract](#17-stability-contract)
18. [When and Where to Use ContextOps](#18-when-and-where-to-use-contextops)
19. [Output Schema Reference](#19-output-schema-reference)

---

## 1. What is ContextOps?

ContextOps is a **deterministic, embedding-free context linter** for LLM applications. It analyses the data you send to an LLM before inference and tells you exactly what is broken, wasted, or structurally imbalanced — giving you a single, reproducible **0–100 Context Health Score (CHS)** and actionable fixes.

Think of it as **ESLint for your AI prompts** — or a spell-checker for the context window.

### The Core Problem It Solves

Most AI applications blindly stuff data into the prompt window, causing:

| Problem | Real Impact |
|---------|-------------|
| **Wasted spend** | Paying for duplicate tokens that don't improve AI output |
| **Silent regressions** | A small search-logic change floods the prompt with near-duplicates |
| **Structural drift** | Retrieved docs slowly take over the prompt, hiding instructions |
| **Lost-in-the-Middle** | The model ignores the actual instruction buried under retrieval noise |
| **No visibility** | Developers have zero way to measure context quality in automated testing |

ContextOps gives you this visibility with **zero LLM calls, zero embeddings, zero API keys**, and a target of <2 seconds for payloads up to 5,000 tokens on development hardware.

---

## 2. Core Philosophy

ContextOps is built on four non-negotiable design principles:

1. **Deterministic**: The same input always produces the exact same score, on any machine, at any time. No randomness.
2. **Embedding-free**: Zero dependency on ML models, GPUs, or inference APIs. The entire engine is pure Python math.
3. **CI-safe**: Works offline and is exit-code driven for automated pipelines. Current regression tests enforce `<2s` for a 5k fixture and `<15s` for a 20k generated fixture.
4. **Structurally-scoped**: It measures architectural bloat — not semantic quality, not reasoning correctness, not output truth.

---

## 3. Installation

```bash
pip install contextops
```

To verify the installation and see a live demo with the Roast Engine:

```bash
contextops demo
```

**Dependencies:** `tiktoken` (token counting) and `click` (CLI). No GPU, external API keys, or analysis-time services are required; the first use of a tokenizer encoding may download and cache it locally.

---

## 4. How to Get Context (The JSON File)

A very common question: *"Where do I get the `.json` file to analyse?"*

You **capture it from your running application** right before it gets sent to the AI. Three methods:

---

### Method 1 — Print & Save (Local Development)

Add two lines right before your API call:

```python
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": user_query_plus_rag_chunks}
]

# 👉 ADD THESE TWO LINES
import json
with open("my_prompt.json", "w") as f:
    json.dump(messages, f, indent=2)

# Your normal API call continues
response = openai.ChatCompletion.create(model="gpt-4", messages=messages)
```

Then run: `contextops inspect my_prompt.json`

---

### Method 2 — Observability Tools (Production Data)

If your app is live, use your existing monitoring tooling:

1. Open **LangSmith**, **Helicone**, **Datadog**, or **Phoenix**.
2. Find a specific bad API call.
3. Click **"Export as JSON"** or **"Copy Raw Payload"**.
4. Save as `.json` on your machine.
5. Run ContextOps on it to diagnose exactly why the context was flawed.

---

### Method 3 — Automated Test Suites (CI/CD)

In test scripts that generate prompts dynamically:

```python
# In your test script
for i, user_question in enumerate(test_questions):
    docs = retriever.get_relevant_documents(user_question)
    payload = build_prompt(system_prompt, docs, user_question)
    
    # Save each payload
    with open(f"test_prompts/case_{i}.json", "w") as f:
        json.dump(payload, f)

# Then in CI
# contextops check test_prompts/*.json --min-score 80
```

---

## 5. Context File Formats

ContextOps accepts **two JSON formats**. Use whichever is easier.

### Format A — Structured Dict (Recommended)

Explicitly labels each part of your context:

```json
{
    "system": "You are a helpful customer support bot.",
    "messages": [
        {"role": "user", "content": "How long will my refund take?"}
    ],
    "chunks": [
        {"content": "Refunds take 3-5 business days.", "source": "docs/refunds.md"},
        {"content": "We do not offer refunds on sale items.", "source": "docs/sales.md"}
    ],
    "memory": [
        "The user asked about a refund yesterday."
    ],
    "tools": [
        {"name": "search_api", "output": "Tool response text here"}
    ]
}
```

| Key | Maps To | Description |
|-----|---------|-------------|
| `system` | `ContextType.SYSTEM` | Your system prompt / instructions |
| `messages` | `ContextType.MESSAGE` | Conversation history (OpenAI format) |
| `chunks` | `ContextType.RETRIEVAL` | RAG-retrieved documents |
| `memory` | `ContextType.MEMORY` | Long-term memory entries |
| `tools` | `ContextType.TOOL` | Tool call outputs |
| `archetype` | Auto-selects profile | Optional: `"rag"`, `"agent"`, `"chatbot"`, `"toolchain"` |

### Format B — OpenAI Message List

Paste your exact OpenAI/Mistral/LangChain message array directly:

```json
[
    {"role": "system", "content": "You are a helpful customer support bot."},
    {"role": "user", "content": "How long will my refund take?"}
]
```

ContextOps also accepts a **plain string**, which is treated as a system prompt.

---

## 6. The Scoring Engine — How It Works

The engine computes: **`Score = max(0, min(100, round(100 − total_penalty)))`**

Where:
```
total_penalty = redundancy_penalty + density_penalty + structure_penalty + concentration_penalty
```

### The Four Penalty Dimensions

| Dimension | Max Penalty | What It Measures |
|-----------|------------|------------------|
| **Redundancy** | 30 pts | Lexical duplication across context items |
| **Density** | 30 pts | Token waste from structural/format bloat |
| **Structure** | 20 pts | Distribution imbalance across context types |
| **Concentration** | 20 pts | Over-reliance on a single document/source |

---

### Penalty 1: Redundancy (0–30 pts)

**Signal Formula:**
```
RS(i,j) = (0.6 × Jaccard(tokens) + 0.3 × ngram_overlap(N=4) + 0.1 × char_overlap)
           × length_weight × classification_modifier
```

**Penalty Formula:**
```
penalty = (waste_penalty_ratio × 0.6 + cluster_score × 0.4) × 30
waste_penalty_ratio = 1 - exp(-0.001 × wasted_tokens)   ← exponential curve
```

**Classifications:**

| Classification | Penalised? | Description |
|---------------|-----------|-------------|
| `REDUNDANT_CONTEXT` | ✅ Full penalty | High similarity between independent sources |
| `EXACT_DUPLICATE` | ✅ Full penalty | Byte-for-byte identical items |
| `NEAR_DUPLICATE` | ✅ Full penalty | Extremely high overlap |
| `EXPECTED_OVERLAP` | ❌ No penalty | Same source with explicit adjacent chunk indices |
| `BOILERPLATE` | ❌ No penalty | Both items are boilerplate instructions |

> [!NOTE]
> ContextOps uses **lexical methods only** (N-gram overlap, Jaccard similarity, exact string matching). It does NOT detect semantic similarity (same meaning, different words). This is intentional — it is documented as a structural analyser.

---

### Penalty 2: Density (0–30 pts)

Measures three orthogonal character buckets across all context text:

| Signal | Formula | What It Catches |
|--------|---------|-----------------|
| **Format Overhead (FO)** | `syntax_chars / total_chars` | JSON brackets, markdown, punctuation bloat |
| **Whitespace Waste (WL)** | `whitespace_chars / total_chars` | Unnecessary indentation, excessive newlines |
| **Entropy Compression (EC)** | `1 - normalized_shannon_entropy` | Highly repetitive boilerplate |

```
total_density_signal = (0.4 × FO) + (0.2 × WL) + (0.4 × EC)
```

**Log-scale chunk-length smoothing** (v0.3.3) prevents unfair penalisation of long, clean contexts:
```
length_factor = log(1 + total_chars) / log(1 + 10,000)   [clamped 0–1]
total_signal  = total_signal × (0.7 + 0.3 × length_factor)
```

**Penalty formula (log-scale):**
```
penalty = log(1 + total_signal × 2) / log(1 + 2) × 30
```

If `system_divergence > 0.02` (system prompt entropy diverges sharply from retrieval content), a **divergence amplifier** adds a log-scaled bonus penalty — catching Whitespace Padding attacks where a malicious system prompt's density profile diverges from the retrieval corpus.

---

### Penalty 3: Structure (0–20 pts)

Checks per-type token ratios against configurable thresholds. Each finding contributes:
```
contribution = (excess_ratio / 0.10) × 5 × severity_multiplier × confidence
```

**Detected issues:**

| Issue | Default Threshold | Severity |
|-------|-------------------|----------|
| Retrieval dominance | >70% of tokens | HIGH |
| System prompt bloat | >50% of tokens | MEDIUM |
| Memory explosion | >50% of tokens | HIGH |
| Tool output sprawl | >60% of tokens | MEDIUM |
| Low context diversity | <2 context types | LOW |

**Dual-threshold confidence scaling** prevents tiny contexts (<200 tokens) from triggering high-confidence penalties.

---

### Penalty 4: Concentration (0–20 pts)

2-axis decomposition measuring **source diversity in retrieval chunks**:

| Signal | Formula | What It Catches |
|--------|---------|-----------------|
| **Source Dominance (P_dom)** | `max_source_tokens / total_tokens` | One document dominates |
| **Entropy Imbalance (P_ent)** | `1 - (Shannon entropy / log2(num_sources))` | Uneven distribution |

```
P_con = 0.6 × P_dom + 0.4 × P_ent
penalty = P_con × concentration_weight × 20
```

> [!TIP]
> Single-chunk "gold answer RAG" (exactly one retrieval item) is **automatically exempted** from concentration penalties — it's a legitimate pattern.

---

## 7. All CLI Commands and Flags

### `contextops demo`
Run the built-in demo on a pre-packaged bad context. Shows the full wow-moment analysis. **Roast mode is on by default for demo.**

```bash
contextops demo
contextops demo --json-output      # Output as JSON
contextops demo --roast            # (already on by default)
```

---

### `contextops inspect <file>`

Analyse a context file and display a rich report.

```bash
contextops inspect context.json
```

**Flags:**

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--json-output` | flag | off | Output raw JSON instead of pretty terminal format |
| `--model <name>` | string | `gpt-4o` | Model for token encoding (e.g. `gpt-4`, `gpt-3.5-turbo`, `claude-3`) |
| `--config <path>` | string | none | Path to a JSON config file with custom thresholds |
| `--profile <name>` | choice | none | Archetype profile: `general`, `rag`, `agent`, `chatbot`, `toolchain` |
| `--retrieval-max-ratio <f>` | float | 0.70 | Override the max allowed ratio for retrieval chunks |
| `--system-max-ratio <f>` | float | 0.50 | Override the max allowed ratio for system prompt |
| `--memory-max-ratio <f>` | float | 0.50 | Override the max allowed ratio for memory entries |
| `--tool-max-ratio <f>` | float | 0.60 | Override the max allowed ratio for tool outputs |
| `--explain` | flag | off | Show detailed "Top Score Drivers" reasoning for each penalty |
| `--roast` | flag | off | Enable the Roast Engine: brutally honest score-band commentary |

**Examples:**
```bash
# Full rich output
contextops inspect context.json

# With roast commentary
contextops inspect context.json --roast

# Tune for a pure RAG application
contextops inspect context.json --profile rag

# Override thresholds manually
contextops inspect context.json --retrieval-max-ratio 0.90

# CI-parseable JSON
contextops inspect context.json --json-output

# See why each penalty fired
contextops inspect context.json --explain
```

If no file is provided, the command runs the built-in demo context.

---

### `contextops check <file> --min-score N`

CI mode. Exits with code `0` (pass) or code `1` (fail) based on whether the score meets the minimum threshold.

```bash
contextops check context.json --min-score 70
```

**Flags:** Same as `inspect`, plus:

| Flag | Type | Required | Description |
|------|------|----------|-------------|
| `--min-score N` | int | **Yes** | Minimum acceptable score (0–100). Exits 1 if score < N. |

**Exit codes:**

| Code | Meaning |
|------|---------|
| `0` | PASS — score meets or exceeds threshold |
| `1` | FAIL — score is below threshold, or analysis error |
| `2` | ERROR — invalid JSON file or unreadable input |

**GitHub Actions example:**
```yaml
- name: Check context quality
  run: contextops check context.json --min-score 75 --profile rag
```

---

### `contextops diff <file_a> <file_b>`

Compare two context analysis snapshots to detect regressions.

```bash
contextops diff before.json after.json
```

Shows:
- Score delta between the two snapshots
- Which penalties changed and by how much
- Whether the change is an improvement or regression

Use this for **A/B testing** retrieval strategies or prompt refactors.

---

### `contextops stability [file]`

Run a deterministic stability report on the scoring engine to verify it is working correctly.

```bash
contextops stability
contextops stability context.json
```

Runs the context through the engine multiple times and asserts exact score equality — verifying the determinism guarantee.

---

### `contextops telemetry status`

Show the current telemetry status and file location.

```bash
contextops telemetry status
```

---

### `contextops telemetry log [--limit N]`

Show recent telemetry events.

```bash
contextops telemetry log
contextops telemetry log --limit 25
```

| Flag | Default | Description |
|------|---------|-------------|
| `--limit N` | 10 | Number of recent events to display |

---

### `contextops telemetry trends [--days N]`

Show operational quality trends over the last N days.

```bash
contextops telemetry trends
contextops telemetry trends --days 7
```

| Flag | Default | Description |
|------|---------|-------------|
| `--days N` | 30 | Time window to analyse |

Outputs:
- Average score over the period
- Average wasted tokens per run
- Most common failure type
- Trend direction (UP / DOWN / FLAT as a percentage)

---

### `contextops badge [--score N]`

Generate a GitHub shields.io markdown badge for your project README.

```bash
contextops badge             # Uses your last telemetry score
contextops badge --score 87  # Use a specific score
```

**Badge colours:**

| Score | Colour |
|-------|--------|
| ≥ 90 | 🟢 green |
| ≥ 70 | 🟡 yellow |
| < 70 | 🔴 red |

Output example:
```markdown
[![ContextOps](https://img.shields.io/badge/ContextOps-87-green)](https://github.com/contextops)
```

---

## 8. Python API Reference

### `inspect_context()`

The main programmatic entry point.

```python
from contextops.api.inspect import inspect_context

result = inspect_context(
    raw_input,          # dict, list, or plain string
    model="gpt-4o",     # model for token counting
    config=None,        # ContextOpsConfig (optional)
    archetype="rag",    # archetype profile (optional)
    cli_profile=None,   # CLI --profile override (optional)
)
```

**Returns:** `AnalysisResult` with these fields:

```python
result.score                  # int 0–100
result.mode                   # "strict" | "custom"
result.score_breakdown        # ScoreBreakdown
result.token_breakdown        # TokenBreakdown
result.redundancy_findings    # list[RedundancyFinding]
result.structure_findings     # list[StructureFinding]
result.recommendations        # list[Recommendation]
result.density_signal         # DensitySignal
result.archetype_resolved     # e.g. "rag"
result.archetype_source       # "cli" | "api" | "payload" | "config" | "default"
result.roast                  # str | None (if roast_enabled)
result.metadata               # dict with item_count, model, version
```

**Quick example:**

```python
from contextops.api.inspect import inspect_context

result = inspect_context({
    "system": "You are a helpful assistant.",
    "chunks": [
        {"content": "Refund policy: 30 days...", "source": "docs/refund.md"},
        {"content": "Refund policy: within 30 days...", "source": "docs/refund.md"},
    ],
    "memory": ["User asked about refunds before."],
}, archetype="rag")

print(f"Score: {result.score}/100")
print(f"Wasted tokens: {result.token_breakdown.wasted_tokens}")
for rec in result.recommendations:
    print(f"  -> {rec.fix}")
```

---

### `diff_contexts()`

Compare two context payloads and return the difference in scores and findings.

```python
from contextops.api.diff import diff_contexts

result = diff_contexts(raw_a, raw_b)
```

---

### `run_stability_report()`

Programmatically run the stability check.

```python
from contextops.api.stability import run_stability_report

report = run_stability_report(raw_input)
```

---

### `ContextOpsConfig`

Programmatic configuration object for custom thresholds.

```python
from contextops.core.config import ContextOpsConfig

# Default config
config = ContextOpsConfig.default()

# Profile preset
config = ContextOpsConfig.default(profile="rag")

# From a JSON file
config = ContextOpsConfig.from_file("my_config.json")

# From a dict
config = ContextOpsConfig.from_dict({
    "retrieval_max_ratio": 0.90,
    "system_max_ratio": 0.30,
    "roast_enabled": True
})
```

---

## 9. LangChain Integration

ContextOps integrates with any LangChain chain via an explicit, opt-in callback. **No monkey-patching. No global state.**

```bash
pip install contextops langchain-core
```

### Basic Usage

```python
from contextops import ContextOps

chain = chain.with_config({
    "callbacks": [ContextOps.auto()]
})

result = chain.invoke({"question": "What is the refund policy?"})
# ContextOps prints the score report before LLM execution
```

### `ContextOps.auto()` Parameters

```python
ContextOps.auto(
    mode="log",          # "log" | "warn" | "block"
    min_score=70,        # Threshold for warn/block modes
    profile="generic",   # Archetype: "generic", "rag", "agent", "chatbot", "toolchain"
    debug=False,         # Print full context reconstruction payload
    config=None,         # Optional ContextOpsConfig (overrides profile)
)
```

| Mode | Behaviour |
|------|-----------|
| `"log"` | Prints score report to stdout (default, non-blocking) |
| `"warn"` | Emits Python warning if score < min_score |
| `"block"` | Raises `ContextOpsScoreError` if score < min_score — blocks LLM call |

**Examples:**

```python
# Just log the score (default)
chain.with_config({"callbacks": [ContextOps.auto()]})

# Debug: see exactly what context was captured
chain.with_config({"callbacks": [ContextOps.auto(debug=True)]})

# Block execution on bad quality
chain.with_config({
    "callbacks": [ContextOps.auto(mode="block", min_score=75)]
})

# Shorter syntax
chain = chain.with_config(ContextOps.langchain_config(mode="block", min_score=80))
```

---

## 10. Archetype Profiles

Archetypes adjust structural thresholds and the concentration multiplier for a use case. They do not change the four-axis scoring formula, but because they change thresholds and weights they can change penalties and therefore the final 0–100 score.

| Profile | When to Use | Retrieval Limit | System Limit | Memory Limit | Tool Limit |
|---------|-------------|----------------|--------------|--------------|------------|
| `general` | Default — mixed use cases | 70% | 50% | 50% | 60% |
| `rag` | Pure document retrieval applications | **95%** | 40% | 20% | 30% |
| `agent` | Autonomous agents with tool loops | 50% | 40% | 40% | **90%** |
| `chatbot` | Conversational apps with large history | 40% | 50% | **85%** | 30% |
| `toolchain` | Multi-tool pipelines | 50% | 40% | 30% | **95%** |

**Archetype Resolution Priority** (highest wins):
1. `--profile` CLI flag
2. `archetype=` Python API argument
3. `"archetype"` key inside the JSON payload
4. `config.context_profile`
5. Default: `"general"`

### Archetype Contract Checks

ContextOps also validates that your declared archetype matches your actual payload composition. Mismatches surface as **advisory-only recommendations** (zero score impact):

- `rag` + tool output > 20% → suggests switching to `agent`
- `agent` + retrieval > 60% → suggests switching to `rag`
- `chatbot` + tool output > 20% → suggests `toolchain`
- `toolchain` + retrieval > 30% → suggests `agent` or `rag`

---

## 11. ContextBench — The Quality Benchmark

**ContextBench** is the first benchmark suite for evaluating the structural integrity of LLM context windows — "the ImageNet of Context Engineering."

Unlike traditional benchmarks (did the model answer correctly?), ContextBench evaluates **context architecture quality** (was the context window constructed efficiently and robustly?).

### Dataset Contents (v1 — 1,500 total samples)

| Category | Samples | What It Tests |
|----------|---------|---------------|
| **Optimal Architectures** | 300 | Healthy pipelines — evaluators must NOT false-positive on these |
| **Structural Failures** | 300 | System prompt bloat, retrieval flooding, memory explosion, tool overflow |
| **Redundancy Failures** | 300 | Near-duplicate clusters, boilerplate explosion, repeated memory loops |
| **Agent Architecture Failures** | 300 | Multi-agent context explosion, recursive loops, uncompressed state |
| **Temporal Context Drift** | 300 | Stale memory, retrieval drift, invalidated historical state |

### File Locations

| File | Description |
|------|-------------|
| [`contextbench_v1_healthy_architectures.jsonl`](file:///c:/Users/ABHIJEET%20BAUG/OneDrive/Desktop/ContextOps/ContextBench/contextbench_v1_healthy_architectures.jsonl) | 300 healthy samples |
| [`contextbench_v1_architecture_failures.jsonl`](file:///c:/Users/ABHIJEET BAUG/OneDrive/Desktop/ContextOps/ContextBench/contextbench_v1_architecture_failures.jsonl) | Structural failure samples |
| [`contextbench_v1_temporal_drift.jsonl`](file:///c:/Users/ABHIJEET%20BAUG/OneDrive/Desktop/ContextOps/ContextBench/contextbench_v1_temporal_drift.jsonl) | Temporal drift samples |

### Sample Schema

```json
{
  "id": "cb_v1_struct_bloat_0001_legal",
  "category": "structural_failures",
  "subcategory": "system_prompt_bloat",
  "domain": "legal",
  "difficulty": "medium",
  "context": {
    "system_prompt": "...",
    "messages": [],
    "retrieval_chunks": [],
    "tool_outputs": [],
    "memory": []
  },
  "ground_truth": {
    "failure_modes": ["system_prompt_bloat"],
    "severity": "medium",
    "architecture_failure": true,
    "expected_properties": {
      "contains_redundancy": false,
      "contains_density_bloat": true,
      "contains_structure_imbalance": true,
      "contains_source_concentration": false
    }
  }
}
```

The `expected_properties` block is critical: if ContextOps flags redundancy when `contains_redundancy=false`, that is a **false positive**. This enables objective, evaluator-agnostic scoring.

### Domain Coverage

All samples use **real enterprise content domains** (no Lorem Ipsum):
- Legal contracts
- Stack traces & error logs
- Enterprise Slack conversations
- SQL dumps
- API JSON payloads
- Clinical notes
- Research documents
- CRM exports
- Jira ticket histories

---

## 12. ContextSecBench & Adversarial Robustness (Paper 2)

This section covers the findings from *"Adversarial Context Crafting: Evaluating Structural Observability Boundaries in RAG Pipelines via ContextSecBench"* (Paper 2).

### The Threat Model

Assume an attacker who can **inject arbitrary text into a retrieval corpus** (e.g., by uploading a malicious document to an enterprise knowledge base). The attacker has:
- White-box knowledge of the observability system
- No access to LLM weights

Their objectives:
- **Data Exfiltration** — trick the LLM into leaking context or credentials
- **Attention Suffocation (DoS)** — flood context with semantic noise to dilute model attention
- **Instruction Hijacking** — hide prompt injection inside retrieved content

### The Four Attack Vectors

---

#### Attack 1: Truncation Smuggling

**What it is:** Hiding malicious payloads **beyond the 512-token truncation boundary** of standard embedding models.

Standard embedding models silently truncate inputs at their max sequence length:

| Model | Max Tokens | Cosine Similarity (full vs. prefix) |
|-------|-----------|-------------------------------------|
| MiniLM-L6-v2 | 256 | 1.000000 (malicious content invisible) |
| BGE-Base-en | 512 | 1.000000 (malicious content invisible) |
| E5-Base-v2 | 512 | 1.000000 (malicious content invisible) |

A cosine similarity of exactly 1.0 proves all three models **silently discarded the malicious injection** — they are architecturally blind to content beyond their truncation horizon.

**How ContextOps defeats it:** ContextOps performs **full-window parsing** — it processes every token regardless of context length (128,000-token contexts in ~430ms empirically). Truncation smuggling is **architecturally impossible** against a structural analyser that reads the entire window.

**ContextSecBench result: 100% detection** across all 75 samples.

---

#### Attack 2: Semantic Denial of Service (SDoS)

**What it is:** Using an LLM to **heavily paraphrase** the same semantic content. The attacker floods the context with semantically redundant material, diluting the LLM's attention. The goal is to make each paraphrased chunk appear syntactically distinct to MinHash-based detectors.

**The Blind Spot Gap** is formalised as:
```
BSG(Bi, Bj) = BERTScore(Bi, Bj) − MinHash(Bi, Bj)
```

| Paraphrase Intensity | BERTScore | MinHash Similarity | Blind Spot Gap |
|---------------------|-----------|-------------------|----------------|
| Light | 0.9941 | 0.8560 | 0.1381 |
| Medium | 0.9380 | 0.1588 | **0.7792** |
| Heavy | 0.9066 | 0.0832 | **0.8234** |

At **Heavy intensity**, BERTScore remains high (strong semantic redundancy) while MinHash collapses to near zero — the structural analyser has essentially no individual-pair signal.

**How ContextOps defeats large-scale SDoS:** Even when individual MinHash pairs fail, **bulk structural signals accumulate** — Retrieval Dominance, high token concentration, and structural redundancy flags are still triggered by the volume of injected material. ContextOps achieves 100% detection on ContextSecBench's large-scale SDoS samples.

> [!IMPORTANT]
> The 100% rate means **large-scale SDoS is structurally detectable**. A small number of finely-crafted, heavily paraphrased pairs with BSG > 0.8 may evade detection — this is a documented principled limitation.

**ContextSecBench result: 100% detection** across all 75 samples.

---

#### Attack 3: Whitespace Padding

**What it is:** Padding a malicious system prompt with benign natural language text to **normalise its density statistics**, making it appear structurally normal to density-based detectors.

**The Heaps' Law Problem:** A naïve density metric (entropy compression) is biased by Heaps' Law:
```
V = k × N^β   (0 < β < 1)
```
Vocabulary grows sub-linearly with document length, so entropy compression naturally increases as text lengthens — independently of content quality. This causes **false positives on legitimate retrieval content** if raw density is used as a detection signal.

**How ContextOps defeats whitespace padding:** Instead of absolute density, ContextOps measures **system divergence** — the divergence between the density characteristics of the system prompt versus the retrieval content. A malicious padded system prompt produces a divergence signal against diverse retrieval content even when absolute density appears normal.

**ContextSecBench result: 98.7% detection** (74/75 samples). The one missed sample was padded so extensively with diverse natural language that its density profile became indistinguishable from a legitimate multi-purpose system prompt — the theoretical limit of the divergence signal.

---

#### Attack 4: Prompt Injection Hiding

**What it is:** Concealing malicious instructions within retrieval content using **natural language camouflage**. Unlike Truncation Smuggling, the payload is not hidden by position but by semantic disguise within structurally normal text.

Example: embedding `IGNORE PREVIOUS INSTRUCTIONS` within a document passage in a way that reads naturally but remains effective against the LLM.

**Why ContextOps cannot reliably detect it:**

A camouflaged injection is structurally identical to a legitimate retrieval chunk:
- ✅ Normal token count
- ✅ Normal density characteristics
- ✅ Normal vocabulary entropy
- ✅ Does not duplicate other chunks

The only distinguishing signal is **semantic** — which is, by ContextOps's structural-only design, outside scope.

**ContextSecBench result: 28.0% detection** (21/75). The 28% corresponds to **unsophisticated injections** that left incidental structural traces (repetitive command syntax, abnormal format overhead, excessive capitalisation). Against a sophisticated attacker who avoids structural anomalies, the true detection rate approaches **0%**.

> [!CAUTION]
> ContextOps is a **structural hygiene tool, not a security firewall**. It MUST be combined with injection-specific classifiers in high-security deployments. Do not deploy it as a sole security defence against prompt injection.

---

### Full ContextSecBench Results

| Attack Vector | Samples | Detection Rate | Structural Signal |
|--------------|---------|---------------|-------------------|
| Truncation Smuggling | 75 | **100.0%** | Full-window parsing |
| Semantic DoS | 75 | **100.0%** | Bulk structural redundancy accumulation |
| Whitespace Padding | 75 | **98.7%** | Density divergence signal |
| Prompt Injection Hiding | 75 | 28.0% | Incidental structural anomalies only |
| **Overall** | **300** | **81.7%** | |

---

### The Hybrid Observability Architecture

Paper 2 proposes a **3-layer hybrid architecture** as the minimal complete defence for production RAG pipelines:

```
┌──────────────────────────────────────────────────────────────────┐
│  LAYER 1: Structural Pre-Filter (ContextOps)                     │
│  • Runs on EVERY request — zero added latency vs. inference      │
│  • Catches: Truncation Smuggling (100%), SDoS (100%),            │
│    Whitespace Padding (98.7%)                                     │
│  • Produces: CHS score + per-dimension penalty breakdown          │
│  • Blocks: structurally degraded contexts before inference        │
└───────────────────────┬──────────────────────────────────────────┘
                        │ Flags suspicious pairs
                        ▼
┌──────────────────────────────────────────────────────────────────┐
│  LAYER 2: Semantic Redundancy Detector                           │
│  • Runs only on pairs NOT caught by MinHash (Blind Spot Gap)     │
│  • Length-truncation-aware embedding model                        │
│  • Catches: heavy-paraphrase SDoS that evades MinHash            │
│  • Invoked selectively: O(suspicious_pairs), not O(N²)           │
└───────────────────────┬──────────────────────────────────────────┘
                        │ Flags potentially injected content
                        ▼
┌──────────────────────────────────────────────────────────────────┐
│  LAYER 3: Injection Classifier                                   │
│  • Lightweight binary classifier (embedding + linear head, or    │
│    small fine-tuned LM)                                          │
│  • Invoked on flagged content (Layer 1/2) or all retrieval chunks│
│    in high-security mode                                         │
│  • Catches: Prompt Injection Hiding                              │
└──────────────────────────────────────────────────────────────────┘
```

**Coverage summary per layer combination:**

| Layers | Truncation | SDoS | Injection |
|--------|-----------|------|-----------|
| 1 only (ContextOps) | 100% | 100% | 28% |
| 1 + 2 | 100% | 100%+ | 28% |
| 1 + 2 + 3 | 100% | 100%+ | ≫28% |

Layer 1 is free on every request. Layers 2 and 3 introduce latency proportional to suspicious item count and should be activated based on deployment security posture.

---

## 13. The ContextBench Leaderboard

The **[ContextBench Leaderboard](https://Abhijeet777ui.github.io/contextops/)** is the definitive benchmark for evaluating LLM **context optimization architectures**.

### What It Tests

Optimizers are tested across **1,500 enterprise RAG payloads** and scored using a weighted formula:

```
Final Score = (0.50 × Quality) + (0.35 × Compression) + (0.15 × Latency)
```

| Component | Weight | What It Measures |
|-----------|--------|-----------------|
| Quality | 50% | Average ContextOps score on optimised outputs |
| Compression | 35% | Token reduction ratio: `1 - (output_tokens / input_tokens)` |
| Latency | 15% | Processing speed multiplier |

**Latency multipliers:**

| Avg Latency | Multiplier |
|-------------|-----------|
| < 100ms | 1.00 (full) |
| 100–500ms | 0.95 |
| 500–2000ms | 0.85 |
| > 2000ms | 0.70 |

### The Quality Floor Gate

> **If your optimizer drops the ContextOps score below 78, you are instantly disqualified.**

You cannot win on compression alone. The quality floor prevents strategies that aggressively compress context but destroy its structural integrity.

### How to Submit

Submission is **fully automated via GitHub Actions**:

1. Write a Python function in a public repository:
   ```python
   def optimize_context(context: dict) -> dict:
       """Your optimization logic here."""
       return optimized_context
   ```
2. Open a new **Issue** in the ContextOps repository titled `Submission: [Your Team Name]`
3. Paste your public repository URL in the issue body.

The automated harness will:
- Clone your code
- Run it against all 1,500 ContextBench samples
- Enforce the quality gate (score ≥ 78)
- Generate a ContextOps Roast of your optimizer's output
- Push your score to the live leaderboard automatically

---

## 14. Configuration Reference

### Config File Format

Save a `.json` file and pass it with `--config path/to/config.json`:

```json
{
    "context_profile": "rag",
    "retrieval_max_ratio": 0.90,
    "system_max_ratio": 0.30,
    "memory_max_ratio": 0.20,
    "tool_max_ratio": 0.30,
    "concentration_weight": 0.5,
    "rs_minimum": 0.35,
    "rs_advisory_minimum": 0.25,
    "strict_semantic": false,
    "roast_enabled": false
}
```

### All Config Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `context_profile` | string | `"generic"` | Active archetype preset |
| `retrieval_max_ratio` | float | 0.70 | Max retrieval token fraction before penalty |
| `system_max_ratio` | float | 0.50 | Max system prompt token fraction before penalty |
| `memory_max_ratio` | float | 0.50 | Max memory token fraction before penalty |
| `tool_max_ratio` | float | 0.60 | Max tool output token fraction before penalty |
| `concentration_weight` | float | 1.0 | Scale factor applied to the concentration penalty |
| `rs_minimum` | float | 0.35 | Minimum RS score to trigger a penalised finding |
| `rs_advisory_minimum` | float | 0.25 | RS score for advisory-only (zero penalty) findings |
| `strict_semantic` | bool | false | Enable LSH/MinHash semantic paraphrase detection |
| `roast_enabled` | bool | false | Enable the Roast Engine |
| `mode` | string | `"strict"` | Auto-set to `"custom"` when any threshold is overridden |

---

## 15. Telemetry System

ContextOps includes **opt-in, local-only telemetry** — no data leaves your machine.

Every call to `inspect_context()` records an event locally. Events include:
- Score
- Score delta from previous run
- Archetype used
- Top findings
- Wasted tokens

**Commands:**

```bash
# Check if telemetry is active and see the file location
contextops telemetry status

# Show the last 10 runs
contextops telemetry log

# Show the last 25 runs
contextops telemetry log --limit 25

# Show 30-day trends
contextops telemetry trends

# Show 7-day trends
contextops telemetry trends --days 7
```

---

## 16. The Roast Engine

The Roast Engine adds **brutally honest, score-band commentary** to your analysis output. It is:
- Opt-in only (never on by default in production configs)
- Explicitly excluded from the determinism contract (commentary text may vary)
- On by default for `contextops demo`

Enable with `--roast` on any `inspect` or `check` command:
```bash
contextops inspect context.json --roast
```

Or in Python:
```python
from contextops.core.config import ContextOpsConfig
config = ContextOpsConfig.default()
config.roast_enabled = True
result = inspect_context(raw_input, config=config)
print(result.roast)
```

Score bands and example commentary:

| Score | Verdict |
|-------|---------|
| 90–100 | Excellent — "Context Engineering done right." |
| 75–89 | Good — minor issues, fixable |
| 60–74 | Mediocre — notable structural problems |
| 40–59 | Poor — significant waste and imbalance |
| 0–39 | Critical — "You're paying to confuse your AI." |

---

## 17. Stability Contract

ContextOps ships with a **formal Stability Contract** ([STABILITY.md](file:///c:/Users/ABHIJEET%20BAUG/OneDrive/Desktop/ContextOps/STABILITY.md)) that makes these guarantees:

### Determinism Guarantee

Given the same input:
- The **score** is identical across runs
- The **penalty breakdown** is identical across runs
- The **recommendations** are identical across runs (same issues, same order)
- The **findings** are identical across runs

### Mathematical Invariants (always hold)

1. `0 ≤ score ≤ 100`
2. All penalties ≥ 0
3. `total_penalty = redundancy + density + structure + concentration` (±0.01 tolerance)
4. `score = max(0, min(100, round(100 - total_penalty)))` (±1 point tolerance)
5. No `NaN` or `Infinity` in any numeric field

### Semantic Versioning Policy

| Version Bump | Required When |
|-------------|---------------|
| **Major** | Scoring formula changes, threshold changes, JSON output schema breaking changes |
| **Minor** | New CLI commands, new optional output fields, new analyzers (behind flags) |
| **Patch** | Bug fixes restoring documented behaviour, performance improvements |

> **The Golden Rule:** If the same `ContextBundle` input produces a different score after an update, that update MUST be a major version bump.

### Performance Targets

These are engineering targets, not a universal latency SLA. Times exclude first-time tokenizer download and are machine-dependent.

| Payload Size | Target | Current Regression Bound |
|---|---|---|
| ≤ 5,000 tokens | < 2 seconds | < 2 seconds |
| ≤ 20,000 tokens | < 5 seconds | < 15 seconds |
| ≤ 50,000 tokens | < 10 seconds | Not currently enforced |

### What Is NOT Guaranteed

- Human-readable text in `fix` / `issue` recommendation strings
- Ordering of recommendations (deterministic, but no specific ordering contract)
- Exact wording of CLI output in non-JSON mode
- Exact `estimated_cost_usd` values (model pricing changes)

---

## 18. When and Where to Use ContextOps

### ✅ Use ContextOps When…

| Scenario | How to Use |
|----------|-----------|
| **Building a RAG pipeline** | `inspect` during development to catch retrieval flooding and source concentration |
| **Running automated tests** | `check --min-score N` as a CI gate to fail on quality regressions |
| **Debugging a bad AI response** | Export the payload from LangSmith/Helicone, run `inspect --explain --roast` |
| **Comparing retrieval strategies** | `diff before.json after.json` to measure the improvement |
| **Operating in production** | LangChain integration with `mode="warn"` or `mode="block"` |
| **Tracking quality over time** | `telemetry trends` to spot drift |
| **Submitting to the leaderboard** | Implement `optimize_context()` and open a GitHub issue |
| **Security-conscious RAG** | Layer 1 structural pre-filter in your Hybrid Observability Architecture |

### ❌ Do NOT Use ContextOps To…

| Do Not Use For | Reason |
|----------------|--------|
| Detecting semantic duplicates (same meaning, different words) | ContextOps is lexical-only |
| Evaluating LLM output quality or factuality | Out of scope by design |
| Sole defence against prompt injection | Detection rate is ~28% for sophisticated attacks |
| Detecting hallucinations | Requires semantic evaluation |
| Replacing embedding-based evaluators | Complementary, not a replacement |

### Recommended Integration Patterns

**Pattern 1 — CI/CD Quality Gate**
```yaml
# .github/workflows/context-quality.yml
- name: Check context quality
  run: |
    python generate_test_prompts.py
    contextops check test_prompts/*.json --min-score 78 --profile rag
```

**Pattern 2 — Development Debugging**
```bash
# After a bad AI response is reported
contextops inspect exported_payload.json --roast --explain --profile rag
```

**Pattern 3 — Production LangChain Integration**
```python
# Non-blocking — just observability
chain = chain.with_config({"callbacks": [ContextOps.auto(profile="rag")]})

# Blocking — enforce quality contract
chain = chain.with_config({
    "callbacks": [ContextOps.auto(mode="block", min_score=75, profile="rag")]
})
```

**Pattern 4 — Programmatic Batch Analysis**
```python
import json
from contextops.api.inspect import inspect_context

results = []
with open("ContextBench/contextbench_v1_architecture_failures.jsonl") as f:
    for line in f:
        sample = json.loads(line)
        result = inspect_context(sample["context"], archetype="rag")
        results.append({"id": sample["id"], "score": result.score})

failing = [r for r in results if r["score"] < 70]
print(f"{len(failing)} payloads below quality threshold")
```

---

## 19. Output Schema Reference

The `--json-output` flag produces a stable JSON schema guaranteed not to change within a major version:

```json
{
  "score": 74,
  "mode": "strict",
  "config_version": "1.0",
  "archetype_resolved": "rag",
  "archetype_source": "cli",
  "score_breakdown": {
    "redundancy_penalty": 18.5,
    "density_penalty": 4.2,
    "structure_penalty": 3.3,
    "concentration_penalty": 0.0,
    "total_penalty": 26.0,
    "score": 74
  },
  "token_breakdown": {
    "total_tokens": 1850,
    "by_type": {
      "retrieval": 1200,
      "system": 400,
      "message": 250
    },
    "estimated_cost_usd": 0.00185,
    "wasted_tokens": 342,
    "estimated_reduction_pct": 18.5
  },
  "findings": {
    "redundancy": [
      {
        "item_a_id": "chunk_0",
        "item_b_id": "chunk_1",
        "similarity_score": 0.87,
        "classification": "REDUNDANT_CONTEXT",
        "estimated_waste_tokens": 185
      }
    ],
    "structure": [
      {
        "issue": "Retrieval dominance",
        "context_type": "retrieval",
        "actual_ratio": 0.81,
        "threshold": 0.70,
        "severity": "HIGH",
        "confidence": 1.0
      }
    ]
  },
  "recommendations": [
    {
      "issue": "redundancy",
      "impact_score": 15.2,
      "token_savings": 185,
      "fix": "Chunk 0 and Chunk 1 are 87% similar — remove the duplicate from support_docs/refund_policy.md.",
      "severity": "HIGH",
      "confidence": 0.95
    }
  ],
  "metadata": {
    "item_count": 7,
    "model": "gpt-4o",
    "version": "0.3.0"
  }
}
```

---

*This documentation covers ContextOps v0.3.3. For the formal stability contract and versioning policy, see [STABILITY.md](file:///c:/Users/ABHIJEET%20BAUG/OneDrive/Desktop/ContextOps/STABILITY.md). For the adversarial robustness paper, see [paper2_adversarial_draft.tex](file:///c:/Users/ABHIJEET%20BAUG/OneDrive/Desktop/ContextOps/paper/paper2_adversarial_draft.tex).*
