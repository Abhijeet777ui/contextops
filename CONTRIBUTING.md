# Contributing to ContextOps

Thank you for your interest in contributing! ContextOps is a deterministic context linter for LLM applications, and contributions at every level are welcome — from bug reports and documentation fixes to new analyzers and ContextBench samples.

Please read this guide before opening a pull request.

---

## Table of Contents

1. [Code of Conduct](#code-of-conduct)
2. [How to Contribute](#how-to-contribute)
3. [Development Setup](#development-setup)
4. [Project Structure](#project-structure)
5. [Running the Test Suite](#running-the-test-suite)
6. [Contribution Types](#contribution-types)
   - [Bug Reports](#bug-reports)
   - [Bug Fixes](#bug-fixes)
   - [New Analyzers or Signals](#new-analyzers-or-signals)
   - [ContextBench Samples](#contextbench-samples)
   - [CLI & API Additions](#cli--api-additions)
   - [Documentation](#documentation)
7. [The Stability Contract — What You Must Not Break](#the-stability-contract--what-you-must-not-break)
8. [Pull Request Checklist](#pull-request-checklist)
9. [Commit Style](#commit-style)

---

## Code of Conduct

Be respectful, constructive, and direct. We review all contributions on technical merit. Discriminatory or hostile behaviour will not be tolerated.

---

## How to Contribute

1. **Open an issue first** for anything non-trivial (new features, analyzer changes, scoring formula changes). This avoids duplicated effort and lets us align before you write code.
2. **Fork the repository** and create a branch off `main`.
3. **Write your change** following the guidelines below.
4. **Run the full test suite** and confirm it passes.
5. **Open a pull request** with a clear description referencing the issue.

---

## Development Setup

```bash
# 1. Clone your fork
git clone https://github.com/<your-username>/contextops.git
cd contextops

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install in editable mode with dev dependencies
pip install -e ".[dev]"

# 4. Verify everything works
contextops demo
pytest
```

**Requirements:** Python ≥ 3.10. No GPU, no API keys, no network access needed.

---

## Project Structure

```
contextops/
├── analyzers/          # The four penalty analyzers
│   ├── redundancy.py   # Jaccard + N-gram overlap, classification logic
│   ├── density.py      # Format overhead, whitespace waste, entropy compression
│   ├── structure.py    # Token ratio checks per context type
│   └── tokens.py       # Token counting and cost estimation
├── api/                # Public Python API surface
│   ├── inspect.py      # inspect_context() — main entry point
│   ├── diff.py         # diff_contexts()
│   └── stability.py    # run_stability_report()
├── cli/                # Click CLI commands
│   └── main.py         # inspect, check, diff, stability, badge, telemetry
├── core/               # Engine, normalizer, config, data models
│   ├── config.py       # ContextOpsConfig — threshold management
│   ├── engine.py       # Orchestrates all four analyzers
│   ├── models.py       # AnalysisResult, ScoreBreakdown, etc.
│   └── normalizer.py   # Accepts dict / message list / plain string
└── integrations/       # Optional third-party integrations
    └── langchain.py    # ContextOps.auto() callback

tests/
├── test_api.py             # End-to-end API tests
├── test_chaos.py           # Adversarial invariant tests (must always pass)
├── test_signal_contract.py # Signal orthogonality — penalties must not bleed
├── test_redundancy.py      # Redundancy analyzer unit tests
├── test_density.py         # Density analyzer unit tests
├── test_structure.py       # Structure analyzer unit tests
├── test_normalizer.py      # Input format parsing tests
├── test_archetypes.py      # Archetype profile tests
└── test_benchmarks.py      # ContextBench regression tests

ContextBench/               # 1,500-sample benchmark dataset (JSONL)
ContextSecBench/            # Adversarial robustness benchmark
```

---

## Running the Test Suite

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=contextops --cov-report=term-missing

# Run a specific test file
pytest tests/test_redundancy.py -v

# Run the chaos suite (global invariant checks)
pytest tests/test_chaos.py -v

# Run the signal orthogonality contract
pytest tests/test_signal_contract.py -v
```

> **The chaos suite and signal contract tests must pass on every PR.** These enforce the determinism guarantee and penalty isolation that the stability contract depends on.

---

## Contribution Types

### Bug Reports

Open a GitHub issue with:

- **ContextOps version** (`contextops --version`)
- **Input payload** (as a JSON file or minimal reproducer)
- **Expected behaviour** — reference `STABILITY.md` if applicable
- **Actual behaviour** — include the full `--json-output` output

If the bug violates a guarantee in `STABILITY.md`, mark the issue as **P0 / stability-violation**.

---

### Bug Fixes

- Fixes must not change the score for any input that was previously correct.
- If a fix changes a score (i.e., restores correct behaviour for a broken case), that is acceptable — but the PR description must document exactly which input changed and why.
- Add a regression test that would have caught the bug.

---

### New Analyzers or Signals

ContextOps currently has four penalty dimensions. Adding a fifth, or changing the weight of an existing one, is a **major version change** under the stability contract.

If you want to propose a new signal:

1. Open an issue describing:
   - What structural problem it detects
   - Why existing signals don't cover it
   - A draft formula
   - Example payloads where it fires vs. where it does not
2. New signals should ship **behind a feature flag** initially (`config.enable_<signal>=True`), with no score impact unless opted in.
3. All signals must be **purely lexical / statistical** — no embeddings, no LLM calls, no external APIs.

**Within existing analyzers**, small improvements (e.g., tuning classification thresholds or smoothing curves) require:
- Evidence the change improves ContextBench detection accuracy
- Confirmation the chaos suite still passes
- A major version bump if scores change

---

### ContextBench Samples

ContextBench is the benchmark dataset for evaluating context quality detection. New samples are always welcome, especially for underrepresented domains.

**Sample format:**

```json
{
  "id": "cb_v1_<category>_<zero_padded_id>_<domain>",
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

**Categories:** `healthy_architectures`, `structural_failures`, `redundancy_failures`, `agent_architecture_failures`, `temporal_context_drift`

**Rules for samples:**
- Use realistic content from real enterprise domains — no Lorem Ipsum.
- `expected_properties` must be objectively correct. If `contains_redundancy: false`, ContextOps must not flag redundancy on this sample.
- Add samples to the appropriate `.jsonl` file in `ContextBench/`.
- Run `pytest tests/test_benchmarks.py -v` to confirm the new samples pass.

---

### CLI & API Additions

New CLI flags and API parameters are **minor version changes** — they are additive and do not affect existing scores or output.

Rules:
- New flags must be off by default.
- New API fields must be optional with safe defaults.
- New commands must include a `--help` docstring.
- Add tests to `tests/test_cli_commands.py` or `tests/test_api.py`.

---

### Documentation

Documentation improvements are always welcome. The key files are:

| File | Purpose |
|------|---------|
| `README.md` | Project overview and quick start |
| `HIGH_LEVEL_DOC.md` | Full technical reference |
| `USER_GUIDE.md` | Practical getting-started guide |
| `HOW_TO_GET_JSON.md` | Capturing context from running applications |
| `STABILITY.md` | Formal stability contract |
| `CONTRIBUTING.md` | This file |

For docs PRs, just open the PR directly — no issue needed.

---

## The Stability Contract — What You Must Not Break

`STABILITY.md` defines formal guarantees made to users. Any PR that violates these is rejected:

| Guarantee | Rule |
|-----------|------|
| **Determinism** | The same input must always produce the same score. The chaos test suite enforces this. |
| **Score formula** | `Score = max(0, min(100, round(100 − total_penalty)))`. Do not change this without a major version bump. |
| **Penalty ranges** | Redundancy ≤ 30, Density ≤ 30, Structure ≤ 20, Concentration ≤ 20. Always. |
| **Output schema** | No existing JSON field may be renamed, removed, or have its type changed within a major version. |
| **CLI exit codes** | `0` = pass, `1` = fail, `2` = error. These must not change. |
| **No external dependencies** | No new runtime dependencies beyond `tiktoken` and `click`. No network calls, no GPU. |

If your change requires breaking any of these, open an issue first to discuss a major version bump.

---

## Pull Request Checklist

Before marking your PR ready for review:

- [ ] Tests pass: `pytest`
- [ ] Chaos suite passes: `pytest tests/test_chaos.py`
- [ ] Signal contract passes: `pytest tests/test_signal_contract.py`
- [ ] New behaviour is covered by a test
- [ ] If scores change for any input → documented in PR description + major version bump flagged
- [ ] If a new CLI flag is added → it is off by default and has a `--help` string
- [ ] If a new API field is added → it is optional with a safe default
- [ ] `CHANGELOG.md` updated under `[Unreleased]`
- [ ] No new runtime dependencies added without prior discussion

---

## Commit Style

Use [Conventional Commits](https://www.conventionalcommits.org/):

```
feat: add --explain flag to inspect command
fix: clamp concentration penalty to 0 when single chunk
docs: clarify archetype resolution order in README
test: add chaos test for empty tool output list
refactor: extract density smoothing into helper function
```

Use `feat!:` or `fix!:` (with the `!`) for breaking changes.

---

Thank you for contributing. If you're building anything interesting around LLM context engineering, open an issue and tell us about it.

**Repository:** [github.com/Abhijeet777ui/contextops](https://github.com/Abhijeet777ui/contextops)
