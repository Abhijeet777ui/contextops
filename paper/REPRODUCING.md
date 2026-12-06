# Reproducing the ContextOps Paper 1 evaluation

The authoritative source fingerprint, dependency versions, dataset hashes, and
artifact hashes are recorded in `ARTIFACT_MANIFEST.json`. Regenerate that file
after any final run:

```powershell
python scripts/create_paper1_manifest.py
```

## Environment

The final runs used Python 3.14.2 on Windows 11 x86-64. Install the package
and pinned experimental dependencies:

```powershell
python -m pip install -e .
python -m pip install -r requirements-paper1.txt
```

The tokenizer encoding and public datasets/model weights may be downloaded on
first use. Analysis itself makes no model or service calls.

## Development and audit runs

```powershell
python -m pytest
python experiments/rerun_pinned_benchmarks.py --paper1
python experiments/paper1_contextbench_v2_evaluation.py --split dev --output exp_results/contextbench_v2_dev_evaluation_v1_0_0.json
python experiments/paper1_real_text_redundancy.py --groups 8 --group-size 32 --embeddings
python experiments/paper1_public_pairs.py --per-class 100 --embeddings
python experiments/paper1_public_retrieval.py --ms-marco-limit 64 --beir-query-limit 32
python experiments/paper1_datasketch_baseline.py --groups 8 --group-size 32 --trials 3 --retrieval
```

The ContextBench v2 test split is unlocked exactly once for the frozen
confirmatory evaluation:

```powershell
python experiments/paper1_contextbench_v2_evaluation.py --split test --allow-test --output exp_results/contextbench_v2_test_evaluation_v1_0_0.json
```

Do not rerun the test command after changing thresholds, metrics, or analysis
code. Any change to those decisions requires a new independent confirmation.

## Paper build

```powershell
New-Item -ItemType Directory -Force -Path paper/build | Out-Null
tectonic --outdir paper/build paper/contextops_paper1_v1.tex
```

If Tectonic is not on `PATH`, invoke the installed executable directly, for
example
`& "$env:LOCALAPPDATA/Programs/tectonic/0.17.0/tectonic.exe" --outdir paper/build paper/contextops_paper1_v1.tex`.

## Data handling

Public result artifacts contain identifiers, hashes, scores, and aggregate
metrics, not public-dataset source passages. The private 40-pair annotation
pilot is deliberately excluded and must remain local. The `.env` file and all
credentials are excluded from the release.

## Scope

Single-run timing measurements are descriptive and machine-specific. The
reported candidate recall is relative to exhaustive application of the
production ContextOps redundancy signal, not independent human accuracy
labels.
