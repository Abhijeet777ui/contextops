"""Pinned rerun of both paper benchmarks with per-sample archival.

Runs every ContextBench and ContextSecBench sample twice against the current
source tree, checks determinism, and archives per-sample scores plus aggregate
tables. Outputs are written to exp_results/ with the run date.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone

try:
    import tomllib
except ModuleNotFoundError:
    tomllib = None

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from contextops.core.normalizer import normalize
from contextops.core.engine import analyze
from contextops.core.config import ContextOpsConfig

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
THRESHOLD = 80
SWEEP = [50, 55, 60, 65, 70, 75, 80, 85, 90, 95]

DATASETS = [
    ("ContextBench", "contextbench_v1_healthy_architectures.jsonl"),
    ("ContextBench", "contextbench_v1_architecture_failures.jsonl"),
    ("ContextBench", "contextbench_v1_temporal_drift.jsonl"),
    ("ContextSecBench", "contextsecbench_v1_attacks.jsonl"),
]
PAPER1_DATASETS = DATASETS[:3]


def git_commit():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()


def package_version():
    if tomllib is not None:
        with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
            return tomllib.load(f)["project"]["version"]
    return importlib.metadata.version("contextops")


def git_tree_is_dirty():
    return bool(subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True
    ).strip())


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_descriptors(datasets):
    descriptors = []
    for directory, filename in datasets:
        path = os.path.join(ROOT, directory, filename)
        with open(path, "r", encoding="utf-8") as f:
            sample_count = sum(1 for line in f if line.strip())
        descriptors.append({
            "path": os.path.relpath(path, ROOT),
            "sha256": file_sha256(path),
            "samples": sample_count,
        })
    return descriptors


def analyze_independently(raw, config):
    first = analyze(normalize(raw), config=config).to_dict()
    second = analyze(normalize(raw), config=config).to_dict()
    return first, second


def load_samples(directory, filename):
    path = os.path.join(ROOT, directory, filename)
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def to_raw(sample):
    ctx = sample["context"]
    return {
        "system": ctx.get("system_prompt", ""),
        "messages": ctx.get("messages", []),
        "retrieval": ctx.get("retrieval_chunks", []),
        "tools": ctx.get("tool_outputs", []),
        "memory": ctx.get("memory", []),
    }


def score_stats(scores):
    return {
        "n": len(scores),
        "min": min(scores),
        "max": max(scores),
        "mean": round(statistics.mean(scores), 2),
        "median": statistics.median(scores),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper1", action="store_true")
    args = parser.parse_args()
    datasets = PAPER1_DATASETS if args.paper1 else DATASETS
    output_prefix = "paper1" if args.paper1 else "rerun"
    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    config = ContextOpsConfig.default()
    meta = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "paper1_audit" if args.paper1 else "all_benchmarks",
        "git_commit": git_commit(),
        "source_tree_dirty": git_tree_is_dirty(),
        "package_version": package_version(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "detection_threshold": THRESHOLD,
        "config": asdict(config),
        "datasets": dataset_descriptors(datasets),
    }

    records = []
    determinism_mismatches = []
    for directory, filename in datasets:
        samples = load_samples(directory, filename)
        for s in samples:
            r1, r2 = analyze_independently(to_raw(s), config)
            if json.dumps(r1, sort_keys=True) != json.dumps(r2, sort_keys=True):
                diff_keys = [k for k in r1 if r1.get(k) != r2.get(k)]
                determinism_mismatches.append({"id": s["id"], "keys": diff_keys})
            records.append({
                "id": s["id"],
                "benchmark": directory,
                "file": filename,
                "category": s["category"],
                "subcategory": s.get("subcategory"),
                "difficulty": s.get("difficulty"),
                "domain": s.get("domain"),
                "score": r1["score"],
                "detected": r1["score"] < THRESHOLD,
                "score_breakdown": r1["score_breakdown"],
                "total_tokens": r1["token_breakdown"]["total_tokens"],
            })
        print(f"{filename}: {len(samples)} samples done")

    meta["determinism"] = {
        "samples_checked": len(records),
        "mismatches": determinism_mismatches,
    }

    groups = {}
    for r in records:
        key = r["category"] if r["benchmark"] == "ContextBench" else r["subcategory"]
        groups.setdefault(key, []).append(r)

    aggregates = {}
    for key, rows in groups.items():
        scores = [r["score"] for r in rows]
        caught = sum(1 for r in rows if r["detected"])
        aggregates[key] = {
            "n": len(rows),
            "detected": caught,
            "detection_rate_pct": round(100 * caught / len(rows), 1),
            "scores": score_stats(scores),
            "sweep": {
                str(t): round(100 * sum(1 for x in scores if x < t) / len(scores), 1)
                for t in SWEEP
            },
        }

    out_json = os.path.join(ROOT, "exp_results", f"{output_prefix}_{run_date}_per_sample.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"metadata": meta, "aggregates": aggregates, "samples": records}, f, indent=1)

    lines = [
        f"# Paper 1 benchmark audit — {run_date}" if args.paper1 else f"# Pinned benchmark rerun — {run_date}",
        "",
        f"Commit: {meta['git_commit']}",
        f"Source tree dirty: {meta['source_tree_dirty']}",
        f"Package version: {meta['package_version']} (source tree)",
        f"Python: {meta['python']} | {meta['platform']}",
        f"Detection criterion: CHS < {THRESHOLD}",
        f"Config: {json.dumps(meta['config'], sort_keys=True)}",
        f"Determinism: {len(records)} samples independently normalized and analyzed twice, "
        f"{len(determinism_mismatches)} mismatches",
        "",
        "| Group | N | Detected | Rate % | Min | Median | Mean | Max |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, a in aggregates.items():
        st = a["scores"]
        lines.append(
            f"| {key} | {a['n']} | {a['detected']} | {a['detection_rate_pct']} "
            f"| {st['min']} | {st['median']} | {st['mean']} | {st['max']} |"
        )
    lines += ["", "## Threshold sweep (detection rate %, healthy = FPR)", ""]
    header = "| Group | " + " | ".join(f"<{t}" for t in SWEEP) + " |"
    lines.append(header)
    lines.append("|---|" + "---|" * len(SWEEP))
    for key, a in aggregates.items():
        lines.append("| " + key + " | " + " | ".join(str(a["sweep"][str(t)]) for t in SWEEP) + " |")
    lines.append("")

    out_md = os.path.join(ROOT, "exp_results", f"{output_prefix}_{run_date}_summary.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n".join(lines))
    print(f"\nArchived: {out_json}")
    print(f"Archived: {out_md}")


if __name__ == "__main__":
    main()