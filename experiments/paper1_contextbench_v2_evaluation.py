import argparse
import hashlib
import json
import os
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from contextops import __version__
from contextops.core.config import ContextOpsConfig
from contextops.core.engine import analyze
from contextops.core.normalizer import normalize

ACTIONABLE_CLASSES = {"exact_duplicate", "near_duplicate", "redundant_context"}


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_split(split, allow_test=False):
    if split == "test" and not allow_test:
        raise PermissionError("The v2 test split is locked until development choices are frozen")
    if split not in {"dev", "test"}:
        raise ValueError("split must be 'dev' or 'test'")
    directory = Path(ROOT) / "ContextBench"
    manifest = json.loads((directory / "contextbench_v2_manifest.json").read_text(encoding="utf-8"))
    descriptor = manifest["splits"][split]
    path = directory / descriptor["path"]
    actual_hash = file_sha256(path)
    if actual_hash != descriptor["sha256"]:
        raise ValueError(f"Dataset hash mismatch for {split}: {actual_hash}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def to_raw(sample):
    context = sample["context"]
    return {
        "system": context.get("system_prompt", ""),
        "messages": context.get("messages", []),
        "chunks": context.get("retrieval_chunks", []),
        "tools": context.get("tool_outputs", []),
        "memory": context.get("memory", []),
    }


def evaluate_samples(samples, config=None):
    config = config or ContextOpsConfig.default()
    records = []
    for sample in samples:
        result = analyze(normalize(to_raw(sample)), config=config)
        classifications = Counter(f.classification.value for f in result.redundancy_findings)
        parameters = sample["mutation"]["parameters"]
        records.append({
            "id": sample["id"],
            "category": sample["category"],
            "subcategory": sample["subcategory"],
            "domain": sample["domain"],
            "difficulty": sample["difficulty"],
            "role": parameters["role"],
            "pair_id": parameters["pair_id"],
            "family_id": parameters["family_id"],
            "score": result.score,
            "global_detected": result.score < 80,
            "redundancy_positive": result.score_breakdown.redundancy_penalty > 0,
            "redundancy_penalty": result.score_breakdown.redundancy_penalty,
            "density_penalty": result.score_breakdown.density_penalty,
            "structure_penalty": result.score_breakdown.structure_penalty,
            "concentration_penalty": result.score_breakdown.concentration_penalty,
            "density_signal": result.density_signal.total_density_signal,
            "tokens": result.token_breakdown.total_tokens,
            "actionable_findings": sum(classifications[name] for name in ACTIONABLE_CLASSES),
            "classifications": dict(sorted(classifications.items())),
        })
    grouped = defaultdict(list)
    for record in records:
        grouped[record["subcategory"]].append(record)
    summary = {}
    for subcategory, rows in sorted(grouped.items()):
        summary[subcategory] = {
            "n": len(rows),
            "global_detected": sum(row["global_detected"] for row in rows),
            "redundancy_positive": sum(row["redundancy_positive"] for row in rows),
            "actionable_findings": sum(row["actionable_findings"] for row in rows),
            "expected_overlap_samples": sum(
                row["classifications"].get("expected_overlap", 0) > 0 for row in rows
            ),
            "mean_score": round(statistics.mean(row["score"] for row in rows), 3),
            "mean_redundancy_penalty": round(statistics.mean(row["redundancy_penalty"] for row in rows), 3),
            "mean_density_penalty": round(statistics.mean(row["density_penalty"] for row in rows), 3),
            "mean_density_signal": round(statistics.mean(row["density_signal"] for row in rows), 4),
        }
    paired_records = defaultdict(dict)
    for record in records:
        paired_records[record["pair_id"]][record["role"]] = record
    pairs = []
    for pair_id, roles in sorted(paired_records.items()):
        if set(roles) != {"treatment", "control"}:
            raise ValueError(f"Pair {pair_id} must contain one treatment and one control")
        treatment = roles["treatment"]
        control = roles["control"]
        pairs.append({
            "pair_id": pair_id,
            "subcategory": treatment["subcategory"],
            "treatment_id": treatment["id"],
            "control_id": control["id"],
            "chs_delta": treatment["score"] - control["score"],
            "token_delta": treatment["tokens"] - control["tokens"],
            "density_signal_delta": round(treatment["density_signal"] - control["density_signal"], 4),
            "density_penalty_delta": round(treatment["density_penalty"] - control["density_penalty"], 3),
            "treatment_redundancy_positive": treatment["redundancy_positive"],
            "control_redundancy_positive": control["redundancy_positive"],
        })
    return {"summary": summary, "pairs": pairs, "samples": records}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    samples = load_split(args.split, allow_test=args.allow_test)
    config = ContextOpsConfig.default()
    evaluation = evaluate_samples(samples, config=config)
    dataset_path = Path(ROOT) / "ContextBench" / f"contextbench_v2_{args.split}.jsonl"
    output = {
        "metadata": {
            "benchmark": "contextbench_v2",
            "split": args.split,
            "dataset_sha256": file_sha256(dataset_path),
            "package_version": __version__,
            "config": asdict(config),
            "global_detection_threshold": 80,
            "test_unlocked": args.allow_test,
        },
        **evaluation,
    }
    output_path = Path(args.output) if args.output else Path(ROOT) / "exp_results" / f"contextbench_v2_{args.split}_evaluation.json"
    output_path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(output["summary"], indent=2, sort_keys=True))
    print(f"Archived: {output_path}")


if __name__ == "__main__":
    main()
