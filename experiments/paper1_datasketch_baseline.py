import argparse
import importlib.metadata
import json
import os
import statistics
import sys
import time
import tracemalloc
from collections import defaultdict
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

from datasketch import MinHash, MinHashLSH

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from contextops import __version__
from contextops.analyzers.redundancy import (
    _classify,
    _compute_rs,
    _content_hash,
    generate_candidate_pairs,
)
from contextops.core.config import ContextOpsConfig
from contextops.core.models import RedundancyClassification
from experiments.paper1_real_text_redundancy import load_squad_groups, make_controlled_group

SEED = 20261129
NUM_PERM = 90
BANDS = 30
ROWS = 3
ACTIONABLE_CLASSES = {
    RedundancyClassification.EXACT_DUPLICATE,
    RedundancyClassification.NEAR_DUPLICATE,
    RedundancyClassification.REDUNDANT_CONTEXT,
}


def ratio(numerator, denominator):
    return round(numerator / denominator, 6) if denominator else None


def exact_duplicate_pairs(items):
    buckets = defaultdict(list)
    pairs = set()
    for index, item in enumerate(items):
        if not item.content.strip():
            continue
        content_hash = _content_hash(item.content)
        for matching_index in buckets[content_hash]:
            pairs.add((matching_index, index))
        buckets[content_hash].append(index)
    return pairs


def datasketch_candidate_pairs(items, num_perm=NUM_PERM, bands=BANDS, rows=ROWS, seed=SEED):
    lsh = MinHashLSH(threshold=0.5, num_perm=num_perm, params=(bands, rows))
    minhashes = {}
    for index, item in enumerate(items):
        normalized = item.content.lower().strip()
        if len(normalized) < 50:
            continue
        shingles = {normalized[offset:offset + 3] for offset in range(len(normalized) - 2)}
        if not shingles:
            continue
        minhash = MinHash(num_perm=num_perm, seed=seed, gpu_mode="disable", scheme="affine64")
        for shingle in sorted(shingles):
            minhash.update(shingle.encode())
        minhashes[index] = minhash
        lsh.insert(index, minhash)

    candidates = exact_duplicate_pairs(items)
    for index, minhash in minhashes.items():
        for matching_index in lsh.query(minhash):
            if matching_index == index:
                continue
            pair = (matching_index, index) if matching_index < index else (index, matching_index)
            candidates.add(pair)
    for index in range(len(items) - 1):
        candidates.add((index, index + 1))
    return candidates


def candidate_metrics(candidates, all_pairs, positive_pairs, actionable_pairs):
    return {
        "candidate_pairs": len(candidates),
        "candidate_pair_rate": ratio(len(candidates), len(all_pairs)),
        "candidate_true_positive_pairs": len(candidates & positive_pairs),
        "candidate_recall": ratio(len(candidates & positive_pairs), len(positive_pairs)),
        "candidate_precision": ratio(len(candidates & positive_pairs), len(candidates)),
        "actionable_candidate_true_positive_pairs": len(candidates & actionable_pairs),
        "actionable_candidate_recall": ratio(len(candidates & actionable_pairs), len(actionable_pairs)),
        "actionable_candidate_precision": ratio(len(candidates & actionable_pairs), len(candidates)),
    }


def evaluate_candidate_methods(items, config=None):
    config = config or ContextOpsConfig.default()
    items = list(items)
    all_pairs = set(combinations(range(len(items)), 2))
    exact_pairs = exact_duplicate_pairs(items)
    positive_pairs = set()
    actionable_pairs = set()
    for left, right in sorted(all_pairs):
        if (left, right) in exact_pairs:
            rs = 1.0
            classification = RedundancyClassification.EXACT_DUPLICATE
        else:
            rs, _ = _compute_rs(items[left], items[right])
            classification = _classify(items[left], items[right], rs)
        if rs >= config.rs_minimum:
            positive_pairs.add((left, right))
        if classification in ACTIONABLE_CLASSES and rs >= config.rs_minimum:
            actionable_pairs.add((left, right))

    production_candidates, _ = generate_candidate_pairs(items)
    datasketch_candidates = datasketch_candidate_pairs(items)
    return {
        "items": len(items),
        "all_pairs": len(all_pairs),
        "positive_pairs": len(positive_pairs),
        "actionable_reference_pairs": len(actionable_pairs),
        "production": candidate_metrics(production_candidates, all_pairs, positive_pairs, actionable_pairs),
        "datasketch": candidate_metrics(datasketch_candidates, all_pairs, positive_pairs, actionable_pairs),
    }


def timing_statistics(values):
    return {
        "median": round(statistics.median(values) * 1000, 3),
        "min": round(min(values) * 1000, 3),
        "max": round(max(values) * 1000, 3),
        "stdev": round(statistics.stdev(values) * 1000, 3) if len(values) > 1 else 0.0,
    }


def benchmark_candidate_methods(groups, trials=3):
    if trials < 1:
        raise ValueError("trials must be at least 1")
    generators = {
        "production": generate_candidate_pairs,
        "datasketch": datasketch_candidate_pairs,
    }
    results = {}
    for method, generator in generators.items():
        timings = []
        for _ in range(trials):
            start = time.perf_counter()
            for _, items in groups:
                generator(items)
            timings.append(time.perf_counter() - start)
        tracemalloc.start()
        try:
            for _, items in groups:
                generator(items)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        results[method] = {
            "trials": trials,
            "timing_ms": timing_statistics(timings),
            "python_peak_bytes": peak,
        }
    return results


def aggregate_evaluations(evaluated):
    all_pairs = sum(row["all_pairs"] for row in evaluated)
    positive_pairs = sum(row["positive_pairs"] for row in evaluated)
    actionable_pairs = sum(row["actionable_reference_pairs"] for row in evaluated)
    aggregate = {
        "groups": len(evaluated),
        "items": sum(row["items"] for row in evaluated),
        "all_pairs": all_pairs,
        "positive_pairs": positive_pairs,
        "actionable_reference_pairs": actionable_pairs,
    }
    for method in ("production", "datasketch"):
        candidates = sum(row[method]["candidate_pairs"] for row in evaluated)
        positive_hits = sum(row[method]["candidate_true_positive_pairs"] for row in evaluated)
        actionable_hits = sum(row[method]["actionable_candidate_true_positive_pairs"] for row in evaluated)
        aggregate[method] = {
            "candidate_pairs": candidates,
            "candidate_pair_rate": ratio(candidates, all_pairs),
            "candidate_true_positive_pairs": positive_hits,
            "candidate_recall": ratio(positive_hits, positive_pairs),
            "candidate_precision": ratio(positive_hits, candidates),
            "actionable_candidate_true_positive_pairs": actionable_hits,
            "actionable_candidate_recall": ratio(actionable_hits, actionable_pairs),
            "actionable_candidate_precision": ratio(actionable_hits, candidates),
        }
    return aggregate


def evaluate_collection(groups, trials, config):
    evaluated = []
    for group_id, items in groups:
        result = evaluate_candidate_methods(items, config=config)
        result["group"] = group_id
        result["row_ids"] = [item.metadata.get("row_id", str(index)) for index, item in enumerate(items)]
        evaluated.append(result)
    return {
        "aggregate": aggregate_evaluations(evaluated),
        "benchmark": benchmark_candidate_methods(groups, trials=trials),
        "groups": evaluated,
    }


def run_baseline(group_count=8, group_size=32, trials=3, include_retrieval=False, ms_marco_limit=64, beir_query_limit=32):
    config = ContextOpsConfig.default()
    squad_groups = load_squad_groups(group_count=group_count, group_size=group_size)
    natural = [(items[0].metadata["title"], items) for items in squad_groups]
    controlled = [
        (f"{items[0].metadata['title']}_controlled", make_controlled_group(items))
        for items in squad_groups
    ]
    collections = {
        "squad_natural": natural,
        "squad_controlled": controlled,
    }
    if include_retrieval:
        from experiments.paper1_public_retrieval import load_beir_groups, load_ms_marco_groups

        collections["ms_marco"] = load_ms_marco_groups(ms_marco_limit)
        for key in ("scifact", "nfcorpus"):
            groups, _ = load_beir_groups(key, beir_query_limit)
            collections[key] = groups

    output = {
        "metadata": {
            "evaluation": "development_only",
            "package_version": __version__,
            "datasketch_version": importlib.metadata.version("datasketch"),
            "source_text_archived": False,
            "reference": "exhaustive_production_rs_not_independent_human_labels",
            "config": asdict(config),
            "datasketch": {
                "num_perm": NUM_PERM,
                "bands": BANDS,
                "rows": ROWS,
                "seed": SEED,
                "scheme": "affine64",
                "gpu_mode": "disable",
                "shingles": "3_characters_min_length_50",
                "exact_hash_and_adjacent_fallbacks": True,
            },
            "memory_scope": "tracemalloc_python_allocations_native_and_numpy_buffers_may_be_excluded",
        },
        "collections": {},
    }
    for name, groups in collections.items():
        output["collections"][name] = evaluate_collection(groups, trials=trials, config=config)
        print(f"{name}: {len(groups)} groups evaluated")
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--retrieval", action="store_true")
    parser.add_argument("--ms-marco-limit", type=int, default=64)
    parser.add_argument("--beir-query-limit", type=int, default=32)
    parser.add_argument("--output")
    args = parser.parse_args()
    result = run_baseline(
        group_count=args.groups,
        group_size=args.group_size,
        trials=args.trials,
        include_retrieval=args.retrieval,
        ms_marco_limit=args.ms_marco_limit,
        beir_query_limit=args.beir_query_limit,
    )
    output = Path(args.output) if args.output else Path(ROOT) / "exp_results" / "paper1_datasketch_baseline_dev.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        name: {
            "aggregate": collection["aggregate"],
            "benchmark": collection["benchmark"],
        }
        for name, collection in result["collections"].items()
    }, indent=2, sort_keys=True))
    print(f"Archived: {output}")


if __name__ == "__main__":
    main()
