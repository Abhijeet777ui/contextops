import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
from collections import Counter, OrderedDict
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from contextops import __version__
from contextops.analyzers.redundancy import (
    _classify,
    _compute_rs,
    _content_hash,
    _get_ordered_tokens,
    generate_candidate_pairs,
)
from contextops.core.config import ContextOpsConfig
from contextops.core.models import ContextItem, ContextType, RedundancyClassification

DATASET = "rajpurkar/squad"
DATASET_REVISION = "7b6d24c440a36b6815f21b70d25016731768db1f"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
ACTIONABLE_CLASSES = {
    RedundancyClassification.EXACT_DUPLICATE,
    RedundancyClassification.NEAR_DUPLICATE,
    RedundancyClassification.REDUNDANT_CONTEXT,
}


def select_title_groups(rows, group_count, group_size):
    grouped = OrderedDict()
    for row in rows:
        contexts = grouped.setdefault(row["title"], OrderedDict())
        contexts.setdefault(row["context"], row["id"])
    complete = [(title, contexts) for title, contexts in grouped.items() if len(contexts) >= group_size]
    if len(complete) < group_count:
        raise ValueError(f"Only {len(complete)} titles contain {group_size} unique contexts")
    groups = []
    for title, contexts in complete[:group_count]:
        items = []
        for index, (context, row_id) in enumerate(list(contexts.items())[:group_size]):
            items.append(ContextItem(
                type=ContextType.RETRIEVAL,
                content=context,
                source=f"{title}::{index}",
                metadata={
                    "row_id": row_id,
                    "title": title,
                    "context_sha256": hashlib.sha256(context.encode("utf-8")).hexdigest(),
                },
            ))
        groups.append(items)
    return groups


def load_squad_groups(group_count=8, group_size=32):
    from datasets import load_dataset

    stream = load_dataset(
        DATASET,
        "plain_text",
        split="validation",
        streaming=True,
        revision=DATASET_REVISION,
    )
    return select_title_groups(stream, group_count=group_count, group_size=group_size)


def make_controlled_group(items, exact_count=8, near_count=8):
    items = list(items)
    controlled = list(items)
    for index, item in enumerate(items[:exact_count]):
        controlled.append(ContextItem(
            type=ContextType.RETRIEVAL,
            content=item.content,
            source=f"{item.source}::exact_copy",
            metadata={
                "row_id": f"{item.metadata['row_id']}_exact",
                "source_row_id": item.metadata["row_id"],
                "mutation": "exact_duplicate",
                "context_sha256": hashlib.sha256(item.content.encode("utf-8")).hexdigest(),
            },
        ))
    intervals = (10, 5)
    for index, item in enumerate(items[:near_count]):
        interval = intervals[index % len(intervals)]
        words = item.content.split()
        content = " ".join(
            word for word_index, word in enumerate(words)
            if (word_index + 1) % interval != 0
        )
        controlled.append(ContextItem(
            type=ContextType.RETRIEVAL,
            content=content,
            source=f"{item.source}::near_copy",
            metadata={
                "row_id": f"{item.metadata['row_id']}_near_{interval}",
                "source_row_id": item.metadata["row_id"],
                "mutation": f"near_duplicate_delete_{interval}",
                "context_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            },
        ))
    return controlled


def simhash(text):
    tokens = _get_ordered_tokens(text)
    if not tokens:
        return 0
    weights = Counter(tokens)
    vector = [0] * 64
    for token, weight in weights.items():
        digest = int.from_bytes(hashlib.sha256(token.encode("utf-8")).digest()[:8], "big")
        for bit in range(64):
            vector[bit] += weight if digest & (1 << bit) else -weight
    fingerprint = 0
    for bit, value in enumerate(vector):
        if value >= 0:
            fingerprint |= 1 << bit
    return fingerprint


def simhash_candidates(items, hamming_threshold=3):
    fingerprints = [simhash(item.content) for item in items]
    return {
        (left, right)
        for left, right in combinations(range(len(items)), 2)
        if (fingerprints[left] ^ fingerprints[right]).bit_count() <= hamming_threshold
    }


def ratio(numerator, denominator):
    return round(numerator / denominator, 6) if denominator else None


def binary_score_metrics(labels, scores, threshold):
    labels = list(labels)
    scores = list(scores)
    positive = sum(labels)
    negative = len(labels) - positive
    predicted = [score >= threshold for score in scores]
    true_positive = sum(label and prediction for label, prediction in zip(labels, predicted))
    false_positive = sum(not label and prediction for label, prediction in zip(labels, predicted))
    wins = ties = 0
    for label, score in zip(labels, scores):
        if not label:
            continue
        for other_label, other_score in zip(labels, scores):
            if other_label:
                continue
            if score > other_score:
                wins += 1
            elif score == other_score:
                ties += 1
    precision = ratio(true_positive, true_positive + false_positive)
    recall = ratio(true_positive, positive)
    f1 = None
    if precision is not None and recall is not None and precision + recall > 0:
        f1 = round(2 * precision * recall / (precision + recall), 6)
    return {
        "pairs": len(labels),
        "positive_pairs": positive,
        "threshold": threshold,
        "predicted_pairs": sum(predicted),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": ratio(wins + 0.5 * ties, positive * negative),
    }


def evaluate_items(items, config=None):
    config = config or ContextOpsConfig.default()
    items = list(items)
    start = time.perf_counter()
    candidates, exact_pairs = generate_candidate_pairs(items)
    candidate_ms = (time.perf_counter() - start) * 1000
    all_pairs = set(combinations(range(len(items)), 2))
    positive_pairs = set()
    actionable_pairs = set()
    start = time.perf_counter()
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
    exhaustive_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    simhash_pairs = simhash_candidates(items)
    simhash_ms = (time.perf_counter() - start) * 1000
    missed = sorted(positive_pairs - candidates)
    missed_actionable = sorted(actionable_pairs - candidates)

    def row_pair(pair):
        return [items[pair[0]].metadata.get("row_id", str(pair[0])), items[pair[1]].metadata.get("row_id", str(pair[1]))]

    return {
        "items": len(items),
        "all_pairs": len(all_pairs),
        "candidate_pairs": len(candidates),
        "candidate_pair_rate": ratio(len(candidates), len(all_pairs)),
        "positive_pairs": len(positive_pairs),
        "candidate_true_positive_pairs": len(positive_pairs & candidates),
        "candidate_recall": ratio(len(positive_pairs & candidates), len(positive_pairs)),
        "candidate_precision": ratio(len(positive_pairs & candidates), len(candidates)),
        "actionable_reference_pairs": len(actionable_pairs),
        "actionable_candidate_true_positive_pairs": len(actionable_pairs & candidates),
        "actionable_candidate_recall": ratio(len(actionable_pairs & candidates), len(actionable_pairs)),
        "exact_hash_predicted_pairs": len(exact_pairs),
        "exact_hash_true_positive_pairs": len(actionable_pairs & exact_pairs),
        "exact_hash_recall": ratio(len(actionable_pairs & exact_pairs), len(actionable_pairs)),
        "exact_hash_precision": ratio(len(actionable_pairs & exact_pairs), len(exact_pairs)),
        "simhash_predicted_pairs": len(simhash_pairs),
        "simhash_true_positive_pairs": len(actionable_pairs & simhash_pairs),
        "simhash_recall": ratio(len(actionable_pairs & simhash_pairs), len(actionable_pairs)),
        "simhash_precision": ratio(len(actionable_pairs & simhash_pairs), len(simhash_pairs)),
        "missed_positive_pairs": [row_pair(pair) for pair in missed],
        "missed_actionable_pairs": [row_pair(pair) for pair in missed_actionable],
        "timing_ms": {
            "candidate_generation": round(candidate_ms, 3),
            "exhaustive_rs": round(exhaustive_ms, 3),
            "simhash": round(simhash_ms, 3),
        },
    }


def chunked_embedding_scores(items, model):
    import numpy as np

    max_tokens = model.max_seq_length - 2
    chunk_texts = []
    chunk_weights = []
    item_slices = []
    for item in items:
        token_ids = model.tokenizer(
            item.content,
            add_special_tokens=False,
            truncation=False,
        )["input_ids"]
        start = len(chunk_texts)
        for offset in range(0, len(token_ids), max_tokens):
            chunk = token_ids[offset:offset + max_tokens]
            chunk_texts.append(model.tokenizer.decode(chunk, skip_special_tokens=True))
            chunk_weights.append(len(chunk))
        item_slices.append((start, len(chunk_texts)))
    encoded = model.encode(
        chunk_texts,
        batch_size=16,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    encoded = np.asarray(encoded)
    output = []
    for start, end in item_slices:
        weights = np.asarray(chunk_weights[start:end], dtype=float)
        weights /= weights.sum()
        vector = (encoded[start:end] * weights[:, None]).sum(axis=0)
        output.append(vector / np.linalg.norm(vector))
    return np.asarray(output)


def evaluate_embedding_items(items, model, threshold=0.8, config=None):
    config = config or ContextOpsConfig.default()
    items = list(items)
    pairs = list(combinations(range(len(items)), 2))
    content_hashes = [_content_hash(item.content) for item in items]
    labels = []
    for left, right in pairs:
        if content_hashes[left] == content_hashes[right]:
            rs = 1.0
            classification = RedundancyClassification.EXACT_DUPLICATE
        else:
            rs, _ = _compute_rs(items[left], items[right])
            classification = _classify(items[left], items[right], rs)
        labels.append(int(classification in ACTIONABLE_CLASSES and rs >= config.rs_minimum))
    start = time.perf_counter()
    embeddings = chunked_embedding_scores(items, model)
    similarity = embeddings @ embeddings.T
    scores = [float(similarity[left, right]) for left, right in pairs]
    elapsed_ms = (time.perf_counter() - start) * 1000
    return {
        "metrics": binary_score_metrics(labels, scores, threshold=threshold),
        "timing_ms": round(elapsed_ms, 3),
        "labels": labels,
        "scores": scores,
    }


def aggregate_groups(groups):
    positive = sum(group["positive_pairs"] for group in groups)
    actionable = sum(group["actionable_reference_pairs"] for group in groups)
    candidate_hits = sum(group["candidate_true_positive_pairs"] for group in groups)
    actionable_hits = sum(group["actionable_candidate_true_positive_pairs"] for group in groups)
    exact_hits = sum(group["exact_hash_true_positive_pairs"] for group in groups)
    simhash_hits = sum(group["simhash_true_positive_pairs"] for group in groups)
    timing_totals = {
        stage: round(sum(group["timing_ms"][stage] for group in groups), 3)
        for stage in ("candidate_generation", "exhaustive_rs", "simhash")
    }
    return {
        "groups": len(groups),
        "items": sum(group["items"] for group in groups),
        "all_pairs": sum(group["all_pairs"] for group in groups),
        "candidate_pairs": sum(group["candidate_pairs"] for group in groups),
        "candidate_pair_rate": ratio(sum(group["candidate_pairs"] for group in groups), sum(group["all_pairs"] for group in groups)),
        "positive_pairs": positive,
        "candidate_recall": ratio(candidate_hits, positive),
        "actionable_reference_pairs": actionable,
        "actionable_candidate_recall": ratio(actionable_hits, actionable),
        "exact_hash_recall": ratio(exact_hits, actionable),
        "simhash_recall": ratio(simhash_hits, actionable),
        "groups_without_positive_pairs": sum(group["positive_pairs"] == 0 for group in groups),
        "timing_ms_total": timing_totals,
    }


def evaluate_groups(groups, config, label):
    evaluated = []
    for index, items in enumerate(groups):
        result = evaluate_items(items, config=config)
        result["group"] = items[0].metadata["title"]
        result["row_ids"] = [item.metadata["row_id"] for item in items]
        evaluated.append(result)
        print(f"{label} {index + 1}/{len(groups)} {result['group']}: {result['positive_pairs']} positive pairs")
    return evaluated


def run_pilot(group_count=8, group_size=32, include_embeddings=False):
    groups = load_squad_groups(group_count=group_count, group_size=group_size)
    config = ContextOpsConfig.default()
    natural = evaluate_groups(groups, config, "natural")
    controlled_groups = [make_controlled_group(items) for items in groups]
    controlled = evaluate_groups(controlled_groups, config, "controlled")
    output = {
        "metadata": {
            "dataset": DATASET,
            "dataset_revision": DATASET_REVISION,
            "dataset_split": "validation",
            "dataset_license": "cc-by-sa-4.0",
            "datasets_library_version": importlib.metadata.version("datasets"),
            "selection": "first_titles_with_sufficient_unique_contexts",
            "group_count": group_count,
            "group_size": group_size,
            "source_text_archived": False,
            "package_version": __version__,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "config": asdict(config),
            "simhash": {"bits": 64, "hamming_threshold": 3},
            "controlled_mutations": {"exact_copies_per_group": 8, "near_copies_per_group": 8, "deletion_intervals": [10, 5]},
        },
        "natural_aggregate": aggregate_groups(natural),
        "controlled_aggregate": aggregate_groups(controlled),
        "natural_groups": natural,
        "controlled_groups": controlled,
    }
    if include_embeddings:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(EMBEDDING_MODEL, revision=EMBEDDING_MODEL_REVISION)
        embedding_groups = []
        all_labels = []
        all_scores = []
        total_ms = 0.0
        for items in controlled_groups:
            evaluated = evaluate_embedding_items(items, model, config=config)
            all_labels.extend(evaluated.pop("labels"))
            all_scores.extend(evaluated.pop("scores"))
            total_ms += evaluated["timing_ms"]
            evaluated["group"] = items[0].metadata["title"]
            embedding_groups.append(evaluated)
            print(f"embedding {len(embedding_groups)}/{len(controlled_groups)} {evaluated['group']}")
        output["metadata"]["embedding_model"] = {
            "name": EMBEDDING_MODEL,
            "revision": EMBEDDING_MODEL_REVISION,
            "library_version": importlib.metadata.version("sentence-transformers"),
            "chunk_tokens": model.max_seq_length,
            "aggregation": "token_weighted_mean",
            "threshold": 0.8,
        }
        output["embedding_evaluation"] = {
            "aggregate": binary_score_metrics(all_labels, all_scores, threshold=0.8),
            "timing_ms_total": round(total_ms, 3),
            "groups": embedding_groups,
        }
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--output")
    parser.add_argument("--embeddings", action="store_true")
    args = parser.parse_args()
    result = run_pilot(group_count=args.groups, group_size=args.group_size, include_embeddings=args.embeddings)
    default_name = "paper1_real_text_redundancy_pilot_with_embeddings.json" if args.embeddings else "paper1_real_text_redundancy_pilot.json"
    output = Path(args.output) if args.output else Path(ROOT) / "exp_results" / default_name
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "natural": result["natural_aggregate"],
        "controlled": result["controlled_aggregate"],
    }, indent=2, sort_keys=True))
    if "embedding_evaluation" in result:
        print(json.dumps(result["embedding_evaluation"]["aggregate"], indent=2, sort_keys=True))
    print(f"Archived: {output}")


if __name__ == "__main__":
    main()
