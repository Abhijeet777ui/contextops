import argparse
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from contextops.analyzers.redundancy import (
    _classify,
    _compute_rs,
    _content_hash,
    _minhash_signature,
    _minhash_similarity,
)
from contextops.core.models import ContextItem, ContextType, RedundancyClassification
from experiments.paper1_real_text_redundancy import (
    EMBEDDING_MODEL,
    EMBEDDING_MODEL_REVISION,
    binary_score_metrics,
    chunked_embedding_scores,
    simhash,
)

DATASETS = {
    "paws": {
        "name": "google-research-datasets/paws",
        "config": "labeled_final",
        "split": "validation",
        "revision": "161ece9501cf0a11f3e48bd356eaa82de46d6a09",
        "fields": ("sentence1", "sentence2"),
        "license": "custom_permissive_acknowledge_google",
        "label_semantics": "paraphrase",
    },
    "qqp": {
        "name": "nyu-mll/glue",
        "config": "qqp",
        "split": "validation",
        "revision": "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c",
        "fields": ("question1", "question2"),
        "license": "other_original_terms_unverified",
        "label_semantics": "duplicate_question",
    },
}
ACTIONABLE_CLASSES = {
    RedundancyClassification.EXACT_DUPLICATE,
    RedundancyClassification.NEAR_DUPLICATE,
    RedundancyClassification.REDUNDANT_CONTEXT,
}


def stratified_reservoir(rows, per_class, seed):
    rng = random.Random(seed)
    reservoirs = defaultdict(list)
    counts = defaultdict(int)
    for row in rows:
        label = int(row["label"])
        counts[label] += 1
        reservoir = reservoirs[label]
        if len(reservoir) < per_class:
            reservoir.append(row)
        else:
            selected = rng.randrange(counts[label])
            if selected < per_class:
                reservoir[selected] = row
    selected_ids = {row["id"] for rows in reservoirs.values() for row in rows}
    return [row for row in rows if row["id"] in selected_ids]


def lsh_collision(signature_a, signature_b):
    if not signature_a or not signature_b:
        return False
    return any(
        signature_a[index:index + 3] == signature_b[index:index + 3]
        for index in range(0, 90, 3)
    )


def prediction_metrics(labels, scores, predictions):
    positive = sum(labels)
    predicted_positive = sum(predictions)
    true_positive = sum(int(label and prediction) for label, prediction in zip(labels, predictions))
    precision = round(true_positive / predicted_positive, 6) if predicted_positive else None
    recall = round(true_positive / positive, 6) if positive else None
    f1 = None
    if precision is not None and recall is not None and precision + recall:
        f1 = round(2 * precision * recall / (precision + recall), 6)
    auc = binary_score_metrics(labels, scores, threshold=0.5)["auc"]
    return {
        "positive_pairs": positive,
        "predicted_pairs": predicted_positive,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
    }


def evaluate_pairs(rows, model=None):
    records = []
    for row in rows:
        item_a = ContextItem(type=ContextType.RETRIEVAL, content=row["text1"], source=f"{row['id']}_a")
        item_b = ContextItem(type=ContextType.RETRIEVAL, content=row["text2"], source=f"{row['id']}_b")
        rs, _ = _compute_rs(item_a, item_b)
        signature_a = _minhash_signature(item_a.content)
        signature_b = _minhash_signature(item_b.content)
        exact = _content_hash(item_a.content) == _content_hash(item_b.content)
        classification = RedundancyClassification.EXACT_DUPLICATE if exact else _classify(item_a, item_b, rs)
        contextops_prediction = exact or (rs >= 0.35 and classification in ACTIONABLE_CLASSES)
        simhash_distance = (simhash(item_a.content) ^ simhash(item_b.content)).bit_count()
        records.append({
            "id": str(row["id"]),
            "label": int(row["label"]),
            "rs": rs,
            "contextops_prediction": contextops_prediction,
            "exact_hash": exact,
            "minhash": _minhash_similarity(signature_a, signature_b),
            "lsh_collision": lsh_collision(signature_a, signature_b),
            "simhash_similarity": 1 - simhash_distance / 64,
        })
    if model is not None:
        texts = list(dict.fromkeys(record for row in rows for record in (row["text1"], row["text2"])))
        text_items = [ContextItem(type=ContextType.RETRIEVAL, content=text) for text in texts]
        embeddings = chunked_embedding_scores(text_items, model)
        index = {text: position for position, text in enumerate(texts)}
        for row, record in zip(rows, records):
            left = embeddings[index[row["text1"]]]
            right = embeddings[index[row["text2"]]]
            record["embedding_cosine"] = float(left @ right)
    labels = [record["label"] for record in records]
    methods = {
        "rs": binary_score_metrics(labels, [record["rs"] for record in records], threshold=0.35),
        "contextops": prediction_metrics(labels, [record["rs"] for record in records], [record["contextops_prediction"] for record in records]),
        "exact_hash": binary_score_metrics(labels, [record["exact_hash"] for record in records], threshold=0.5),
        "minhash": binary_score_metrics(labels, [record["minhash"] for record in records], threshold=0.5),
        "lsh": binary_score_metrics(labels, [record["lsh_collision"] for record in records], threshold=0.5),
        "simhash": binary_score_metrics(labels, [record["simhash_similarity"] for record in records], threshold=61 / 64),
    }
    if model is not None:
        methods["chunked_minilm"] = binary_score_metrics(labels, [record["embedding_cosine"] for record in records], threshold=0.8)
    return {"methods": methods, "pairs": records}


def load_pair_dataset(key, per_class, seed):
    from datasets import load_dataset

    descriptor = DATASETS[key]
    stream = load_dataset(
        descriptor["name"],
        descriptor["config"],
        split=descriptor["split"],
        streaming=True,
        revision=descriptor["revision"],
    )
    field_a, field_b = descriptor["fields"]
    rows = []
    for index, row in enumerate(stream):
        identifier = row.get("id", row.get("idx", index))
        rows.append({
            "id": str(identifier),
            "text1": row[field_a],
            "text2": row[field_b],
            "label": int(row["label"]),
        })
    return stratified_reservoir(rows, per_class=per_class, seed=seed)


def run_pair_pilot(per_class=100, seed=20261129, include_embeddings=False):
    model = None
    if include_embeddings:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(EMBEDDING_MODEL, revision=EMBEDDING_MODEL_REVISION)
    output = {
        "metadata": {
            "evaluation": "development_only",
            "per_class": per_class,
            "sampling_seed": seed,
            "labels": "semantic_not_structural_ground_truth",
            "source_text_archived": False,
            "embedding_model": EMBEDDING_MODEL if model else None,
            "embedding_revision": EMBEDDING_MODEL_REVISION if model else None,
        },
        "datasets": {},
    }
    for key in DATASETS:
        rows = load_pair_dataset(key, per_class=per_class, seed=seed)
        output["datasets"][key] = {
            "metadata": {**DATASETS[key], "selected_rows": len(rows)},
            **evaluate_pairs(rows, model=model),
        }
        print(f"{key}: {len(rows)} pairs evaluated")
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--embeddings", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    result = run_pair_pilot(per_class=args.per_class, seed=args.seed, include_embeddings=args.embeddings)
    output = Path(args.output) if args.output else Path(ROOT) / "exp_results" / "paper1_public_pairs_dev.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for name, dataset in result["datasets"].items():
        print(name, json.dumps(dataset["methods"], sort_keys=True))
    print(f"Archived: {output}")


if __name__ == "__main__":
    main()
