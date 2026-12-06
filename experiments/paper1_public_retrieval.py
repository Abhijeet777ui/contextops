import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from itertools import combinations, islice
from pathlib import Path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from contextops.analyzers.redundancy import _compute_rs, generate_candidate_pairs
from contextops.core.models import ContextItem, ContextType
from experiments.paper1_real_text_redundancy import aggregate_groups, evaluate_items

MS_MARCO_REVISION = "a47ee7aae8d7d466ba15f9f0bfac3b3681087b3a"
BEIR_DATASETS = {
    "scifact": {
        "name": "mteb/scifact",
        "revision": "cf10ab6856b15b0e670ef8ae5dae4e266c12d035",
        "qrels_split": "train",
        "license": "claims_cc_by_4_0_abstracts_odc_by_1_0",
    },
    "nfcorpus": {
        "name": "mteb/nfcorpus",
        "revision": "52ac3f19d3449632d9f00aab0ad34a110fc03816",
        "qrels_split": "train",
        "license": "academic_use_upstream_terms_apply",
    },
}


def bm25_tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25_topk(corpus, queries, k=10, k1=1.5, b=0.75):
    documents = sorted(corpus, key=lambda row: str(row["_id"]))
    document_tokens = [bm25_tokens(f"{row.get('title', '')} {row.get('text', '')}") for row in documents]
    lengths = [len(tokens) for tokens in document_tokens]
    average_length = sum(lengths) / len(lengths) if lengths else 0.0
    document_frequency = Counter()
    term_frequencies = []
    inverted = defaultdict(list)
    for index, tokens in enumerate(document_tokens):
        frequencies = Counter(tokens)
        term_frequencies.append(frequencies)
        for term in frequencies:
            document_frequency[term] += 1
            inverted[term].append(index)
    run = {}
    for query in sorted(queries, key=lambda row: str(row["_id"])):
        scores = defaultdict(float)
        for term in set(bm25_tokens(query["text"])):
            if term not in inverted:
                continue
            frequency = document_frequency[term]
            idf = math.log(1 + (len(documents) - frequency + 0.5) / (frequency + 0.5))
            for index in inverted[term]:
                tf = term_frequencies[index][term]
                denominator = tf + k1 * (1 - b + b * lengths[index] / average_length)
                scores[index] += idf * tf * (k1 + 1) / denominator
        ranked = sorted(scores, key=lambda index: (-scores[index], str(documents[index]["_id"])))[:k]
        run[str(query["_id"])] = [(str(documents[index]["_id"]), scores[index]) for index in ranked]
    return run


def ms_marco_items(row):
    passages = row["passages"]
    items = []
    for rank, (content, url) in enumerate(zip(passages["passage_text"], passages["url"])):
        items.append(ContextItem(
            type=ContextType.RETRIEVAL,
            content=content,
            source=url,
            metadata={"row_id": f"{row['query_id']}:{rank}", "rank": rank},
        ))
    return items


def load_ms_marco_groups(limit):
    from datasets import load_dataset

    stream = load_dataset(
        "microsoft/ms_marco",
        "v1.1",
        split="validation",
        streaming=True,
        revision=MS_MARCO_REVISION,
    )
    groups = []
    for row in islice(stream, limit):
        groups.append((f"query_{row['query_id']}", ms_marco_items(row)))
    return groups


def load_beir_groups(key, query_limit):
    from datasets import load_dataset

    descriptor = BEIR_DATASETS[key]
    corpus = list(load_dataset(
        descriptor["name"], "corpus", split="corpus", streaming=True, revision=descriptor["revision"]
    ))
    queries = list(load_dataset(
        descriptor["name"], "queries", split="queries", streaming=True, revision=descriptor["revision"]
    ))
    qrels = load_dataset(
        descriptor["name"], "default", split=descriptor["qrels_split"], streaming=True,
        revision=descriptor["revision"]
    )
    development_ids = {str(row["query-id"]) for row in qrels}
    development_queries = sorted(
        (query for query in queries if str(query["_id"]) in development_ids),
        key=lambda row: str(row["_id"]),
    )[:query_limit]
    start = time.perf_counter()
    run = bm25_topk(corpus, development_queries, k=10)
    retrieval_ms = (time.perf_counter() - start) * 1000
    documents = {str(row["_id"]): row for row in corpus}
    groups = []
    for query_id, ranked in run.items():
        items = []
        for rank, (document_id, score) in enumerate(ranked):
            document = documents[document_id]
            content = f"{document.get('title', '')}\n{document.get('text', '')}".strip()
            items.append(ContextItem(
                type=ContextType.RETRIEVAL,
                content=content,
                source=document_id,
                metadata={
                    "row_id": f"{query_id}:{rank}",
                    "rank": rank,
                    "document_id": document_id,
                    "retrieval_score": score,
                },
            ))
        groups.append((f"query_{query_id}", items))
    return groups, retrieval_ms


def evaluate_retrieval_groups(groups):
    evaluated = []
    for group_id, items in groups:
        result = evaluate_items(items)
        result["group"] = group_id
        result["row_ids"] = [item.metadata["row_id"] for item in items]
        evaluated.append(result)
    return evaluated


def add_annotation_rows(store, dataset, group_id, items, per_band, seed):
    rng = random.Random(seed)
    candidates, _ = generate_candidate_pairs(items)
    for left, right in combinations(range(len(items)), 2):
        rs, _ = _compute_rs(items[left], items[right])
        if rs < 0.1:
            band = "lt_0.10"
        elif rs < 0.2:
            band = "0.10_0.20"
        elif rs < 0.35:
            band = "0.20_0.35"
        else:
            band = "ge_0.35"
        row = {
            "dataset": dataset,
            "group_id": group_id,
            "pair_id": f"{dataset}:{items[left].metadata['row_id']}:{items[right].metadata['row_id']}",
            "text1": items[left].content,
            "text2": items[right].content,
            "rs": rs,
            "candidate": (left, right) in candidates,
            "label": "",
            "notes": "",
        }
        reservoir = store[band]
        if len(reservoir) < per_band:
            reservoir.append(row)
        else:
            selected = rng.randrange(store["_counts"][band])
            if selected < per_band:
                reservoir[selected] = row
        store["_counts"][band] += 1


def write_annotation_sample(group_sets, output_path, per_band=10, seed=20261129):
    store = defaultdict(list)
    store["_counts"] = defaultdict(int)
    for dataset, groups in group_sets:
        for group_id, items in groups:
            add_annotation_rows(store, dataset, group_id, items, per_band, seed)
    rows = []
    for band in ("lt_0.10", "0.10_0.20", "0.20_0.35", "ge_0.35"):
        rows.extend(store[band])
    Path(output_path).write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return len(rows)


def run_retrieval_pilot(ms_marco_limit=64, beir_query_limit=32, annotation_output=None):
    ms_groups = load_ms_marco_groups(ms_marco_limit)
    output = {
        "metadata": {
            "evaluation": "development_only",
            "source_text_archived": False,
            "bm25": {"k": 10, "k1": 1.5, "b": 0.75, "tie_break": "document_id"},
            "annotation_text_released": False,
        },
        "ms_marco": {
            "metadata": {
                "revision": MS_MARCO_REVISION,
                "terms": "noncommercial_research_only",
                "selection": f"first_{ms_marco_limit}_validation_queries",
                "relevance_labels_used": False,
            },
            "aggregate": aggregate_groups(evaluate_retrieval_groups(ms_groups)),
        },
        "beir": {},
    }
    annotation_sets = [("ms_marco", ms_groups)]
    for key in BEIR_DATASETS:
        groups, retrieval_ms = load_beir_groups(key, beir_query_limit)
        evaluated = evaluate_retrieval_groups(groups)
        output["beir"][key] = {
            "metadata": {
                **BEIR_DATASETS[key],
                "queries": len(groups),
                "query_pool": "train_qrels_only",
                "retrieval": "new_deterministic_bm25_not_official_beir_baseline",
                "retrieval_ms": round(retrieval_ms, 3),
            },
            "aggregate": aggregate_groups(evaluated),
            "groups": evaluated,
        }
        annotation_sets.append((key, groups))
        print(f"{key}: {len(groups)} BM25 retrieval sets evaluated")
    if annotation_output:
        count = write_annotation_sample(annotation_sets, annotation_output)
        print(f"Private annotation sample: {count} pairs")
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ms-marco-limit", type=int, default=64)
    parser.add_argument("--beir-query-limit", type=int, default=32)
    parser.add_argument("--annotation-output")
    parser.add_argument("--output")
    args = parser.parse_args()
    result = run_retrieval_pilot(
        ms_marco_limit=args.ms_marco_limit,
        beir_query_limit=args.beir_query_limit,
        annotation_output=args.annotation_output,
    )
    output = Path(args.output) if args.output else Path(ROOT) / "exp_results" / "paper1_public_retrieval_dev.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "ms_marco": result["ms_marco"]["aggregate"],
        "beir": {key: value["aggregate"] for key, value in result["beir"].items()},
    }, indent=2, sort_keys=True))
    print(f"Archived: {output}")


if __name__ == "__main__":
    main()
