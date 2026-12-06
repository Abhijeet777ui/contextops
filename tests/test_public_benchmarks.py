import importlib
import json
from pathlib import Path

import pytest

from contextops.core.models import ContextItem, ContextType


ROOT = Path(__file__).parents[1]
PAIR_MODULE_PATH = ROOT / "experiments" / "paper1_public_pairs.py"
RETRIEVAL_MODULE_PATH = ROOT / "experiments" / "paper1_public_retrieval.py"
DATASKETCH_MODULE_PATH = ROOT / "experiments" / "paper1_datasketch_baseline.py"


def load_pair_module():
    assert PAIR_MODULE_PATH.exists()
    return importlib.import_module("experiments.paper1_public_pairs")


def load_retrieval_module():
    assert RETRIEVAL_MODULE_PATH.exists()
    return importlib.import_module("experiments.paper1_public_retrieval")


def load_datasketch_module():
    pytest.importorskip("datasketch")
    assert DATASKETCH_MODULE_PATH.exists()
    return importlib.import_module("experiments.paper1_datasketch_baseline")


def test_stratified_reservoir_is_deterministic_and_balanced():
    module = load_pair_module()
    rows = [{"id": str(index), "label": index % 2} for index in range(20)]

    first = module.stratified_reservoir(rows, per_class=3, seed=17)
    second = module.stratified_reservoir(rows, per_class=3, seed=17)

    assert first == second
    assert sum(row["label"] for row in first) == 3
    assert len(first) == 6
    assert [row["id"] for row in first] != [str(index) for index in range(6)]


def test_pair_evaluation_emits_metrics_without_source_text():
    module = load_pair_module()
    duplicate = "A public pair used to verify exact duplicate behaviour."
    rows = [
        {"id": "positive", "text1": duplicate, "text2": duplicate, "label": 1},
        {"id": "negative", "text1": "Quantum particles behave probabilistically.", "text2": "Recipes require culinary ingredients.", "label": 0},
    ]

    result = module.evaluate_pairs(rows)

    assert result["methods"]["rs"]["recall"] == 1.0
    assert result["methods"]["exact_hash"]["recall"] == 1.0
    assert result["methods"]["lsh"]["recall"] == 1.0
    assert result["pairs"][0]["id"] == "positive"
    assert "text1" not in json.dumps(result)


def test_bm25_is_deterministic_and_prefers_matching_document():
    module = load_retrieval_module()
    corpus = [
        {"_id": "d2", "title": "", "text": "beta gamma delta"},
        {"_id": "d1", "title": "", "text": "alpha beta"},
    ]
    queries = [{"_id": "q1", "text": "alpha"}]

    first = module.bm25_topk(corpus, queries, k=2)
    second = module.bm25_topk(corpus, list(reversed(queries),), k=2)

    assert first == second
    assert first["q1"][0][0] == "d1"


def test_ms_marco_mapping_preserves_rank_without_reusing_relevance_as_redundancy():
    module = load_retrieval_module()
    row = {
        "query_id": 42,
        "passages": {
            "passage_text": ["first passage", "second passage"],
            "url": ["https://example.invalid/a", "https://example.invalid/b"],
            "is_selected": [1, 0],
        },
    }

    items = module.ms_marco_items(row)

    assert [item.metadata["rank"] for item in items] == [0, 1]
    assert [item.metadata["row_id"] for item in items] == ["42:0", "42:1"]
    assert all("is_selected" not in item.metadata for item in items)


def test_datasketch_candidates_are_deterministic_with_exact_and_adjacent_fallbacks():
    module = load_datasketch_module()
    duplicate = "Identical retention guidance requires every record to remain archived for seven years."
    items = [
        ContextItem(type=ContextType.RETRIEVAL, content=duplicate, source="a.txt"),
        ContextItem(type=ContextType.RETRIEVAL, content=duplicate, source="b.txt"),
        ContextItem(
            type=ContextType.RETRIEVAL,
            content="Independent astronomy guidance describes orbital observations around distant planetary bodies.",
            source="c.txt",
        ),
    ]

    first = module.datasketch_candidate_pairs(items)
    second = module.datasketch_candidate_pairs(items)

    assert first == second
    assert {(0, 1), (1, 2)} <= first


def test_datasketch_evaluation_uses_production_rs_reference():
    module = load_datasketch_module()
    duplicate = "Identical retention guidance requires every record to remain archived for seven years."
    items = [
        ContextItem(type=ContextType.RETRIEVAL, content=duplicate, source="a.txt", token_count=20),
        ContextItem(type=ContextType.RETRIEVAL, content=duplicate, source="b.txt", token_count=20),
    ]

    result = module.evaluate_candidate_methods(items)

    assert result["production"]["candidate_recall"] == 1.0
    assert result["datasketch"]["candidate_recall"] == 1.0
    assert result["datasketch"]["actionable_candidate_recall"] == 1.0
    assert result["datasketch"]["candidate_precision"] == 1.0


def test_datasketch_benchmark_reports_repeated_runtime_and_python_memory():
    module = load_datasketch_module()
    duplicate = "Identical retention guidance requires every record to remain archived for seven years."
    groups = [("duplicate_pair", [
        ContextItem(type=ContextType.RETRIEVAL, content=duplicate, source="a.txt"),
        ContextItem(type=ContextType.RETRIEVAL, content=duplicate, source="b.txt"),
    ])]

    result = module.benchmark_candidate_methods(groups, trials=2)

    for method in ("production", "datasketch"):
        assert result[method]["trials"] == 2
        assert result[method]["timing_ms"]["median"] >= 0
        assert result[method]["timing_ms"]["stdev"] >= 0
        assert result[method]["python_peak_bytes"] >= 0
