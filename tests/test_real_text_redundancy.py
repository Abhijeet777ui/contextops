import importlib
from pathlib import Path

from contextops.core.config import ContextOpsConfig
from contextops.core.models import ContextItem, ContextType


MODULE_PATH = Path(__file__).parents[1] / "experiments" / "paper1_real_text_redundancy.py"


def load_module():
    assert MODULE_PATH.exists()
    return importlib.import_module("experiments.paper1_real_text_redundancy")


def make_item(content, source):
    return ContextItem(
        type=ContextType.RETRIEVAL,
        content=content,
        source=source,
        metadata={"row_id": source},
    )


def test_title_selection_deduplicates_repeated_question_contexts():
    module = load_module()
    rows = [
        {"id": "a1", "title": "A", "context": "first passage"},
        {"id": "a2", "title": "A", "context": "first passage"},
        {"id": "a3", "title": "A", "context": "second passage"},
        {"id": "b1", "title": "B", "context": "third passage"},
    ]

    groups = module.select_title_groups(rows, group_count=1, group_size=2)

    assert len(groups) == 1
    assert [item.metadata["row_id"] for item in groups[0]] == ["a1", "a3"]


def test_candidate_metrics_cover_exact_pairs_and_exact_hash_baseline():
    module = load_module()
    duplicate = "Identical real-text passage used for candidate verification."
    items = [
        make_item(duplicate, "row_a"),
        make_item(duplicate, "row_b"),
        make_item("A distinct passage about an unrelated scientific observation.", "row_c"),
    ]

    result = module.evaluate_items(items, ContextOpsConfig.default())

    assert result["positive_pairs"] == 1
    assert result["candidate_recall"] == 1.0
    assert result["actionable_reference_pairs"] == 1
    assert result["actionable_candidate_recall"] == 1.0
    assert result["exact_hash_recall"] == 1.0
    assert result["missed_positive_pairs"] == []


def test_candidate_recall_is_not_reported_without_positive_pairs():
    module = load_module()
    items = [
        make_item("Quantum observations concern subatomic behaviour.", "row_a"),
        make_item("Culinary recipes require entirely different ingredients.", "row_b"),
    ]

    result = module.evaluate_items(items, ContextOpsConfig.default())

    assert result["positive_pairs"] == 0
    assert result["candidate_recall"] is None
    assert result["actionable_candidate_recall"] is None
    assert result["exact_hash_recall"] is None
    assert result["simhash_recall"] is None

    aggregate = module.aggregate_groups([result])
    assert aggregate["candidate_recall"] is None
    assert aggregate["actionable_candidate_recall"] is None
    assert aggregate["exact_hash_recall"] is None
    assert aggregate["simhash_recall"] is None
    assert aggregate["timing_ms_total"] == result["timing_ms"]


def test_controlled_arm_adds_labelled_exact_and_near_duplicates():
    module = load_module()
    originals = [
        make_item("A real passage contains enough words for deterministic near duplicate construction.", "row_a"),
        make_item("Another real passage discusses a separate topic with sufficient lexical detail.", "row_b"),
    ]

    controlled = module.make_controlled_group(originals, exact_count=1, near_count=2)

    assert len(controlled) == 5
    assert controlled[2].content == originals[0].content
    assert controlled[2].metadata["mutation"] == "exact_duplicate"
    assert controlled[3].metadata["mutation"] == "near_duplicate_delete_10"
    assert controlled[4].metadata["mutation"] == "near_duplicate_delete_5"
    assert len(controlled[3].content.split()) < len(originals[0].content.split())
    assert len(controlled[4].content.split()) < len(originals[1].content.split())


def test_embedding_metrics_handle_auc_and_zero_recall_denominators():
    module = load_module()

    result = module.binary_score_metrics([1, 1, 0, 0], [0.99, 0.70, 0.80, 0.10], threshold=0.8)
    empty = module.binary_score_metrics([0, 0], [0.2, 0.1], threshold=0.8)

    assert result["auc"] == 0.75
    assert result["recall"] == 0.5
    assert result["precision"] == 0.5
    assert empty["auc"] is None
    assert empty["recall"] is None


