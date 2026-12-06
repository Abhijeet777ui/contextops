import dataclasses
import hashlib
import importlib
import json
from pathlib import Path

from contextops.analyzers.tokens import count_tokens


MODULE_PATH = Path(__file__).parents[1] / "scripts" / "generators" / "contextbench_v2.py"
RUNNER_PATH = Path(__file__).parents[1] / "scripts" / "generate_contextbench_v2.py"


def load_generator():
    assert MODULE_PATH.exists()
    module = importlib.import_module("scripts.generators.contextbench_v2")
    return module.ContextBenchV2Generator


def generate_samples():
    generator = load_generator()(seed=20261129)
    return [dataclasses.asdict(sample) for sample in generator.generate()]


def test_generation_is_deterministic_and_ids_are_unique():
    first = generate_samples()
    second = generate_samples()

    assert first == second
    assert len(first) == 210
    assert len({sample["id"] for sample in first}) == 210


def test_families_never_cross_development_and_test_splits():
    samples = generate_samples()
    family_splits = {}
    for sample in samples:
        parameters = sample["mutation"]["parameters"]
        family_splits.setdefault(parameters["family_id"], set()).add(parameters["split"])

    assert all(len(splits) == 1 for splits in family_splits.values())
    assert {next(iter(splits)) for splits in family_splits.values()} == {"dev", "test"}


def test_every_treatment_has_a_matched_control():
    samples = generate_samples()
    pairs = {}
    for sample in samples:
        parameters = sample["mutation"]["parameters"]
        pairs.setdefault(parameters["pair_id"], {})[parameters["role"]] = sample

    assert len(pairs) == 105
    for pair in pairs.values():
        assert set(pair) == {"treatment", "control"}
        treatment = pair["treatment"]
        control = pair["control"]
        assert treatment["context"]["system_prompt"] == control["context"]["system_prompt"]
        assert treatment["context"]["messages"] == control["context"]["messages"]
        assert len(treatment["context"]["retrieval_chunks"]) == len(control["context"]["retrieval_chunks"])
        assert control["ground_truth"]["architecture_failure"] is False


def test_evaluation_targets_distinguish_structural_and_semantic_redundancy():
    samples = generate_samples()
    treatments = {
        sample["subcategory"]: sample
        for sample in samples
        if sample["mutation"]["parameters"]["role"] == "treatment"
    }

    exact = treatments["exact_duplicate"]["ground_truth"]["expected_properties"]
    semantic = treatments["semantic_paraphrase"]["ground_truth"]["expected_properties"]
    boilerplate = treatments["boilerplate_accumulation"]["ground_truth"]["expected_properties"]

    assert exact["contains_redundancy"] is True
    assert exact["structural_detection_expected"] is True
    assert exact["evaluation_target"] == "redundancy"
    assert semantic["contains_redundancy"] is True
    assert semantic["structural_detection_expected"] is False
    assert semantic["evaluation_target"] == "semantic_scope"
    assert boilerplate["contains_redundancy"] is False
    assert boilerplate["contains_density_bloat"] is True
    assert boilerplate["evaluation_target"] == "density"


def test_expected_overlap_has_explicit_same_document_provenance():
    samples = generate_samples()
    expected = next(
        sample for sample in samples
        if sample["subcategory"] == "expected_overlap"
        and sample["mutation"]["parameters"]["role"] == "treatment"
    )
    chunks = expected["context"]["retrieval_chunks"]

    assert len({chunk["source"] for chunk in chunks}) == 1
    assert [chunk["chunk_index"] for chunk in chunks] == list(range(len(chunks)))
    assert expected["ground_truth"]["architecture_failure"] is False
    assert expected["ground_truth"]["expected_properties"]["evaluation_target"] == "expected_overlap"


def test_paired_samples_record_their_own_token_estimates():
    samples = generate_samples()
    for sample in samples:
        context = sample["context"]
        text = " ".join([
            context["system_prompt"],
            *(message["content"] for message in context["messages"]),
            *(chunk["content"] for chunk in context["retrieval_chunks"]),
        ])
        assert sample["metadata"]["token_count"] == len(text) // 4


def test_runner_writes_split_datasets_and_hash_manifest(tmp_path):
    assert RUNNER_PATH.exists()
    runner = importlib.import_module("scripts.generate_contextbench_v2")

    manifest = runner.generate_benchmark(tmp_path)

    assert manifest["benchmark"] == "contextbench_v2"
    assert manifest["splits"]["dev"]["samples"] == 90
    assert manifest["splits"]["test"]["samples"] == 120
    assert manifest["test_status"] == "held_out_from_threshold_tuning"
    for split in ("dev", "test"):
        path = tmp_path / f"contextbench_v2_{split}.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == manifest["splits"][split]["samples"]
        assert all(row["mutation"]["parameters"]["split"] == split for row in rows)
        assert manifest["splits"][split]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_independent_sources_do_not_claim_shared_chunk_positions():
    samples = generate_samples()
    near = next(
        sample for sample in samples
        if sample["subcategory"] == "lexical_near_duplicate"
        and sample["mutation"]["parameters"]["role"] == "treatment"
    )
    chunks = near["context"]["retrieval_chunks"]

    assert len({chunk["source"] for chunk in chunks}) == len(chunks)
    assert all("chunk_index" not in chunk for chunk in chunks)


def test_non_adjacent_expected_overlap_windows_do_not_share_four_grams():
    samples = generate_samples()
    expected = next(
        sample for sample in samples
        if sample["subcategory"] == "expected_overlap"
        and sample["mutation"]["parameters"]["role"] == "treatment"
    )
    chunks = expected["context"]["retrieval_chunks"]
    grams = []
    for chunk in chunks:
        words = chunk["content"].split()
        grams.append({tuple(words[index:index + 4]) for index in range(len(words) - 3)})

    for left in range(len(grams)):
        for right in range(left + 2, len(grams)):
            assert grams[left].isdisjoint(grams[right])


def test_matched_pairs_have_identical_actual_token_counts():
    samples = generate_samples()
    pairs = {}
    for sample in samples:
        parameters = sample["mutation"]["parameters"]
        pairs.setdefault(parameters["pair_id"], {})[parameters["role"]] = sample

    for pair_id, pair in pairs.items():
        counts = {}
        chunk_counts = {}
        for role, sample in pair.items():
            chunk_counts[role] = [
                count_tokens(chunk["content"])
                for chunk in sample["context"]["retrieval_chunks"]
            ]
            counts[role] = sum(chunk_counts[role])
        assert counts["treatment"] == counts["control"], (pair_id, chunk_counts)


def test_boilerplate_controls_do_not_share_cross_chunk_eight_grams():
    samples = generate_samples()
    controls = [
        sample for sample in samples
        if sample["subcategory"] == "boilerplate_accumulation_control"
    ]
    for sample in controls:
        gram_sets = []
        for chunk in sample["context"]["retrieval_chunks"]:
            words = chunk["content"].lower().split()
            gram_sets.append({tuple(words[index:index + 8]) for index in range(len(words) - 7)})
        for left in range(len(gram_sets)):
            for right in range(left + 1, len(gram_sets)):
                assert gram_sets[left].isdisjoint(gram_sets[right]), sample["id"]


def test_legal_controls_do_not_mix_bilateral_indemnification_variants():
    samples = generate_samples()
    legal_controls = [
        sample for sample in samples
        if sample["domain"] == "legal"
        and sample["mutation"]["parameters"]["role"] == "control"
    ]
    for sample in legal_controls:
        text = " ".join(
            chunk["content"] for chunk in sample["context"]["retrieval_chunks"]
        )
        assert not (
            "Indemnification by Service Provider" in text
            and "Indemnification by Customer" in text
        ), sample["id"]
