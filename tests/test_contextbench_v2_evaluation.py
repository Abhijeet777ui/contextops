import dataclasses
import importlib
from pathlib import Path

import pytest

from scripts.generators.contextbench_v2 import ContextBenchV2Generator


MODULE_PATH = Path(__file__).parents[1] / "experiments" / "paper1_contextbench_v2_evaluation.py"


def load_module():
    assert MODULE_PATH.exists()
    return importlib.import_module("experiments.paper1_contextbench_v2_evaluation")


def test_test_split_requires_explicit_unlock():
    module = load_module()

    with pytest.raises(PermissionError):
        module.load_split("test")


def test_pair_evaluation_reports_targeted_redundancy_and_token_delta():
    module = load_module()
    samples = [dataclasses.asdict(sample) for sample in ContextBenchV2Generator().generate()]
    pair = [
        sample for sample in samples
        if sample["mutation"]["parameters"]["pair_id"] == "cbv2_dev_legal_easy_exact_duplicate"
    ]

    result = module.evaluate_samples(pair)

    assert result["summary"]["exact_duplicate"]["redundancy_positive"] == 1
    assert result["summary"]["exact_duplicate_control"]["redundancy_positive"] == 0
    assert result["pairs"][0]["token_delta"] == 0
    assert result["pairs"][0]["treatment_redundancy_positive"] is True
    assert result["pairs"][0]["control_redundancy_positive"] is False
