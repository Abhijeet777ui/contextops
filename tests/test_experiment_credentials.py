import importlib.util
from pathlib import Path

import pytest


EXPERIMENT_MODULES = [
    "exp3_downstream_performance",
    "exp17_sdos",
    "exp18_truncation",
    "exp19_padding",
    "exp20_injection",
]


@pytest.mark.parametrize("module_name", EXPERIMENT_MODULES)
def test_experiment_api_keys_require_environment_configuration(monkeypatch, module_name):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    path = Path(__file__).parents[1] / "experiments" / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.GROQ_API_KEY is None
