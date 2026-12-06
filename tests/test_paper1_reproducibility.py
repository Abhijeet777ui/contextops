import hashlib
import importlib.util
from pathlib import Path

from contextops.core.config import ContextOpsConfig


MODULE_PATH = Path(__file__).parents[1] / "experiments" / "rerun_pinned_benchmarks.py"
SPEC = importlib.util.spec_from_file_location("rerun_pinned_benchmarks", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

MANIFEST_MODULE_PATH = Path(__file__).parents[1] / "scripts" / "create_paper1_manifest.py"
MANIFEST_SPEC = importlib.util.spec_from_file_location("create_paper1_manifest", MANIFEST_MODULE_PATH)
MANIFEST_MODULE = importlib.util.module_from_spec(MANIFEST_SPEC)
MANIFEST_SPEC.loader.exec_module(MANIFEST_MODULE)


def test_independent_analysis_compares_fresh_normalization():
    assert hasattr(MODULE, "analyze_independently")
    raw = {
        "chunks": [
            {"content": "Repeated evidence used for deterministic archival.", "source": "doc_a"},
            {"content": "Repeated evidence used for deterministic archival.", "source": "doc_b"},
        ],
    }

    first, second = MODULE.analyze_independently(raw, ContextOpsConfig.default())

    assert first["findings"]["redundancy"]
    assert first == second


def test_file_sha256_uses_file_bytes(tmp_path):
    assert hasattr(MODULE, "file_sha256")
    content = b'{"id": 1}\n{"id": 2}\n'
    path = tmp_path / "samples.jsonl"
    path.write_bytes(content)

    assert MODULE.file_sha256(path) == hashlib.sha256(content).hexdigest()


def test_manifest_source_fingerprint_is_order_independent_and_content_sensitive(tmp_path):
    assert hasattr(MANIFEST_MODULE, "source_tree_sha256")
    first = tmp_path / "a.py"
    second = tmp_path / "b.py"
    first.write_text("a = 1\n", encoding="utf-8")
    second.write_text("b = 2\n", encoding="utf-8")

    forward = MANIFEST_MODULE.source_tree_sha256([first, second], root=tmp_path)
    reverse = MANIFEST_MODULE.source_tree_sha256([second, first], root=tmp_path)
    assert forward == reverse

    second.write_text("b = 3\n", encoding="utf-8")
    assert MANIFEST_MODULE.source_tree_sha256([first, second], root=tmp_path) != forward


def test_manifest_source_fingerprint_includes_relative_path(tmp_path):
    first = tmp_path / "one" / "same.py"
    second = tmp_path / "two" / "same.py"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_text("x = 1\n", encoding="utf-8")
    second.write_text("x = 1\n", encoding="utf-8")

    first_hash = MANIFEST_MODULE.source_tree_sha256([first], root=tmp_path)
    second_hash = MANIFEST_MODULE.source_tree_sha256([second], root=tmp_path)
    assert first_hash != second_hash


def test_manifest_reads_exact_requirement_pins(tmp_path):
    assert hasattr(MANIFEST_MODULE, "parse_requirement_pins")
    requirements = tmp_path / "requirements.txt"
    requirements.write_text(
        "# comment\nnumpy==2.4.4\nclick>=8.0\ntiktoken==0.12.0\n",
        encoding="utf-8",
    )

    assert MANIFEST_MODULE.parse_requirement_pins(requirements) == [
        ("numpy", "2.4.4"),
        ("tiktoken", "0.12.0"),
    ]
