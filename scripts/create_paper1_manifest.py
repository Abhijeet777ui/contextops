from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    tomllib = None


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "paper" / "ARTIFACT_MANIFEST.json"

SOURCE_PATHS = [
    ROOT / "pyproject.toml",
    ROOT / "requirements-paper1.txt",
]

SOURCE_GLOBS = [
    "contextops/**/*.py",
    "experiments/paper1_*.py",
    "experiments/rerun_pinned_benchmarks.py",
    "scripts/generators/contextbench_v2.py",
    "scripts/generate_contextbench_v2.py",
    "tests/*.py",
]

DATASET_PATHS = [
    ROOT / "ContextBench" / "contextbench_v1_healthy_architectures.jsonl",
    ROOT / "ContextBench" / "contextbench_v1_architecture_failures.jsonl",
    ROOT / "ContextBench" / "contextbench_v1_temporal_drift.jsonl",
    ROOT / "ContextBench" / "contextbench_v2_dev.jsonl",
    ROOT / "ContextBench" / "contextbench_v2_test.jsonl",
    ROOT / "ContextBench" / "contextbench_v2_manifest.json",
]

RESULT_PATHS = [
    ROOT / "exp_results" / "paper1_2026-12-06_per_sample.json",
    ROOT / "exp_results" / "paper1_2026-12-06_summary.md",
    ROOT / "exp_results" / "contextbench_v2_dev_evaluation_v1_0_0.json",
    ROOT / "exp_results" / "contextbench_v2_test_evaluation_v1_0_0.json",
    ROOT / "exp_results" / "paper1_real_text_redundancy_pilot_with_embeddings.json",
    ROOT / "exp_results" / "paper1_public_retrieval_dev.json",
    ROOT / "exp_results" / "paper1_public_pairs_dev.json",
    ROOT / "exp_results" / "paper1_datasketch_baseline_dev.json",
    ROOT / "paper" / "contextops_paper1_v1.pdf",
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def source_tree_sha256(paths, root: Path | None = None) -> str:
    digest = hashlib.sha256()
    base = (root or ROOT).resolve()
    normalized = sorted(
        ((Path(path).resolve(), Path(path).resolve().relative_to(base).as_posix()) for path in paths),
        key=lambda item: item[1],
    )
    for path, relative_name in normalized:
        digest.update(relative_name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def parse_requirement_pins(path: Path) -> list[tuple[str, str]]:
    pins = []
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "==" not in line:
            continue
        name, version = line.split("==", 1)
        pins.append((name.strip(), version.strip()))
    return pins


def package_version() -> str:
    if tomllib is not None:
        with (ROOT / "pyproject.toml").open("rb") as handle:
            return tomllib.load(handle)["project"]["version"]
    return importlib.metadata.version("contextops")


def git_value(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def source_paths() -> list[Path]:
    paths = [path for path in SOURCE_PATHS if path.exists()]
    for pattern in SOURCE_GLOBS:
        paths.extend(ROOT.glob(pattern))
    return sorted({path.resolve() for path in paths})


def existing_hashes(paths) -> dict[str, str]:
    return {
        Path(path).resolve().relative_to(ROOT).as_posix(): sha256_file(path)
        for path in paths
        if Path(path).exists()
    }


def missing_paths(paths) -> list[str]:
    return [
        Path(path).resolve().relative_to(ROOT).as_posix()
        for path in paths
        if not Path(path).exists()
    ]


def dependency_versions() -> dict[str, str | None]:
    versions = {}
    for name, pinned in parse_requirement_pins(ROOT / "requirements-paper1.txt"):
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        versions[name] = installed
        if installed != pinned:
            versions[f"{name}:expected"] = pinned
    return versions


def build_manifest() -> dict:
    sources = source_paths()
    return {
        "manifest_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "package_version": package_version(),
        "source": {
            "git_head": git_value("rev-parse", "HEAD"),
            "git_branch": git_value("rev-parse", "--abbrev-ref", "HEAD"),
            "tracked_tree_dirty": bool(git_value("status", "--porcelain", "--untracked-files=no")),
            "source_tree_sha256": source_tree_sha256(sources, root=ROOT),
            "source_files": [
                path.relative_to(ROOT).as_posix()
                for path in sources
            ],
        },
        "environment": {
            "python": sys.version,
            "python_version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
        },
        "dependencies": dependency_versions(),
        "datasets": existing_hashes(DATASET_PATHS),
        "results": existing_hashes(RESULT_PATHS),
        "missing_expected_artifacts": missing_paths(DATASET_PATHS + RESULT_PATHS),
    }


def main() -> None:
    manifest = build_manifest()
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "manifest": str(MANIFEST_PATH),
        "package_version": manifest["package_version"],
        "source_tree_sha256": manifest["source"]["source_tree_sha256"],
        "missing_expected_artifacts": manifest["missing_expected_artifacts"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
