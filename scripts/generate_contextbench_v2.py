import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from scripts.generators.contextbench_v2 import ContextBenchV2Generator


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def generate_benchmark(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    generator = ContextBenchV2Generator(seed=20261129)
    samples = generator.generate()
    manifest = {
        "benchmark": "contextbench_v2",
        "schema_version": "schema_v3",
        "generator": "contextbench_v2_gen",
        "generator_seed": generator.seed,
        "generator_sha256": file_sha256(Path(__file__).parent / "generators" / "contextbench_v2.py"),
        "split_policy": "domain_family",
        "family_assignments": generator.split_by_domain,
        "test_status": "held_out_from_threshold_tuning",
        "splits": {},
    }
    for split in ("dev", "test"):
        split_samples = [
            sample for sample in samples
            if sample.mutation.parameters["split"] == split
        ]
        filename = f"contextbench_v2_{split}.jsonl"
        path = output_dir / filename
        generator.save_dataset(split_samples, str(path))
        manifest["splits"][split] = {
            "path": filename,
            "samples": len(split_samples),
            "pairs": len({sample.mutation.parameters["pair_id"] for sample in split_samples}),
            "families": sorted({sample.mutation.parameters["family_id"] for sample in split_samples}),
            "categories": dict(sorted(Counter(sample.category for sample in split_samples).items())),
            "sha256": file_sha256(path),
        }
    manifest_path = output_dir / "contextbench_v2_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main():
    manifest = generate_benchmark(Path(ROOT) / "ContextBench")
    for split, details in manifest["splits"].items():
        print(f"{split}: {details['samples']} samples, {details['pairs']} pairs")
    print("Manifest: ContextBench/contextbench_v2_manifest.json")


if __name__ == "__main__":
    main()
