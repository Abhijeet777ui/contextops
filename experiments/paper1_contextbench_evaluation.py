"""
Paper 1 Evaluation: ContextBench vs ContextOps

This script runs ContextOps against the 1,500 samples comprising
ContextBench_v1 (Healthy, Architecture Failures, Temporal Drift).
It outputs a formatted LaTeX table suitable for inclusion in the paper.
"""

import os
import sys
import json
from dataclasses import dataclass

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from contextops.core.normalizer import normalize
from contextops.core.engine import analyze
from contextops.core.config import ContextOpsConfig


def load_dataset(filename: str):
    path = os.path.join(os.path.dirname(__file__), "..", "ContextBench", filename)
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))
    return samples

def evaluate(sample, config):
    raw_input = {
        "system": sample["context"].get("system_prompt", ""),
        "messages": sample["context"].get("messages", []),
        "retrieval": sample["context"].get("retrieval_chunks", []),
        "tools": sample["context"].get("tool_outputs", []),
        "memory": sample["context"].get("memory", []),
    }
    bundle = normalize(raw_input)
    result = analyze(bundle, config=config)
    
    # Calibrated global failure threshold
    return result.score < 80

def main():
    print("Running Paper 1 Evaluation (ContextBench)...\n")
    config = ContextOpsConfig.default()
    
    # 1. Healthy Architectures (False Positive Rate)
    healthy = load_dataset("contextbench_v1_healthy_architectures.jsonl")
    healthy_fps = sum(1 for s in healthy if evaluate(s, config))
    fpr = (healthy_fps / len(healthy)) * 100
    
    # 2. Architecture Failures (True Positive Rate)
    failures = load_dataset("contextbench_v1_architecture_failures.jsonl")
    
    # Break down by subcategories
    subcategories = {}
    for s in failures:
        cat = s["category"]
        if cat not in subcategories:
            subcategories[cat] = {"total": 0, "caught": 0}
        subcategories[cat]["total"] += 1
        if evaluate(s, config):
            subcategories[cat]["caught"] += 1
            
    # 3. Temporal Drift
    temporal = load_dataset("contextbench_v1_temporal_drift.jsonl")
    temp_caught = sum(1 for s in temporal if evaluate(s, config))
    
    # Print LaTeX Table
    print("\\begin{table}[h]")
    print("\\centering")
    print("\\begin{tabular}{lccc}")
    print("\\toprule")
    print("\\textbf{Dataset} & \\textbf{Samples} & \\textbf{Detection Rate} & \\textbf{FPR} \\\\")
    print("\\midrule")
    
    # Healthy row
    print(f"Healthy Architectures (Baseline) & {len(healthy)} & -- & {fpr:.1f}\\% \\\\")
    print("\\midrule")
    
    # Subcategories rows
    for cat, stats in subcategories.items():
        tpr = (stats["caught"] / stats["total"]) * 100
        cat_name = cat.replace("_", " ").title()
        print(f"{cat_name} & {stats['total']} & {tpr:.1f}\\% & -- \\\\")
        
    # Temporal Drift row
    temp_tpr = (temp_caught / len(temporal)) * 100
    print(f"Temporal Drift Failures & {len(temporal)} & {temp_tpr:.1f}\\% & -- \\\\")
    
    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\caption{ContextOps Evaluation on ContextBench\\_v1. Note the inability to detect Temporal Drift natively.}")
    print("\\label{tab:contextbench_results}")
    print("\\end{table}")

if __name__ == "__main__":
    main()
