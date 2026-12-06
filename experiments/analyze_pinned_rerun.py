"""Analysis of the pinned benchmark rerun (rerun_2026-11-07_per_sample.json).

Computes penalty correlation matrices, per-dimension separation (Mann-Whitney
AUC) for each failure category vs healthy, and the redundancy-failure miss
diagnosis. Pure standard library; writes a markdown report to exp_results/.
"""

import json
import os
import statistics
import sys
from datetime import datetime, timezone

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PENALTIES = ["redundancy_penalty", "density_penalty", "structure_penalty", "concentration_penalty"]


def rank(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(xs, ys):
    return statistics.correlation(rank(xs), rank(ys))


def corr_pair(xs, ys):
    if len(set(xs)) < 2 or len(set(ys)) < 2:
        return "n/a (constant)"
    return f"{statistics.correlation(xs, ys):.2f} ({spearman(xs, ys):.2f})"


def auc(failure_vals, healthy_vals, higher_is_failure=True):
    wins = ties = 0
    for f in failure_vals:
        for h in healthy_vals:
            if higher_is_failure:
                if f > h:
                    wins += 1
                elif f == h:
                    ties += 1
            else:
                if f < h:
                    wins += 1
                elif f == h:
                    ties += 1
    return (wins + 0.5 * ties) / (len(failure_vals) * len(healthy_vals))


def main():
    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    src = os.path.join(ROOT, "exp_results", f"rerun_{run_date}_per_sample.json")
    with open(src, "r", encoding="utf-8") as f:
        data = json.load(f)
    samples = data["samples"]

    healthy = [s for s in samples if s["category"] == "healthy_architectures"]
    groups = {}
    for s in samples:
        key = s["category"] if s["benchmark"] == "ContextBench" else s["subcategory"]
        groups.setdefault(key, []).append(s)

    lines = [
        f"# Pinned rerun analysis — {run_date}",
        "",
        f"Source: {os.path.basename(src)} (commit {data['metadata']['git_commit'][:12]}, "
        f"v{data['metadata']['package_version']})",
        "",
        "## Penalty correlation (all 1800 samples)",
        "",
        "Pearson (Spearman) in each cell.",
        "",
        "| | " + " | ".join(p.replace("_penalty", "") for p in PENALTIES) + " |",
        "|---|" + "---|" * len(PENALTIES),
    ]
    cols = {p: [s["score_breakdown"][p] for s in samples] for p in PENALTIES}
    for p in PENALTIES:
        cells = [corr_pair(cols[p], cols[q]) for q in PENALTIES]
        lines.append("| " + p.replace("_penalty", "") + " | " + " | ".join(cells) + " |")

    lines += ["", "## Penalty correlation (healthy only, n=300)", "",
              "| | " + " | ".join(p.replace("_penalty", "") for p in PENALTIES) + " |",
              "|---|" + "---|" * len(PENALTIES)]
    hcols = {p: [s["score_breakdown"][p] for s in healthy] for p in PENALTIES}
    for p in PENALTIES:
        cells = [corr_pair(hcols[p], hcols[q]) for q in PENALTIES]
        lines.append("| " + p.replace("_penalty", "") + " | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Separation vs healthy (Mann-Whitney AUC, 0.5 = no separation)",
        "",
        "CHS column: lower score = failure. Penalty columns: higher penalty = failure.",
        "",
        "| Category | CHS | redundancy | density | structure | concentration |",
        "|---|---|---|---|---|---|",
    ]
    hscores = [s["score"] for s in healthy]
    for cat in ["structural_failures", "redundancy_failures", "agent_failures", "temporal_drift"]:
        rows = groups[cat]
        aucs = [auc([s["score"] for s in rows], hscores, higher_is_failure=False)]
        for p in PENALTIES:
            aucs.append(auc([s["score_breakdown"][p] for s in rows],
                            [s["score_breakdown"][p] for s in healthy]))
        lines.append("| " + cat + " | " + " | ".join(f"{a:.3f}" for a in aucs) + " |")

    lines += ["", "## Redundancy failure miss diagnosis", ""]
    red = groups["redundancy_failures"]
    rp = [s["score_breakdown"]["redundancy_penalty"] for s in red]
    hrp = [s["score_breakdown"]["redundancy_penalty"] for s in healthy]
    zero = sum(1 for v in rp if v == 0)
    lines += [
        f"- redundancy_failures with redundancy_penalty == 0: {zero}/{len(red)}",
        f"- redundancy_penalty on failures: min {min(rp)}, median {statistics.median(rp)}, "
        f"mean {statistics.mean(rp):.2f}, max {max(rp)}",
        f"- redundancy_penalty on healthy: min {min(hrp)}, median {statistics.median(hrp)}, "
        f"mean {statistics.mean(hrp):.2f}, max {max(hrp)}",
        "",
        "Penalty composition on redundancy failures (mean):",
    ]
    for p in PENALTIES:
        vals = [s["score_breakdown"][p] for s in red]
        lines.append(f"- {p}: {statistics.mean(vals):.2f}")
    lines += ["", "Subcategory breakdown (redundancy failures):", ""]
    subs = {}
    for s in red:
        subs.setdefault(s["subcategory"], []).append(s)
    lines += ["| Subcategory | N | Mean red. penalty | Mean CHS |", "|---|---|---|---|"]
    for sub, rows in sorted(subs.items()):
        mrp = statistics.mean(s["score_breakdown"]["redundancy_penalty"] for s in rows)
        mchs = statistics.mean(s["score"] for s in rows)
        lines.append(f"| {sub} | {len(rows)} | {mrp:.2f} | {mchs:.1f} |")
    lines.append("")

    out = os.path.join(ROOT, "exp_results", f"rerun_{run_date}_analysis.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"Archived: {out}")


if __name__ == "__main__":
    main()