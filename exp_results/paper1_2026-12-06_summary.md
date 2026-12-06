# Paper 1 benchmark audit — 2026-12-06

Commit: fa92aba8c9bc6c3a08d79ec3642985460b5fee3e
Source tree dirty: True
Package version: 1.0.0 (source tree)
Python: 3.14.2 | Windows-11-10.0.26300-SP0
Detection criterion: CHS < 80
Config: {"concentration_weight": 1.0, "context_profile": "generic", "memory_max_ratio": 0.5, "mode": "strict", "retrieval_max_ratio": 0.7, "roast_enabled": false, "rs_advisory_minimum": 0.25, "rs_minimum": 0.35, "strict_semantic": false, "system_max_ratio": 0.5, "tool_max_ratio": 0.6, "version": "1.0"}
Determinism: 1500 samples independently normalized and analyzed twice, 0 mismatches

| Group | N | Detected | Rate % | Min | Median | Mean | Max |
|---|---|---|---|---|---|---|---|
| healthy_architectures | 300 | 0 | 0.0 | 87 | 92.0 | 92.84 | 98 |
| structural_failures | 300 | 99 | 33.0 | 47 | 87.0 | 79.2 | 93 |
| redundancy_failures | 300 | 0 | 0.0 | 85 | 90.0 | 89.66 | 93 |
| agent_failures | 300 | 129 | 43.0 | 40 | 80.0 | 75.88 | 98 |
| temporal_drift | 300 | 0 | 0.0 | 88 | 91.0 | 90.73 | 93 |

## Threshold sweep (detection rate %, healthy = FPR)

| Group | <50 | <55 | <60 | <65 | <70 | <75 | <80 | <85 | <90 | <95 |
|---|---|---|---|---|---|---|---|---|---|---|
| healthy_architectures | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 8.7 | 72.0 |
| structural_failures | 9.3 | 11.0 | 20.3 | 22.0 | 29.7 | 31.3 | 33.0 | 44.3 | 57.7 | 100.0 |
| redundancy_failures | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 40.7 | 100.0 |
| agent_failures | 22.7 | 22.7 | 22.7 | 22.7 | 34.0 | 34.0 | 43.0 | 62.0 | 67.0 | 67.0 |
| temporal_drift | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 7.7 | 100.0 |
