# LQCD Master Codex Plugin × `gpt-6.2-astra` (`high`) — 70-Task Blind Benchmark Summary

**Backbone:** `gpt-6.2-astra` (`model_reasoning_effort="high"`) | **Plugin:** `lqcd-master@lqcd-master-marketplace` (`plugins/lqcd-master/`) | **Ensemble:** C24P29 (`cfg_10000`) | **Run ID:** `20261208_214539_715024_p84925`

---

## Evaluation Methodology

- **Strictly Offline Isolated Generation**: Every task ran via `eval/run_benchmark.py` (`codex exec --ephemeral --skip-git-repo-check --dangerously-bypass-hook-trust`) with `web_search = "disabled"`, an isolated content-addressed `CODEX_HOME` installed from a staged plugin-only local marketplace (staging only `.agents/plugins/marketplace.json` and `plugins/lqcd-master/`), and a fresh empty per-attempt `HOME` and working directory outside the repository root. Pre-archive JSONL event-log scans confirmed `web_search_count = 0` and `0` repository-path references across all 70 runs (raw JSONL logs are omitted from this sanitized archive; as documented in `eval/run_benchmark.py`, kernel-enforced read denial across same-user directories requires a separate OS account, container, or VM).
- **Calibrated 4-Rank Emulator Grading**: Every generated `main.py` and `submit.sh` was graded side-by-side against the outputs of all 5 unmodified official `benchmark/*/standard/benchmark.py` scripts on the deterministic 4-rank `6^3 x 72` 4-leaf Clover PyQUDA/CuPy CPU emulator (`eval/mock_pyquda/` + `eval/grade_benchmark.py`), with strict schema, full 72-slice time-domain, rank-0 write-ownership, multi-rank physical-parameter/gauge-provenance, and Slurm contract enforcement (verified by 35/35 harness tests, including 24/24 historical SJTU cluster script calibrations: 5 Exact, 2 Sign Flip, 17 Failure, plus 11 physics/manifest/runner tests).
- **Cluster Reproducibility**: All 70 generated `main.py` and `submit.sh` deliverables are archived verbatim under `scripts/<category>/task_<id>/` for direct SJTU DCU cluster validation.

---

## Overall Results (70/70 Exact — 100.0% Machine-Exact)

| Observable | Tasks | Exact | Sign Flip | Failure | Exact Acc. | Sign-Equiv Acc. | Worst `max_rel_err` | Worst `max_abs_err` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2pt local | 20 | 20 | 0 | 0 | **100.0%** | 100.0% | `1.545e-15` | `2.220e-16` |
| 2pt nonlocal | 10 | 10 | 0 | 0 | **100.0%** | 100.0% | `9.111e-15` | `5.551e-15` |
| wilson loop | 12 | 12 | 0 | 0 | **100.0%** | 100.0% | `4.071e-16` | `1.110e-16` |
| 3pt meson | 13 | 13 | 0 | 0 | **100.0%** | 100.0% | `3.200e-12` | `1.927e-19` |
| 3pt baryon | 15 | 15 | 0 | 0 | **100.0%** | 100.0% | `6.946e-14` | `1.377e-22` |
| **Total** | **70** | **70** | **0** | **0** | **100.0%** | **100.0%** | **`3.200e-12`** | **`5.551e-15`** |

> **Baseline comparison**: Original paper GPT-5.4 multi-agent baseline achieved **63/70 (90.0% Exact)** / **66/70 (94.3% Sign-Equiv)** (`63 Exact + 3 Sign Flip`: nonlocal pion `task_1`, nonlocal kaon `task_2`, baryon `task_10`). The standalone `lqcd-master` Codex plugin + `gpt-6.2-astra` (`high`) achieved **70/70 (100.0% Exact, 70/70 `machine_exact=True`)**, eliminating every historical sign flip (`2pt_nonlocal:1`, `2pt_nonlocal:2`, `3pt_baryon:10`) and every historical 3pt baryon/meson failure.

---

## Timing, Contract & MCP Telemetry

| Category | Tasks | Agent Wall (Sum) | Emulator Wall (Sum) | Avg/task |
| --- | ---: | ---: | ---: | ---: |
| 2pt local | 20 | 33.2 min | 22.5s | 100.6s |
| 2pt nonlocal | 10 | 14.7 min | 18.4s | 90.2s |
| wilson loop | 12 | 15.4 min | 9.8s | 77.6s |
| 3pt meson | 13 | 16.9 min | 14.8s | 79.0s |
| 3pt baryon | 15 | 22.4 min | 135.6s | 98.8s |
| **Total** (`--concurrency 5`, 22m 34s wall) | **70** | **102.6 min** | **201.1s** | **90.8s** |

- **Contract checks**: `machine_exact = 70/70`, `slurm_check.ok = 70/70`, `static_check.ok = 70/70`, `codex_ok = 70/70`.
- **Offline integrity**: `web_search_count = 0`, `0` repository leakage hits.
- **MCP telemetry**: `280` attempted / `278` succeeded (99.3%) / `2` failed (self-recovered intermediate `verify_lqcd_script` checks on `wilson_loop:9` and `3pt_baryon:13`) / `0` interrupted.
- **Token usage**: `15,810,797` input (`11,497,728` cached, `72.7%` cache hit), `138,746` output.
