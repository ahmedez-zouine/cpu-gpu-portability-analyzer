# Methodology, Schema Rules, and Interpretation Limits

This repository provides two complementary analysis engines for HPC performance portability and scaling studies. Neither tool executes benchmarks or accesses cluster hardware.

---

## 1. Cross-Device Performance Portability (`analysis.py`)

### Inputs
UTF-8 `CSV`, `TSV` (including semicolon-delimited tables), `JSON`, `JSONL`, or `NDJSON`:
- **Long layout** — One timed attempt per row. Auto-maps `implementation`, `programming_model` (optional), `kernel`, `device`, `problem_size`, `precision` (or `--fixed-precision`), `runtime_ms` (`--unit s|ms|us|ns`), `status` (optional), `repeat` (optional), and `workload` (optional). JSON runtime arrays are exploded as explicit replicates.
- **Wide layout** — Timing columns follow `implementation_kernel_unit` (e.g., `AoS_Jacobi_ms`). Requires `--wide-device` and `--wide-precision` plus a mapped problem-size column. Blank/`NA`/`NaN`/`null` cells mean `missing`, never `failed`.
- **Validation** — Successful (`ok`/`success`/`pass`/`passed`) rows require finite positive runtimes (`> 0`). Explicit `failed`/`error`/`timeout`/`oom` and `unsupported`/`not_supported` attempts receive $0$ efficiency. Missingness is never inferred from `0`.

### Hierarchical Portability & Uncertainty
- Exact `(kernel, problem_size, precision, workload)` tuples are compared within each device; candidate identity combines `implementation` and `programming_model`.
- Per-tuple efficiency $e$ normalizes against the fastest selected successful candidate on that tuple and device (observed-best, not theoretical hardware peak).
- Device efficiency $E$ is the geometric mean across workload tuples; overall $\text{PP} = |D| / \sum_{d \in D} [1 / E]$ weights target devices equally.
- **Missing policies:** `strict` propagates unknowns to `Undefined`; `zero` imputes $0$; `available` omits unobserved tuples/devices (exploratory only—coverage differs across candidates).
- **Bootstrap:** Resamples successful repeats independently within each candidate–device–workload group (seed `20261116`) and reports 95% percentile intervals. Single-observation groups have no interval.

---

## 2. Campaign Provenance Audit & MPI Scaling (`campaign_audit.py`)

### `portable-cpp-v1` Schema & Semantic Invariants
Process-replicate records (`schema/results.schema.json` and `schema/campaign_config.json`) undergo structural, cryptographic, and physical-consistency checks before entering any summary:
- **Identity & Digests:** Verifies `case_id` equals the first 20 hex characters of `SHA-256(canonical_json(case_without_case_id))` and rejects duplicate `(case_id, block_id, replicate_index, hardware_sha256)` tuples.
- **Numerical & Warm-Up Checks:** Requires `pre_passed = true`, `post_passed = true`, `reference_precision_bits >= 53` (`>= 64` for `fp64`), `max_scaled_error <= 1` (`protocol-v1`), and tracks incomplete/unstable warm-ups without silently dropping records.
- **Sample & MPI Rank Consistency:** Requires 20 ordered samples (`0..19`) per `ok` process, consistent `inner_iterations` ($K = 1$ for `stencil`), `elapsed_seconds == max(per_rank_elapsed_seconds)`, valid 3D/2D/1D rank decompositions (`stencil`, `spmv`, `reduction`), and matching transfer/communication policies (`cpu_no_device_transfer`, `device_resident`, `explicit_pinned`/`explicit_pageable`, `cpu_mpi`, `gpu_aware_mpi`, `host_staged_mpi`).

### Block-Bootstrap Estimates & MPI Scaling
- **Hierarchical aggregation:** Sample `elapsed_seconds / K` $\rightarrow$ process medians $\rightarrow$ SLURM allocation-block (`block_id`) medians in `ms/invocation`.
- **Bootstrap intervals:** 10,000-draw percentile 95% intervals over allocation blocks (seed `20261117`). Ratios against `native_baseline`/`host_baseline` (`native_cuda`, `native_hip`, `native_sycl`, `openmp_cpu`) and $P=1$ MPI scaling baselines require `--attest-equivalence` and support either unpaired or `--paired` block resampling.
- **Scaling metrics:** Strong speedup $T(1)/T(P)$, strong parallel efficiency $T(1)/(P \cdot T(P))$, and weak scaling efficiency $T(1)/T(P)$.

---

## Outputs
- `analysis.py` writes `ranking.csv`, `device_efficiency.csv`, `workload_measurements.csv`, `results.json`, and optional `relative_efficiency.svg` & `portability_ranking.svg`.
- `campaign_audit.py` writes `import_report.json`, `filtered_processes.csv`, `comparison_cells.csv`, `scaling_curves.csv`, and optional `campaign_scaling.svg`.
