# CPU and GPU performance portability toolkit

[![CI](https://github.com/archsys-solvers/cpu-gpu-portability-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/archsys-solvers/cpu-gpu-portability-analyzer/actions/workflows/ci.yml)
[![SonarCloud Code Analysis](https://github.com/archsys-solvers/cpu-gpu-portability-analyzer/actions/workflows/sonarcloud.yml/badge.svg)](https://github.com/archsys-solvers/cpu-gpu-portability-analyzer/actions/workflows/sonarcloud.yml)
[![SonarCloud Quality Gate](https://sonarcloud.io/api/project_badges/measure?project=ahmedez-zouine_cpu-gpu-portability-analyzer&metric=alert_status&token=f41e24576cb932c76c083a517bcc69c40288453d)](https://sonarcloud.io/project/overview?id=ahmedez-zouine_cpu-gpu-portability-analyzer)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This repository contains two Python command-line scripts (plus a Jupyter notebook) for analyzing CPU and GPU benchmark timings using only `numpy` and `pandas`.

1. `analysis.py` computes Pennycook harmonic-mean Performance Portability ($\text{PP}$), per-device efficiency, geometric-mean speedups, and 95% bootstrap confidence intervals from CSV, TSV, or JSON tables. It treats failed or unsupported runs (`0%`) separately from missing runs that have not been collected yet.
2. `campaign_audit.py` checks process-level JSONL logs against the `portable-cpp-v1` schema and `case_id` SHA-256 hashes. It also computes paired SLURM block-bootstrap ratios against native baselines (`CUDA`, `HIP`, `SYCL`, `OpenMP`) and measures multi-node MPI strong and weak scaling ($P = 1..8+$ ranks).

> Note: These scripts only analyze timing logs you have already collected. They do not run benchmarks on your hardware or submit cluster jobs.

## Sample figures

### Figure 1: Portability across CPUs and GPUs
<p align="center">
  <a href="https://cdn.jsdelivr.net/gh/archsys-solvers/cpu-gpu-portability-analyzer@main/figures/fig1_portability_overview.pdf#view=FitH">
    <img src="figures/fig1_portability_overview.svg" width="100%" alt="Figure 1: Cross-Architecture Performance Portability Overview" />
  </a>
  <br />
  <sub>Click figure to open full-width vector PDF (<a href="figures/fig1_portability_overview.pdf">repo PDF</a>)</sub>
</p>

- `Fig. 1-1` (panel a): Sorts each model's efficiency from its best chip ($k=1$) to its fourth chip ($k=4$). `Kokkos` and `RAJA` stay above the 90% line across all four chips. `OpenMP` and `CUDA` drop to 0% as soon as $k$ goes past the chips they support.
- `Fig. 1-2` (panel b): Shows geometric-mean efficiency on each chip across 16 matched workloads (`EPYC 9654`, `Xeon Max`, `MI300X`, and `H100 SXM5`). Unsupported hardware (`UNSUP`), crashed runs (`FAIL` from `fp64` out-of-memory or timeouts), and uncollected runs (the hatched `NA` cell for `SYCL` on `MI300X`) are labeled separately so they do not get mixed up.
- `Fig. 1-3` (panel c): Compares three ways of scoring the same dataset. Under strict rules on all four chips, `Kokkos` (92.5%) and `RAJA` (90.5%) lead, while `SYCL` is left undefined because two `MI300X` tests were not run. Using the available-case rule gives `SYCL` 90.1% across its 62 completed tests. Filtering to GPUs only at `fp32` moves `Triton` from 0% to first place at 100.0%.

### Figure 2: Baseline checks and multi-node MPI scaling
<p align="center">
  <a href="https://cdn.jsdelivr.net/gh/archsys-solvers/cpu-gpu-portability-analyzer@main/figures/fig2_campaign_mpi_scaling.pdf#view=FitH">
    <img src="figures/fig2_campaign_mpi_scaling.svg" width="100%" alt="Figure 2: Campaign Qualification and MPI Scaling" />
  </a>
  <br />
  <sub>Click figure to open full-width vector PDF (<a href="figures/fig2_campaign_mpi_scaling.pdf">repo PDF</a>)</sub>
</p>

- `Fig. 2-1` (panel a): Compares portable builds (`kokkos`, `raja`, `sycl`, `omp_target`) against `native_cuda` on an H100 $256^3$ stencil across 5 paired SLURM blocks (10,000 bootstrap draws). `kokkos` ($0.927\times$), `raja` ($0.895\times$), and `sycl` ($0.861\times$) all clear the $0.80\times$ floor, while `omp_target` is recorded as an out-of-memory (`OOM`) failure instead of being dropped.
- `Fig. 2-2` (panel b): Follows `Kokkos` 3D stencil (`512x256^2`) strong scaling from 1 GPU up to 2, 4, and 8 H100 nodes over GPU-aware MPI. It reaches $1.91\times$, $3.62\times$, and $6.77\times$ speedup compared against ideal linear scaling ($S = P$).
- `Fig. 2-3` (panel c): Plots parallel efficiency from 1 to 8 MPI ranks. Strong scaling on H100 GPUs holds at 84.6% at $P=8$, and weak scaling on `EPYC 9654` CPUs (27-point `SpMV` with fixed work per rank) holds at 87.2% at $P=8$. Both stay above the 80% target line.

### Figure 3: Run spread, PCIe transfer cost, and model profiles
<p align="center">
  <a href="https://cdn.jsdelivr.net/gh/archsys-solvers/cpu-gpu-portability-analyzer@main/figures/fig3_tradeoff_radar_distributions.pdf#view=FitH">
    <img src="figures/fig3_tradeoff_radar_distributions.svg" width="100%" alt="Figure 3: Cohort Efficiency Dispersion, PCIe Transfer Cliff, and Archetype Envelopes" />
  </a>
  <br />
  <sub>Click figure to open full-width vector PDF (<a href="figures/fig3_tradeoff_radar_distributions.pdf">repo PDF</a>)</sub>
</p>

- `Fig. 3-1` (panel a): Plots boxplots and individual points for every completed workload ($n=64$ for `Kokkos` and `RAJA`, $n=62$ for `SYCL`, $n=30$ for `Triton`, $n=32$ for `OpenMP`, and $n=16$ for `CUDA`) so you can see the full spread behind the average score.
- `Fig. 3-2` (panel b): Shows `Kokkos` GPU speedup over a 96-core `EPYC 9654` CPU at $N = 16\text{M}$ (`fp64`). When host-to-device copies are included in the timer, PCIe bandwidth limits GPU speedup to $4.0\times$ to $4.7\times$. When data stays in GPU HBM memory, speedup jumps to $11.5\times$ to $13.9\times$ across `StreamTriad`, `Stencil3D`, and `GEMM`.
- `Fig. 3-3` (panel c): Compares four different model types across five $[0, 100]$ axes (`CPU Eff.`, `GPU fp32`, `GPU fp64`, `Coverage`, and `Supported Eff.`). You can see the shape difference between an all-around portable model (`Kokkos`), a nearly complete model (`SYCL`), a GPU specialist (`Triton`), and a CPU specialist (`OpenMP`).

## Quick start

Run the commands from a workspace directory containing your input data and output folders. Relative paths start at that directory. Absolute paths and symlinks must also resolve inside it. Python callers can pass a trusted directory as the keyword argument `workspace` to `run_analysis` or `audit_campaign`.

### 1. Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run cross-device portability (`analysis.py`)

Compute harmonic-mean $\text{PP} = |D| / \sum_{d \in D} \frac{1}{E(a,d)}$ across CPUs and GPUs and save CSVs plus SVG charts:

```bash
python analysis.py benchmarks_all_fields.csv --outdir results --svg
```

Try different missing-data policies (`strict`, `zero`, `available`) or filter to specific chips and precisions:

```bash
# Available-case policy (scores SYCL on its completed runs despite missing MI300X Stencil3D)
python analysis.py benchmarks_all_fields.csv --policy available --outdir results

# GPUs only at fp32 (Triton moves to Rank 1 at 100% PP)
python analysis.py benchmarks_all_fields.csv \
  --devices "NVIDIA H100 SXM5 GPU" "AMD Instinct MI300X GPU" \
  --precisions fp32 \
  --outdir results
```

### 3. Run campaign audit and MPI scaling (`campaign_audit.py`)

Check SHA-256 hashes, numerical error bounds (`max_scaled_error <= 1`), per-rank timers, paired SLURM block ratios (`native_cuda / model`), and MPI scaling curves:

```bash
python campaign_audit.py sample_campaign_records.jsonl \
  --attest-equivalence \
  --paired \
  --svg \
  --outdir campaign-results
```

You can map 64-character hardware hashes to readable names with `--alias SHA256=LABEL`, or filter runs with `--workload {stencil,spmv,reduction}`, `--scaling {single,strong,weak}`, and `--site {cpu,nvidia_gpu,amd_gpu,intel_gpu}`.

### 4. Run in Jupyter or run tests

Open `notebook.ipynb` in JupyterLab, VS Code, or Colab and run all cells to view the portability rankings and MPI scaling tables.

To run the automated test suite locally:

```bash
python -m unittest discover -s tests -v
```

### SonarQube Cloud setup

Import this repository into SonarQube Cloud and check that its organization and project keys match `sonar-project.properties`. In the project's analysis settings, disable Automatic Analysis to use the coverage report from GitHub Actions. Store a token with **Execute Analysis** permission in the repository's Actions secrets as `SONAR_TOKEN`.

The SonarCloud workflow runs tests and generates coverage on pushes to `feat/sonarqube-cloud` and `main`, and on pull requests targeting `main`. It uploads coverage and checks the quality gate on `main` and on same-repository pull requests into `main`, except for Dependabot runs. Set the SonarQube project's main branch to `main` so pull requests use the same baseline as GitHub.

## Metrics

| Metric | Formula | Script |
| :--- | :--- | :--- |
| Tuple efficiency | $e(a,d,w) = \min_{a' \in S_{\text{ok}}} T(a',d,w) / T(a,d,w)$ | `analysis.py` |
| Device efficiency | $E(a,d) = \left(\prod_{w} e(a,d,w)\right)^{1/\lvert W \rvert}$ | `analysis.py` |
| Performance portability | $\text{PP}(a) = \lvert D \rvert / \sum_{d \in D} \frac{1}{E(a,d)}$ | `analysis.py` |
| Native baseline ratio | $\text{median}(T_{\text{native},b}) / \text{median}(T_{\text{model},b})$ (or paired block median) | `campaign_audit.py` |
| MPI strong efficiency | $T(1) / (P \cdot T(P))$ | `campaign_audit.py` |
| MPI weak efficiency | $T(1) / T(P)$ (fixed work per rank) | `campaign_audit.py` |

## Input rules and outputs

### Timing tables (`analysis.py`)
- Reads UTF-8 `CSV`, `TSV`, `JSON`, or `JSONL` in long format (one row per run) or wide format (`impl_kernel_unit` columns like `AoS_Jacobi_ms` with `--wide-device` and `--wide-precision`).
- Successful (`ok`) rows must have `runtime > 0`. Failed (`oom`, `timeout`, `error`) and `unsupported` rows get `0%` efficiency, while blank, `NA`, and `not_run` cells stay unknown (`strict` = undefined, `zero` = `0%`, `available` = skipped).
- Saves `ranking.csv`, `device_efficiency.csv`, `workload_measurements.csv`, and `results.json` (plus SVGs with `--svg`).

### Campaign records (`campaign_audit.py`)
- Validates each record against `schema/results.schema.json`, `case_id` SHA-256 hashes, numerical error limits (`max_scaled_error <= 1`), and 20 ordered samples per `ok` process.
- Aggregates `samples -> process median -> SLURM block_id median` (`ms/invocation`) with 10,000-draw bootstrap intervals. Pass `--attest-equivalence` (and optional `--paired`) to compute native-baseline and `P=1` MPI ratios.
- Saves `import_report.json`, `filtered_processes.csv`, `comparison_cells.csv`, and `scaling_curves.csv` (plus `campaign_scaling.svg` with `--svg`).
