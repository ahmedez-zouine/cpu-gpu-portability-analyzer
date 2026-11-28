# CPU and GPU performance portability toolkit

This repository contains two Python command-line scripts (plus a Jupyter notebook) for analyzing CPU and GPU benchmark timings using only `numpy` and `pandas`.

1. `analysis.py` computes Pennycook harmonic-mean Performance Portability ($\text{PP}$), per-device efficiency, geometric-mean speedups, and 95% bootstrap confidence intervals from CSV, TSV, or JSON tables. It treats failed or unsupported runs (`0%`) separately from missing runs that have not been collected yet.
2. `campaign_audit.py` checks process-level JSONL logs against the `portable-cpp-v1` schema and `case_id` SHA-256 hashes. It also computes paired SLURM block-bootstrap ratios against native baselines (`CUDA`, `HIP`, `SYCL`, `OpenMP`) and measures multi-node MPI strong and weak scaling ($P = 1..8+$ ranks).

> Note: These scripts only analyze timing logs you have already collected. They do not run benchmarks on your hardware or submit cluster jobs.

## How it works

```mermaid
flowchart LR
    subgraph Inputs["1. Input logs"]
        CSV["benchmarks_all_fields.csv (1,460 rows)"]
        JSONL["sample_campaign_records.jsonl (61 records)"]
    end

    subgraph Engines["2. Python scripts"]
        PP["analysis.py (PP scores and missing rules)"]
        AUD["campaign_audit.py (schema check and MPI scaling)"]
    end

    subgraph Fig1["Figure 1: Cross-device PP"]
        F1_1["Fig. 1-1: Platform cascade"]
        F1_2["Fig. 1-2: Device matrix"]
        F1_3["Fig. 1-3: Scope comparison"]
    end

    subgraph Fig2["Figure 2: Campaign and MPI"]
        F2_1["Fig. 2-1: H100 native ratios"]
        F2_2["Fig. 2-2: Strong speedup"]
        F2_3["Fig. 2-3: Parallel efficiency"]
    end

    subgraph Fig3["Figure 3: Spread and trade-offs"]
        F3_1["Fig. 3-1: Efficiency spread"]
        F3_2["Fig. 3-2: PCIe transfer cliff"]
        F3_3["Fig. 3-3: Model radar"]
    end

    CSV --> PP
    JSONL --> AUD
    PP --> Fig1
    PP --> Fig3
    AUD --> Fig2
```

## Sample figures

### Figure 1: Portability across CPUs and GPUs
![Figure 1: Cross-Architecture Performance Portability Overview](figures/fig1_portability_overview.svg)

- `Fig. 1-1` (panel a): Sorts each model's efficiency from its best chip ($k=1$) to its fourth chip ($k=4$). `Kokkos` and `RAJA` stay above the 90% line across all four chips. `OpenMP` and `CUDA` drop to 0% as soon as $k$ goes past the chips they support.
- `Fig. 1-2` (panel b): Shows geometric-mean efficiency on each chip across 16 matched workloads (`EPYC 9654`, `Xeon Max`, `MI300X`, and `H100 SXM5`). Unsupported hardware (`UNSUP`), crashed runs (`FAIL` from `fp64` out-of-memory or timeouts), and uncollected runs (the hatched `NA` cell for `SYCL` on `MI300X`) are labeled separately so they do not get mixed up.
- `Fig. 1-3` (panel c): Compares three ways of scoring the same dataset. Under strict rules on all four chips, `Kokkos` (92.5%) and `RAJA` (90.5%) lead, while `SYCL` is left undefined because two `MI300X` tests were not run. Using the available-case rule gives `SYCL` 90.1% across its 62 completed tests. Filtering to GPUs only at `fp32` moves `Triton` from 0% to first place at 100.0%.

### Figure 2: Baseline checks and multi-node MPI scaling
![Figure 2: Campaign Qualification and MPI Scaling](figures/fig2_campaign_mpi_scaling.svg)

- `Fig. 2-1` (panel a): Compares portable builds (`kokkos`, `raja`, `sycl`, `omp_target`) against `native_cuda` on an H100 $256^3$ stencil across 5 paired SLURM blocks (10,000 bootstrap draws). `kokkos` ($0.927\times$), `raja` ($0.895\times$), and `sycl` ($0.861\times$) all clear the $0.80\times$ floor, while `omp_target` is recorded as an out-of-memory (`OOM`) failure instead of being dropped.
- `Fig. 2-2` (panel b): Follows `Kokkos` 3D stencil (`512x256^2`) strong scaling from 1 GPU up to 2, 4, and 8 H100 nodes over GPU-aware MPI. It reaches $1.91\times$, $3.62\times$, and $6.77\times$ speedup compared against ideal linear scaling ($S = P$).
- `Fig. 2-3` (panel c): Plots parallel efficiency from 1 to 8 MPI ranks. Strong scaling on H100 GPUs holds at 84.6% at $P=8$, and weak scaling on `EPYC 9654` CPUs (27-point `SpMV` with fixed work per rank) holds at 87.2% at $P=8$. Both stay above the 80% target line.

### Figure 3: Run spread, PCIe transfer cost, and model profiles
![Figure 3: Cohort Efficiency Dispersion, PCIe Transfer Cliff, and Archetype Envelopes](figures/fig3_tradeoff_radar_distributions.svg)

- `Fig. 3-1` (panel a): Plots boxplots and individual points for every completed workload ($n=64$ for `Kokkos` and `RAJA`, $n=62$ for `SYCL`, $n=30$ for `Triton`, $n=32$ for `OpenMP`, and $n=16$ for `CUDA`) so you can see the full spread behind the average score.
- `Fig. 3-2` (panel b): Shows `Kokkos` GPU speedup over a 96-core `EPYC 9654` CPU at $N = 16\text{M}$ (`fp64`). When host-to-device copies are included in the timer, PCIe bandwidth limits GPU speedup to $4.0\times$ to $4.7\times$. When data stays in GPU HBM memory, speedup jumps to $11.5\times$ to $13.9\times$ across `StreamTriad`, `Stencil3D`, and `GEMM`.
- `Fig. 3-3` (panel c): Compares four different model types across five $[0, 100]$ axes (`CPU Eff.`, `GPU fp32`, `GPU fp64`, `Coverage`, and `Supported Eff.`). You can see the shape difference between an all-around portable model (`Kokkos`), a nearly complete model (`SYCL`), a GPU specialist (`Triton`), and a CPU specialist (`OpenMP`).

## Files in this repo

```text
.
├── analysis.py                     # CLI and module for cross-device Performance Portability (PP)
├── campaign_audit.py               # CLI and module for portable-cpp-v1 audit and MPI scaling
├── figures/                        # Vector PDF, SVG, and 300-DPI PNG figures
├── notebook.ipynb                  # Jupyter notebook running both workflows
├── benchmarks_all_fields.csv       # 1,460-row CPU/GPU CSV dataset covering all 10 PP fields
├── sample_campaign_records.jsonl   # 61-record campaign JSONL (single-GPU + MPI strong/weak scaling)
├── schema/
│   ├── campaign_config.json        # portable-cpp-v1 protocol and sampling settings
│   └── results.schema.json         # JSON Schema (2020-12) for process-level records
├── requirements.txt                # Dependencies: numpy, pandas
└── ABOUT.md                        # Input rules, metric details, and limits
```

## Quick start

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

### 4. Run in Jupyter

Open `notebook.ipynb` in JupyterLab, VS Code, or Colab and run all cells to view the portability rankings and MPI scaling tables.

## Metrics

| Metric | Formula | Script |
| :--- | :--- | :--- |
| Tuple efficiency | $e(a,d,w) = \min_{a' \in S_{\text{ok}}} T(a',d,w) / T(a,d,w)$ | `analysis.py` |
| Device efficiency | $E(a,d) = \left(\prod_{w} e(a,d,w)\right)^{1/\|W\|}$ | `analysis.py` |
| Performance portability | $\text{PP}(a) = \|D\| / \sum_{d \in D} \frac{1}{E(a,d)}$ | `analysis.py` |
| Native baseline ratio | $\text{median}_b(T_{\text{native}, b}) / \text{median}_b(T_{\text{model}, b})$ (or paired block median) | `campaign_audit.py` |
| MPI strong efficiency | $T(1) / (P \cdot T(P))$ | `campaign_audit.py` |
| MPI weak efficiency | $T(1) / T(P)$ (fixed work per rank) | `campaign_audit.py` |

See [ABOUT.md](ABOUT.md) for schema validation details, missing-data rules, and edge cases.
