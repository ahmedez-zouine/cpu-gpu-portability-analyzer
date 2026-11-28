# CPU & GPU Performance Portability and MPI Scaling Toolkit

A zero-bloat Python CLI and Jupyter toolkit (`numpy` + `pandas` only) for rigorous High-Performance Computing (HPC) benchmark analysis across CPUs and GPUs:

1. **Cross-Architecture Performance Portability (`analysis.py`)** — Computes Pennycook harmonic-mean Performance Portability ($\text{PP}$), per-device relative efficiency, geometric-mean speedups, and 95% bootstrap confidence intervals from CSV/TSV/JSON timing tables, with explicit distinction between `failed`/`unsupported` attempts and `missing` records.
2. **Reproducible Campaign Audit & MPI Scaling (`campaign_audit.py`)** — Audits process-level benchmark records against the `portable-cpp-v1` JSON Schema and cryptographic `case_id` SHA-256 digests, computes SLURM allocation-block bootstrap ratios against native baselines (`CUDA`, `HIP`, `SYCL`, `OpenMP`), and evaluates **multi-node MPI strong & weak scaling** ($P = 1..8+$ ranks).

> **Note:** This toolkit analyzes collected benchmark observations—it does not submit cluster jobs or execute hardware benchmarks.

---

## Publication Figures (`figures.py`)

### Figure 1: Cross-Architecture Performance Portability Cascade, Efficiency Matrix & Scope Ablation
![Figure 1: Cross-Architecture Performance Portability Overview](figures/fig1_portability_overview.svg)

### Figure 2: `portable-cpp-v1` Native-Baseline Qualification & Multi-Node MPI Scaling
![Figure 2: Campaign Qualification and MPI Scaling](figures/fig2_campaign_mpi_scaling.svg)

### Figure 3: Replicate Runtime Dispersion, PCIe Transfer Penalty & Multi-Axis Portability Profiles
![Figure 3: Runtime Dispersion, Transfer Penalty, and Portability Radar](figures/fig3_tradeoff_radar_distributions.svg)

---

## Repository Structure

```text
.
├── analysis.py                     # CLI & module for cross-device Performance Portability (PP)
├── campaign_audit.py               # CLI & module for portable-cpp-v1 provenance audit & MPI scaling
├── figures.py                      # Matplotlib vector PDF/SVG/PNG figure generator (Elsevier/IEEE style)
├── figures/                        # Vector PDF, SVG, and 300-DPI PNG composite paper figures
├── notebook.ipynb                  # End-to-end Jupyter notebook running both workflows
├── benchmarks_all_fields.csv       # 1,460-row multi-CPU/GPU CSV dataset covering all 10 PP fields
├── sample_campaign_records.jsonl   # 61-record schema-valid campaign JSONL (single-GPU + MPI strong/weak scaling)
├── schema/
│   ├── campaign_config.json        # portable-cpp-v1 experimental protocol & sampling rules
│   └── results.schema.json         # JSON Schema (2020-12) for process-level benchmark records
├── requirements.txt                # Dependencies: numpy, pandas, matplotlib
└── ABOUT.md                        # Detailed metric definitions, validation rules, and limits
```

---

## Quick Start

### 1. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Tool 1: Cross-Device Performance Portability (`analysis.py`)

Compute harmonic-mean $\text{PP} = |D| / \sum_{d \in D} \frac{1}{E(a,d)}$ across CPUs and GPUs and export CSVs + vector SVG figures:

```bash
python analysis.py benchmarks_all_fields.csv --outdir results --svg
```

Explore missing-data policies (`strict`, `zero`, `available`) or target hardware/precision subsets:

```bash
# Available-case policy (ranks SYCL over observed cells despite missing MI300X Stencil3D)
python analysis.py benchmarks_all_fields.csv --policy available --outdir results

# GPU-only subset at fp32 (Triton jumps to Rank 1 at 100% PP)
python analysis.py benchmarks_all_fields.csv \
  --devices "NVIDIA H100 SXM5 GPU" "AMD Instinct MI300X GPU" \
  --precisions fp32 \
  --outdir results
```

### 3. Tool 2: Campaign Provenance Audit & MPI Scaling (`campaign_audit.py`)

Validate SHA-256 provenance digests, numerical error tolerances (`max_scaled_error <= 1`), per-rank timing invariants, paired SLURM block ratios (`native_cuda / model`), and MPI strong/weak scaling curves:

```bash
python campaign_audit.py sample_campaign_records.jsonl \
  --attest-equivalence \
  --paired \
  --svg \
  --outdir campaign-results
```

Map 64-char hardware SHA-256 fingerprints to human-readable node labels with `--alias SHA256=LABEL`, or filter by `--workload {stencil,spmv,reduction}`, `--scaling {single,strong,weak}`, and `--site {cpu,nvidia_gpu,amd_gpu,intel_gpu}`.

### 4. Interactive Jupyter Notebook

Open `notebook.ipynb` in JupyterLab, VS Code, or Google Colab and run all cells to inspect both the cross-device $\text{PP}$ ranking tables and the MPI strong/weak scaling curves interactively.

---

## Metrics Summary

| Metric | Formula | Where Computed |
| :--- | :--- | :--- |
| **Tuple Efficiency** | $e(a,d,w) = \min_{a' \in S_{\text{ok}}} T(a',d,w) / T(a,d,w)$ | `analysis.py` |
| **Device Efficiency** | $E(a,d) = \left(\prod_{w} e(a,d,w)\right)^{1/\|W\|}$ | `analysis.py` |
| **Performance Portability** | $\text{PP}(a) = \|D\| / \sum_{d \in D} \frac{1}{E(a,d)}$ | `analysis.py` |
| **Native Baseline Ratio** | $\text{median}_b(T_{\text{native}, b}) / \text{median}_b(T_{\text{model}, b})$ (or paired block median) | `campaign_audit.py` |
| **MPI Strong Efficiency** | $T(1) / (P \cdot T(P))$ | `campaign_audit.py` |
| **MPI Weak Efficiency** | $T(1) / T(P)$ (constant work per rank) | `campaign_audit.py` |

See [ABOUT.md](ABOUT.md) for full schema validation rules, missingness semantics, and interpretation limits.
