#!/usr/bin/env python3
"""Compare performance portability (PP) across CPUs and GPUs from benchmark timings."""

import argparse
import html
import io
import itertools
import json
import os
import sys
import numpy as np
import pandas as pd

from workspace_paths import WorkspacePathError, report_file, workspace_path

STATE_MIXED_FAILURE = "mixed failure"
STATE_PARTIAL_MISSING = "partial missing"

FIELDS = [
    "implementation",
    "programming_model",
    "kernel",
    "device",
    "problem_size",
    "precision",
    "runtime",
    "status",
    "repeat",
    "workload",
]

ALIASES = {
    "implementation": ["implementation", "impl", "variant", "name"],
    "programming_model": ["programming_model", "model", "framework", "backend"],
    "kernel": ["kernel", "benchmark"],
    "device": ["device", "platform", "hardware"],
    "problem_size": ["problem_size", "size", "n"],
    "precision": ["precision", "dtype", "datatype"],
    "runtime": ["runtime_ms", "runtime", "time_ms", "time", "elapsed", "runtime_s"],
    "status": ["status", "state"],
    "repeat": ["repeat", "rep", "trial", "iteration"],
    "workload": ["workload", "context", "configuration"],
}


def guess_mapping(headers):
    lower_map = {str(h).lower(): str(h) for h in headers}
    out = {}
    for field in FIELDS:
        matched = ""
        for alias in ALIASES[field]:
            if alias in lower_map:
                matched = lower_map[alias]
                break
        out[field] = matched
    return out


def _esc(val):
    return html.escape(str(val), quote=True)


def _pct(val):
    return "Unknown" if val is None else f"{val * 100:.1f}%"


def render_svg(result, kind="heatmap"):
    candidates = result["candidates"]
    devices = result["devices"]
    width = 1000
    height = 140 + max(len(candidates) * 65, 240)
    body = []

    if kind == "heatmap":
        left = 250
        cw = (width - left - 30) / max(len(devices), 1)
        for j, dev in enumerate(devices):
            body.append(
                f'<text x="{left + j * cw + cw / 2:.1f}" y="70" text-anchor="middle" font-size="12">{_esc(dev)}</text>'
            )
        eff_lookup = {(r["implementation"], r["device"]): r["efficiency"] for r in result["device_rows"]}
        for i, cand in enumerate(candidates):
            body.append(f'<text x="12" y="{111 + i * 65}" font-size="13">{_esc(cand)}</text>')
            for j, dev in enumerate(devices):
                val = eff_lookup.get((cand, dev))
                color = "#e5e7eb" if val is None else f"hsl(195,55%,{95 - 55 * val:.1f}%)"
                label = "Missing" if val is None else _pct(val)
                body.append(
                    f'<rect x="{left + j * cw:.1f}" y="{85 + i * 65}" width="{cw - 4:.1f}" height="58" rx="4" fill="{color}"/>'
                    f'<text x="{left + j * cw + cw / 2:.1f}" y="{119 + i * 65}" text-anchor="middle" font-size="15">{label}</text>'
                )
        title = "Relative efficiency by device"
    else:
        for i, row in enumerate(result["scores"]):
            pp_val = row["portability"] or 0.0
            rank_str = row["rank"] if row["rank"] is not None else "—"
            body.append(
                f'<text x="12" y="{105 + i * 65}" font-size="13">{_esc(row["implementation"])}</text>'
                f'<rect x="255" y="{85 + i * 65}" width="{pp_val * 560:.1f}" height="32" rx="3" fill="#318ba5"/>'
                f'<text x="{265 + pp_val * 560:.1f}" y="{106 + i * 65}" font-size="13">{_pct(row["portability"])} · rank {rank_str}</text>'
            )
        title = "Performance portability ranking"

    synth_note = "SYNTHETIC — ILLUSTRATIVE ONLY" if result.get("synthetic") else ""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        f'<rect width="100%" height="100%" fill="white"/>'
        f'<g font-family="sans-serif" fill="#292720">'
        f'<text x="12" y="28" font-size="20">{title}</text>'
        f'<text x="12" y="49" font-size="12">{_esc(result["source"])} · {_esc(result["policy"])} missing policy · {_esc(result["aggregate"])} runtime</text>'
        f'{"".join(body)}'
        f'<text x="12" y="{height - 15}" font-size="12">Observed-best reference within selected implementations; conditional on exact workload strata. {synth_note}</text>'
        f"</g></svg>"
    )


def _read_benchmarks(path, ext):
    with path.open("rb") as raw:
        signature = raw.read(4096).lstrip()
        if signature.startswith((b"%PDF-", b"PK\x03\x04")) or b"\x00" in signature:
            raise ValueError(
                "This file contains a document or binary data, not a benchmark timing table. Export measurements as UTF-8 CSV, TSV or JSON."
            )
        raw.seek(0)
        with io.TextIOWrapper(raw, encoding="utf-8-sig") as stream:
            if ext in {".jsonl", ".ndjson"}:
                records = []
                for line_number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"Invalid JSON on JSONL/NDJSON line {line_number}. Each nonempty line must contain one complete JSON object. No rows were analyzed."
                        ) from exc
                    if not isinstance(row, dict):
                        raise ValueError(
                            f"JSONL/NDJSON line {line_number} must be a row object, not an array, null or scalar. No rows were analyzed."
                        )
                    records.append(row)
                    if len(records) > 200000:
                        raise ValueError("At most 200,000 input rows are supported; split this benchmark collection.")
                return pd.DataFrame(records)
            if ext == ".json":
                obj = json.load(stream)
                if isinstance(obj, dict):
                    obj = obj.get("results", obj.get("benchmarks", obj.get("data")))
                if not isinstance(obj, list):
                    raise ValueError("JSON must be an array of row objects, or an object containing results, benchmarks, or data.")
                return pd.DataFrame(obj)
            return pd.read_csv(stream, sep=None, engine="python", dtype=str, keep_default_na=False)


def _wide_timing_parts(name):
    stem, _, unit = name.rpartition("_")
    if unit.lower() not in {"s", "ms", "us", "ns"} or "\n" in name:
        return None
    # The first delimiter follows a nonempty implementation. The kernel can contain underscores.
    delimiter = stem.find("_", 1)
    if delimiter == -1 or delimiter == len(stem) - 1:
        return None
    return stem[:delimiter], stem[delimiter + 1:], unit


def run_analysis(p, outdir, benchmarks_path=None, write_svg=False, *, workspace=None):
    outdir = workspace_path(outdir, workspace)
    outdir.mkdir(parents=True, exist_ok=True)
    result = {}
    try:
        if p.get("useDemoData", True):
            records = []
            for ii, impl in enumerate(["Kokkos", "SYCL", "OpenMP", "CUDA"]):
                for di, dev in enumerate(["AMD EPYC CPU", "Intel Xeon CPU", "NVIDIA A100 GPU", "AMD MI250 GPU"]):
                    for ki, kernel in enumerate(["Triad", "Stencil"]):
                        for size in ["1048576", "16777216"]:
                            unsupported = (impl == "OpenMP" and di > 1) or (impl == "CUDA" and di != 2)
                            if impl == "SYCL" and di == 3 and kernel == "Stencil":
                                continue
                            base = [18, 23, 2.7, 3.1][di] * (1 if size == "1048576" else 12) * (1 if ki == 0 else 2.2)
                            factor = [
                                [1.12, 1.08, 1.20, 1.10],
                                [1.2, 1.04, 1.12, 1.22],
                                [1, 1, 1, 1],
                                [1, 1, 1, 1],
                            ][ii][di]
                            for rep, noise in enumerate([0.96, 1.0, 1.05, 0.99], 1):
                                records.append(
                                    dict(
                                        implementation=impl,
                                        programming_model=impl,
                                        kernel=kernel,
                                        device=dev,
                                        problem_size=size,
                                        precision="fp64",
                                        runtime_ms=None if unsupported else base * factor * noise,
                                        status="unsupported" if unsupported else "ok",
                                        repeat=rep,
                                        workload="standard-v1",
                                    )
                                )
            df = pd.DataFrame(records)
            source = "Synthetic example — illustrative only; not measured hardware results"
        else:
            path = workspace_path(benchmarks_path, workspace) if benchmarks_path else None
            if path is None or not path.is_file():
                raise ValueError("Select a benchmark file or the synthetic example.")
            source = os.path.basename(benchmarks_path)
            ext = os.path.splitext(source)[1].lower()
            if ext not in [".csv", ".tsv", ".json", ".jsonl", ".ndjson"]:
                raise ValueError(
                    "Unsupported benchmark input: "
                    + (ext or "unknown file type")
                    + ". Provide CSV, TSV, JSON or JSONL/NDJSON measurements, not a PDF/document."
                )
            df = _read_benchmarks(path, ext)

        if len(df) == 0:
            raise ValueError("The input contains no data rows.")
        if len(df) > 200000:
            raise ValueError("At most 200,000 input rows are supported; split this benchmark collection.")
        df.columns = [str(x).strip() for x in df.columns]
        input_row_count = len(df)
        guessed = guess_mapping(df.columns)
        raw_mapping = p.get("mapping") or {}
        mapping = {k: raw_mapping.get(k) or guessed.get(k, "") for k in FIELDS} if p.get("autoMap", False) else dict(raw_mapping)

        wide_columns = [(name, parts) for name in df.columns if (parts := _wide_timing_parts(name))]
        canonical_runtime = any(
            name.lower() in ["runtime_ms", "runtime", "time_ms", "time", "elapsed", "runtime_s"] for name in df.columns
        )
        wide_mode = not p.get("useDemoData", True) and (
            p.get("layout", "auto") == "wide"
            or (p.get("layout", "auto") != "long" and not canonical_runtime and bool(wide_columns))
        )
        if wide_mode:
            selected = p.get("wideTimings", [])
            timings = [(name, parts) for name, parts in wide_columns if not selected or name in selected]
            if not timings:
                raise ValueError("No selected timing columns match implementation_kernel_unit, for example AoS_Jacobi_ms.")
            size_column = mapping.get("problem_size")
            if not size_column or size_column not in df:
                raise ValueError("Choose the problem size column for the wide timing table, for example N.")
            device = str(p.get("wideDevice", "")).strip()
            precision = str(p.get("widePrecision", "")).strip()
            if not device or not precision:
                raise ValueError(
                    "Declare the actual common device/platform and precision for this wide timing table. These metadata cannot be inferred from runtimes."
                )
            if len(df) * len(timings) > 200000:
                raise ValueError("Wide reshaping exceeds 200,000 measurements. Select fewer timing columns or rows.")
            records = []
            for source_index, row in df.iterrows():
                for name, (implementation, kernel, unit) in timings:
                    raw = row[name]
                    absent = raw is None or str(raw).strip().lower() in ["", "na", "n/a", "nan", "null", "none"]
                    try:
                        runtime_ms = (
                            None
                            if absent
                            else float(raw) * {"s": 1000.0, "ms": 1.0, "us": 0.001, "ns": 0.000001}[unit.lower()]
                        )
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            f"Wide timing column {name}, source row {source_index + 2}, contains a non-numeric runtime. Use an NA marker for unknown measurements."
                        ) from exc
                    records.append(
                        dict(
                            implementation=implementation,
                            programming_model="",
                            kernel=kernel,
                            device=device,
                            problem_size=row[size_column],
                            precision=precision,
                            runtime_ms=runtime_ms,
                            status="missing" if absent else "ok",
                            repeat="",
                            workload="",
                        )
                    )
            df = pd.DataFrame(records)

        if p.get("useDemoData", True) or wide_mode:
            mapping = {
                k: k
                for k in [
                    "implementation",
                    "programming_model",
                    "kernel",
                    "device",
                    "problem_size",
                    "precision",
                    "status",
                    "repeat",
                    "workload",
                ]
            }
            mapping["runtime"] = "runtime_ms"

        for field in ["implementation", "kernel", "device", "problem_size", "runtime"]:
            if not mapping.get(field) or mapping[field] not in df:
                raise ValueError("Map the required column: " + field)

        def col(key, default=""):
            name = mapping.get(key)
            if name and name in df:
                return df[name]
            return pd.Series([default] * len(df), index=df.index)

        canonical = pd.DataFrame({k: col(k) for k in FIELDS})
        if not mapping.get("precision"):
            fixed = str(p.get("fixedPrecision", "")).strip()
            if not fixed:
                raise ValueError("Map precision, or explicitly declare the common precision of this entire file.")
            canonical["precision"] = fixed

        for k in [
            "implementation",
            "programming_model",
            "kernel",
            "device",
            "problem_size",
            "precision",
            "status",
            "repeat",
            "workload",
        ]:
            canonical[k] = canonical[k].fillna("").astype(str).str.strip()

        for k in ["implementation", "kernel", "device", "problem_size", "precision"]:
            bad = canonical[k].eq("")
            if bad.any():
                raise ValueError(f"{int(bad.sum())} rows have empty {k}; all identity fields must be populated.")

        # Optional JSON arrays are explicit replicate lists, not an average supplied by the tool.
        canonical["runtime"] = canonical["runtime"].apply(lambda v: v if isinstance(v, list) else [v])
        canonical = canonical.explode("runtime", ignore_index=True)

        status_map = {
            "": "ok",
            "ok": "ok",
            "success": "ok",
            "passed": "ok",
            "pass": "ok",
            "failed": "failed",
            "failure": "failed",
            "error": "failed",
            "timeout": "failed",
            "oom": "failed",
            "unsupported": "unsupported",
            "not_supported": "unsupported",
            "missing": "missing",
            "not_run": "missing",
        }
        raw_status = canonical.status.str.lower()
        unknown = sorted(set(raw_status) - set(status_map))
        if unknown:
            raise ValueError(
                "Status is mapped to column "
                + repr(mapping.get("status"))
                + ", which contains non-status values: "
                + ", ".join(unknown[:5])
                + ". Choose the actual status column or set Status to Not provided. Numeric memory sizes and runtimes are not statuses; no records were reclassified."
            )
        canonical["status"] = raw_status.map(status_map)
        canonical["runtime"] = pd.to_numeric(canonical.runtime, errors="coerce")
        invalid = canonical.status.eq("ok") & (~np.isfinite(canonical.runtime) | canonical.runtime.le(0))
        if invalid.any():
            raise ValueError(
                f"{int(invalid.sum())} successful rows have non-positive or non-numeric runtime. Set failed/unsupported/missing explicitly, never encode failure as zero."
            )

        # Wide columns already encode units and have been converted to milliseconds.
        unit_scale = (
            1.0
            if p.get("useDemoData", True) or wide_mode
            else {"s": 1000.0, "ms": 1.0, "us": 0.001, "ns": 0.000001}[p.get("unit", "ms")]
        )
        canonical["runtime"] = canonical.runtime * unit_scale
        canonical["candidate"] = canonical["implementation"] + canonical["programming_model"].apply(
            lambda x: " / " + x if x else ""
        )
        same = canonical["implementation"].eq(canonical["programming_model"])
        canonical.loc[same, "candidate"] = canonical.loc[same, "implementation"]

        filters = p.get("filters", {})
        full = canonical.copy()
        for field in ["kernel", "problem_size", "precision", "candidate"]:
            chosen = filters.get(field, [])
            if chosen:
                full = full[full[field].isin(chosen)]
        if full.empty:
            raise ValueError("No records match the chosen comparison subset.")

        devices_all = sorted(full.device.unique().tolist())
        devices = [d for d in devices_all if not filters.get("device") or d in filters["device"]]
        if not devices:
            raise ValueError("No target devices remain.")

        candidates = sorted(full.candidate.unique().tolist())
        cohort_cols = ["kernel", "problem_size", "precision", "workload"]
        cohorts = sorted(set(map(tuple, full[cohort_cols].to_numpy())))
        if len(candidates) * len(devices_all) * len(cohorts) > 30000:
            raise ValueError("Comparison grid exceeds 30,000 cells. Narrow kernels, sizes, precision, or implementations.")

        agg = np.median if p.get("aggregate", "median") == "median" else np.mean
        grouped = {}
        duplicate_repeat = 0
        for key, g in full.groupby(["candidate", "device"] + cohort_cols, sort=False, dropna=False):
            values = g.loc[g.status.eq("ok"), "runtime"].to_numpy(dtype=float)
            fail = g.status.isin(["failed", "unsupported"]).any()
            missing = g.status.eq("missing").any()
            state = (
                (STATE_MIXED_FAILURE if len(values) else ("failed" if g.status.eq("failed").any() else "unsupported"))
                if fail
                else ("ok" if len(values) else "missing")
            )
            if missing and len(values) and not fail:
                state = STATE_PARTIAL_MISSING
            ids = g.loc[g["repeat"].ne(""), "repeat"]
            duplicate_repeat += int(ids.duplicated().sum())
            grouped[key] = dict(
                values=values,
                state=state,
                n=len(values),
                failures=int(g.status.isin(["failed", "unsupported"]).sum()),
                missing=int(g.status.eq("missing").sum()),
                runtime=float(agg(values)) if len(values) else None,
            )

        def lookup(c, d, w):
            return grouped.get(
                (c, d) + w, dict(values=np.array([]), state="missing", n=0, failures=0, missing=0, runtime=None)
            )

        runtime = {k: v["runtime"] for k, v in grouped.items()}

        def calc(times):
            best = {}
            for d, w in itertools.product(devices_all, cohorts):
                vals = [times.get((c, d) + w) for c in candidates if lookup(c, d, w)["state"] == "ok"]
                vals = [x for x in vals if x is not None]
                best[(d, w)] = min(vals) if vals else None
            e = {}
            for c, d, w in itertools.product(candidates, devices_all, cohorts):
                g = lookup(c, d, w)
                t = times.get((c, d) + w)
                e[(c, d) + w] = (
                    0.0
                    if g["state"] in ["failed", "unsupported", STATE_MIXED_FAILURE]
                    else (best[(d, w)] / t if g["state"] == "ok" and t is not None and best[(d, w)] is not None else None)
                )
            policy = p.get("missingPolicy", "strict")

            def combine(vals, harmonic=False):
                if any(x is None for x in vals):
                    if policy == "strict":
                        return None
                    if policy == "zero":
                        vals = [0.0 if x is None else x for x in vals]
                    else:
                        vals = [x for x in vals if x is not None]
                if not vals:
                    return None
                if any(x <= 0.0 for x in vals):
                    return 0.0
                return float(len(vals) / sum(1 / x for x in vals)) if harmonic else float(np.exp(np.mean(np.log(vals))))

            de = {(c, d): combine([e[(c, d) + w] for w in cohorts]) for c, d in itertools.product(candidates, devices_all)}
            pp = {c: combine([de[(c, d)] for d in devices], True) for c in candidates}
            pp_all = {c: combine([de[(c, d)] for d in devices_all], True) for c in candidates}
            baseline = p.get("baseline")
            if baseline not in candidates:
                baseline = candidates[0]
            speeds = {}
            matched = {}
            for c in candidates:
                vals = []
                for d, w in itertools.product(devices, cohorts):
                    if lookup(c, d, w)["state"] == "ok" and lookup(baseline, d, w)["state"] == "ok":
                        a, b = times.get((baseline, d) + w), times.get((c, d) + w)
                        if a is not None and b is not None:
                            vals.append(a / b)
                matched[c] = len(vals)
                speeds[c] = float(np.exp(np.mean(np.log(vals)))) if vals else None
            return e, de, pp, pp_all, speeds, matched, baseline

        e, de, pp, pp_all, speeds, matched, baseline = calc(runtime)
        boot_n = int(p.get("bootstrap", 200))
        rng = np.random.default_rng(20261116)
        boot_pp = {c: [] for c in candidates}
        boot_speed = {c: [] for c in candidates}
        boot_de = {(c, d): [] for c, d in itertools.product(candidates, devices)}
        boot_rt = {k: [] for k in grouped}
        has_repeats = any(g["n"] > 1 for g in grouped.values())
        if has_repeats and boot_n:
            for _ in range(boot_n):
                bt = {
                    k: (float(agg(rng.choice(g["values"], size=g["n"], replace=True))) if g["n"] else None)
                    for k, g in grouped.items()
                }
                _, bd, bp, _, bs, _, _ = calc(bt)
                for c in candidates:
                    if bp[c] is not None:
                        boot_pp[c].append(bp[c])
                    if bs[c] is not None:
                        boot_speed[c].append(bs[c])
                for k in boot_de:
                    if bd[k] is not None:
                        boot_de[k].append(bd[k])
                for k in grouped:
                    if bt[k] is not None:
                        boot_rt[k].append(bt[k])

        def ci(vals, eligible=True):
            return [float(x) for x in np.quantile(vals, [0.025, 0.975])] if vals and eligible else [None, None]

        def ranks(score_dict):
            # Competition ranks: equal scores share a rank; unknown scores stay unranked.
            return {
                c: (
                    1 + sum(v is not None and v > score_dict[c] + 1e-12 for v in score_dict.values())
                    if score_dict[c] is not None
                    else None
                )
                for c in candidates
            }

        selected_ranks, all_ranks = ranks(pp), ranks(pp_all)
        scores = []
        device_rows = []
        cell_rows = []
        for c in candidates:
            relevant = [lookup(c, d, w) for d, w in itertools.product(devices, cohorts)]
            repeat_evidence = any(g["n"] > 1 and g["state"] == "ok" for g in relevant)
            lo, hi = ci(boot_pp[c], repeat_evidence)
            sl, sh = ci(
                boot_speed[c],
                repeat_evidence or any(lookup(baseline, d, w)["n"] > 1 for d, w in itertools.product(devices, cohorts)),
            )
            scores.append(
                dict(
                    implementation=c,
                    portability=pp[c],
                    ci_low=lo,
                    ci_high=hi,
                    rank=selected_ranks[c],
                    all_devices_rank=all_ranks[c],
                    rank_change=(
                        all_ranks[c] - selected_ranks[c]
                        if selected_ranks[c] is not None and all_ranks[c] is not None
                        else None
                    ),
                    all_devices_portability=pp_all[c],
                    speedup=speeds[c],
                    speedup_ci_low=sl,
                    speedup_ci_high=sh,
                    matched_pairs=matched[c],
                    expected_pairs=len(relevant),
                    ok=sum(g["state"] == "ok" for g in relevant),
                    missing=sum(g["state"] in ["missing", STATE_PARTIAL_MISSING] for g in relevant),
                    failure=sum(g["state"] in ["failed", "unsupported", STATE_MIXED_FAILURE] for g in relevant),
                )
            )
            for d in devices:
                dl, dh = ci(boot_de[(c, d)], any(lookup(c, d, w)["n"] > 1 and lookup(c, d, w)["state"] == "ok" for w in cohorts))
                device_rows.append(dict(implementation=c, device=d, efficiency=de[(c, d)], ci_low=dl, ci_high=dh))
                for w in cohorts:
                    g = lookup(c, d, w)
                    rl, rh = ci(boot_rt.get((c, d) + w, []), g["n"] > 1)
                    cell_rows.append(
                        dict(
                            implementation=c,
                            device=d,
                            kernel=w[0],
                            problem_size=w[1],
                            precision=w[2],
                            workload=w[3],
                            state=g["state"],
                            runtime_ms=g["runtime"],
                            n=g["n"],
                            failures=g["failures"],
                            missing_records=g["missing"],
                            runtime_ci_low=rl,
                            runtime_ci_high=rh,
                            efficiency=e[(c, d) + w],
                        )
                    )

        scores.sort(key=lambda r: (r["portability"] is None, -(r["portability"] or 0), r["implementation"]))
        warnings = []
        if wide_mode:
            warnings.append(
                "Wide timing columns were reshaped using their unit suffixes; memory and supplied speedup columns were excluded. NA cells mean unknown, not unsupported. Device and precision are user declarations. A single supplied device is not evidence of portability across hardware."
            )
        if duplicate_repeat:
            warnings.append(
                f"{duplicate_repeat} duplicate nonempty repeat IDs within groups. Rows remain independent observations; check for accidental duplicates."
            )
        if any(r["missing"] for r in scores):
            warnings.append(
                "Missing workload–device cells exist. Strict policy leaves affected portability scores undefined; available-case scores are not comparable on identical coverage."
            )
        if any(g["state"] == STATE_MIXED_FAILURE for g in grouped.values()):
            warnings.append("Some groups mix successful and failed attempts; they receive zero efficiency conservatively.")
        if any(g["state"] == STATE_PARTIAL_MISSING for g in grouped.values()):
            warnings.append("Some groups include explicit missing attempts and successful attempts; treated as unknown, not fully supported.")
        if not mapping.get("workload"):
            warnings.append(
                "No extra workload context mapped. Ensure algorithms, input data, compiler options and timing scope are equivalent within kernel/size/precision."
            )
        if not has_repeats:
            warnings.append("No repeated measurements: uncertainty intervals are unavailable.")

        result = dict(
            source=source,
            inputPath=None if p.get("useDemoData", True) else str(benchmarks_path or ""),
            synthetic=p.get("useDemoData", True),
            scores=scores,
            devices=devices,
            all_devices=devices_all,
            candidates=candidates,
            cohorts=len(cohorts),
            baseline=baseline,
            device_rows=device_rows,
            cells=cell_rows,
            warnings=warnings,
            bootstrap=boot_n if has_repeats else 0,
            policy=p.get("missingPolicy", "strict"),
            aggregate=p.get("aggregate", "median"),
            input_rows=input_row_count,
            input_layout="wide" if wide_mode else "long",
            measurements=len(canonical),
            settings=p,
        )
        with report_file(outdir, "ranking.csv") as stream:
            pd.DataFrame(scores).to_csv(stream, index=False)
        with report_file(outdir, "device_efficiency.csv") as stream:
            pd.DataFrame(device_rows).to_csv(stream, index=False)
        with report_file(outdir, "workload_measurements.csv") as stream:
            pd.DataFrame(cell_rows).to_csv(stream, index=False)
        if write_svg:
            with report_file(outdir, "relative_efficiency.svg") as sf:
                sf.write(render_svg(result, "heatmap"))
            with report_file(outdir, "portability_ranking.svg") as sf:
                sf.write(render_svg(result, "ranking"))
    except Exception as exc:
        result = {"error": f"{type(exc).__name__}: {exc}", "settings": p}

    with report_file(outdir, "results.json") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    return result


def _print_summary(res, outdir):
    if "error" in res:
        print(f"Error: {res['error']}", file=sys.stderr)
        sys.exit(1)
    print(f"Source       : {res['source']}")
    print(
        f"Scope        : {res['measurements']} measurements | {res['cohorts']} workload strata | "
        f"{len(res['devices'])}/{len(res['all_devices'])} target devices | {len(res['candidates'])} candidates"
    )
    print(
        f"Configuration: {res['aggregate']} summary | {res['policy']} missing policy | "
        f"baseline='{res['baseline']}' | bootstrap={res['bootstrap']}"
    )
    print("-" * 106)
    print(
        f"{'Rank':>4}  {'Implementation':<28}  {'PP':>9}  {'95% PP CI':<17}  "
        f"{'GM Speedup':>10}  {'Matched':>9}  {'OK/Miss/Fail'}"
    )
    print("-" * 106)
    for s in res["scores"]:
        rk = str(s["rank"]) if s["rank"] is not None else "—"
        pp_str = f"{s['portability'] * 100:.1f}%" if s["portability"] is not None else "Undefined"
        ci_str = (
            f"[{s['ci_low'] * 100:.1f}%, {s['ci_high'] * 100:.1f}%]"
            if s["ci_low"] is not None and s["ci_high"] is not None
            else "—"
        )
        sp_str = f"{s['speedup']:.3f}x" if s["speedup"] is not None else "—"
        mp_str = f"{s['matched_pairs']}/{s['expected_pairs']}"
        counts = f"{s['ok']}/{s['missing']}/{s['failure']}"
        print(
            f"{rk:>4}  {s['implementation']:<28}  {pp_str:>9}  {ci_str:<17}  "
            f"{sp_str:>10}  {mp_str:>9}  {counts}"
        )
    print("-" * 106)
    if res["warnings"]:
        print("Notes / Warnings:")
        for w in res["warnings"]:
            print(f"  * {w}")
    print(f"Outputs written to: {outdir}/")


def main():
    parser = argparse.ArgumentParser(
        description="Analyze CPU/GPU Performance Portability (PP) from imported benchmark timings."
    )
    parser.add_argument(
        "input",
        nargs="?",
        help="Path to CSV, TSV, JSON, or JSONL/NDJSON benchmark timings (omit with --demo for synthetic dataset).",
    )
    parser.add_argument("--demo", action="store_true", help="Run on the built-in synthetic 4-model x 4-device example.")
    parser.add_argument("-o", "--outdir", default="results", help="Output directory for CSV/JSON/SVG files (default: results).")
    parser.add_argument(
        "--policy",
        choices=["strict", "zero", "available"],
        default="strict",
        help="Missing-data policy: strict (default), zero (pessimistic), or available (omit unknowns).",
    )
    parser.add_argument(
        "--aggregate",
        choices=["median", "mean"],
        default="median",
        help="Repeat summary statistic: median (default) or mean.",
    )
    parser.add_argument("--bootstrap", type=int, default=200, help="Bootstrap resamples for 95%% CIs (default: 200; 0 to disable).")
    parser.add_argument("--baseline", default="", help="Candidate name for geometric-mean speedup baseline.")
    parser.add_argument("--unit", choices=["s", "ms", "us", "ns"], default="ms", help="Runtime unit for long-format inputs (default: ms).")
    parser.add_argument("--fixed-precision", default="", help="Uniform precision label if no precision column is mapped.")
    parser.add_argument("--layout", choices=["auto", "long", "wide"], default="auto", help="Input table layout (default: auto).")
    parser.add_argument("--wide-device", default="", help="Common device name (required for wide timing tables).")
    parser.add_argument("--wide-precision", default="", help="Common precision label (required for wide timing tables).")
    parser.add_argument("--devices", nargs="+", default=[], help="Subset of target devices to include in PP.")
    parser.add_argument("--kernels", nargs="+", default=[], help="Subset of kernels to include.")
    parser.add_argument("--sizes", nargs="+", default=[], help="Subset of problem sizes to include.")
    parser.add_argument("--precisions", nargs="+", default=[], help="Subset of precisions to include.")
    parser.add_argument("--candidates", nargs="+", default=[], help="Subset of implementation candidates to compare.")
    parser.add_argument("--map", action="append", default=[], metavar="FIELD=COLUMN", help="Explicit column mapping override, e.g. --map runtime=elapsed_ms.")
    parser.add_argument("--svg", action="store_true", help="Also export relative_efficiency.svg and portability_ranking.svg.")

    args = parser.parse_args()
    if not args.input and not args.demo:
        parser.error("Provide an input benchmark file (e.g. benchmarks_all_fields.csv) or pass --demo.")

    explicit_map = {}
    for item in args.map:
        if "=" not in item:
            parser.error(f"Invalid --map '{item}'; expected FIELD=COLUMN.")
        k, v = item.split("=", 1)
        explicit_map[k.strip()] = v.strip()

    params = {
        "useDemoData": bool(args.demo and not args.input),
        "autoMap": True,
        "mapping": explicit_map,
        "layout": args.layout,
        "wideDevice": args.wide_device,
        "widePrecision": args.wide_precision,
        "unit": args.unit,
        "fixedPrecision": args.fixed_precision,
        "aggregate": args.aggregate,
        "missingPolicy": args.policy,
        "baseline": args.baseline,
        "bootstrap": args.bootstrap,
        "filters": {
            "device": args.devices,
            "kernel": args.kernels,
            "problem_size": args.sizes,
            "precision": args.precisions,
            "candidate": args.candidates,
        },
    }
    try:
        res = run_analysis(params, args.outdir, benchmarks_path=args.input, write_svg=args.svg)
    except WorkspacePathError as exc:
        parser.error(str(exc))
    _print_summary(res, args.outdir)


if "params_json" in globals():
    result = run_analysis(json.loads(params_json), outdir, globals().get("benchmarks"))
elif __name__ == "__main__":
    main()
