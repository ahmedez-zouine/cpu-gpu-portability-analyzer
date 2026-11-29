#!/usr/bin/env python3
"""Audit portable-cpp-v1 campaign records, native-baseline ratios, and MPI strong/weak scaling."""

import argparse
import hashlib
import html
import json
import math
import os
import re
import sys
from datetime import datetime, timezone
import numpy as np
import pandas as pd

from workspace_paths import WorkspacePathError, report_file, workspace_path

HEX20_RE = re.compile(r"^[0-9a-f]{20}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

STATUSES = {
    "ok",
    "unsupported",
    "build_failed",
    "correctness_failed",
    "oom",
    "timeout",
    "runtime_failed",
    "not_run",
}

TOP_KEYS = {
    "schema_version",
    "campaign_id",
    "case_id",
    "block_id",
    "replicate_index",
    "status",
    "reason",
    "started_at_utc",
    "case",
    "provenance",
    "execution",
    "correctness",
    "warmup",
    "setup_seconds",
    "samples",
    "work",
}


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _finite_tree(x):
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return True
    if isinstance(x, (int, float)):
        return math.isfinite(float(x))
    if isinstance(x, list):
        return all(_finite_tree(v) for v in x)
    if isinstance(x, dict):
        return all(_finite_tree(v) for v in x.values())
    return False


def canonical_json(x):
    if isinstance(x, list):
        return "[" + ",".join(canonical_json(v) for v in x) + "]"
    if isinstance(x, dict):
        return "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + canonical_json(x[k]) for k in sorted(x.keys())) + "}"
    return json.dumps(x, ensure_ascii=False)


def digest_case(case_obj):
    c = dict(case_obj)
    c.pop("case_id", None)
    return hashlib.sha256(canonical_json(c).encode("utf-8")).hexdigest()[:20]


def _check_ref(obj, path_label, errs):
    if not isinstance(obj, dict) or set(obj.keys()) != {"path", "sha256"}:
        errs.append(f"{path_label} must be {{path, sha256}}")
        return
    if not isinstance(obj.get("path"), str) or not obj["path"]:
        errs.append(f"{path_label}.path must be a non-empty string")
    if not isinstance(obj.get("sha256"), str) or not HEX64_RE.match(obj["sha256"]):
        errs.append(f"{path_label}.sha256 must be 64 lowercase hex chars")


def validate_schema_record(r):
    """Enforces schema/results.schema.json (JSON Schema 2020-12) without external dependencies."""
    errs = []
    if not isinstance(r, dict):
        return ["/ record must be a JSON object"]
    missing = TOP_KEYS - set(r.keys())
    extra = set(r.keys()) - TOP_KEYS
    if missing:
        errs.append("missing required keys: " + ", ".join(sorted(missing)))
    if extra:
        errs.append("unexpected top-level keys: " + ", ".join(sorted(extra)))
    if errs:
        return errs

    if r["schema_version"] != "1.0":
        errs.append("/schema_version must be '1.0'")
    if r["campaign_id"] != "portable-cpp-v1":
        errs.append("/campaign_id must be 'portable-cpp-v1'")
    if not isinstance(r["case_id"], str) or not HEX20_RE.match(r["case_id"]):
        errs.append("/case_id must match ^[0-9a-f]{20}$")
    if not isinstance(r["block_id"], str) or not r["block_id"]:
        errs.append("/block_id must be a non-empty string")
    if not _is_int(r["replicate_index"]) or not (0 <= r["replicate_index"] <= 4):
        errs.append("/replicate_index must be an integer in 0..4")
    if r["status"] not in STATUSES:
        errs.append("/status is invalid")
    if not isinstance(r["started_at_utc"], str):
        errs.append("/started_at_utc must be an ISO-8601 string")
    else:
        try:
            datetime.fromisoformat(r["started_at_utc"].replace("Z", "+00:00"))
        except ValueError:
            errs.append("/started_at_utc is not valid date-time")
    if not isinstance(r["case"], dict):
        errs.append("/case must be an object")
    if not isinstance(r["samples"], list) or len(r["samples"]) > 20:
        errs.append("/samples must be an array of at most 20 items")

    if r["status"] == "ok":
        if r["reason"] is not None:
            errs.append("/reason must be null when status='ok'")
        if not _is_num(r["setup_seconds"]) or r["setup_seconds"] < 0:
            errs.append("/setup_seconds must be >= 0 when status='ok'")
        if isinstance(r["samples"], list):
            if len(r["samples"]) != 20:
                errs.append("/samples must contain exactly 20 items when status='ok'")
            for idx, s in enumerate(r["samples"]):
                req_s = {"sample_index", "inner_iterations", "elapsed_seconds", "per_rank_elapsed_seconds", "output_check_passed"}
                if not isinstance(s, dict) or set(s.keys()) != req_s:
                    errs.append(f"/samples/{idx} has invalid properties")
                    break
                if not _is_int(s["sample_index"]) or not (0 <= s["sample_index"] <= 19):
                    errs.append(f"/samples/{idx}/sample_index out of range")
                if not _is_int(s["inner_iterations"]) or not (1 <= s["inner_iterations"] <= 1000000):
                    errs.append(f"/samples/{idx}/inner_iterations out of range")
                if not _is_num(s["elapsed_seconds"]) or s["elapsed_seconds"] <= 0:
                    errs.append(f"/samples/{idx}/elapsed_seconds must be > 0")
                if (
                    not isinstance(s["per_rank_elapsed_seconds"], list)
                    or not s["per_rank_elapsed_seconds"]
                    or not all(_is_num(v) and v > 0 for v in s["per_rank_elapsed_seconds"])
                ):
                    errs.append(f"/samples/{idx}/per_rank_elapsed_seconds must be positive numbers")
                if s["output_check_passed"] is not True:
                    errs.append(f"/samples/{idx}/output_check_passed must be true")

        # provenance
        prov = r["provenance"]
        req_prov = {"matrix", "config", "hardware", "build_manifest", "input", "tuning_log", "binary_sha256", "source_commit"}
        if not isinstance(prov, dict) or set(prov.keys()) != req_prov:
            errs.append("/provenance missing required fields")
        else:
            for rk in ["matrix", "config", "hardware", "build_manifest", "input", "tuning_log"]:
                _check_ref(prov[rk], f"/provenance/{rk}", errs)
            if not isinstance(prov["binary_sha256"], str) or not HEX64_RE.match(prov["binary_sha256"]):
                errs.append("/provenance/binary_sha256 must be 64 hex chars")
            if not isinstance(prov["source_commit"], str) or not prov["source_commit"]:
                errs.append("/provenance/source_commit must be non-empty")

        # execution
        exe = r["execution"]
        req_exe = {
            "ranks",
            "device_ids",
            "placement",
            "communication_mode",
            "transfer_policy",
            "clock",
            "timer_resolution_seconds",
            "empty_bracket_seconds",
            "environment_ref",
            "slurm_job_id",
        }
        if not isinstance(exe, dict) or set(exe.keys()) != req_exe:
            errs.append("/execution missing required fields")
        else:
            if not _is_int(exe["ranks"]) or exe["ranks"] < 1:
                errs.append("/execution/ranks must be >= 1")
            if not isinstance(exe["device_ids"], list) or not all(isinstance(d, str) for d in exe["device_ids"]):
                errs.append("/execution/device_ids must be string array")
            if not isinstance(exe["placement"], str):
                errs.append("/execution/placement must be string")
            if exe["communication_mode"] not in {"none", "cpu_mpi", "gpu_aware_mpi", "host_staged_mpi"}:
                errs.append("/execution/communication_mode invalid")
            if exe["transfer_policy"] not in {"device_resident", "explicit_pinned", "explicit_pageable", "cpu_no_device_transfer"}:
                errs.append("/execution/transfer_policy invalid")
            if exe["clock"] != "monotonic_host_rank_max":
                errs.append("/execution/clock must be 'monotonic_host_rank_max'")
            if not _is_num(exe["timer_resolution_seconds"]) or exe["timer_resolution_seconds"] <= 0:
                errs.append("/execution/timer_resolution_seconds must be > 0")
            if not _is_num(exe["empty_bracket_seconds"]) or exe["empty_bracket_seconds"] < 0:
                errs.append("/execution/empty_bracket_seconds must be >= 0")
            _check_ref(exe["environment_ref"], "/execution/environment_ref", errs)
            if exe["slurm_job_id"] is not None and not isinstance(exe["slurm_job_id"], str):
                errs.append("/execution/slurm_job_id must be string or null")

        # correctness
        corr = r["correctness"]
        req_corr = {
            "pre_passed",
            "post_passed",
            "reference_precision_bits",
            "max_abs_error",
            "max_scaled_error",
            "max_relative_error",
            "tolerance_policy",
            "report_ref",
        }
        if not isinstance(corr, dict) or set(corr.keys()) != req_corr:
            errs.append("/correctness missing required fields")
        else:
            if corr["pre_passed"] is not True or corr["post_passed"] is not True:
                errs.append("/correctness pre_passed and post_passed must be true")
            if not _is_int(corr["reference_precision_bits"]) or corr["reference_precision_bits"] < 53:
                errs.append("/correctness/reference_precision_bits must be >= 53")
            if not _is_num(corr["max_abs_error"]) or corr["max_abs_error"] < 0:
                errs.append("/correctness/max_abs_error must be >= 0")
            if not _is_num(corr["max_scaled_error"]) or not (0 <= corr["max_scaled_error"] <= 1):
                errs.append("/correctness/max_scaled_error must be in [0, 1]")
            if corr["max_relative_error"] is not None and (not _is_num(corr["max_relative_error"]) or corr["max_relative_error"] < 0):
                errs.append("/correctness/max_relative_error must be >= 0 or null")
            if corr["tolerance_policy"] != "protocol-v1":
                errs.append("/correctness/tolerance_policy must be 'protocol-v1'")
            _check_ref(corr["report_ref"], "/correctness/report_ref", errs)

        # warmup
        warm = r["warmup"]
        req_warm = {"invocations", "elapsed_seconds", "minimum_met", "stable"}
        if not isinstance(warm, dict) or set(warm.keys()) != req_warm:
            errs.append("/warmup missing required fields")
        else:
            if not _is_int(warm["invocations"]) or warm["invocations"] < 0:
                errs.append("/warmup/invocations must be >= 0")
            if not _is_num(warm["elapsed_seconds"]) or warm["elapsed_seconds"] < 0:
                errs.append("/warmup/elapsed_seconds must be >= 0")
            if not isinstance(warm["minimum_met"], bool) or not isinstance(warm["stable"], bool):
                errs.append("/warmup minimum_met and stable must be booleans")

        # work
        work = r["work"]
        req_work = {
            "global_elements",
            "global_nnz",
            "useful_updates",
            "useful_flops_per_invocation",
            "input_bytes",
            "output_bytes",
            "peak_allocated_bytes_per_rank",
            "row_length_stats_ref",
        }
        if not isinstance(work, dict) or set(work.keys()) != req_work:
            errs.append("/work missing required fields")
        else:
            if not _is_int(work["global_elements"]) or work["global_elements"] < 1:
                errs.append("/work/global_elements must be >= 1")
            for opt_int in ["global_nnz", "useful_updates", "useful_flops_per_invocation"]:
                if work[opt_int] is not None and (not _is_int(work[opt_int]) or work[opt_int] < 0):
                    errs.append(f"/work/{opt_int} must be >= 0 or null")
            for req_int in ["input_bytes", "output_bytes"]:
                if not _is_int(work[req_int]) or work[req_int] < 0:
                    errs.append(f"/work/{req_int} must be >= 0")
            if (
                not isinstance(work["peak_allocated_bytes_per_rank"], list)
                or not work["peak_allocated_bytes_per_rank"]
                or not all(_is_int(v) and v >= 0 for v in work["peak_allocated_bytes_per_rank"])
            ):
                errs.append("/work/peak_allocated_bytes_per_rank must be non-negative int array")
            if work["row_length_stats_ref"] is not None:
                _check_ref(work["row_length_stats_ref"], "/work/row_length_stats_ref", errs)
    else:
        if not isinstance(r["reason"], str) or not r["reason"].strip():
            errs.append("/reason must be a non-empty string when status != 'ok'")
        if isinstance(r["samples"], list) and len(r["samples"]) > 0:
            errs.append("/samples must be empty when status != 'ok'")
        if r["setup_seconds"] is not None:
            errs.append("/setup_seconds must be null when status != 'ok'")

    return errs[:5]


def validate_semantics(r):
    """Enforces portable-cpp-v1 semantic invariants ported from engine.ts."""
    errs = []
    c = r["case"]
    req_case = [
        "implementation",
        "implementation_role",
        "site_role",
        "workload",
        "input_family",
        "precision",
        "timing_mode",
        "tuning_profile",
        "scaling",
        "nodes",
        "ranks",
        "devices_per_rank",
        "global_shape",
        "local_shape",
        "math_mode",
        "seed",
        "steps_per_invocation",
    ]
    for k in req_case:
        if c.get(k) is None or c.get(k) == "":
            errs.append(f"case.{k} is required")
    if errs:
        return errs

    if c["implementation_role"] not in {"portable", "host_baseline", "native_baseline"}:
        errs.append("Unknown implementation_role")
    if c["site_role"] not in {"cpu", "nvidia_gpu", "amd_gpu", "intel_gpu"}:
        errs.append("Unknown site_role")
    if c["workload"] not in {"stencil", "spmv", "reduction"}:
        errs.append("Unknown workload")
    if c["precision"] not in {"fp32", "fp64"}:
        errs.append("Unknown precision")
    if c["timing_mode"] not in {"resident", "transfer_inclusive"}:
        errs.append("Unknown timing mode")
    if c["tuning_profile"] not in {"default", "budgeted"}:
        errs.append("Unknown tuning profile")
    if c["scaling"] not in {"single", "strong", "weak"}:
        errs.append("Unknown scaling mode")
    if c.get("case_id") != r["case_id"] or c.get("campaign_id") != r["campaign_id"]:
        errs.append("Top-level and case identifiers differ")
    if not _is_int(c["ranks"]) or c["ranks"] < 1 or c["nodes"] != c["ranks"]:
        errs.append("Campaign requires one rank per node, with positive rank count")
    if not all(
        isinstance(arr, list) and len(arr) > 0 and all(_is_int(n) and n > 0 for n in arr)
        for arr in [c["global_shape"], c["local_shape"]]
    ):
        errs.append("Invalid global/local dimensions")
    if (c["scaling"] == "single") == bool(c.get("mpi_required")):
        errs.append("MPI flag conflicts with scaling scope")
    if c["scaling"] == "single" and c["ranks"] != 1:
        errs.append("Single-device case must use exactly one rank")
    if c["devices_per_rank"] != (0 if c["site_role"] == "cpu" else 1):
        errs.append("devices_per_rank conflicts with hardware role")

    g, loc, p = c["global_shape"], c["local_shape"], c["ranks"]
    if isinstance(g, list) and isinstance(loc, list) and _is_int(p) and p >= 1:
        if c["workload"] == "stencil":
            valid = len(g) == 3 and len(loc) == 3 and g[0] == loc[0] * p and g[1] == loc[1] and g[2] == loc[2]
        elif c["workload"] == "spmv":
            valid = len(g) == 2 and len(loc) == 2 and g[0] == g[1] and g[0] == loc[0] * p and g[1] == loc[1]
        else:
            valid = len(g) == 1 and len(loc) == 1 and g[0] == loc[0] * p
        if not valid:
            errs.append("Global/local shape does not match campaign rank decomposition")

    if c["math_mode"] != "strict":
        errs.append("Campaign accepts strict-math records only")
    if r["status"] != "ok":
        return errs

    if r["execution"]["ranks"] != c["ranks"]:
        errs.append("execution.ranks differs from case.ranks")
    if r["correctness"]["reference_precision_bits"] < (64 if c["precision"] == "fp64" else 53):
        errs.append("Insufficient independent-reference precision")
    if len(r["work"]["peak_allocated_bytes_per_rank"]) != c["ranks"]:
        errs.append("Per-rank memory vector length mismatch")
    if c["workload"] == "spmv" and (r["work"]["global_nnz"] is None or not r["work"]["row_length_stats_ref"]):
        errs.append("SpMV needs actual nnz and row statistics evidence")
    if any(s["sample_index"] != i for i, s in enumerate(r["samples"])):
        errs.append("Sample indices must be 0..19 in order")
    ks = {s["inner_iterations"] for s in r["samples"]}
    if len(ks) != 1 or (c["workload"] == "stencil" and r["samples"][0]["inner_iterations"] != 1):
        errs.append("Inconsistent batching, or stencil K is not one")
    for s in r["samples"]:
        if len(s["per_rank_elapsed_seconds"]) != c["ranks"]:
            errs.append("Per-rank sample vector length mismatch")
            break
        mx = max(s["per_rank_elapsed_seconds"])
        if abs(mx - s["elapsed_seconds"]) > max(1e-15, 1e-12 * mx):
            errs.append("Sample elapsed time is not the per-rank maximum")
            break

    if c["site_role"] == "cpu":
        if r["execution"]["device_ids"] or r["execution"]["transfer_policy"] != "cpu_no_device_transfer":
            errs.append("CPU device/transfer policy mismatch")
    else:
        if len(r["execution"]["device_ids"]) != c["ranks"] or len(set(r["execution"]["device_ids"])) != c["ranks"]:
            errs.append("GPU records require one unique device ID per rank")
        if c["timing_mode"] == "resident" and r["execution"]["transfer_policy"] != "device_resident":
            errs.append("Resident case has wrong transfer policy")
        if c["timing_mode"] == "transfer_inclusive" and r["execution"]["transfer_policy"] not in {
            "explicit_pinned",
            "explicit_pageable",
        }:
            errs.append("Transfer-inclusive case requires explicit copy policy")

    comm = r["execution"]["communication_mode"]
    if c["scaling"] == "single" and comm != "none":
        errs.append("Single-device case has MPI communication")
    if c["scaling"] != "single" and comm == "none":
        errs.append("Distributed case omits MPI communication")
    if c["site_role"] == "cpu" and c["scaling"] != "single" and comm != "cpu_mpi":
        errs.append("CPU distributed case must use cpu_mpi")

    return errs


def parse_records(text):
    cleaned = text.lstrip("\ufeff").strip()
    if not cleaned:
        raise ValueError("Input is empty.")
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict) and isinstance(obj.get("records"), list):
            return obj["records"]
        if isinstance(obj, dict):
            return [obj]
        raise ValueError("Top-level JSON must contain result objects.")
    except json.JSONDecodeError as orig_err:
        lines = [(ln, i + 1) for i, ln in enumerate(cleaned.splitlines()) if ln.strip()]
        if len(lines) >= 1:
            out = []
            for ln, num in lines:
                try:
                    row = json.loads(ln)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON/JSONL at line {num}: {exc}") from orig_err
                if not isinstance(row, dict):
                    raise ValueError(f"JSONL line {num} must be an object.")
                out.append(row)
            return out
        raise ValueError(f"Could not parse JSON/JSONL: {orig_err}") from orig_err


def parse_aliases(alias_items):
    mapping = {}
    errors = []
    for idx, line in enumerate(alias_items, 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if "=" not in s:
            errors.append(f"Alias {idx} must be full_sha256=label")
            continue
        h, label = [p.strip() for p in s.split("=", 1)]
        if not HEX64_RE.match(h) or not label:
            errors.append(f"Alias {idx} requires 64-char hex SHA-256 and non-empty label")
        elif h in mapping:
            errors.append(f"Duplicate alias hash on item {idx}")
        else:
            mapping[h] = label
    return mapping, errors


def process_times(r):
    if r["status"] != "ok":
        return []
    return [float(s["elapsed_seconds"]) / float(s["inner_iterations"]) for s in r["samples"]]


def process_median(r):
    t = process_times(r)
    return float(np.median(t)) if t else None


def block_medians(records):
    by_block = {}
    for r in records:
        pm = process_median(r)
        if pm is not None:
            by_block.setdefault(r["block_id"], []).append(pm)
    return {bid: float(np.median(vals)) for bid, vals in by_block.items()}


def time_estimate(records, draws=10000, seed=20261117):
    bmap = block_medians(records)
    vals = np.array(list(bmap.values()), dtype=float)
    if len(vals) == 0:
        return {"value": None, "low": None, "high": None, "n": 0}
    val = float(np.median(vals))
    if len(vals) < 2 or draws <= 0:
        return {"value": val, "low": None, "high": None, "n": len(vals)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(draws, len(vals)))
    medians = np.median(vals[idx], axis=1)
    lo, hi = np.quantile(medians, [0.025, 0.975])
    return {"value": val, "low": float(lo), "high": float(hi), "n": len(vals)}


def ratio_estimate(base_records, model_records, paired=False, draws=10000, seed=20261117):
    a = block_medians(base_records)
    b = block_medians(model_records)
    rng = np.random.default_rng(seed)
    if paired:
        shared = [k for k in a if k in b]
        if not shared:
            return None
        ratios = np.array([a[k] / b[k] for k in shared], dtype=float)
        val = float(np.median(ratios))
        if len(ratios) < 2 or draws <= 0:
            return {"value": val, "low": None, "high": None, "n": len(ratios)}
        idx = rng.integers(0, len(ratios), size=(draws, len(ratios)))
        dist = np.median(ratios[idx], axis=1)
        lo, hi = np.quantile(dist, [0.025, 0.975])
        return {"value": val, "low": float(lo), "high": float(hi), "n": len(ratios)}

    av = np.array(list(a.values()), dtype=float)
    bv = np.array(list(b.values()), dtype=float)
    if len(av) == 0 or len(bv) == 0:
        return None
    val = float(np.median(av) / np.median(bv))
    n_eff = min(len(av), len(bv))
    if n_eff < 2 or draws <= 0:
        return {"value": val, "low": None, "high": None, "n": n_eff}
    ia = rng.integers(0, len(av), size=(draws, len(av)))
    ib = rng.integers(0, len(bv), size=(draws, len(bv)))
    dist = np.median(av[ia], axis=1) / np.median(bv[ib], axis=1)
    lo, hi = np.quantile(dist, [0.025, 0.975])
    return {"value": val, "low": float(lo), "high": float(hi), "n": n_eff}


def target_name(r, alias_map):
    h = (r.get("provenance") or {}).get("hardware", {}).get("sha256")
    if not h:
        return "unknown-hardware"
    return alias_map.get(h, f"hardware-{h[:12]}")


def cell_key(r, alias_map):
    c = dict(r["case"])
    c.pop("case_id", None)
    c.pop("implementation", None)
    c.pop("implementation_role", None)
    prov = r.get("provenance") or {}
    exe = r.get("execution") or {}
    return canonical_json(
        {
            "case": c,
            "target": target_name(r, alias_map),
            "config": (prov.get("config") or {}).get("sha256"),
            "input": (prov.get("input") or {}).get("sha256"),
            "matrix": (prov.get("matrix") or {}).get("sha256"),
            "transfer": exe.get("transfer_policy"),
            "communication": exe.get("communication_mode"),
            "placement": exe.get("placement"),
        }
    )


def cell_label(r, alias_map):
    c = r["case"]
    shape = "x".join(str(x) for x in c["global_shape"])
    return (
        f"{c['workload']} · {c['input_family']} · {shape} · {c['precision']} · "
        f"{c['timing_mode']} · {c['tuning_profile']} · {c['scaling']} P={c['ranks']} · "
        f"{target_name(r, alias_map)}"
    )


def build_key(r):
    return f"{r['case']['implementation']} · {r['provenance']['binary_sha256'][:10]}"


def curve_key(r, alias_map):
    c = r["case"]
    p = c["ranks"]
    shape = [float(x) for x in c["global_shape"]]
    if c["scaling"] == "weak":
        shape[0] /= p
        if c["workload"] == "spmv":
            shape[1] /= p
    prov = r["provenance"]
    exe = r["execution"]
    return canonical_json(
        {
            "model": build_key(r),
            "site": c["site_role"],
            "target": target_name(r, alias_map),
            "workload": c["workload"],
            "family": c["input_family"],
            "precision": c["precision"],
            "timing": c["timing_mode"],
            "profile": c["tuning_profile"],
            "scaling": c["scaling"],
            "shape": shape,
            "math": c["math_mode"],
            "seed": c["seed"],
            "steps": c["steps_per_invocation"],
            "config": prov["config"]["sha256"],
            "matrix": prov["matrix"]["sha256"],
            "transfer": exe["transfer_policy"],
            "comm": exe["communication_mode"],
        }
    )


def _esc_xml(val):
    return html.escape(str(val), quote=True)


def render_scaling_svg(scaling_rows, source):
    series_names = sorted({r["series"] for r in scaling_rows})
    width, height = 960, 140 + max(len(series_names) * 120, 260)
    palette = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
    body = []
    for idx, sname in enumerate(series_names):
        pts = sorted([r for r in scaling_rows if r["series"] == sname], key=lambda x: x["ranks"])
        y_top = 80 + idx * 120
        color = palette[idx % len(palette)]
        body.append(f'<text x="16" y="{y_top}" font-size="14" font-weight="bold" fill="{color}">{_esc_xml(sname)}</text>')
        for j, pt in enumerate(pts):
            bx = 30 + j * 220
            eff = pt["parallel_efficiency"]
            eff_str = f"eff={eff * 100:.1f}%" if eff is not None else "eff=—"
            sp_str = f"speedup={pt['speedup']:.2f}x" if pt["speedup"] is not None else "speedup=—"
            body.append(
                f'<rect x="{bx}" y="{y_top + 12}" width="205" height="68" rx="5" fill="#F8FAFC" stroke="#CBD5E1"/>'
                f'<text x="{bx + 10}" y="{y_top + 33}" font-size="13" font-weight="bold">P={pt["ranks"]} ({_esc_xml(pt["mode"])})</text>'
                f'<text x="{bx + 10}" y="{y_top + 52}" font-size="12">{pt["time_ms"]:.3f} ms/inv</text>'
                f'<text x="{bx + 10}" y="{y_top + 70}" font-size="11.5" fill="#334155">{sp_str} · {eff_str}</text>'
            )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        f'<rect width="100%" height="100%" fill="white"/>'
        f'<g font-family="sans-serif" fill="#1E293B">'
        f'<text x="16" y="30" font-size="20">MPI Strong &amp; Weak Scaling Summary</text>'
        f'<text x="16" y="50" font-size="12" fill="#64748B">Source: {_esc_xml(source)} · 10,000-draw allocation-block bootstrap</text>'
        f'{"".join(body)}</g></svg>'
    )


def audit_campaign(
    input_path,
    outdir="campaign-results",
    attest_equivalence=False,
    paired=False,
    aliases_list=None,
    bootstrap_draws=10000,
    filters=None,
    write_svg=False,
    *,
    workspace=None,
):
    records_path = workspace_path(input_path, workspace)
    if not records_path.is_file():
        raise ValueError("Select a campaign records file.")
    outdir = workspace_path(outdir, workspace)
    outdir.mkdir(parents=True, exist_ok=True)
    filters = filters or {}
    alias_map, alias_errors = parse_aliases(aliases_list or [])

    with records_path.open(encoding="utf-8-sig") as f:
        text = f.read()

    source = os.path.basename(input_path)
    raw_list = parse_records(text)
    if len(raw_list) > 100000:
        raise ValueError("Maximum 100,000 records per import.")

    accepted = []
    issues = []
    seen = set()

    for idx, r in enumerate(raw_list, 1):
        errs = []
        if not _finite_tree(r):
            errs.append("Non-finite number")
        errs.extend(validate_schema_record(r))
        if not errs:
            errs.extend(validate_semantics(r))
        if not errs:
            expected_id = digest_case(r["case"])
            if expected_id != r["case_id"]:
                errs.append(f"case_id SHA-256 digest mismatch (expected {expected_id})")
        hw_hash = ((r.get("provenance") or {}).get("hardware") or {}).get("sha256", "no-hardware") if isinstance(r, dict) else "no-hardware"
        ident = (
            r.get("case_id") if isinstance(r, dict) else None,
            r.get("block_id") if isinstance(r, dict) else None,
            r.get("replicate_index") if isinstance(r, dict) else None,
            hw_hash,
        )
        if not errs and ident in seen:
            errs.append("Duplicate process identity (case_id, block_id, replicate_index, hardware sha256)")

        if errs:
            issues.append(
                {
                    "record": idx,
                    "case_id": r.get("case_id", "—") if isinstance(r, dict) else "—",
                    "message": "; ".join(errs),
                }
            )
        else:
            seen.add(ident)
            accepted.append(r)

    def _keep(r):
        c = r["case"]
        for fk, ck in [
            ("workload", "workload"),
            ("precision", "precision"),
            ("timing", "timing_mode"),
            ("profile", "tuning_profile"),
            ("scaling", "scaling"),
            ("site", "site_role"),
        ]:
            wanted = filters.get(fk)
            if wanted and wanted != "all" and c[ck] != wanted:
                return False
        return True

    filtered = [r for r in accepted if _keep(r)]
    ok_records = [r for r in filtered if r["status"] == "ok"]

    # Process-level table
    process_rows = []
    for r in filtered:
        c = r["case"]
        t_times = process_times(r)
        p_med = process_median(r)
        iqr_ms = (float(np.quantile(t_times, 0.75) - np.quantile(t_times, 0.25)) * 1000.0) if t_times else None
        warm = r.get("warmup")
        process_rows.append(
            {
                "case_id": r["case_id"],
                "implementation": c["implementation"],
                "role": c["implementation_role"],
                "site_role": c["site_role"],
                "workload": c["workload"],
                "input_family": c["input_family"],
                "precision": c["precision"],
                "timing_mode": c["timing_mode"],
                "tuning_profile": c["tuning_profile"],
                "scaling": c["scaling"],
                "ranks": c["ranks"],
                "global_shape": "x".join(str(x) for x in c["global_shape"]),
                "target": target_name(r, alias_map),
                "block_id": r["block_id"],
                "replicate_index": r["replicate_index"],
                "status": r["status"],
                "time_ms": p_med * 1000.0 if p_med is not None else None,
                "iqr_ms": iqr_ms,
                "samples": len(r["samples"]),
                "max_scaled_error": (r.get("correctness") or {}).get("max_scaled_error"),
                "warmup_status": ("complete/stable" if warm["minimum_met"] and warm["stable"] else "flagged") if warm else "not_run",
                "reason": r["reason"] or "",
            }
        )

    # Matched comparison cells
    cells_by_key = {}
    for r in ok_records:
        cells_by_key.setdefault(cell_key(r, alias_map), []).append(r)

    comparison_rows = []
    for cell_recs in cells_by_key.values():
        label = cell_label(cell_recs[0], alias_map)
        models = {}
        for r in cell_recs:
            models.setdefault(build_key(r), []).append(r)
        natives = [
            (mname, mrs)
            for mname, mrs in models.items()
            if mrs[0]["case"]["implementation_role"] in {"native_baseline", "host_baseline"}
        ]
        native_name, native_recs = natives[0] if natives else ("", [])

        for mname, mrs in sorted(models.items()):
            t_est = time_estimate(mrs, draws=bootstrap_draws)
            ratio = None
            if attest_equivalence and native_recs:
                if mname == native_name:
                    ratio = {"value": 1.0, "low": None, "high": None, "n": t_est["n"]}
                else:
                    ratio = ratio_estimate(native_recs, mrs, paired=paired, draws=bootstrap_draws)
            comparison_rows.append(
                {
                    "cell": label,
                    "model": mname,
                    "implementation": mrs[0]["case"]["implementation"],
                    "role": mrs[0]["case"]["implementation_role"],
                    "processes": len(mrs),
                    "blocks": t_est["n"],
                    "time_ms": t_est["value"] * 1000.0 if t_est["value"] is not None else None,
                    "time_ci_low_ms": t_est["low"] * 1000.0 if t_est["low"] is not None else None,
                    "time_ci_high_ms": t_est["high"] * 1000.0 if t_est["high"] is not None else None,
                    "native_baseline": native_name or None,
                    "native_over_model": ratio["value"] if ratio else None,
                    "ratio_ci_low": ratio["low"] if ratio else None,
                    "ratio_ci_high": ratio["high"] if ratio else None,
                    "ratio_blocks": ratio["n"] if ratio else 0,
                }
            )

    # MPI Strong & Weak Scaling curves
    curves_by_key = {}
    for r in ok_records:
        if r["case"]["scaling"] != "single":
            curves_by_key.setdefault(curve_key(r, alias_map), []).append(r)

    scaling_rows = []
    for _, crecs in curves_by_key.items():
        c0 = crecs[0]["case"]
        sname = f"{build_key(crecs[0])} | {c0['workload']}/{c0['input_family']} | {c0['precision']} | {c0['scaling']} | {target_name(crecs[0], alias_map)}"
        by_p = {}
        for r in crecs:
            by_p.setdefault(r["case"]["ranks"], []).append(r)
        base_p1 = by_p.get(1, [])

        for p_ranks in sorted(by_p.keys()):
            prs = by_p[p_ranks]
            t_est = time_estimate(prs, draws=bootstrap_draws)
            sp_est = None
            if attest_equivalence and base_p1:
                if p_ranks == 1:
                    sp_est = {"value": 1.0, "low": None, "high": None, "n": t_est["n"]}
                else:
                    sp_est = ratio_estimate(base_p1, prs, paired=paired, draws=bootstrap_draws)
            mode = prs[0]["case"]["scaling"]
            eff_val = None
            eff_lo = None
            eff_hi = None
            if sp_est and sp_est["value"] is not None:
                denom = float(p_ranks) if mode == "strong" else 1.0
                eff_val = sp_est["value"] / denom
                eff_lo = sp_est["low"] / denom if sp_est["low"] is not None else None
                eff_hi = sp_est["high"] / denom if sp_est["high"] is not None else None

            scaling_rows.append(
                {
                    "series": sname,
                    "implementation": prs[0]["case"]["implementation"],
                    "mode": mode,
                    "ranks": p_ranks,
                    "global_shape": "x".join(str(x) for x in prs[0]["case"]["global_shape"]),
                    "processes": len(prs),
                    "blocks": t_est["n"],
                    "time_ms": t_est["value"] * 1000.0 if t_est["value"] is not None else None,
                    "time_ci_low_ms": t_est["low"] * 1000.0 if t_est["low"] is not None else None,
                    "time_ci_high_ms": t_est["high"] * 1000.0 if t_est["high"] is not None else None,
                    "speedup": sp_est["value"] if sp_est else None,
                    "parallel_efficiency": eff_val,
                    "efficiency_ci_low": eff_lo,
                    "efficiency_ci_high": eff_hi,
                }
            )

    report = {
        "source": source,
        "analyzed_at": datetime.now(timezone.utc).isoformat(),
        "submitted": len(raw_list),
        "accepted": len(accepted),
        "rejected": len(issues),
        "ok_records": len(ok_records),
        "flagged_warmup": sum(1 for r in ok_records if not (r["warmup"]["minimum_met"] and r["warmup"]["stable"])),
        "attested_equivalence": attest_equivalence,
        "paired_blocks": paired,
        "alias_errors": alias_errors,
        "issues": issues,
        "comparisons": comparison_rows,
        "scaling": scaling_rows,
    }

    with report_file(outdir, "filtered_processes.csv") as stream:
        pd.DataFrame(process_rows).to_csv(stream, index=False)
    with report_file(outdir, "comparison_cells.csv") as stream:
        pd.DataFrame(comparison_rows).to_csv(stream, index=False)
    with report_file(outdir, "scaling_curves.csv") as stream:
        pd.DataFrame(scaling_rows).to_csv(stream, index=False)
    with report_file(outdir, "import_report.json") as rf:
        json.dump(report, rf, indent=2)
    if write_svg and scaling_rows:
        with report_file(outdir, "campaign_scaling.svg") as sf:
            sf.write(render_scaling_svg(scaling_rows, source))

    return report


def _print_report(rep, outdir):
    print(f"Campaign Source : {rep['source']}")
    print(
        f"Audit Summary   : {rep['accepted']}/{rep['submitted']} accepted | "
        f"{rep['ok_records']} ok | {rep['rejected']} rejected | {rep['flagged_warmup']} warm-up flagged"
    )
    if rep["issues"]:
        print("\nRejected Records:")
        for iss in rep["issues"][:10]:
            print(f"  - Record #{iss['record']} (case {iss['case_id']}): {iss['message']}")

    if rep["comparisons"]:
        print("\n=== Matched Comparison Cells (Allocation-Block Medians) ===")
        current_cell = None
        for row in rep["comparisons"]:
            if row["cell"] != current_cell:
                current_cell = row["cell"]
                print(f"\nCell: {current_cell}")
                print(f"  {'Model · Binary':<26} {'Blocks':>6}  {'Median (ms)':>12}  {'95% Time CI (ms)':<21}  {'Native/Model':>12}  {'95% Ratio CI'}")
            ci_t = (
                f"[{row['time_ci_low_ms']:.3f}, {row['time_ci_high_ms']:.3f}]"
                if row["time_ci_low_ms"] is not None
                else "—"
            )
            eff = (
                f"{row['native_over_model']:.3f}x"
                if row["native_over_model"] is not None
                else ("(no baseline)" if not row["native_baseline"] else "(unattested)")
            )
            ci_r = (
                f"[{row['ratio_ci_low']:.3f}, {row['ratio_ci_high']:.3f}]"
                if row["ratio_ci_low"] is not None
                else "—"
            )
            print(
                f"  {row['model']:<26} {row['blocks']:>6}  {row['time_ms']:>12.4f}  {ci_t:<21}  {eff:>12}  {ci_r}"
            )

    if rep["scaling"]:
        print("\n=== MPI Strong & Weak Scaling Series ===")
        current_series = None
        for row in rep["scaling"]:
            if row["series"] != current_series:
                current_series = row["series"]
                print(f"\nSeries: {current_series}")
                print(f"  {'Ranks':>5}  {'Global Shape':<18}  {'Blocks':>6}  {'Time (ms)':>11}  {'Speedup':>9}  {'Efficiency':>11}  {'95% Eff CI'}")
            sp = f"{row['speedup']:.3f}x" if row["speedup"] is not None else "—"
            ef = f"{row['parallel_efficiency'] * 100:.1f}%" if row["parallel_efficiency"] is not None else "—"
            eci = (
                f"[{row['efficiency_ci_low'] * 100:.1f}%, {row['efficiency_ci_high'] * 100:.1f}%]"
                if row["efficiency_ci_low"] is not None
                else "—"
            )
            print(
                f"  {row['ranks']:>5}  {row['global_shape']:<18}  {row['blocks']:>6}  {row['time_ms']:>11.4f}  {sp:>9}  {ef:>11}  {eci}"
            )
    print(f"\nCampaign audit outputs written to: {outdir}/")


def main():
    parser = argparse.ArgumentParser(
        description="Validate portable-cpp-v1 campaign JSON/JSONL records, native ratios, and MPI scaling."
    )
    parser.add_argument("input", help="Path to portable-cpp-v1 JSON or JSONL file (e.g. sample_campaign_records.jsonl).")
    parser.add_argument("-o", "--outdir", default="campaign-results", help="Output directory (default: campaign-results).")
    parser.add_argument(
        "--attest-equivalence",
        action="store_true",
        help="Confirm hardware/numerical/timing equivalence to unlock native-relative ratios and normalized MPI scaling.",
    )
    parser.add_argument("--paired", action="store_true", help="Use paired SLURM allocation-block bootstrap ratios.")
    parser.add_argument("--alias", action="append", default=[], metavar="SHA256=LABEL", help="Map 64-char hardware SHA-256 to a readable label.")
    parser.add_argument("--draws", type=int, default=10000, help="Bootstrap draws (default: 10000).")
    parser.add_argument("--workload", default="all", choices=["all", "stencil", "spmv", "reduction"])
    parser.add_argument("--precision", default="all", choices=["all", "fp32", "fp64"])
    parser.add_argument("--scaling", default="all", choices=["all", "single", "strong", "weak"])
    parser.add_argument("--site", default="all", choices=["all", "cpu", "nvidia_gpu", "amd_gpu", "intel_gpu"])
    parser.add_argument("--svg", action="store_true", help="Export campaign_scaling.svg summary figure.")

    args = parser.parse_args()
    try:
        rep = audit_campaign(
            input_path=args.input,
            outdir=args.outdir,
            attest_equivalence=args.attest_equivalence,
            paired=args.paired,
            aliases_list=args.alias,
            bootstrap_draws=args.draws,
            filters={"workload": args.workload, "precision": args.precision, "scaling": args.scaling, "site": args.site},
            write_svg=args.svg,
        )
    except WorkspacePathError as exc:
        parser.error(str(exc))
    _print_report(rep, args.outdir)


if __name__ == "__main__":
    main()
