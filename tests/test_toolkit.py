import copy
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import analysis
import campaign_audit
from analysis import run_analysis
from campaign_audit import audit_campaign
from workspace_paths import WorkspacePathError, report_file, workspace_path


class ToolkitTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(ROOT_DIR)

    def test_workspace_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            root.mkdir()
            sibling = Path(tmp) / "data-other"
            sibling.mkdir()
            (root / "link").symlink_to(sibling, target_is_directory=True)
            (root / "nested").mkdir()
            (root / "inside").symlink_to(root / "nested", target_is_directory=True)
            self.assertEqual(workspace_path("inside", root), (root / "nested").resolve())
            for path in ("../data-other", sibling, "link/reports"):
                with self.subTest(path=path), self.assertRaises(WorkspacePathError):
                    run_analysis({"useDemoData": True}, path, workspace=root)
            result = run_analysis({"useDemoData": False}, "reports", sibling / "data.csv", workspace=root)
            self.assertIn("inside the workspace", result["error"])
            with self.assertRaises(WorkspacePathError):
                audit_campaign("link/records.jsonl", "reports", workspace=root)
            records = root / "records.jsonl"
            records.touch()
            with self.assertRaises(WorkspacePathError):
                audit_campaign(records, "link/reports", workspace=root)
            self.assertEqual(list(sibling.iterdir()), [])

    def test_report_replacement_and_interrupted_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "original"
            original.write_text("original")
            report = root / "results.json"
            report.symlink_to(original)
            with report_file(root, report.name) as stream:
                stream.write("complete")
            self.assertEqual(original.read_text(), "original")
            self.assertFalse(report.is_symlink())
            with self.assertRaises(RuntimeError):
                with report_file(root, report.name) as stream:
                    stream.write("partial")
                    raise RuntimeError("interrupted")
            self.assertEqual(report.read_text(), "complete")
            self.assertEqual(set(root.iterdir()), {original, report})

    def test_wide_timing_names(self):
        cases = {
            "AoS_Jacobi_2D_MS": ("AoS", "Jacobi_2D", "MS"),
            "_impl_kernel_us": ("_impl", "kernel", "us"),
            "A___ns": ("A", "_", "ns"),
            "impl__ms": None,
            "_kernel_ms": None,
            "impl_kernel_ticks": None,
            "impl_ker\nnel_s": None,
            "a_" * 20_000 + "invalid": None,
        }
        for name, expected in cases.items():
            with self.subTest(name=name[:50]):
                self.assertEqual(analysis._wide_timing_parts(name), expected)

    def test_synthetic_demo_analysis(self):
        with tempfile.TemporaryDirectory(dir=ROOT_DIR) as tmp:
            res = run_analysis({"useDemoData": True, "bootstrap": 50}, outdir=tmp, write_svg=True)
            self.assertNotIn("error", res)
            self.assertEqual(res["measurements"], 248)
            scores = {s["implementation"]: s for s in res["scores"]}
            self.assertAlmostEqual(scores["Kokkos"]["portability"], 0.9090909, places=5)
            self.assertEqual(scores["CUDA"]["portability"], 0.0)
            self.assertIsNone(scores["SYCL"]["portability"])
            ET.parse(os.path.join(tmp, "relative_efficiency.svg"))
            ET.parse(os.path.join(tmp, "portability_ranking.svg"))

    def test_all_fields_csv_policies_and_gpu_subset(self):
        csv_path = os.path.join(ROOT_DIR, "benchmarks_all_fields.csv")
        with tempfile.TemporaryDirectory(dir=ROOT_DIR) as tmp:
            strict_res = run_analysis(
                {"useDemoData": False, "autoMap": True, "missingPolicy": "strict", "bootstrap": 30},
                outdir=os.path.join(tmp, "strict"),
                benchmarks_path=csv_path,
            )
            self.assertNotIn("error", strict_res)
            s_map = {s["implementation"]: s for s in strict_res["scores"]}
            self.assertEqual(s_map["portable_kokkos / Kokkos"]["rank"], 1)
            self.assertIsNone(s_map["oneapi_dpcpp / SYCL"]["portability"])

            zero_res = run_analysis(
                {"useDemoData": False, "autoMap": True, "missingPolicy": "zero", "aggregate": "mean", "bootstrap": 0},
                outdir=os.path.join(tmp, "zero"),
                benchmarks_path=csv_path,
            )
            z_map = {s["implementation"]: s for s in zero_res["scores"]}
            self.assertEqual(z_map["oneapi_dpcpp / SYCL"]["portability"], 0.0)

            avail_res = run_analysis(
                {"useDemoData": False, "autoMap": True, "missingPolicy": "available", "bootstrap": 0},
                outdir=os.path.join(tmp, "avail"),
                benchmarks_path=csv_path,
            )
            a_map = {s["implementation"]: s for s in avail_res["scores"]}
            self.assertGreater(a_map["oneapi_dpcpp / SYCL"]["portability"], 0.85)

            gpu_res = run_analysis(
                {
                    "useDemoData": False,
                    "autoMap": True,
                    "missingPolicy": "strict",
                    "bootstrap": 0,
                    "filters": {
                        "device": ["NVIDIA H100 SXM5 GPU", "AMD Instinct MI300X GPU"],
                        "precision": ["fp32"],
                    },
                },
                outdir=os.path.join(tmp, "gpu32"),
                benchmarks_path=csv_path,
            )
            g_map = {s["implementation"]: s for s in gpu_res["scores"]}
            self.assertEqual(g_map["triton_autotune / Triton"]["rank"], 1)
            self.assertAlmostEqual(g_map["triton_autotune / Triton"]["portability"], 1.0, places=5)

    def test_json_jsonl_wide_and_error_paths(self):
        with tempfile.TemporaryDirectory(dir=ROOT_DIR) as tmp:
            # 1. JSON wrapper with replicate runtime array and fixedPrecision
            json_path = os.path.join(tmp, "bench.json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "results": [
                            {"impl": "kokkos", "kernel": "Triad", "device": "GPU1", "size": "1024", "time": [1.0, 1.1]},
                            {"impl": "sycl", "kernel": "Triad", "device": "GPU1", "size": "1024", "time": [1.2, 1.3]},
                        ]
                    },
                    f,
                )
            j_res = run_analysis(
                {"useDemoData": False, "autoMap": True, "fixedPrecision": "fp32", "unit": "ms", "bootstrap": 20},
                outdir=os.path.join(tmp, "out_json"),
                benchmarks_path=json_path,
            )
            self.assertNotIn("error", j_res)
            self.assertEqual(j_res["measurements"], 4)

            # 2. JSONL input with duplicate repeat warning and partial missing
            jsonl_path = os.path.join(tmp, "bench.jsonl")
            rows = [
                {"implementation": "kokkos", "kernel": "K1", "device": "D1", "problem_size": "10", "precision": "fp64", "runtime_ms": 2.0, "repeat": "1", "status": "ok"},
                {"implementation": "kokkos", "kernel": "K1", "device": "D1", "problem_size": "10", "precision": "fp64", "runtime_ms": 2.1, "repeat": "1", "status": "ok"},
                {"implementation": "sycl", "kernel": "K1", "device": "D1", "problem_size": "10", "precision": "fp64", "runtime_ms": 2.5, "repeat": "1", "status": "ok"},
                {"implementation": "sycl", "kernel": "K1", "device": "D1", "problem_size": "10", "precision": "fp64", "runtime_ms": None, "repeat": "2", "status": "missing"},
            ]
            with open(jsonl_path, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            jl_res = run_analysis(
                {"useDemoData": False, "autoMap": True, "bootstrap": 0},
                outdir=os.path.join(tmp, "out_jsonl"),
                benchmarks_path=jsonl_path,
            )
            self.assertNotIn("error", jl_res)
            self.assertTrue(any("duplicate" in w.lower() for w in jl_res["warnings"]))
            self.assertTrue(any("explicit missing" in w.lower() for w in jl_res["warnings"]))

            # 3. Wide table reshaping
            wide_csv = os.path.join(tmp, "wide.csv")
            with open(wide_csv, "w", encoding="utf-8") as f:
                f.write("N,AoS_Jacobi_ms,SoA_Jacobi_us\n1024,2.0,1000\n2048,NA,2000\n")
            w_res = run_analysis(
                {
                    "useDemoData": False,
                    "autoMap": True,
                    "layout": "wide",
                    "wideDevice": "Test GPU",
                    "widePrecision": "fp64",
                    "missingPolicy": "strict",
                    "bootstrap": 0,
                },
                outdir=os.path.join(tmp, "out_wide"),
                benchmarks_path=wide_csv,
            )
            self.assertNotIn("error", w_res)
            s_map = {s["implementation"]: s for s in w_res["scores"]}
            self.assertAlmostEqual(s_map["SoA"]["portability"], 1.0, places=5)
            self.assertIsNone(s_map["AoS"]["portability"])

            # 4. Zero runtime rejection & binary PDF signature rejection
            bad_csv = os.path.join(tmp, "bad_zero.csv")
            with open(bad_csv, "w", encoding="utf-8") as f:
                f.write("implementation,kernel,device,problem_size,precision,runtime_ms,status\n")
                f.write("kokkos,Triad,CPU,1024,fp64,0,ok\n")
            bad_res = run_analysis({"useDemoData": False, "autoMap": True}, outdir=os.path.join(tmp, "out_bad"), benchmarks_path=bad_csv)
            self.assertIn("non-positive", bad_res["error"])

            fake_pdf = os.path.join(tmp, "fake.csv")
            with open(fake_pdf, "wb") as f:
                f.write(b"%PDF-1.7 fake document")
            pdf_res = run_analysis({"useDemoData": False, "autoMap": True}, outdir=os.path.join(tmp, "out_pdf"), benchmarks_path=fake_pdf)
            self.assertIn("document or binary", pdf_res["error"])

    def test_campaign_audit_unpaired_aliases_and_validation(self):
        jsonl_path = os.path.join(ROOT_DIR, "sample_campaign_records.jsonl")
        with open(jsonl_path, "r", encoding="utf-8") as f:
            first_rec = json.loads(f.readline())
        hw_sha = first_rec["provenance"]["hardware"]["sha256"]

        with tempfile.TemporaryDirectory(dir=ROOT_DIR) as tmp:
            # Unpaired bootstrap + hardware alias mapping + JSON array wrapper
            rep = audit_campaign(
                input_path=jsonl_path,
                outdir=os.path.join(tmp, "audit_unpaired"),
                attest_equivalence=True,
                paired=False,
                aliases_list=[f"{hw_sha}=H100-Node", "bad_alias_line"],
                bootstrap_draws=150,
                write_svg=True,
            )
            self.assertEqual(rep["accepted"], 61)
            self.assertEqual(len(rep["alias_errors"]), 1)
            self.assertTrue(any("H100-Node" in r["cell"] for r in rep["comparisons"]))
            ET.parse(os.path.join(tmp, "audit_unpaired", "campaign_scaling.svg"))

            # Tamper, duplicate, and invalid schema/semantic records in a JSON wrapper
            tampered = copy.deepcopy(first_rec)
            tampered["case"]["steps_per_invocation"] = 99

            bad_sem = copy.deepcopy(first_rec)
            bad_sem["case"]["math_mode"] = "fast"
            bad_sem["case_id"] = campaign_audit.digest_case(bad_sem["case"])
            bad_sem["case"]["case_id"] = bad_sem["case_id"]

            bad_schema = {"schema_version": "2.0"}

            wrapped_path = os.path.join(tmp, "wrapped.json")
            with open(wrapped_path, "w", encoding="utf-8") as f:
                json.dump({"records": [first_rec, first_rec, tampered, bad_sem, bad_schema]}, f)

            mix_rep = audit_campaign(
                input_path=wrapped_path,
                outdir=os.path.join(tmp, "audit_mix"),
                bootstrap_draws=0,
            )
            self.assertEqual(mix_rep["submitted"], 5)
            self.assertEqual(mix_rep["accepted"], 1)
            self.assertEqual(mix_rep["rejected"], 4)

            # Schema and semantic boundary checks
            bad_fields = copy.deepcopy(first_rec)
            bad_fields["schema_version"] = "0.9"
            bad_fields["campaign_id"] = "other"
            bad_fields["replicate_index"] = 99
            bad_fields["started_at_utc"] = "not-a-date"
            bad_fields["reason"] = "unexpected"
            bad_fields["setup_seconds"] = -1.0
            bad_fields["samples"] = [{"sample_index": 99, "inner_iterations": 0, "elapsed_seconds": 0, "per_rank_elapsed_seconds": [], "output_check_passed": False}]
            bad_fields["provenance"]["binary_sha256"] = "bad"
            bad_fields["provenance"]["source_commit"] = ""
            bad_fields["execution"]["ranks"] = 0
            bad_fields["execution"]["communication_mode"] = "bad"
            bad_fields["execution"]["transfer_policy"] = "bad"
            bad_fields["execution"]["clock"] = "bad"
            bad_fields["correctness"]["pre_passed"] = False
            bad_fields["correctness"]["reference_precision_bits"] = 32
            bad_fields["correctness"]["max_scaled_error"] = 2.0
            bad_fields["warmup"]["invocations"] = -1
            bad_fields["work"]["global_elements"] = 0
            self.assertTrue(len(campaign_audit.validate_schema_record(bad_fields)) > 0)

            bad_non_ok = copy.deepcopy(first_rec)
            bad_non_ok["status"] = "failed"
            bad_non_ok["reason"] = ""
            self.assertTrue(len(campaign_audit.validate_schema_record(bad_non_ok)) >= 2)

    def test_inprocess_cli_entrypoints_and_schemas(self):
        for schema_name in ("campaign_config.json", "results.schema.json"):
            with open(os.path.join(ROOT_DIR, "schema", schema_name), "r", encoding="utf-8") as sf:
                self.assertIsInstance(json.load(sf), dict)

        with tempfile.TemporaryDirectory(dir=ROOT_DIR) as tmp:
            buf1 = io.StringIO()
            with patch(
                "sys.argv",
                [
                    "analysis.py",
                    os.path.join(ROOT_DIR, "benchmarks_all_fields.csv"),
                    "--bootstrap",
                    "10",
                    "--map",
                    "runtime=runtime_ms",
                    "--svg",
                    "--outdir",
                    os.path.join(tmp, "cli1"),
                ],
            ), patch("sys.stdout", buf1):
                analysis.main()
            self.assertIn("portable_kokkos / Kokkos", buf1.getvalue())

            buf2 = io.StringIO()
            with patch(
                "sys.argv",
                [
                    "campaign_audit.py",
                    os.path.join(ROOT_DIR, "sample_campaign_records.jsonl"),
                    "--attest-equivalence",
                    "--paired",
                    "--draws",
                    "50",
                    "--svg",
                    "--outdir",
                    os.path.join(tmp, "cli2"),
                ],
            ), patch("sys.stdout", buf2):
                campaign_audit.main()
            self.assertIn("Audit Summary", buf2.getvalue())

    def test_notebook_executes_cleanly(self):
        nb_path = os.path.join(ROOT_DIR, "notebook.ipynb")
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        self.assertEqual(nb.get("nbformat"), 4)

        with tempfile.TemporaryDirectory(dir=ROOT_DIR) as tmp:
            prev_cwd = os.getcwd()
            try:
                for fname in ("benchmarks_all_fields.csv", "sample_campaign_records.jsonl"):
                    shutil.copyfile(os.path.join(ROOT_DIR, fname), os.path.join(tmp, fname))
                os.chdir(tmp)
                ns = {"display": lambda *_args, **_kwargs: None}
                for cell in nb["cells"]:
                    if cell.get("cell_type") == "code":
                        exec("".join(cell["source"]), ns)
                self.assertTrue(os.path.isfile(os.path.join(tmp, "results", "ranking.csv")))
                self.assertTrue(os.path.isfile(os.path.join(tmp, "campaign-results", "scaling_curves.csv")))
            finally:
                os.chdir(prev_cwd)


if __name__ == "__main__":
    unittest.main()
