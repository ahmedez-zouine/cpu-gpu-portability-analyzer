import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from analysis import run_analysis
from campaign_audit import audit_campaign


class ToolkitTests(unittest.TestCase):
    def test_synthetic_demo_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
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
        with tempfile.TemporaryDirectory() as tmp:
            strict_res = run_analysis(
                {"useDemoData": False, "autoMap": True, "missingPolicy": "strict", "bootstrap": 50},
                outdir=os.path.join(tmp, "strict"),
                benchmarks_path=csv_path,
            )
            self.assertNotIn("error", strict_res)
            s_map = {s["implementation"]: s for s in strict_res["scores"]}
            self.assertEqual(s_map["portable_kokkos / Kokkos"]["rank"], 1)
            self.assertIsNone(s_map["oneapi_dpcpp / SYCL"]["portability"])

            avail_res = run_analysis(
                {"useDemoData": False, "autoMap": True, "missingPolicy": "available", "bootstrap": 0},
                outdir=os.path.join(tmp, "avail"),
                benchmarks_path=csv_path,
            )
            a_map = {s["implementation"]: s for s in avail_res["scores"]}
            self.assertIsNotNone(a_map["oneapi_dpcpp / SYCL"]["portability"])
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

    def test_wide_table_and_zero_runtime_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            wide_csv = os.path.join(tmp, "wide.csv")
            with open(wide_csv, "w", encoding="utf-8") as f:
                f.write("N,AoS_Jacobi_ms,SoA_Jacobi_us\n1024,2.0,1000\n2048,NA,2000\n")

            res = run_analysis(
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
            self.assertNotIn("error", res)
            s_map = {s["implementation"]: s for s in res["scores"]}
            self.assertAlmostEqual(s_map["SoA"]["portability"], 1.0, places=5)
            self.assertIsNone(s_map["AoS"]["portability"])

            bad_csv = os.path.join(tmp, "bad_zero.csv")
            with open(bad_csv, "w", encoding="utf-8") as f:
                f.write("implementation,kernel,device,problem_size,precision,runtime_ms,status\n")
                f.write("kokkos,Triad,CPU,1024,fp64,0,ok\n")
            bad_res = run_analysis(
                {"useDemoData": False, "autoMap": True, "bootstrap": 0},
                outdir=os.path.join(tmp, "out_bad"),
                benchmarks_path=bad_csv,
            )
            self.assertIn("error", bad_res)
            self.assertIn("non-positive", bad_res["error"])

    def test_campaign_audit_and_tamper_detection(self):
        jsonl_path = os.path.join(ROOT_DIR, "sample_campaign_records.jsonl")
        with tempfile.TemporaryDirectory() as tmp:
            rep = audit_campaign(
                input_path=jsonl_path,
                outdir=os.path.join(tmp, "audit"),
                attest_equivalence=True,
                paired=True,
                bootstrap_draws=200,
                write_svg=True,
            )
            self.assertEqual(rep["submitted"], 61)
            self.assertEqual(rep["accepted"], 61)
            self.assertEqual(rep["rejected"], 0)
            self.assertEqual(rep["ok_records"], 60)
            self.assertTrue(len(rep["scaling"]) == 8)
            ET.parse(os.path.join(tmp, "audit", "campaign_scaling.svg"))

            # Tamper with case content and confirm SHA-256 case_id digest check rejects it
            with open(jsonl_path, "r", encoding="utf-8") as f:
                first_rec = json.loads(f.readline())
            tampered = copy.deepcopy(first_rec)
            tampered["case"]["steps_per_invocation"] = 99
            tampered_path = os.path.join(tmp, "tampered.jsonl")
            with open(tampered_path, "w", encoding="utf-8") as f:
                f.write(json.dumps(tampered) + "\n")

            bad_rep = audit_campaign(
                input_path=tampered_path,
                outdir=os.path.join(tmp, "audit_bad"),
                bootstrap_draws=0,
            )
            self.assertEqual(bad_rep["accepted"], 0)
            self.assertEqual(bad_rep["rejected"], 1)
            self.assertIn("digest mismatch", bad_rep["issues"][0]["message"])

    def test_cli_entrypoints_and_schemas(self):
        for schema_name in ("campaign_config.json", "results.schema.json"):
            with open(os.path.join(ROOT_DIR, "schema", schema_name), "r", encoding="utf-8") as sf:
                obj = json.load(sf)
            self.assertIsInstance(obj, dict)

        with tempfile.TemporaryDirectory() as tmp:
            p1 = subprocess.run(
                [sys.executable, os.path.join(ROOT_DIR, "analysis.py"), "--demo", "--bootstrap", "20", "--outdir", os.path.join(tmp, "cli1")],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p1.returncode, 0, msg=p1.stderr)

            p2 = subprocess.run(
                [
                    sys.executable,
                    os.path.join(ROOT_DIR, "campaign_audit.py"),
                    os.path.join(ROOT_DIR, "sample_campaign_records.jsonl"),
                    "--attest-equivalence",
                    "--paired",
                    "--draws",
                    "100",
                    "--outdir",
                    os.path.join(tmp, "cli2"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p2.returncode, 0, msg=p2.stderr)

    def test_notebook_executes_cleanly(self):
        nb_path = os.path.join(ROOT_DIR, "notebook.ipynb")
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        self.assertEqual(nb.get("nbformat"), 4)

        with tempfile.TemporaryDirectory() as tmp:
            prev_cwd = os.getcwd()
            try:
                # Symlink input datasets into temporary working directory so notebook writes no repo files
                for fname in ("benchmarks_all_fields.csv", "sample_campaign_records.jsonl"):
                    os.symlink(os.path.join(ROOT_DIR, fname), os.path.join(tmp, fname))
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
