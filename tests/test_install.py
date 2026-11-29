"""Installation contracts that do not require model weights or a GPU."""
import json
import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from install import config, parser, report_ok


class InstallTests(unittest.TestCase):
    def test_default_runtime_contract(self):
        a = parser().parse_args([])
        c = config(a, Path("/pack"), Path("/mtp"), Path("/vision"))
        self.assertEqual(c["host"], "127.0.0.1")
        self.assertEqual(c["port"], 30001)
        self.assertEqual(c["parallel"], 2)
        self.assertEqual(c["env"]["STRATA_PREFILL_NVFP4"], "fp16")
        self.assertEqual(c["env"]["STRATA_PREFILL_RING"], "256")
        self.assertEqual(c["env"]["STRATA_NVFP4_FUSED_MOE"], "2")
        self.assertEqual(c["env"]["STRATA_PLE_EARLY_UPLOAD"], "1")
        self.assertEqual(c["env"]["STRATA_PLE_RAW_UPLOAD"], "1")
        self.assertEqual(c["env"]["STRATA_PLE_RAW_CACHE_MIB"], "64")
        self.assertEqual(c["env"]["STRATA_EXCHANGE_ROTATE"], "1")
        self.assertNotIn("--vram-reserve-mib", c["args"])
        for key, value in (("--prefill", "8192"), ("--max-context", "262144"), ("--kv", "int8")):
            self.assertEqual(c["args"][c["args"].index(key) + 1], value)
        self.assertTrue(c["vision"]["gpu"])
        self.assertEqual(c["reasoning_loop_recovery"], "recover")

    def test_text_only_and_capacity_overrides(self):
        a = parser().parse_args(["--no-vision", "--context", "32768", "--parallel", "1", "--port", "30113"])
        c = config(a, Path("/pack"), Path("/mtp"), Path("/vision"))
        self.assertNotIn("vision", c)
        self.assertNotIn("--vision", c["args"])
        self.assertEqual(c["parallel"], 1)
        self.assertEqual(c["port"], 30113)

    def test_raw_modelopt_dflash2_uses_original_model_and_bundled_vocabulary(self):
        a = parser().parse_args(["--model-dir", "/checkpoints/original", "--raw-dflash2", "/draft/weights.pack"])
        c = config(a, Path("/metadata"), None, Path("/vision"))
        self.assertNotIn("STRATA_RAW_MODEL_DIR", c["env"])
        args = c["args"]
        self.assertEqual(args[args.index("--pack") + 1], "/metadata")
        self.assertEqual(args[args.index("--ple-gguf") + 1], "/checkpoints/original/model-fp8-mtp-ple.safetensors")
        self.assertEqual(args[args.index("--draft-model") + 1], "/draft/weights.pack")
        self.assertEqual(args[args.index("--draft") + 1], "dflash2")
        self.assertNotIn("--mtp", args)
        self.assertTrue(Path(args[args.index("--mtp-draft-vocab") + 1]).is_file())
        a.raw_dense_loader = "memfd"
        fallback = config(a, Path("/memfd-metadata"), None, Path("/vision"))
        self.assertIn("/memfd-metadata/ple.stidx", fallback["args"])
        self.assertEqual(fallback["env"]["STRATA_RAW_MODEL_DIR"], "/checkpoints/original")
        self.assertEqual(fallback["env"]["STRATA_RAW_PYTHON"], sys.executable)

    def test_completed_data_must_match_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "report.json"
            self.assertFalse(report_ok(p, "original"))
            p.write_text(json.dumps(dict(passed=True, source_index_sha256="original")))
            self.assertTrue(report_ok(p, "original"))
            with self.assertRaises(ValueError):
                report_ok(p, "different")
            p.write_text(json.dumps(dict(passed=False, source_index_sha256="original")))
            with self.assertRaises(ValueError):
                report_ok(p, "original")


if __name__ == "__main__":
    unittest.main()
