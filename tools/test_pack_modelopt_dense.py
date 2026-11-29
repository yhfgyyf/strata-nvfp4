"""CPU regressions for the in-memory dense startup path."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pack_modelopt_dense as dense


class Source:
    fingerprint = "fixture"

    def __init__(self, path):
        self.path = path
        self.headers = {"lm_head.weight": {"shape": [11, 256], "dtype": "BF16"}}
        self.value = dense.torch.arange(11 * 256).reshape(11, 256).to(dense.torch.bfloat16)

    def get(self, name):
        return self.value


class Model:
    def __init__(self, *args, **kwargs):
        self.gguf_writer = dense.gguf.GGUFWriter(None, "fixture")
        self.hparams = {"layer_types": []}

    def modify_tensors(self, values, name, layer):
        return [("output.weight", values)]

    def prepare_metadata(self, **kwargs):
        pass


class RawDenseTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "linux", "Linux memfd test")
    def test_runtime_passes_sealed_descriptor_and_closes_it_on_exec_failure(self):
        import fcntl
        inherited = []

        def prepare(source, out, handle, reference):
            handle.write(b"fixture")

        def fail_exec(program, argv, env):
            fd = int(env["STRATA_RAW_DENSE_FD"])
            inherited.append(fd)
            self.assertTrue(os.get_inheritable(fd))
            self.assertEqual(os.pread(fd, 7, 0), b"fixture")
            self.assertEqual(fcntl.fcntl(fd, getattr(fcntl, "F_GET_SEALS", 1034)), 0x0f)
            with self.assertRaises(PermissionError):
                os.pwrite(fd, b"x", 0)
            raise FileNotFoundError(program)

        with patch.object(dense, "prepare_runtime", prepare), patch.object(os, "execvpe", fail_exec):
            with self.assertRaises(FileNotFoundError):
                dense.exec_dense(None, Path.cwd(), ["missing-test-engine"])
        with self.assertRaises(OSError):
            os.fstat(inherited[0])

    def test_multiple_chunks_match_gguf_for_all_dense_types(self):
        # A transposed tensor crosses the one-million-element staging boundary.
        values = dense.torch.randn(64, 16390, generator=dense.torch.Generator().manual_seed(31)).T
        for kind in (dense.Q.BF16, dense.Q.Q8_0, dense.Q.F32, dense.Q.F16):
            with self.subTest(kind=kind):
                expected = dense.gguf.quants.quantize(values.contiguous().numpy(), kind).tobytes()
                dest, digest = io.BytesIO(), hashlib.sha256()
                self.assertEqual(dense.write_dense_tensor(dest, values, kind, digest), len(expected))
                self.assertEqual(dest.getvalue(), expected)
                self.assertEqual(digest.digest(), hashlib.sha256(expected).digest())

    def test_restart_and_concurrent_metadata_match_the_packed_reference(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "config.json").write_text("{}")
            source = Source(root)
            meta, pack = root / "meta", root / "pack"

            def ple(source, directory):
                (directory / "ple.stidx").write_bytes(b"ple")
                return {}

            with patch.object(dense, "Qwen4ExpTextModel", Model), patch.object(dense, "prepare_ple", ple):
                dense.prepare(source, pack)
                packed = (pack / "dense.bin").read_bytes()
                report = json.loads((pack / "dense-prepare-report.json").read_text())
                dense.prepare_runtime(source, meta, None)
                initial = (meta / "model.stidx").read_bytes()
                self.assertIn(dense.RAW_DENSE_MARKER.encode(), initial)

                def startup():
                    buf = io.BytesIO()
                    dense.prepare_runtime(source, meta, buf, report)
                    return buf.getvalue(), (meta / "raw-dense.sha256").read_bytes()

                with ThreadPoolExecutor(max_workers=2) as pool:
                    launches = [pool.submit(startup) for _ in range(2)]
                    results = [launch.result() for launch in launches]
                self.assertEqual(results[0], results[1])
                self.assertEqual(results[0][0], packed)
                self.assertEqual(initial, (meta / "model.stidx").read_bytes())
                self.assertFalse((meta / "dense.bin").exists())
                self.assertEqual((meta / "index.txt").read_bytes(), (pack / "index.txt").read_bytes())

                report["tensors"][0]["sha256"] = "invalid"
                with self.assertRaisesRegex(ValueError, "sha256"):
                    dense.prepare_runtime(source, meta, io.BytesIO(), report)
                with self.assertRaisesRegex(ValueError, "without a dense.bin"):
                    dense.prepare_runtime(source, pack, None)


if __name__ == "__main__":
    dense.torch.set_num_threads(1)
    unittest.main()
