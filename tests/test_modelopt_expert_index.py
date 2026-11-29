import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct
import tempfile
import unittest

from tools.index_modelopt_experts import INDEX_NAME, prepare_experts


class ModelOptExpertIndexTests(unittest.TestCase):
    def prepare_fixture(self, root, broken_scale=False):
        model = root / "model"
        model.mkdir()
        config = {"num_hidden_layers": 48, "num_experts": 1, "hidden_size": 2560, "moe_intermediate_size": 640}
        (model / "config.json").write_text(json.dumps({"text_config": config}))
        headers, offset = {}, 0
        for layer in range(48):
            for role in ("gate", "up", "down"):
                rows, cols = (2560, 640) if role == "down" else (640, 2560)
                name = f"model.language_model.layers.{layer}.mlp.experts.0.{role}_proj."
                for suffix, dtype, shape, size in (
                    ("weight", "U8", [rows, cols // 2], rows * cols // 2),
                    ("weight_scale", "F8_E4M3", [rows, cols // 16], rows * cols // 16),
                    ("weight_scale_2", "F32", [], 4),
                ):
                    headers[name + suffix] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
                    offset += size
        if broken_scale:
            headers["model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale"]["dtype"] = "U8"
        filename = "original.safetensors"
        data = json.dumps(headers).encode()
        with (model / filename).open("wb") as f:
            f.write(struct.pack("<Q", len(data)) + data)
            f.truncate(f.tell() + offset)  # sparse; indexing must only need the header
        (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(headers, filename)}))
        return model

    def test_only_metadata_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = self.prepare_fixture(root)
            out = root / "metadata"
            index = prepare_experts(model, out)
            self.assertEqual(set(f.name for f in out.iterdir()), {INDEX_NAME, "native_experts.txt"})
            lines = index.read_text().splitlines()
            self.assertEqual(lines[:2], ["strata-modelopt-experts-v1", "48 1 2560 640 1"])
            self.assertEqual(len(lines[4:]), 48 * 3)
            self.assertEqual(lines[3], str(model / "original.safetensors"))
            self.assertLess(index.stat().st_size, 16 * 1024)

    def test_retry_and_concurrency_preserve_published_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = self.prepare_fixture(root)
            out = root / "metadata"
            with ThreadPoolExecutor(2) as pool:
                results = [pool.submit(prepare_experts, model, out) for _ in range(2)]
                for result in results:
                    self.assertEqual(result.result(), out / INDEX_NAME)
            original = (out / INDEX_NAME).stat().st_ino
            (out / "native_experts.txt").unlink()  # simulate a stopped first installation
            self.assertEqual(prepare_experts(model, out).stat().st_ino, original)
            self.assertTrue((out / "native_experts.txt").is_file())
            other = root / "other"
            other.mkdir()
            with self.assertRaises(FileExistsError):
                prepare_experts(self.prepare_fixture(other), out)
            self.assertEqual((out / INDEX_NAME).stat().st_ino, original)

    def test_existing_layout_or_payload_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = self.prepare_fixture(root)
            out = root / "metadata"
            out.mkdir()
            layout = out / "native_experts.txt"
            layout.write_bytes(b"legacy layout")
            with self.assertRaises(FileExistsError):
                prepare_experts(model, out)
            self.assertEqual(layout.read_bytes(), b"legacy layout")
            self.assertFalse((out / INDEX_NAME).exists())
            (out / "experts.bin").touch()
            with self.assertRaisesRegex(ValueError, "experts.bin"):
                prepare_experts(model, out)

    def test_wrong_scale_dtype_does_not_publish_partial_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = self.prepare_fixture(root, broken_scale=True)
            out = root / "metadata"
            with self.assertRaisesRegex(ValueError, "weight_scale"):
                prepare_experts(model, out)
            self.assertEqual(list(out.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
