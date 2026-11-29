"""Byte-exact CPU checks of the C++ source reader against the pinned Qwen4Exp packer."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import pack_modelopt_dense as dense
from check_direct_dense import checker, verify


class FixtureModel(dense.Qwen4ExpTextModel):
    model_arch = dense.gguf.MODEL_ARCH.QWEN4EXP

    def __init__(self, *args, **kwargs):
        self.hparams = dict(kwargs['hparams'])
        self.gguf_writer = dense.gguf.GGUFWriter(None, 'qwen4exp')
        self.tensor_map = dense.gguf.get_tensor_name_map(self.model_arch, 2)
        self.fuse_gate_up_exps = self.fuse_qkv = False
        self._experts = None

    def prepare_metadata(self, **kwargs):
        pass


def checkpoint(path):
    torch = dense.torch
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(717)
    hp = dict(linear_num_key_heads=2, linear_num_value_heads=6, linear_value_head_dim=32, linear_key_head_dim=32,
              indexer_n_heads=4, indexer_head_dim=32, layer_types=['linear_attention', 'qwen_sparse_attention'])
    (path / 'config.json').write_text(json.dumps(hp))
    weights, scales = {}, {}
    specs = {
        'lm_head.weight': ((1777, 2560), 'BF16'), 'model.embed_tokens.weight': ((41, 128), 'BF16'),
        'layers.0.linear_attn.A_log': ((6,), 'BF16'), 'layers.0.linear_attn.dt_bias': ((6,), 'BF16'),
        'layers.0.linear_attn.in_proj_a.weight': ((6, 256), 'BF16'),
        'layers.0.linear_attn.in_proj_qkv.weight': ((320, 256), 'F8_E4M3'),
        'layers.0.linear_attn.in_proj_z.weight': ((192, 256), 'BF16'),
        'layers.0.linear_attn.out_proj.weight': ((137, 192), 'F8_E4M3'),
        'layers.0.linear_attn.conv1d.weight': ((320, 1, 4), 'BF16'),
        'layers.0.linear_attn.norm.weight': ((32,), 'BF16'),
        'layers.0.attn_hyper_connection.hc_norm.weight': ((128,), 'BF16'),
        'layers.1.ple.norm_key.weight': ((64,), 'F32'), 'layers.1.ple.conv1d.weight': ((32, 1, 4), 'BF16'),
        'layers.1.self_attn.indexer.index_qk_proj.weight': ((160, 256), 'F8_E4M3'),
        'layers.1.self_attn.indexer.q_layernorm.weight': ((32,), 'BF16'),
    }
    for name, (shape, kind) in specs.items():
        name = 'model.language_model.' + name if name.startswith('layers.') else name
        tensor = torch.randn(shape, generator=rng)
        if kind == 'F8_E4M3':
            scales[name + '_scale_inv'] = (torch.rand(((shape[0] + 127) // 128, (shape[1] + 127) // 128), generator=rng) + 0.1).bfloat16()
            tensor = tensor.to(torch.float8_e4m3fn)
        if kind == 'BF16':
            tensor = tensor.bfloat16()
        weights[name] = tensor
    mapping = {}
    for filename, data in [('dense.safetensors', weights), ('scale.safetensors', scales)]:
        save_file(data, path / filename)
        mapping.update(dict.fromkeys(data, filename))
    (path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': mapping}))
    return dense.Source(path)


class DirectDenseTests(unittest.TestCase):
    def test_direct_native_bytes_match_packer_then_refuse_a_replaced_shard(self):
        with tempfile.TemporaryDirectory() as tmp, checker() as exe:
            root = Path(tmp)
            source = checkpoint(root)
            pack, direct = root / 'pack', root / 'direct'
            with patch.object(dense, 'Qwen4ExpTextModel', FixtureModel), patch.object(dense, 'prepare_ple', return_value={}):
                dense.prepare(source, pack)
                dense.prepare_runtime(source, direct, None, direct=True)
                dense.prepare_runtime(source, direct, None, direct=True)
            report = json.loads((pack / 'dense-prepare-report.json').read_text())
            count, size, _ = verify(exe, direct / 'model.stidx', report)
            self.assertEqual(count, 16)
            self.assertGreater(size, 4 << 20)
            self.assertFalse((direct / 'dense.bin').exists())
            self.assertLess((direct / 'raw-dense.index').stat().st_size, 300_000)
            # -exp(-inf) is finite, but the pinned source reader rejects a nonfinite A_log before exp.
            # Preserve the timestamp here so the numerical check itself has to reject it.
            gdn = 'model.language_model.layers.0.linear_attn.A_log'
            weight = root / source.index[gdn]
            old = weight.stat()
            at = source.bases[source.index[gdn]] + source.headers[gdn]['data_offsets'][0]
            with weight.open('r+b') as f:
                f.seek(at)
                original = f.read(2)
                f.seek(at)
                f.write(b'\x80\xff')
            os.utime(weight, ns=(old.st_atime_ns, old.st_mtime_ns))
            with self.assertRaises(subprocess.CalledProcessError) as bad_value:
                verify(exe, direct / 'model.stidx', report)
            self.assertIn('nonfinite GDN A_log', bad_value.exception.stderr)
            with weight.open('r+b') as f:
                f.seek(at)
                f.write(original)
            os.utime(weight, ns=(old.st_atime_ns, old.st_mtime_ns))
            shard = root / 'scale.safetensors'
            shard.write_bytes(shard.read_bytes() + b'x')
            with self.assertRaises(subprocess.CalledProcessError) as failed:
                verify(exe, direct / 'model.stidx', report)
            self.assertIn('shard changed', failed.exception.stderr)


if __name__ == '__main__':
    unittest.main()
