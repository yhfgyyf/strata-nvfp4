"""Describe the source coordinates for Qwen4Exp's native, bounded dense reader."""
import math
import struct

from modelopt_source import torch


def _string(handle, value):
    data = str(value).encode('utf-8')
    handle.write(struct.pack('<I', len(data)) + data)


class DenseIndex:
    def __init__(self, source, hparams):
        self.source, self.hp = source, hparams
        self.files = sorted(set(source.index.values()))
        self.rows = []

    def add(self, name, target, shape, kind, destination):
        source, hp = self.source, self.hp
        h = source.headers[name]
        dtype = {'BF16': 0, 'F32': 1, 'F8_E4M3': 2, 'F16': 3}[h['dtype']]
        file = source.index[name]
        start, end = h['data_offsets']
        cols = h['shape'][-1] if len(h['shape']) > 1 else 1
        src_rows = math.prod(h['shape']) // cols
        elements = math.prod(shape)
        if elements % cols or end - start != src_rows * cols * (2, 4, 1, 2)[dtype]:
            raise ValueError('Unexpected dense source shape at ' + name)
        rows = elements // cols
        offset = source.bases[file] + start
        scale_file, scale_offset, scale_width = 0xffffffff, 0, 0
        if dtype == 2:
            s = name + '_scale_inv'
            sh = source.headers[s]
            scale_width = {'BF16': 2, 'F32': 4}[sh['dtype']]
            if sh['shape'] != [(src_rows + 127) // 128, (cols + 127) // 128]:
                raise ValueError('Block scale shape mismatch at ' + name)
            sf = source.index[s]
            scale_file, scale_offset = self.files.index(sf), source.bases[sf] + sh['data_offsets'][0]

        first, axis, prefix, groups, copies, unit, op = 0, 0, 0, 1, 1, 1, 0
        if '.indexer.index_qk_proj.weight' in name:
            split = hp['indexer_n_heads'] * hp['indexer_head_dim']
            if target.endswith('.indexer.k_proj.weight'):
                first = split
            elif not target.endswith('.indexer.q_proj.weight') or rows != split:
                raise ValueError('Unknown split indexer projection: ' + target)
        if name.endswith('.A_log'):
            if dtype != 0:
                raise ValueError('Exact GDN exp table requires BF16 A_log: ' + name)
            op = 2
        elif (name.endswith('norm.weight') and not name.endswith('linear_attn.norm.weight') or
              name.endswith(('.ple.norm_key.weight', '.ple.norm_query.weight', '.ple.norm_conv.weight',
                             '.indexer.q_layernorm.weight', '.indexer.k_layernorm.weight'))):
            op = 1
        if '.linear_attn.' in name:
            groups = hp['linear_num_key_heads']
            copies, rest = divmod(hp['linear_num_value_heads'], groups)
            if rest:
                raise ValueError('Nonintegral GDN head group at ' + name)
            if copies != 1:
                if '.in_proj_qkv.' in name or '.conv1d.' in name:
                    axis, unit, prefix = 1, hp['linear_value_head_dim'], 2 * groups * hp['linear_key_head_dim']
                elif '.in_proj_z.' in name:
                    axis, unit = 1, hp['linear_value_head_dim']
                elif '.in_proj_b.' in name or '.in_proj_a.' in name or name.endswith(('.A_log', '.dt_bias')):
                    axis = 1
                elif '.out_proj.' in name:
                    axis, unit = 2, hp['linear_value_head_dim']
        if rows + first > src_rows or (rows != src_rows and '.indexer.index_qk_proj.weight' not in name):
            raise ValueError('Unsupported dense source slice: ' + name)
        if axis and prefix + groups * copies * unit != (rows if axis == 1 else cols):
            raise ValueError('Inconsistent GDN permutation geometry: ' + name)
        self.rows.append((target, (int(kind), dtype, self.files.index(file), scale_file, offset, scale_offset,
                                   destination, src_rows, cols, rows, first, axis, prefix, groups, copies,
                                   unit, op, scale_width)))

    def write(self, path):
        with path.open('wb') as handle:
            handle.write(b'STRDSN01' + struct.pack('<I', len(self.files)))
            for file in self.files:
                p = (self.source.path / file).resolve()
                stat = p.stat()
                _string(handle, p)
                handle.write(struct.pack('<Qq', stat.st_size, stat.st_mtime_ns))
            handle.write(struct.pack('<I', len(self.rows)))
            for name, fields in self.rows:
                _string(handle, name)
                handle.write(struct.pack('<4I3Q11I', *fields))
            # A universal BF16 -> -exp(F32) lookup handles PyTorch's vector-math rounding, which
            # can differ from libm expf by 1 ULP. It contains no checkpoint-dependent weights.
            has_exp = any(fields[-2] == 2 for _, fields in self.rows)
            handle.write(struct.pack('<I', int(has_exp)))
            if has_exp:
                values = torch.arange(65536, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16).float()
                handle.write((-torch.exp(values)).numpy().astype('<f4', copy=False).tobytes())
