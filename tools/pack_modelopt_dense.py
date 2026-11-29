"""Prepare Strata's dense pack and metadata indices without a GGUF weights file.

The dense compatibility policy is explicit: Q8_0 large projections, BF16 token
embedding/small projections, F32 norms, F16 PLE convolution. PLE remains the
original FP8 safetensors bytes with its per-tensor scale and shard order.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
from contextlib import redirect_stdout

ROOT = Path(__file__).resolve().parents[1]
LLAMA = ROOT / "third_party/llama.cpp"
sys.path[:0] = [str(LLAMA), str(LLAMA / "gguf-py"), str(ROOT / "tools")]

import gguf
from conversion.qwen4exp import Qwen4ExpTextModel
from iq_pack import form_of
from modelopt_source import Source, np, torch

Q = gguf.GGMLQuantizationType


def publish_index(writer, path):
    # Reuse the existing typed metadata serializer. STRI v1 is a metadata-only
    # index with an external payload; it is deliberately not a GGUF weights file.
    temporary = path.with_suffix(".tmp")
    writer.write_header_to_file(temporary)
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    writer.close()
    header = temporary.read_bytes()
    header += b"\0" * ((-len(header)) % 32)
    temporary.write_bytes(b"STRI" + struct.pack("<I", 1) + header[8:])
    temporary.replace(path)


RAW_DENSE_MARKER = "@strata-raw-dense-memfd"
DIRECT_DENSE_MARKER = "@strata-raw-dense-direct"


def dense_tensors(source, model, metadata_only):
    for name, header in sorted(source.headers.items()):
        if "visual." in name or name.startswith("mtp.") or ".mlp.experts." in name:
            continue
        if ".ple_embedding." in name or name.endswith(("_scale", "_scale_inv")):
            continue
        normalized = name.replace("language_model.", "")
        layer = re.search(r"\.layers\.(\d+)\.", normalized)
        if metadata_only:
            values = torch.empty(header["shape"], device="meta", dtype=torch.float32)
        elif header["dtype"] == "BF16" and normalized in ("lm_head.weight", "model.embed_tokens.weight"):
            # These two plain matrices are each over 1 GiB on the released model.
            # Keep their mmap and widen one group of rows at a time.
            values = source.get(name)
        else:
            values = source.values(name)
        for target, tensor in model.modify_tensors(values, normalized, int(layer[1]) if layer else None):
            kind = {"BF16": Q.BF16, "F32": Q.F32, "F16": Q.F16}.get(form_of(target), Q.Q8_0)
            if tensor.ndim <= 1:
                kind = Q.F32
            if target == "token_embd.weight":
                kind = Q.BF16
            yield name, target, tensor, kind


def write_dense_tensor(handle, tensor, kind, digest):
    width = tensor.shape[-1]
    rows = tensor.reshape(-1, width)
    rows_per_chunk = max(1, (1 << 20) // width)
    written = 0
    for chunk in rows.split(rows_per_chunk):
        values = chunk.float().contiguous().numpy()
        if not np.isfinite(values).all():
            raise ValueError("Non-finite dense weight")
        if kind == Q.F32:
            blob = values.astype("<f4", copy=False)
        elif kind == Q.F16:
            blob = values.astype("<f2")
        else:
            blob = gguf.quants.quantize(values, kind)
        data = memoryview(blob).cast("B")
        handle.write(data)
        digest.update(data)
        written += len(data)
    return written


def build_dense(source, out, handle, *, runtime, reference=None, direct=False):
    torch.set_num_threads(1)
    model = Qwen4ExpTextModel(source.path, gguf.LlamaFileType.MOSTLY_Q8_0, out / "model.stidx",
                             hparams=json.loads((source.path / "config.json").read_text()))
    writer = model.gguf_writer
    if direct:
        from raw_dense_index import DenseIndex
        index = DenseIndex(source, model.hparams)
    rows, records, offset, pool = [], [], 0, 0
    if reference is not None and (reference.get("passed") is not True
                                  or reference.get("source_index_sha256") != source.fingerprint):
        raise ValueError("Dense reference report is incomplete or describes a different checkpoint")
    # The list of names, offsets, sizes and per-tensor hashes identifies every
    # byte used by the engine even after the anonymous upload buffer is closed.
    digest = hashlib.sha256()
    for name, target, tensor, kind in dense_tensors(source, model, metadata_only=handle is None):
        size = math.prod(gguf.quants.quant_shape_to_byte_shape(tensor.shape, kind))
        tensor_hash = hashlib.sha256()
        if handle is not None:
            if handle.tell() != offset or write_dense_tensor(handle, tensor, kind, tensor_hash) != size:
                raise ValueError(f"Dense payload size mismatch at {target}")
            handle.write(bytes((-size) % 32))
            digest.update(target.encode() + b"\0" + struct.pack("<QQ", offset, size) + tensor_hash.digest())
        writer.add_tensor_info(target, tensor.shape, np.dtype(np.float32), size, raw_dtype=kind)
        if direct:
            index.add(name, target, tensor.shape, kind, offset)
        ne0, ne1 = tensor.shape[-1], tensor.shape[-2] if tensor.ndim > 1 else 0
        if kind == Q.Q8_0:
            row = [target, 0, 0, 0, 0, pool, 0, ne0, ne1, 8, 0, 32]
        else:
            index_kind = {Q.BF16: 4, Q.F16: 5, Q.F32: 2}[kind]
            row = [target, 0, index_kind, offset, size, pool, size, ne0, ne1, 0, 0, 1]
            pool += (size + 63) // 64 * 64
        rows.append(" ".join(map(str, row + [0] * 7)) + "\n")
        if not runtime or reference is not None:
            actual = {"name": target, "source": name, "type": kind.name, "offset": offset,
                      "bytes": size, "sha256": tensor_hash.hexdigest()}
            if reference is not None:
                index = len(rows) - 1
                expected = reference["tensors"][index] if index < len(reference["tensors"]) else {}
                different = [k for k, v in actual.items() if expected.get(k) != v]
                if different:
                    raise ValueError(f"Dense reference mismatch at {target}: {', '.join(different)}")
            if not runtime:
                records.append(actual)
        offset += size + (-size) % 32
        if handle is not None and len(rows) % 64 == 0:
            print("RAW_DENSE_PROGRESS", len(rows), offset, flush=True)

    model._ple_row_dim = 160
    model.hparams["layer_types"] = ["full_attention" if x == "qwen_sparse_attention" else x
                                   for x in model.hparams["layer_types"]]
    model.prepare_metadata(vocab_only=False)
    writer.add_string("strata.raw.data_file", DIRECT_DENSE_MARKER if direct else RAW_DENSE_MARKER if runtime else "dense.bin")
    writer.add_uint64("strata.raw.data_offset", 0)
    writer.add_string("strata.raw.source_index_sha256", source.fingerprint)
    publish_index(writer, out / "model.stidx")
    text = f"# strata raw dense pack v3\n# align 64 pool {pool} tensors {len(rows)}\n"
    (out / "index.txt").write_text(text + "".join(rows))
    if direct:
        index.write(out / "raw-dense.index")

    ple_report = None if direct else prepare_ple(source, out)
    if not runtime:
        report = {"passed": True, "source_index_sha256": source.fingerprint, "dense_bytes": offset,
                  "dense_policy": "Q8_0 large projections; BF16 embedding/small; F32 norms; F16 PLE convolution",
                  "tensors": records, "ple": ple_report}
        (out / "dense-prepare-report.json").write_text(json.dumps(report, indent=2) + "\n")
    elif handle is not None:
        (out / "raw-dense.sha256").write_text(digest.hexdigest() + "\n")
    if reference is not None:
        if len(reference["tensors"]) != len(rows) or reference["dense_bytes"] != offset:
            raise ValueError("Dense reference tensor count or payload size mismatch")
        print("RAW_DENSE_VERIFY_PASS", len(rows), offset, digest.hexdigest(), flush=True)
    print("RAW_DENSE_METADATA" if handle is None else "RAW_DENSE_READY", len(rows), offset,
          "PLE reads original FP8", flush=True)


def prepare(source, out):
    out.mkdir(parents=True, exist_ok=True)
    dense = out / "dense.bin"
    if dense.exists():
        raise FileExistsError(dense)
    part = out / "dense.bin.part"
    with part.open("xb") as handle:
        build_dense(source, out, handle, runtime=False)
    part.replace(dense)


def prepare_runtime(source, out, handle, reference=None, *, direct=False):
    out.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(out / "dense.bin"):
        raise ValueError(f"Raw startup requires a metadata directory without a dense.bin: {out}")
    with tempfile.TemporaryDirectory(dir=out, prefix=".raw-dense-") as scratch:
        stage = Path(scratch)
        build_dense(source, stage, handle, runtime=True, reference=reference, direct=direct)
        # A restart or concurrent launch may use the same metadata directory.
        # Publish finished immutable files without overwriting another model.
        for item in sorted(stage.iterdir()):
            target = out / item.name
            try:
                os.link(item, target)
            except FileExistsError:
                if target.read_bytes() != item.read_bytes():
                    raise ValueError(f"Incompatible raw model metadata at {target}")


def create_dense_memfd():
    if sys.platform != "linux":
        raise OSError("In-memory dense startup requires Linux memfd support")
    # Some Linux Python builds target an old glibc and omit these bindings
    # even though the running host libc and kernel support memfd_create.
    flags = 0x0001 | 0x0002  # MFD_CLOEXEC | MFD_ALLOW_SEALING from linux/memfd.h
    if hasattr(os, "memfd_create"):
        return os.memfd_create("strata-raw-dense", flags)
    import ctypes
    create = ctypes.CDLL(None, use_errno=True).memfd_create
    create.argtypes = (ctypes.c_char_p, ctypes.c_uint)
    create.restype = ctypes.c_int
    fd = create(b"strata-raw-dense", flags)
    if fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return fd


def exec_dense(source, out, command, reference=None):
    import fcntl
    fd = create_dense_memfd()
    if fd < 3:
        new_fd = fcntl.fcntl(fd, fcntl.F_DUPFD, 3)
        os.close(fd)
        os.set_inheritable(new_fd, False)
        fd = new_fd
    try:
        with os.fdopen(fd, "wb", closefd=False) as handle, redirect_stdout(sys.stderr):
            prepare_runtime(source, out, handle, reference)
        # Linux UAPI F_ADD_SEALS and F_SEAL_WRITE|GROW|SHRINK|SEAL. The
        # deployed conda build also omits the named Python fcntl constants.
        fcntl.fcntl(fd, getattr(fcntl, "F_ADD_SEALS", 1033), 0x000f)
        os.set_inheritable(fd, True)
        env = dict(os.environ, STRATA_RAW_DENSE_FD=str(fd), STRATA_RAW_DENSE_DIR=str(out.resolve()))
        os.execvpe(command[0], command, env)
    finally:
        os.close(fd)


def prepare_ple(source, out):
    out.mkdir(parents=True, exist_ok=True)
    # Map FP8 PLE in place; preserve numerical-to-physical shard order.
    names = [f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{k}.weight" for k in range(128)]
    files = {source.index[name] for name in names}
    assert len(files) == 1
    filename = files.pop()
    physical = sorted(range(128), key=lambda k: source.headers[names[k]]["data_offsets"][0])
    row_map = [physical.index(k) for k in range(128)]
    first = source.headers[names[physical[0]]]["data_offsets"][0]
    for ordinal, k in enumerate(physical):
        h = source.headers[names[k]]
        assert h["dtype"] == "F8_E4M3" and h["shape"] == [2500012, 160]
        assert h["data_offsets"] == [first + ordinal * 2500012 * 160, first + (ordinal + 1) * 2500012 * 160]
    data_offset = source.bases[filename] + first
    ple_bytes = 320001536 * 160
    assert (source.path / filename).stat().st_size >= data_offset + ple_bytes
    scale_name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"
    scale = float(source.get(scale_name).float().item())
    assert np.isfinite(scale) and scale > 0
    ple = gguf.GGUFWriter(None, "strata-ple")
    ple.add_string("strata.raw.data_file", str(source.path / filename))
    ple.add_uint64("strata.raw.data_offset", data_offset)
    ple.add_uint64("strata.ple.rows_per_shard", 2500012)
    ple.add_array("strata.ple.shard_map", row_map)
    ple.add_string("strata.ple.format", "f8_e4m3")
    ple.add_float32("strata.ple.scale", scale)
    ple.add_tensor_info("per_layer_token_embd.weight", (320001536, 160), np.dtype(np.float32),
                        ple_bytes, raw_dtype=Q.I8)
    # The checkpoint also stores MTP after PLE. Describe its actual first tensor
    # so the reader correctly validates an embedded table rather than requiring
    # the entire remaining safetensors file to consist solely of PLE.
    tail_name = "mtp.layers.0.mlp.experts.0.gate_proj.weight_scale_inv"
    tail = source.headers[tail_name]
    assert source.index[tail_name] == filename and tail['dtype'] == 'BF16'
    assert tail['data_offsets'][0] == first + ple_bytes
    ple.add_tensor_info(tail_name, tail['shape'], np.dtype(np.float32),
                        tail['data_offsets'][1] - tail['data_offsets'][0], raw_dtype=Q.BF16)
    publish_index(ple, out / "ple.stidx")
    return {"source": str(source.path / filename), "dtype": "F8_E4M3", "modified": False,
            "scale": scale, "data_offset": data_offset, "bytes": ple_bytes,
            "physical_shard_map": row_map, "embedded_tail_tensor": tail_name}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dense-q8", action="store_true",
                        help="explicitly choose Q8_0 for the dense compatibility projections")
    mode.add_argument("--ple-only", action="store_true", help="only index the original FP8 PLE shard")
    mode.add_argument("--metadata-only", action="store_true",
                      help="write dense and PLE metadata using shapes and original PLE constants")
    mode.add_argument("--metadata-direct", action="store_true",
                      help="prepare metadata for an engine that reads original safetensors directly, with no launcher")
    mode.add_argument("--exec-dense", action="store_true",
                      help="stream dense weights into anonymous RAM and exec the engine (Linux)")
    parser.add_argument("--verify-dense", type=Path, metavar="DENSE_PREPARE_REPORT",
                        help="check each startup tensor's identity, size, order and SHA-256 before exec")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- ENGINE [ARGS...]")
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if bool(command) != args.exec_dense:
        parser.error("--exec-dense requires an engine command after --")
    if args.verify_dense and not args.exec_dense:
        parser.error("--verify-dense requires --exec-dense")
    source = Source(args.model.resolve())
    if args.ple_only:
        print(json.dumps(prepare_ple(source, args.out)), flush=True)
    elif args.metadata_only or args.metadata_direct:
        prepare_runtime(source, args.out, None, direct=args.metadata_direct)
    elif args.exec_dense:
        verify_path = args.verify_dense or os.environ.get("STRATA_RAW_DENSE_VERIFY")
        reference = json.loads(Path(verify_path).read_text()) if verify_path else None
        exec_dense(source, args.out, command, reference)
    else:
        prepare(source, args.out)
