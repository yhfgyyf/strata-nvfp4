"""Index raw ModelOpt NVFP4 expert tensors for Strata without copying their weights."""

import argparse
import json
import os
from pathlib import Path
import struct
import tempfile
import zlib


ROLES = ("gate", "up", "down")
INDEX_NAME = "modelopt_experts.idx"


def prepare_experts(model, out):
    model = Path(model).resolve()
    out = Path(out)
    config = json.loads((model / "config.json").read_bytes())["text_config"]
    layers = config["num_hidden_layers"]
    experts = config["num_experts"]
    hidden, ff = config["hidden_size"], config["moe_intermediate_size"]
    if (hidden, ff) != (2560, 640) or layers != 48 or not 0 < experts <= 512:
        raise ValueError("Unsupported Strata NVFP4 expert geometry")
    weights = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]

    def tensors():
        for layer in range(layers):
            for expert in range(experts):
                for role in ROLES:
                    stem = f"model.language_model.layers.{layer}.mlp.experts.{expert}.{role}_proj"
                    rows, cols = (hidden, ff) if role == "down" else (ff, hidden)
                    yield stem + ".weight", "U8", [rows, cols // 2], rows * cols // 2
                    yield stem + ".weight_scale", "F8_E4M3", [rows, cols // 16], rows * cols // 16
                    yield stem + ".weight_scale_2", "F32", [], 4

    shards = {weights[name] for name, _, _, _ in tensors()}
    for file in shards:
        if Path(file).name != file:
            raise ValueError(f"Invalid safetensors shard name: {file!r}")

    # Parse one header at a time. Only offsets and source identity go to disk.
    files = sorted(shards)
    file_ids = {name: i for i, name in enumerate(files)}
    offsets = {}
    identities = []
    for file in files:
        path = model / file
        size = path.stat().st_size
        with path.open("rb") as f:
            header_len, = struct.unpack("<Q", f.read(8))
            if header_len > min(size - 8, 100_000_000):
                raise ValueError(f"Invalid safetensors header length: {file}")
            data = f.read(header_len)
        first = 8 + header_len
        for name, tensor in json.loads(data).items():
            if weights.get(name) == file and ".mlp.experts." in name:
                a, b = tensor["data_offsets"]
                if not (0 <= a <= b <= size - first):
                    raise ValueError(f"Invalid safetensors span: {name}")
                offsets[name] = (tensor["dtype"], tensor["shape"], first + a, b - a)
        identities.append((size, header_len, zlib.adler32(data), path))

    role_bytes = hidden * ff // 64 * 36
    blob = 3 * role_bytes + 16
    out.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(out / "experts.bin"):
        raise ValueError("Choose a metadata directory without an existing experts.bin")
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        temp = Path(scratch)
        with (temp / INDEX_NAME).open("w", encoding="utf-8", newline="\n") as f:
            f.write(f"strata-modelopt-experts-v1\n{layers} {experts} {hidden} {ff} {len(files)}\n")
            for size, header_len, checksum, path in identities:
                if any(c in str(path) for c in "\n\r"):
                    raise ValueError(f"Unsupported newline in shard path: {path!r}")
                f.write(f"{size} {header_len} {checksum}\n{path}\n")
            # Every three consecutive tensor spans describe one projection. The
            # geometry fixes the payload lengths, so they are not repeated here.
            row = []
            for name, expected_dtype, expected_shape, expected_size in tensors():
                dtype, shape, start, size = offsets[name]
                if dtype != expected_dtype or shape != expected_shape or size != expected_size:
                    raise ValueError(f"Unexpected tensor layout for {name}: {dtype} {shape} {size}")
                row.append(f"{file_ids[weights[name]]} {start}")
                if len(row) == 3:
                    f.write(" ".join(row) + "\n")
                    row.clear()
        with (temp / "native_experts.txt").open("w", encoding="utf-8") as f:
            total = layers * experts * blob
            f.write(f"# strata native experts v3: ModelOpt NVFP4 (n_expert {experts}, total {total})\n")
            for layer in range(layers):
                f.write(f"{layer} 40 40 {layer * experts * blob} {blob}\n")
        # Claim the raw index first. An interrupted run leaves at most a raw
        # index without its native layout, which the loader rejects. Hard links
        # publish complete files and cannot replace metadata used by a process.
        order = (INDEX_NAME, "native_experts.txt")

        def check_existing(name):
            if (temp / name).read_bytes() != (out / name).read_bytes():
                raise FileExistsError(f"Different {name} already in {out}; use a new metadata directory")

        for name in order:
            if os.path.lexists(out / name):
                check_existing(name)
        for name in order:
            try:
                os.link(temp / name, out / name)
            except FileExistsError:  # concurrent creator or a retry after interruption
                check_existing(name)
    return out / INDEX_NAME


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(prepare_experts(args.model, args.out))
