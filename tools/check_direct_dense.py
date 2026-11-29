"""Verify every bounded native source conversion against a prior dense-prepare-report.json."""
import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def checker():
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / 'check-direct-dense'
        subprocess.run(['c++', '-O3', '-std=c++20', '-I', str(ROOT / 'include'),
                        str(ROOT / 'tools/check_direct_dense.cpp'), '-lcrypto', '-o', str(exe)], check=True)
        yield exe


def verify(exe, model_index, report):
    if report.get('passed') is not True:
        raise ValueError('Incomplete dense reference report')
    result = subprocess.run([exe, model_index], check=True, capture_output=True, text=True)
    lines = result.stdout.splitlines()
    if not lines or lines[0] != 'SOURCE ' + report['source_index_sha256']:
        raise ValueError('The source checkpoint identity differs from the reference')
    rows = report['tensors']
    if len(lines) - 1 != len(rows):
        raise ValueError('Wrong direct tensor count')
    digest = hashlib.sha256()
    size = 0
    for line, row in zip(lines[1:], rows):
        name, kind, off, n, sha = line.split()
        if (name, kind, int(off), int(n), sha) != tuple(row[k] for k in ('name', 'type', 'offset', 'bytes', 'sha256')):
            raise ValueError(f"Direct mismatch for {name}: {line} against {row}")
        size = int(off) + int(n) + (-int(n)) % 32
        digest.update(name.encode() + b'\0' + struct.pack('<QQ', int(off), int(n)) + bytes.fromhex(sha))
    if size != report['dense_bytes']:
        raise ValueError('Wrong direct payload extent')
    return len(rows), size, digest.hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model_index', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--checker', type=Path, help='use this prebuilt CPU checker')
    args = parser.parse_args()
    try:
        with (nullcontext(args.checker) if args.checker else checker()) as exe:
            print('RAW_DENSE_DIRECT_VERIFY_PASS', *verify(exe, args.model_index, json.loads(args.reference.read_text())))
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.stderr or str(exc))
