"""tools/make_profile.py - the expert-cache profile (`data/expert-profile.bin`): every (layer, expert) pair, ranked.

`--expert-cache auto` fills the VRAM slots it can afford with the profile's pairs in order, so the ranking decides
which experts start resident (the adaptive tier then swaps in what a conversation routes most).  A profile that
ranks fewer pairs than a card can hold caps the cache (issue #46: a 32 GB card stopped at 8,000 slots); this tool
writes one that ranks all 24,576.

The order: the base profile's ranking (default: the shipped data/expert-profile.bin), then the pairs your routing
traces used, most frequent first, then every pair still missing, interleaved across the layers.  The base is only
*appended to*, never reordered - and the shipped profile already ranks all 24,576 pairs, so with it a trace is a
no-op.  `--reorder` ranks the traces first and lets the base fill the rest, which is how a workload's trace decides
the top; `--no-base` drops the base entirely.

WATCH THE BASE: `take()` skips a pair it has already ranked, and the shipped base ranks all 24,576, so a plain
`--base` run cannot be moved by any trace - the output is the base again.  `--reorder` (traces first) or
`--no-base` is what makes a trace decide the top.  Which ordering is in use is not cosmetic: the layer-split cost
model reads this RANKING as if it were a frequency curve, and the coverage curve in src/program/generate.cpp
carries the measured hit rates that say how far off that goes (94.9% claimed against 69.2% measured at 5,805 pairs
held, on the IQ3_S 4-way rig).

    python tools/make_profile.py [TRACE ...] [--base data/expert-profile.bin | --no-base] [--reorder] [--out PATH]
                                 [--n-expert 256]      (a pruned model: GSQ-RCO Coder keeps 256 of 512)

For a paired wave experiment, use the actual full/retained slot counts from the loan ledger.
The top full-cache set stays the same. The destination must be a new file.

    python tools/make_profile.py --base SOURCE --cache-slots N --wave-depth D [--under-loan-slots K] --out NEW

A routing trace comes from a one-shot engine run with `--dump-routing FILE` (a prompt typical of your use; the
routed experts of every layer and position are written).  Point the model config's `--expert-profile` at the result.
"""
import argparse
import hashlib
import struct
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
N_LAYER, N_EXPERT = 48, 512
MAGIC, VERSION = b"STRP", 1


def read_profile(path, n_expert=N_EXPERT):
    blob = Path(path).read_bytes()
    if blob[:4] != MAGIC:
        raise SystemExit(f"{path}: not a Strata profile")
    ver, nl, ne, slots, n = struct.unpack_from("<5I", blob, 4)
    if (nl, ne) != (N_LAYER, n_expert):
        raise SystemExit(f"{path}: {nl}x{ne}, not {N_LAYER}x{n_expert}")
    return [struct.unpack_from("<HH", blob, 24 + 4 * i) for i in range(n)]


def read_trace(path, n_expert=N_EXPERT):
    """(layer, k, k expert ids, k weights) records, as `--dump-routing` writes them."""
    blob = Path(path).read_bytes()
    off, freq = 0, defaultdict(int)
    while off + 8 <= len(blob):
        layer, k = struct.unpack_from("<ii", blob, off)
        off += 8
        for e in struct.unpack_from("<%di" % k, blob, off):
            if 0 <= layer < N_LAYER and 0 <= e < n_expert:
                freq[(layer, e)] += 1
        off += 8 * k                                    # the ids and the weights
    return freq


def write_profile(path, ranked, n_expert=N_EXPERT):
    table = [[-1] * n_expert for _ in range(N_LAYER)]
    for slot, (layer, e) in enumerate(ranked):
        table[layer][e] = slot
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<5I", VERSION, N_LAYER, n_expert, len(ranked), len(ranked)))
        for layer, e in ranked:
            f.write(struct.pack("<HH", layer, e))
        for layer in range(N_LAYER):
            f.write(struct.pack("<%di" % n_expert, *table[layer]))


def reorder_wave_profile(blob, slots, depth, kept=None):
    """Reorder only the first `slots` entries of a STRP v1 file and its inverse slot table."""
    if len(blob) < 24:
        raise ValueError("truncated profile header")
    magic, ver, nl, ne, want, n = struct.unpack_from("<4s5I", blob)
    if magic != MAGIC or ver != VERSION or not (0 < nl <= 65535 and 0 < ne <= 65535 and n <= want and n <= nl * ne):
        raise ValueError("invalid STRP v1 geometry or entry count")
    if not 0 < slots <= n or not 0 < depth < nl or (kept is not None and not 0 <= kept <= slots):
        raise ValueError("cache slots, wave depth or under-loan slot count outside the source profile")
    table = 24 + n * 4
    if len(blob) not in (table, table + nl * ne * 4):
        raise ValueError("incorrect profile length")
    pairs = list(struct.iter_unpack("<HH", blob[24:table]))
    if len(set(pairs)) != n or any(l >= nl or e >= ne for l, e in pairs):
        raise ValueError("duplicate or invalid (layer, expert) in the source ranking")
    with_table = len(blob) > table
    if with_table:
        inverse = {(l * ne + e): i for i, (l, e) in enumerate(pairs)}
        if any(v != inverse.get(i, -1) for i, (v,) in enumerate(struct.iter_unpack("<i", blob[table:]))):
            raise ValueError("source ranking and inverse slot table disagree")
    # Keep the same decode resident set. Within it, retain more duplicated early-layer
    # weights in the low physical slots that survive a prefill loan.
    prefix = sorted(pairs[:slots], key=lambda p: p[0] >= depth)
    result = bytearray(blob)
    for i, (l, e) in enumerate(prefix):
        struct.pack_into("<HH", result, 24 + i * 4, l, e)
        if with_table:
            struct.pack_into("<i", result, table + (l * ne + e) * 4, i)
    saved = None if kept is None else sum(l < depth for l, _ in prefix[:kept]) - sum(l < depth for l, _ in pairs[:kept])
    return bytes(result), saved


def rank_profile(base_pairs, trace_freq, n_expert=N_EXPERT, no_base=False, reorder=False):
    """The ranked (layer, expert) list and the counts it was built from (`base`, `trace`, `fill`).

    Default: the base's order, then the traces' pairs most frequent first, then the fill.  With `reorder` (or
    `no_base`) the traces' pairs come first, so a base that already ranks every pair no longer hides them; the base
    (unless `no_base`) and then the fill follow.  A base is never reordered against itself - it only ever fills."""
    ranked, seen, counts = [], set(), defaultdict(int)

    def take(pairs, key):
        for p in pairs:
            p = (int(p[0]), int(p[1]))
            if p not in seen:
                seen.add(p)
                ranked.append(p)
                counts[key] += 1

    trace_pairs = [p for p, _ in sorted(trace_freq.items(), key=lambda kv: (-kv[1], kv[0]))]
    if no_base or reorder:
        take(trace_pairs, "trace")
    if not no_base:
        take(base_pairs, "base")
    if not (no_base or reorder):
        take(trace_pairs, "trace")
    take(((layer, e) for e in range(n_expert) for layer in range(N_LAYER)), "fill")
    return ranked, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("traces", nargs="*", help="routing traces from --dump-routing")
    ap.add_argument("--base", default=str(ROOT / "data" / "expert-profile.bin"), help="ranking to keep first")
    ap.add_argument("--no-base", action="store_true", help="rank by the traces only")
    ap.add_argument("--reorder", action="store_true",
                    help="rank the traces' pairs before the base's (the base, then the fill, follow); needed with a "
                         "base that already ranks every pair, where --base alone cannot change the order")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--wave-depth", type=int, help="move layers below this index first inside an existing cache set")
    ap.add_argument("--cache-slots", type=int, help="full cache slots from the engine loan ledger, required with --wave-depth")
    ap.add_argument("--under-loan-slots", type=int, help="report the additional early experts retained at this slot count")
    ap.add_argument("--n-expert", type=int, default=N_EXPERT, help="experts per layer (default 512)")
    a = ap.parse_args()

    if any(v is not None for v in (a.wave_depth, a.cache_slots, a.under_loan_slots)):
        if a.traces or a.no_base or a.reorder or a.wave_depth is None or a.cache_slots is None or a.out is None:
            ap.error("wave reordering requires --wave-depth, --cache-slots and a new --out file with one base profile")
        try:
            source = Path(a.base).read_bytes()
            result, spared = reorder_wave_profile(source, a.cache_slots, a.wave_depth, a.under_loan_slots)
            with a.out.open("xb") as dest:
                dest.write(result)
        except (ValueError, OSError) as exc:
            ap.error(str(exc))
        print(f"{a.out}  sha256={hashlib.sha256(result).hexdigest()}  source_sha256={hashlib.sha256(source).hexdigest()}")
        if spared is not None:
            print(f"early-layer experts retained additionally under the loan: {spared}")
        return
    if a.out is None:
        a.out = ROOT / "data" / "expert-profile.bin"
    ne = a.n_expert
    freq = defaultdict(int)
    for t in a.traces:
        for p, c in read_trace(t, ne).items():
            freq[p] += c
    base_pairs = [] if a.no_base else read_profile(a.base, ne)
    ranked, counts = rank_profile(base_pairs, freq, ne, no_base=a.no_base, reorder=a.reorder)
    write_profile(a.out, ranked, ne)
    assert read_profile(a.out, ne) == ranked, "the profile did not survive the round trip"
    print(f"wrote {a.out}: {len(ranked)} ranked pairs ({counts['base']} from the base, {counts['trace']} from the "
          f"traces, {counts['fill']} filled in)")


if __name__ == "__main__":
    main()
