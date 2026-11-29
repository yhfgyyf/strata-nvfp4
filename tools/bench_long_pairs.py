"""Replay five pairs of distinct long Responses API requests and test per-stream throughput."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from threading import Barrier
import time
import urllib.request


DELTAS = {
    "response.output_text.delta", "response.reasoning_text.delta",
    "response.reasoning_summary_text.delta", "response.function_call_arguments.delta",
    "response.custom_tool_call_input.delta",
}


def read_stream(lines, start, clock=time.perf_counter, output=None):
    first = None
    usage = None
    terminal = None
    digest = hashlib.sha256()
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if not data or data == b"[DONE]":
            continue
        event = json.loads(data)
        kind = event.get("type")
        if kind in DELTAS and event.get("delta"):
            if first is None:
                first = clock()
            digest.update(event["delta"].encode())
            if output is not None:
                output.append((kind, event.get("output_index"), event["delta"]))
        elif kind in ("response.completed", "response.incomplete"):
            usage = event["response"]["usage"]
            terminal = kind
        elif kind in ("error", "response.failed"):
            raise RuntimeError(f"Stream ended with {kind}")
    end = clock()
    if first is None or not usage or not (start < first < end):
        raise ValueError("Missing output delta, generation interval or terminal usage")
    inputs = int(usage["input_tokens"])
    outputs = int(usage["output_tokens"])
    cached = int((usage.get("input_tokens_details") or {}).get("cached_tokens", 0))
    if inputs <= 16384 or outputs < 2 or not 0 <= cached < inputs:
        raise ValueError(f"Ineligible stream: input={inputs}, cached={cached}, output={outputs}")
    return dict(input_tokens=inputs, cached_tokens=cached, output_tokens=outputs, terminal=terminal,
                ttft_s=first-start, decode_s=end-first, total_s=end-start,
                prefill_tps_wall=(inputs-cached)/(first-start), decode_tps_wall=(outputs-1)/(end-first),
                output_sha256=digest.hexdigest())


def load_cases(folder, rounds, max_tokens):
    cases = []
    seen = set()
    for idx in range(rounds * 2):
        path = folder / f"case_{idx:02d}.json"
        data = json.loads(path.read_bytes())
        if data["meta"]["path"] != "/v1/responses":
            raise ValueError(f"{path.name} requires a different streaming protocol")
        req = dict(data["request"], stream=True, temperature=0.0, max_output_tokens=max_tokens)
        prompt = json.dumps(req["input"], sort_keys=True, ensure_ascii=False).encode()
        key = hashlib.sha256(prompt).hexdigest()
        if key in seen:
            raise ValueError(f"Repeated input at {path.name}")
        seen.add(key)
        cases.append((path.stem, key, json.dumps(req, ensure_ascii=False).encode()))
    return cases


def send_case(base_url, case, barrier, output_dir=None):
    name, key, body = case
    req = urllib.request.Request(base_url.rstrip("/") + "/v1/responses", data=body,
                                 headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
    barrier.wait(timeout=15)
    start = time.perf_counter()
    output = [] if output_dir else None
    with urllib.request.urlopen(req, timeout=600) as response:
        result = read_stream(response, start, output=output)
    if output_dir:
        fd = os.open(output_dir / (name + ".json"), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False)
    return dict(case=name, prompt_sha256=key, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="New private directory for output deltas used in quality comparisons")
    parser.add_argument("--url", default="http://127.0.0.1:30001")
    parser.add_argument("--rounds", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--max-output-tokens", type=int, default=256)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    cases = load_cases(args.prompts, args.rounds, args.max_output_tokens)
    if args.output_dir:
        args.output_dir.mkdir(mode=0o700)
    rounds = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for idx in range(args.rounds):
            gate = Barrier(2)
            jobs = [pool.submit(send_case, args.url, case, gate, args.output_dir) for case in cases[2*idx:2*idx+2]]
            results = [job.result() for job in jobs]
            prefill, decode = (3000, 80) if idx == 0 else (4000, 120)
            passed = all(r["prefill_tps_wall"] >= prefill and r["decode_tps_wall"] >= decode for r in results)
            rounds.append(dict(round=idx+1, kind="cold" if idx == 0 else "warm", passed=passed, requests=results))
            temp = args.out.with_suffix(args.out.suffix + ".partial")
            temp.write_text(json.dumps(rounds, indent=2) + "\n")
            temp.replace(args.out)
            print(f"round {idx+1}", [(r["case"], round(r["prefill_tps_wall"], 1), round(r["decode_tps_wall"], 1))
                                     for r in results], flush=True)
    return 0 if args.rounds == 5 and all(r["passed"] for r in rounds) else 1


if __name__ == "__main__":
    raise SystemExit(main())
