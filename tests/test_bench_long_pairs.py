import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.bench_long_pairs import main, read_stream


def sse(kind, **fields):
    return b"data: " + json.dumps({"type": kind, **fields}).encode() + b"\n"


class LongPairMeasurementTests(unittest.TestCase):
    def test_default_runs_one_cold_and_two_warm_pairs_and_requires_uncached_inputs(self):
        names = [f"case_{i:02}" for i in (0, 1, 2, 3, 6, 7)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in names:
                (root / (name + ".json")).write_text(json.dumps(
                    {"meta": {"path": "/v1/responses"}, "request": {"input": name}}))
            for cached in (0, 1):
                def send(url, case, gate, directory):
                    gate.wait(timeout=5)
                    return dict(case=case[0], cached_tokens=cached if case[0] == names[-1] else 0,
                                prefill_tps_wall=4100, decode_tps_wall=125)
                result = root / f"results-{cached}.json"
                with patch("tools.bench_long_pairs.send_case", side_effect=send):
                    status = main(["--prompts", tmp, "--out", str(result)])
                groups = json.loads(result.read_text())
                self.assertEqual(status, cached)
                self.assertEqual([g["round"] for g in groups], [1, 2, 4])
                self.assertEqual([q["case"] for g in groups for q in g["requests"]], names)
                self.assertEqual([g["passed"] for g in groups], [True, True, cached == 0])

    def test_call_metadata_uses_terminal_output_indices_and_keeps_stream_timing(self):
        usage = {"input_tokens": 20000, "output_tokens": 9}
        items = [{"type": "reasoning"}, {"type": "function_call", "name": "one", "arguments": "{}"},
                 {"type": "custom_tool_call", "name": "two", "namespace": "work"}]
        events = [sse("response.function_call_arguments.delta", output_index=1, delta="{}"),
                  sse("response.completed", response={"usage": usage, "output": items})]
        calls, deltas = [], []
        result = read_stream(events, start=10, clock=iter((12, 16, 18)).__next__, output=deltas, calls=calls)
        self.assertEqual(calls, [{"index":1, "type":"function_call", "name":"one", "namespace":None},
                                 {"index":2, "type":"custom_tool_call", "name":"two", "namespace":"work"}])
        self.assertEqual(deltas, [("response.function_call_arguments.delta", 1, "{}")])
        self.assertEqual((result["ttft_s"], result["decode_s"]), (2, 6))
        self.assertEqual((result["decode_s_to_terminal"], result["decode_tps_to_terminal"],
                          result["stream_close_delay_s"]), (4, 2, 2))

    def test_token_limit_event_supplies_usage_even_when_deltas_are_coalesced(self):
        usage = {"input_tokens": 20000, "input_tokens_details": {"cached_tokens": 1000}, "output_tokens": 33}
        lines = [sse("response.created"), sse("response.reasoning_text.delta", delta="many tokens in one event"),
                 sse("response.incomplete", response={"usage": usage}), b"data: [DONE]\n"]
        result = read_stream(lines, start=10, clock=iter((12, 16, 16)).__next__)
        self.assertEqual(result["prefill_tps_wall"], 9500)
        self.assertEqual(result["decode_tps_wall"], 8)
        self.assertEqual(result["output_tokens"], 33)

    def test_closed_or_failed_stream_yields_no_throughput(self):
        delta = sse("response.output_text.delta", delta="partial")
        with self.assertRaises(ValueError):
            read_stream([delta], start=1, clock=iter((2, 3)).__next__)
        with self.assertRaises(RuntimeError):
            read_stream([delta, sse("response.failed")], start=1, clock=lambda: 2)
