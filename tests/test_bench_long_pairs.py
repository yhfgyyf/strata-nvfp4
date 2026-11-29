import json
import unittest

from tools.bench_long_pairs import read_stream


def sse(kind, **fields):
    return b"data: " + json.dumps({"type": kind, **fields}).encode() + b"\n"


class LongPairMeasurementTests(unittest.TestCase):
    def test_token_limit_event_supplies_usage_even_when_deltas_are_coalesced(self):
        usage = {"input_tokens": 20000, "input_tokens_details": {"cached_tokens": 1000}, "output_tokens": 33}
        lines = [sse("response.created"), sse("response.reasoning_text.delta", delta="many tokens in one event"),
                 sse("response.incomplete", response={"usage": usage}), b"data: [DONE]\n"]
        result = read_stream(lines, start=10, clock=iter((12, 16)).__next__)
        self.assertEqual(result["prefill_tps_wall"], 9500)
        self.assertEqual(result["decode_tps_wall"], 8)
        self.assertEqual(result["output_tokens"], 33)

    def test_closed_or_failed_stream_yields_no_throughput(self):
        delta = sse("response.output_text.delta", delta="partial")
        with self.assertRaises(ValueError):
            read_stream([delta], start=1, clock=iter((2, 3)).__next__)
        with self.assertRaises(RuntimeError):
            read_stream([delta, sse("response.failed")], start=1, clock=lambda: 2)
