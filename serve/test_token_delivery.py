"""Real HTTP/SSE and engine pipe, with target sequences supplied by a deterministic child process."""
import io
import json
import os
import re
import sys
import threading
import time
import unittest
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

from serve import test_parallel as fixture
from serve.token_delivery import Digest, TokenDelivery as WireProbe


ANSWERS = {
    "DIGITTEST_A": "11891",
    "DIGITTEST_B": "703",
    "THOUGHTTEST": "digit 11</think>11891",
    "TOOLTEST": "<tool_call>\n<function=lookup>\n<parameter=n>\n11891\n</parameter>\n</function>\n</tool_call>",
    "CANCELTEST": "first " + "1199 " * 100,
}
NATIVE = fixture.FAKE_BATCH.replace("STEP = 0.02", "STEP = 0.004").replace(
    "    return R, max(k", """
    for name, answer in ANSWERS.items():
        if name.encode() in bytes(i & 255 for i in ids):
            R = list(answer.encode()) + [257]
            break
    return R, max(k""".replace("ANSWERS", repr(ANSWERS)))


class TokenDelivery(unittest.TestCase):
    def test_probe_detects_a_duplicate_and_an_invalid_continuation(self):
        probe = WireProbe()
        def corrupted():
            probe.command("GEN 3 81,82")
            probe.wire("T 49")
            yield 49
            probe.wire("T 56")
            yield 49  # synthetic regression in the handoff
            probe.wire("DONE 2 2 0 0 cancel")
            probe.command("BGEN 0 1 81,82,49,56")
            probe.wire("T 52")
            yield 52
            probe.wire("DONE 1 4 0 0 length")
            probe.wire("BADM 0 0")
        with mock.patch.object(sys, "stderr", new_callable=io.StringIO) as logs:
            self.assertEqual(list(probe.follow(corrupted())), [49,49,52])
        self.assertIn("first_mismatch=1", logs.getvalue())
        self.assertIn("continuation_ok=0", logs.getvalue())

    def start(self, pair, direct=False):
        f = self.f = fixture.ParallelService()
        self.addCleanup(f.tearDown)
        with mock.patch.object(fixture, "FAKE_BATCH", NATIVE), mock.patch.dict(
                os.environ, STRATA_TOKEN_DELIVERY_TRACE="1", STRATA_BATCH_DIRECT_ADMIT=str(int(direct))):
            f.start(2, pair="ok" if pair else "")
        f.engine.YIELDS_MAX = 0
        f.engine.PAIR_MIN_PROMPT = 24

    def request(self, key, **options):
        request = {"input": key + " synthetic text " * 8, "stream": True, "max_output_tokens": 160,
                   "reasoning": {"effort": "low" if key == "THOUGHTTEST" else "none"}}
        if key == "TOOLTEST":
            request["tools"] = [{"type": "function", "name": "lookup", "parameters": {
                "type": "object", "properties": {"n": {"type": "integer"}}}}]
        request.update(options)
        req = urllib.request.Request(self.f.base + "/v1/responses", data=json.dumps(request).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as stream:
            events = [json.loads(line[6:]) for line in stream if line.startswith(b"data: {")]
        content = "".join(ev["delta"] for ev in events if ev["type"] == "response.output_text.delta")
        reasoning = "".join(ev["delta"] for ev in events if ev["type"].startswith("response.reasoning") and
                            ev["type"].endswith(".delta"))
        return content, reasoning, events[-1]["response"]["output"]

    def exercise(self, keys, pair, direct=False):
        self.start(pair, direct)
        logs = io.StringIO()
        e = self.f.engine
        first, barrier = threading.Event(), threading.Barrier(2)
        prepare, send = self.f.svc.prepare, e._send

        def prep(*args, **kwargs):
            if pair or direct:
                barrier.wait(timeout=4)
            return prepare(*args, **kwargs)

        def send_overlap(line):
            if not pair and not direct and line.startswith("GEN ") and not first.is_set():
                # The solitary request already owns control and selected GEN. Put its peer in the
                # real waiting queue before its first token triggers the production STOP/promotion.
                first.set()
                until = time.monotonic() + 4
                while not e.waiting and time.monotonic() < until:
                    time.sleep(.002)
                self.assertGreater(e.waiting, 0)
            send(line)

        with mock.patch.object(self.f.svc, "prepare", prep), mock.patch.object(e, "_send", send_overlap), \
                mock.patch.object(sys, "stderr", logs), ThreadPoolExecutor(2) as pool:
            a = pool.submit(self.request, keys[0])
            if not pair and not direct:
                self.assertTrue(first.wait(4))
            b = pool.submit(self.request, keys[1])
            responses = [a.result(timeout=12), b.result(timeout=12)]
            until = time.monotonic() + 2
            while logs.getvalue().count("token_delivery wire") != logs.getvalue().count("token_delivery http_ids") and time.monotonic() < until:
                time.sleep(.005)
        calls = [line.partition(" ")[0] for line in self.f.log.read_text().splitlines()]
        if pair:
            self.assertEqual(calls, ["BPAIR", "BGENP", "BGENP"])
        elif direct:
            self.assertEqual(calls, ["BGEN", "BGEN"])
            self.assertGreaterEqual(e.info["direct_batch_admissions"], 1)
        else:
            self.assertEqual(calls[0], "GEN")
            self.assertIn("BGEN", calls)
        reports = {}
        for stage, key, count, digest in re.findall(r"token_delivery (wire|http_ids) (leg=\d+ slot=-?\d+ prompt=[0-9a-f]+) count=(\d+) hash=([0-9a-f]+)", logs.getvalue()):
            self.assertNotIn(stage, reports.setdefault(key, {}))
            reports[key][stage] = (int(count), digest)
        self.assertEqual(len(reports), len(calls) - int(pair))
        for record in reports.values():
            self.assertEqual(record["wire"], record["http_ids"])
        self.assertNotIn("continuation_ok=0", logs.getvalue())
        self.assertNotRegex(logs.getvalue(), r"first_mismatch=\d+")
        self.assertEqual(sum(record["wire"][0] for record in reports.values()),
                         sum(len(ANSWERS[key].encode()) + 1 for key in keys))
        if pair or direct:
            expected = []
            for key in keys:
                h = Digest()
                for t in [*ANSWERS[key].encode(), 257]:
                    h.add(t)
                expected.append((h.count, f"{h.value:016x}"))
            self.assertCountEqual([r["wire"] for r in reports.values()], expected)
        return responses

    def test_promote_solo_after_first_digit(self):
        answers = self.exercise(["DIGITTEST_A", "DIGITTEST_B"], False)
        self.assertEqual([r[0] for r in answers], ["11891", "703"])

    def test_direct_admission_with_a_peer_and_lone_request(self):
        answers = self.exercise(["DIGITTEST_A", "DIGITTEST_B"], False, direct=True)
        self.assertEqual([r[0] for r in answers], ["11891", "703"])
        count = self.f.engine.info["direct_batch_admissions"]
        self.assertEqual(self.request("DIGITTEST_B")[0], "703")
        self.assertEqual(self.f.log.read_text().splitlines()[-1].split()[0], "GEN")
        self.assertEqual(self.f.engine.info["direct_batch_admissions"], count)

    def test_direct_admission_preserves_explicit_penalties(self):
        self.start(False, direct=True)
        waiting, release = threading.Event(), threading.Event()
        already = self.f.svc.prepare
        def pause_one(messages, *args, **kwargs):
            if "DIGITTEST_B" in str(messages):
                waiting.set()
                release.wait(5)
            return already(messages, *args, **kwargs)
        with mock.patch.object(self.f.svc, "prepare", pause_one), ThreadPoolExecutor(2) as pool:
            b = pool.submit(self.request, "DIGITTEST_B")
            try:
                self.assertTrue(waiting.wait(3))
                a = pool.submit(self.request, "DIGITTEST_A", frequency_penalty=0.8)
                self.assertEqual(a.result(timeout=5)[0], "11891")
            finally:
                release.set()
            self.assertEqual(b.result(timeout=5)[0], "703")
        self.assertEqual(self.f.log.read_text().splitlines()[0].split()[0], "GEN")
        self.assertEqual(self.f.engine.info["direct_batch_admissions"], 0)

    def test_paired_reasoning_and_tool_outputs(self):
        a, b = self.exercise(["THOUGHTTEST", "TOOLTEST"], True)
        self.assertEqual((a[0], a[1]), ("11891", "digit 11"))
        call = next(item for item in b[2] if item["type"] == "function_call")
        self.assertEqual(call["name"], "lookup")
        self.assertEqual(str(json.loads(call["arguments"])["n"]), "11891")

    def test_disconnect_and_reuse_a_slot_without_delivering_leftovers(self):
        self.start(False)
        request = {"input": "CANCELTEST synthetic", "stream": True, "max_output_tokens": 160,
                   "reasoning": {"effort": "none"}}
        req = urllib.request.Request(self.f.base + "/v1/responses", data=json.dumps(request).encode(),
                                     headers={"Content-Type": "application/json"})
        with mock.patch.object(sys, "stderr", new_callable=io.StringIO) as logs, ThreadPoolExecutor(2) as pool:
            with urllib.request.urlopen(req, timeout=8) as stream:
                peer = pool.submit(self.request, "DIGITTEST_A")
                for line in stream:
                    if line.startswith(b"data: {") and json.loads(line[6:])["type"] == "response.output_text.delta":
                        break
            self.assertEqual(peer.result(timeout=10)[0], "11891")
            self.f.wait_for_pair_state(lambda: not any(self.f.engine.slot_busy))
            self.assertEqual(self.request("DIGITTEST_B")[0], "703")
            self.assertNotRegex(logs.getvalue(), r"first_mismatch=\d+")
            self.assertNotIn("continuation_ok=0", logs.getvalue())
