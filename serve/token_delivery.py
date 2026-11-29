"""Opt-in, content-free comparison of native protocol IDs and the IDs passed to HTTP parsing."""
import sys
import threading
from collections import deque


def _update(value, token):
    return ((value ^ (int(token) & 0xffffffff)) * 1099511628211) & 0xffffffffffffffff


class Digest:
    def __init__(self):
        self.count = 0
        self.value = 14695981039346656037

    def add(self, token):
        self.value = _update(self.value, token)
        self.count += 1


class Leg:
    def __init__(self, number, slot, prompt):
        self.number, self.slot = number, slot
        self.prompt = Digest()
        for token in prompt.split(","):
            self.prompt.add(token)
        self.wire, self.http = Digest(), Digest()
        self.extended = self.prompt.value
        self.continuation_ok = True
        self.finish = ""
        self.unread = deque()
        self.first_mismatch = -1

    def report(self, stage, digest):
        print(f"[strata] token_delivery {stage} leg={self.number} slot={self.slot} "
              f"prompt={self.prompt.value:016x} count={digest.count} hash={digest.value:016x} "
              f"continuation_ok={int(self.continuation_ok)} first_mismatch={self.first_mismatch} "
              f"finish={self.finish or 'pending'} prompt_tokens={self.prompt.count}",
              file=sys.stderr, flush=True)


class TokenDelivery:
    def __init__(self):
        self.lock = threading.Lock()
        self.local = threading.local()
        self.control = None
        self.slots = {}
        self.serial = 0

    def command(self, line):
        verb = line.partition(" ")[0]
        if verb not in ("GEN", "GENI", "BGEN", "BGENI", "BGENP"):
            return
        slot = int(line.split(" ", 2)[1]) if verb.startswith("B") else -1
        with self.lock:
            self.serial += 1
            leg = Leg(self.serial, slot, line.rsplit(" ", 1)[1])
            self.control = leg
            if slot >= 0:
                self.slots[slot] = leg
        if hasattr(self.local, "legs"):
            legs = self.local.legs
            if legs:
                previous = legs[-1]
                leg.continuation_ok = leg.prompt.value == previous.extended and (
                    leg.prompt.count == previous.prompt.count + previous.http.count)
            legs.append(leg)

    def wire(self, line):
        f = line.split(None, 3)
        if not f or f[0] not in ("T", "BT", "DONE", "BADM", "BDONE"):
            return
        with self.lock:
            op = f[0]
            leg = self.slots.get(int(f[1])) if op in ("BT", "BADM", "BDONE") else self.control
            if leg is None:
                return
            if op in ("T", "BT"):
                token = int(f[1 if op == "T" else 2])
                leg.wire.add(token)
                leg.unread.append(token)
                return
            if op == "DONE":
                fields = line.split()
                if len(fields) > 5:
                    leg.finish = fields[5]
            elif op == "BDONE" and len(f) > 3:
                leg.finish = f[3].split()[0]
            if op == "BADM" or (op == "DONE" and leg.slot == -1):
                self.control = None
            if op == "BDONE" or (op == "BADM" and f[2] == "0") or (op == "DONE" and leg.slot == -1):
                if leg.slot >= 0:
                    self.slots.pop(leg.slot, None)
                leg.report("wire", leg.wire)

    def follow(self, generated):
        self.local.legs = legs = []
        try:
            for token in generated:
                if token is not None and legs:
                    leg = legs[-1]
                    with self.lock:
                        expected = leg.unread.popleft() if leg.unread else None
                        if expected != token and leg.first_mismatch < 0:
                            leg.first_mismatch = leg.http.count
                        leg.http.add(token)
                        leg.extended = _update(leg.extended, token)
                yield token
        finally:
            try:
                generated.close()
            finally:
                for leg in legs:
                    leg.report("http_ids", leg.http)
                del self.local.legs
