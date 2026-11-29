import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.make_profile import reorder_wave_profile


class WaveProfileTest(unittest.TestCase):
    pairs = [(2, 1), (3, 0), (0, 2), (1, 0), (2, 2), (3, 1), (1, 1)]

    def profile(self, pairs, with_table=True):
        table = [-1] * 12
        for i, (layer, expert) in enumerate(pairs):
            table[layer * 3 + expert] = i
        return (struct.pack("<4s5I", b"STRP", 1, 4, 3, 11, len(pairs))
                + b"".join(struct.pack("<HH", *p) for p in pairs)
                + (struct.pack("<12i", *table) if with_table else b""))

    def test_keeps_one_slot_per_expert_and_exact_resident_set(self):
        for with_table in [False, True]:
            original = self.profile(self.pairs, with_table)
            result, saved = reorder_wave_profile(original, slots=5, depth=2, kept=2)
            order = [(0, 2), (1, 0), (2, 1), (3, 0), (2, 2)] + self.pairs[5:]
            self.assertEqual(result, self.profile(order, with_table))
            self.assertEqual(saved, 2)
            self.assertEqual(set(order[:5]), set(self.pairs[:5]))
            self.assertEqual(result[:24], original[:24])
            again, saved = reorder_wave_profile(result, 5, 2, 2)
            self.assertEqual((again, saved), (result, 0))
        one = self.profile([(1, 1)])
        for keep in (0, 1):
            self.assertEqual(reorder_wave_profile(one, 1, 2, keep), (one, 0))

    def test_refuses_duplicate_slot_and_invalid_inverse(self):
        original = self.profile(self.pairs)
        for source in [self.profile(self.pairs[:-1] + self.pairs[:1]), original[:-1],
                       original[:-4] + struct.pack("<i", 1)]:
            with self.assertRaises(ValueError):
                reorder_wave_profile(source, 5, 2)
        for n, d, k in [(0, 2, 1), (8, 2, 1), (5, 0, 1), (5, 2, 6)]:
            with self.assertRaises(ValueError):
                reorder_wave_profile(original, n, d, k)

    def test_cli_preserves_source_on_attempted_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, out = Path(tmp) / "source.bin", Path(tmp) / "wave.bin"
            source = self.profile(self.pairs)
            base.write_bytes(source)
            cmd = [sys.executable, "-m", "tools.make_profile", "--base", str(base),
                   "--cache-slots", "5", "--wave-depth", "2", "--under-loan-slots", "2", "--out"]
            ok = subprocess.run(cmd + [str(out)], check=True, capture_output=True, text=True)
            self.assertIn("additionally under the loan: 2", ok.stdout)
            self.assertEqual(out.read_bytes(), reorder_wave_profile(source, 5, 2)[0])
            for dst in (base, out):
                self.assertNotEqual(subprocess.run(cmd + [str(dst)], capture_output=True).returncode, 0)
            self.assertEqual(base.read_bytes(), source)
