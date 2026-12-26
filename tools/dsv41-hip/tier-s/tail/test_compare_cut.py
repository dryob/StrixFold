"""compare_cut.py on synthetic dumps in the ranks' layouts (numpy only)."""
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_cut as cc  # noqa: E402


def half_bytes(first, rng, ring_value=None):
    parts = []
    for name, n in cc.half_layout(first):
        if name.startswith('ring'):
            v = np.full(n // 2, ring_value, np.float32) if ring_value is not None else rng.standard_normal(n // 2).astype(np.float32)
            parts.append((v.view(np.uint32) >> 16).astype(np.uint16).tobytes())
        else:
            parts.append(rng.integers(0, 256, n, np.uint8).tobytes())
    return b''.join(parts)


class CompareCut(unittest.TestCase):
    def test_kv_res_against_capture_on_common_layers(self):
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as d:
            res, cap = Path(d, 'res'), Path(d, 'cap')
            res.mkdir()
            cap.mkdir()
            a, b = half_bytes(15, rng), half_bytes(15, rng)
            (res / '4096.res').write_bytes(a + b)
            # capture at the same cut: identical first half, second half with every ring shifted by one BF16 step
            (cap / '4096.out').write_bytes(a)
            size = len(b)
            planes = cc.half_layout(15)
            shifted = bytearray(b)
            at = 0
            for name, n in planes:
                if name.startswith('ring'):
                    v = np.frombuffer(b[at:at + n], np.uint16) ^ 1
                    shifted[at:at + n] = v.tobytes()
                at += n
            self.assertEqual(at, size)
            (cap / '6144.out').write_bytes(bytes(shifted))
            r = cc.compare_kv(res, 15, cap, 15)
            self.assertEqual(r['halves'], 2)
            self.assertEqual(sorted(r['planes']), sorted(name for name, _ in planes))
            self.assertEqual(r['planes']['kv_codes']['bytes_equal'], 1.0)
            ring = r['planes']['ring15']
            self.assertAlmostEqual(ring['bytes_equal'], 0.75)
            self.assertGreater(ring['max_abs'], 0)
            # an L18 run against the L15 capture compares only the planes both hold (rings 18..19)
            res18 = Path(d, 'res18')
            res18.mkdir()
            (res18 / '4096.res').write_bytes(half_bytes(18, rng, 1.0) * 2)
            r = cc.compare_kv(res18, 18, cap, 15)
            self.assertEqual(sorted(k for k in r['planes'] if k.startswith('ring')), ['ring18', 'ring19'])
            with self.assertRaises(ValueError):
                cc.compare_kv(res18, 15, cap, 15)

    def test_logits(self):
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d, 'a'), Path(d, 'b')
            a.mkdir()
            b.mkdir()
            n, vocab = 4, 50
            ids = np.array([5, 7, 9, 11, -1], np.int32)
            la = rng.standard_normal((n, vocab)).astype(np.float32)
            la[np.arange(3), ids[1:4]] += 10
            lb = la.copy()
            lb[3] += 0.5 * rng.standard_normal(vocab).astype(np.float32)
            for path, logits in ((a, la), (b, lb)):
                (path / '0-20000-4.bin').write_bytes(struct.pack('<IIQ', n, vocab, 20000) + ids.tobytes() + logits.tobytes())
            r = cc.compare_logits(a, b)
            self.assertEqual((r['files'], r['rows'], r['next_token_targets']), (1, 4, 3))
            self.assertEqual(r['next_token_top1_a'], 1.0)
            self.assertEqual(r['next_token_top1_b'], 1.0)
            self.assertGreater(r['kl_max'], 0)
            self.assertEqual(r['kl_median'] >= 0, True)


if __name__ == '__main__':
    unittest.main()
