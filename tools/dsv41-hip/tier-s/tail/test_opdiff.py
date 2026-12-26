"""Offline P14 operator comparisons using synthetic bit patterns and half-batch files."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_cut  # noqa: E402
import opdiff as op  # noqa: E402


class OpDiff(unittest.TestCase):
    def test_typed(self):
        for fmt, dt, one in [('bf', '<u2', 0x3F80), ('hf', '<u2', 0x3C00), ('fp', '<u4', 0x3F800000)]:
            with self.subTest(fmt=fmt):
                sign = 1 << (8 * np.dtype(dt).itemsize - 1)
                a = np.array([[one, sign + one, sign]], dtype=dt)
                b = np.array([[one + 1, sign + one + 2, 0]], dtype=dt)
                result = op.compare(a, b, fmt)
                self.assertEqual((result['diff'], result['max_finite_ulp'], result['signed_zero_diff']), (3, 2, 1))
                self.assertEqual(result['max_abs'], {'bf': 2**-6, 'hf': 2**-9, 'fp': 2**-22}[fmt])

    def test_nonfinite(self):
        # Different NaN payloads, identical NaNs, infinity vs finite, then a step across zero.
        a = np.array([[0x7F800001, 0x7FC00000, 0x7F800000, 0x80000001]], dtype='<u4')
        b = np.array([[0x7FC00000, 0x7FC00000, 0, 1]], dtype='<u4')
        result = op.compare(a, b, 'fp')
        self.assertEqual((result['diff'], result['nonfinite_diff'], result['max_finite_ulp']), (3, 2, 2))
        json.dumps(result, allow_nan=False)

    def test_hc_partials(self):
        a = np.zeros((1, 1280), dtype='<u4')
        b = a.copy()
        b.reshape(40, 32)[:, 25:] = 1
        self.assertEqual(op.compare(a, b, 'fp', part=True)['diff'], 0)
        b[0, 32 + 24] = 1
        result = op.compare(a, b, 'fp', part=True)
        self.assertEqual((result['elements'], result['diff'], result['first']), (1000, 1, [0, 1, 24]))

    def test_routing(self):
        a = np.array([[1, 2], [1, 3]], dtype='<u4')
        b = np.array([[2, 1], [1, 4]], dtype='<u4')
        result = op.compare(a, b, 'i', ids=True)
        self.assertEqual((result['diff'], result['rows_changed'], result['expert_set_changed_rows']), (3, 2, 1))

    def test_schedule(self):
        # The PR's backend plan generator isn't part of the offline tool.
        plan = {name: (ref, fmt, width, rows) for name, ref, fmt, width, rows in op.schedule()}
        self.assertEqual(len(plan), 396)
        self.assertEqual(len({ref for ref, *_ in plan.values()}), 270)
        self.assertEqual(plan['0.18.selection.r0'], ('0.18.selection', 'long', 512, 2048))
        self.assertEqual(plan['0.19.window.r0'], ('0.19.window', 'bf', 512, 2048))
        self.assertEqual(plan['2048.19.window.r1'], ('2048.19.window', 'bf', 512, 2175))
        self.assertEqual(plan['2048.19.xd.r1'], ('2048.19.xd.r1', 'hf', 6912, 2048))
        self.assertEqual(plan['2048.20.krope.r1'], ('2048.20.krope', 'bf', 512, 2048))

    def test_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            r0, r1, card = (Path(tmp, name) for name in ('r0', 'r1', 'card'))
            for path in (r0, r1, card):
                path.mkdir()
            # Both ranks compare to the same card file. Only rank 1 differs, after the first block.
            pre = np.zeros((2048, 4), dtype='<u4')
            pre.tofile(r0 / '0.18.am.pre.r0')
            pre.tofile(card / '0.18.am.pre')
            pre[65, 1] = 1
            pre.tofile(r1 / '0.18.am.pre.r1')
            for path in (r1, card):
                (path / '0.18.order.r1').write_bytes(bytes(2048 * 6 * 4))
            (r0 / '0.18.pre_in.r0').write_bytes(b'short')
            result = op.report(r0, r1, card)
            rows = {row['op']: row for row in result['results']}
            self.assertEqual(result['comparisons'], 408)
            self.assertEqual(result['first_observed'], rows['0.18.am.pre.r1'])
            self.assertEqual(result['first_observed']['first'], [65, 1])
            self.assertEqual(result['differing'], 1)
            self.assertEqual(rows['0.18.am.pre.r0']['diff'], 0)
            self.assertEqual(rows['0.18.order.r1']['diff'], 0)
            self.assertEqual(rows['0.18.pre_in.r0']['unavailable'], 'ValueError')
            self.assertIsNone(rows['0.18.pre_in.r0']['diff'])
            self.assertIn('0.18.pre_in.r1', result['unavailable'])
            json.dumps(result, allow_nan=False)

    def test_output_planes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, card = Path(tmp), Path(tmp, 'card')
            card.mkdir()
            # Current next also supports earlier cuts. Extra rings must invalidate the entire half.
            for path in (root, card):
                (path / '0.out').write_bytes(bytes(sum(size for _, size in compare_cut.half_layout(17))))
            layout = compare_cut.half_layout(18)
            size = sum(n for _, n in layout)
            self.assertEqual(size, 1024000)
            (root / '2048.out').write_bytes(bytes(size))
            half = bytearray(size)
            offset = 0
            for _, length in layout:
                offset += length
                half[offset - 1] = 1
            (card / '2048.out').write_bytes(half)
            result = op.report(root, root, card)
            self.assertEqual(result['differing'], 6)
            self.assertIn('0.out.codes', result['unavailable'])
            self.assertIn('0.out.ring19', result['unavailable'])
            planes = [r for r in result['results'] if r['op'].startswith('2048.out.')]
            self.assertEqual(result['first_observed']['op'], '2048.out.codes')
            self.assertEqual(
                [r['first'] for r in planes], [[2047, 255], [2047, 31], [2047, 63], [2047, 3], [143, 511], [143, 511]]
            )
            self.assertEqual([r['format'] for r in planes], ['byte'] * 4 + ['bf'] * 2)


if __name__ == '__main__':
    unittest.main()
