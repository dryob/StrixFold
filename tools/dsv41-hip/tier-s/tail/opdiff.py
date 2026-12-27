#!/usr/bin/env python3
"""Compare saved rank and card traces for one P14 batch (L18 cut). Print JSON statistics only."""

import argparse
import json
from pathlib import Path

import numpy as np

N = 2048
# Format, elements per row. Shared tensors exist once on the card and on each APU.
MIX = [
    ('h', 'bf', 20480),
    ('cc', 'bf', 5120),
    ('part', 'fp', 1280),
    ('x', 'bf', 5120),
    ('pre', 'fp', 4),
    ('post', 'fp', 4),
    ('comb', 'fp', 16),
]
ATT = [
    ('qa_rot', 'hf', 5120),
    ('kv_rot', 'hf', 5120),
    ('qa', 'bf', 1280),
    ('kv', 'bf', 512),
    ('qn', 'bf', 1280),
    ('qb', 'bf', 16384),
    ('qrope', 'bf', 16384),
    ('window', 'bf', 512),
    ('att', 'bf', 16384),
    ('inv', 'bf', 16384),
    ('oa', 'bf', 4096),
    ('ob', 'fp', 5120),
    ('oe', 'fp', 5120),
]
MOE = [
    ('logits', 'fp', 384),
    ('ids', 'i', 6),
    ('wts', 'fp', 6),
    ('order', 'i', 6),
    ('xg', 'hf', 30720),
    ('xu', 'hf', 30720),
    ('xd', 'hf', 6912),
    ('z', 'fp', 30720),
    ('routed', 'fp', 5120),
    ('gate', 'fp', 1152),
    ('up', 'fp', 1152),
    ('act', 'bf', 1152),
    ('down', 'fp', 5120),
    ('moe', 'fp', 5120),
]
LOCAL = set('qb qrope att inv oa ob oe order xg xu xd z routed gate up act down moe'.split())
END = [
    ('comp', 'bf', 512),
    ('norm', 'bf', 512),
    ('idx', 'bf', 128),
    ('inorm', 'bf', 128),
    ('irope', 'bf', 128),
    ('krope', 'bf', 512),
]
IN = [('pre_in', 'fp', 4), ('selection', 'long', 512), ('codes14', 'byte', 128), ('scales14', 'byte', 16)]
# Compare raw bits first, including NaN payloads and the sign of zero.
TYPES = dict(bf='<u2', hf='<u2', fp='<u4', i='<u4', long='<u8', byte='u1')
# PR #29's .out layout at the default cut. Widths here are bytes per row.
PLANES = [
    ('codes', N, 256),
    ('scales', N, 32),
    ('idx_codes', N, 64),
    ('idx_scales', N, 4),
    ('ring18', 144, 1024),
    ('ring19', 144, 1024),
]
OUT_BYTES = sum(rows * width for _, rows, width in PLANES)


def schedule():
    """Yield rank filename, card filename, format, elements per row and rows in report order."""
    for start in (0, N):
        for layer in (18, 19, 20):
            ops = IN.copy() if layer == 18 else []
            ops += [('am.' + k, f, d) for k, f, d in MIX]
            if layer == 20:
                ops += END
            else:
                ops += ATT + [('fm.' + k, f, d) for k, f, d in MIX] + MOE
            for tag, fmt, width in ops:
                base = f'{start}.{layer}.{tag}'
                rows = N + 127 if tag == 'window' and start else N
                for rank in (0, 1):
                    name = base + f'.r{rank}'
                    yield name, name if tag in LOCAL else base, fmt, width, rows


def floats(x, fmt):
    if fmt == 'bf':
        return (x.astype('<u4') << 16).view('<f4')
    return x.view('<f2' if fmt == 'hf' else '<f4')


def ordered(bits):
    # Collapse the two zeros for ULP distance only; bit differences still count.
    sign = 1 << (bits.itemsize * 8 - 1)
    i = bits.astype(np.int64)
    return np.where(i & sign, -(i - sign), i)


def compare(x, y, fmt, part=False, ids=False):
    """Compare unsigned bit patterns in blocks so large memory-mapped tensors stay practical."""
    count = rows = mismatch = nonfinite = zero_sign = maxulp = reroutes = 0
    first = None
    maxabs = 0.0
    for i in range(0, len(x), 64):
        left, right = x[i : i + 64], y[i : i + 64]
        if part:  # hc_hot writes only 25 of each 32 floats
            left, right = (v.reshape(len(v), 40, 32)[:, :, :25] for v in (left, right))
        diff = left != right
        count += left.size
        n = int(diff.sum())
        if not n:
            continue
        mismatch += n
        rows += int(diff.reshape(len(left), -1).any(axis=1).sum())
        if first is None:
            first = [int(v) for v in np.unravel_index(diff.argmax(), diff.shape)]
            first[0] += i
        if ids:
            reroutes += int((np.sort(left, axis=1) != np.sort(right, axis=1)).any(axis=1).sum())
        if fmt in ('bf', 'hf', 'fp'):
            p, q = left[diff], right[diff]
            # Converting signaling NaNs can raise an invalid-operation warning.
            with np.errstate(invalid='ignore'):
                u, v = floats(p, fmt).astype(float), floats(q, fmt).astype(float)
            valid = np.isfinite(u) & np.isfinite(v)
            nonfinite += int((~valid).sum())
            zero_sign += int(((u == 0) & (v == 0)).sum())
            if valid.any():
                maxulp = max(maxulp, int(np.abs(ordered(p[valid]) - ordered(q[valid])).max()))
                maxabs = max(maxabs, float(np.abs(u[valid] - v[valid]).max()))
    info = dict(elements=count, diff=mismatch, rows_changed=rows, first=first)
    if fmt in ('bf', 'hf', 'fp'):
        info.update(max_finite_ulp=maxulp, max_abs=maxabs, nonfinite_diff=nonfinite, signed_zero_diff=zero_sign)
    if ids:
        info['expert_set_changed_rows'] = reroutes
    return info


def read(path, fmt, rows, width, offset=0, total=None):
    size = rows * width * np.dtype(TYPES[fmt]).itemsize
    if path.stat().st_size != (size if total is None else total):
        raise ValueError('unexpected size: ' + path.name)
    return np.memmap(path, mode='r', dtype=TYPES[fmt], shape=(rows, width), offset=offset)


def report(r0: Path, r1: Path, card: Path) -> dict:
    data = []

    def record(name, rank_path, card_path, fmt, rows, width, offset=0, total=None):
        row = dict(op=name, format=fmt)
        try:
            x, y = (read(f, fmt, rows, width, offset, total) for f in (rank_path, card_path))
        except (OSError, ValueError) as exc:
            row.update(diff=None, unavailable=type(exc).__name__)
        else:
            row.update(compare(x, y, fmt, part='.part.' in name, ids='.ids.' in name))
        data.append(row)

    for name, ref, fmt, width, rows in schedule():
        record(name, (r1 if name.endswith('.r1') else r0) / name, card / ref, fmt, rows, width)
    for start in (0, N):
        offset = 0
        for tag, rows, width in PLANES:
            ring = tag.startswith('ring')
            record(
                f'{start}.out.{tag}',
                r0 / f'{start}.out',
                card / f'{start}.out',
                'bf' if ring else 'byte',
                rows,
                width // 2 if ring else width,
                offset,
                OUT_BYTES,
            )
            offset += rows * width
    unknown = [x['op'] for x in data if x['diff'] is None]
    first = next((x for x in data if x['diff']), None)
    return dict(
        first_observed=first,
        unavailable=unknown,
        comparisons=len(data),
        differing=sum(bool(x['diff']) for x in data),
        results=data,
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('r0', 'r1', 'card'):
        p.add_argument('--' + arg, type=Path, required=True)
    print(json.dumps(report(**vars(p.parse_args())), allow_nan=False, indent=2))
