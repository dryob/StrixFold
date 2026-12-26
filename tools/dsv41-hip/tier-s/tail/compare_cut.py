#!/usr/bin/env python3
"""Compare the P14 cache rows and the prompt logits of two runs (e.g. TF_DS_TAIL_FROM=15 against 18, or a cut
against TP2's own TF_DS_TAIL_CAPTURE). Offline, numpy only, never touches a device.

Inputs, as the ranks write them:
  RES dir  TF_DS_TAIL_RESULT_DUMP: <start>.res, one 4,096-row batch: per half the four L20 planes
           (KV codes 256 B/row, KV scales 32, index codes 64, index scales 4) then one BF16 window ring
           (144 x 512) per helper layer from..19.
  CAP dir  TF_DS_TAIL_CAPTURE: <start>.out per 2,048-row half, the same per-half layout (rings from..19 of the
           TF_DS_TAIL_FROM the capture ran with).
  LOGITS   TF_DS_WINDOW_LOGITS: <k>-<start>-<n>.bin = u32 n, u32 vocab, u64 start, i32 ids[n + 1], f32 logits[n][vocab].

  compare_cut.py kv A FROM_A B FROM_B     (A, B: RES or CAP dirs; FROM: their first helper layer)
  compare_cut.py logits A B               (two TF_DS_WINDOW_LOGITS dirs of the same prompts)
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

HALF = 2048
RING = 144 * 512 * 2
PLANES = (('kv_codes', 256), ('kv_scales', 32), ('idx_codes', 64), ('idx_scales', 4))


def half_layout(first: int) -> list[tuple[str, int]]:
    return [(name, HALF * width) for name, width in PLANES] + [(f'ring{li}', RING) for li in range(first, 20)]


def halves(path: Path, first: int) -> dict[int, dict[str, bytes]]:
    """Every 2,048-row half in a RES or CAP dir, by its start row, split into named planes."""
    size = sum(n for _, n in half_layout(first))
    out = {}
    for f in sorted(path.iterdir()):
        stem, _, ext = f.name.partition('.')
        if ext not in ('res', 'out') or not stem.isdigit():
            continue
        raw = f.read_bytes()
        count = 2 if ext == 'res' else 1
        if len(raw) != count * size:
            raise ValueError(f'{f}: {len(raw)} bytes, expected {count * size} for first layer {first}')
        for i in range(count):
            at, part = i * size, {}
            for name, n in half_layout(first):
                part[name] = raw[at:at + n]
                at += n
            out[int(stem) + i * HALF] = part
    return out


def bf16(raw: bytes) -> np.ndarray:
    return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def compare_kv(a: Path, from_a: int, b: Path, from_b: int) -> dict:
    ha, hb = halves(a, from_a), halves(b, from_b)
    starts = sorted(set(ha) & set(hb))
    if not starts:
        raise ValueError('no common half start rows')
    report = {'halves': len(starts), 'starts': [starts[0], starts[-1]], 'planes': {}}
    common = [name for name, _ in half_layout(max(from_a, from_b))]
    for name in common:
        x = b''.join(ha[s][name] for s in starts)
        y = b''.join(hb[s][name] for s in starts)
        xb, yb = np.frombuffer(x, np.uint8), np.frombuffer(y, np.uint8)
        entry = {'bytes': len(x), 'bytes_equal': float((xb == yb).mean())}
        if name.startswith('ring'):
            u, v = bf16(x), bf16(y)
            d = np.abs(u - v)
            scale = np.maximum(np.abs(u), 1e-30)
            entry.update(max_abs=float(d.max()), mean_abs=float(d.mean()), mean_abs_ref=float(np.abs(u).mean()),
                         max_rel=float((d / scale)[np.abs(u) > 1e-3].max(initial=0.0)))
        report['planes'][name] = entry
    return report


def read_logits(f: Path):
    raw = f.read_bytes()
    n, vocab, start = struct.unpack_from('<IIQ', raw)
    at = 16
    ids = np.frombuffer(raw, np.int32, n + 1, at)
    at += 4 * (n + 1)
    logits = np.frombuffer(raw, np.float32, n * vocab, at).reshape(n, vocab).astype(np.float64)
    return start, ids, logits


def compare_logits(a: Path, b: Path) -> dict:
    files = sorted(f.name for f in a.glob('*.bin') if (b / f.name).exists())
    if not files:
        raise ValueError('no common TF_DS_WINDOW_LOGITS files')
    rows = top1 = hit_a = hit_b = targets = 0
    kl, max_abs = [], 0.0
    for name in files:
        sa, ia, la = read_logits(a / name)
        sb, ib, lb = read_logits(b / name)
        if sa != sb or not np.array_equal(ia, ib) or la.shape != lb.shape:
            raise ValueError(f'{name}: the two runs saw different rows')
        def log_softmax(x):
            x = x - x.max(1, keepdims=True)
            return x - np.log(np.exp(x).sum(1, keepdims=True))

        lpa, lpb = log_softmax(la), log_softmax(lb)
        # KL(A || B) per row; identical rows give exactly 0, rounding below zero is clipped
        kl.extend(np.maximum((np.exp(lpa) * (lpa - lpb)).sum(1), 0.0).tolist())
        ta, tb = la.argmax(1), lb.argmax(1)
        top1 += int((ta == tb).sum())
        rows += la.shape[0]
        max_abs = max(max_abs, float(np.abs(la - lb).max()))
        # teacher-forced: row i predicts ids[i + 1] (-1 past the prompt)
        target = ia[1:]
        ok = target >= 0
        hit_a += int((ta[ok] == target[ok]).sum())
        hit_b += int((tb[ok] == target[ok]).sum())
        targets += int(ok.sum())
    kl = np.array(kl)
    return {'files': len(files), 'rows': rows, 'top1_equal': top1 / rows, 'kl_median': float(np.median(kl)),
            'kl_max': float(kl.max()), 'max_abs_logit': max_abs, 'next_token_targets': targets,
            'next_token_top1_a': hit_a / targets if targets else None,
            'next_token_top1_b': hit_b / targets if targets else None}


def main(argv: list[str]) -> int:
    if len(argv) == 5 and argv[0] == 'kv':
        report = compare_kv(Path(argv[1]), int(argv[2]), Path(argv[3]), int(argv[4]))
    elif len(argv) == 3 and argv[0] == 'logits':
        report = compare_logits(Path(argv[1]), Path(argv[2]))
    else:
        print(__doc__, file=sys.stderr)
        return 2
    print(json.dumps(report, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
