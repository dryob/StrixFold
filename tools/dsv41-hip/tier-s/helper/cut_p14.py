#!/usr/bin/env python3
"""Copy an already-staged P14 pack from a later cut without decoding its weights.

With --stop, produce an intermediate [first,stop) pack for p14-cuda replay.
Without it, retain L20 and produce an ordinary helper pack.
"""
import argparse
from pathlib import Path

from stage_p14 import HEADER, EDIT_ID, ENTRY, Payload, Span, write_pack


def cut(src: Path, first: int, out: Path, stop: int = 21) -> None:
    with src.open('rb') as f:
        magic, limit, count = HEADER.unpack(f.read(HEADER.size))
        edit = EDIT_ID.unpack(f.read(EDIT_ID.size))[0] if magic == b'TFP14W02' else None
        payloads = []
        for _ in range(count):
            raw, offset, size, k2, _reserved = ENTRY.unpack(f.read(ENTRY.size))
            name = raw.rstrip(b'\0').decode('ascii')
            if name in ('cos', 'sin') or first <= int(name.partition('.')[0]) < stop:
                payloads.append(Payload(name, (Span(f, offset, size),), k2))
        size = write_pack(out, limit, payloads, edit)
        print(f'{out}: {len(payloads)} entries, {size} bytes, max_tokens={limit}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('src', type=Path)
    ap.add_argument('first', type=int)
    ap.add_argument('out', type=Path)
    ap.add_argument('--stop', type=int, default=21)
    args = ap.parse_args()
    cut(args.src, args.first, args.out, args.stop)
