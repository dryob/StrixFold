#!/usr/bin/env python3
"""Stage replay.py's P14 weights for the native helper, offline and CPU-only.

TFP14W01 (little endian): <8sQQ magic, max_tokens, entry count.
TFP14W02 adds u64 edit ID (first 16 SHA-256 hex digits) after the count.
Both use <96sQQQQ entries: NUL-padded name, offset, byte size, K2, reserved zero.
Edits are optional triples .r, .g, .alpha; rank is .r byte size / (4*HIDDEN).
V1 supports rank 1 only; v2 permits rank 1..HIDDEN.
Each payload starts at a 256-byte boundary. K2 is zero for non-trellises.
Ordinary EXL3 linears use strips; routed trellises are raw, one entry per
expert, with FP16 signs stacked expert-major. The loader builds device pointers.
--first-layer F (15..18, default 18) packs layers F..19 and the L20 KV source; the
helper takes its first layer from the pack's names, so the header is unchanged.
"""
import argparse
import hashlib
import json
import math
import mmap
import os
import struct
import tempfile
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

HEADER = struct.Struct('<8sQQ')
EDIT_ID = struct.Struct('<Q')
ENTRY = struct.Struct('<96sQQQQ')
RANK_FOOTER = struct.Struct('<Q8s')
ALIGN = 256
CHUNK = 8 << 20
MAX_JSON = 128 << 20  # Only the cache index and edit header are read into memory.
HIDDEN, HEAD_DIM, INDEX_DIM, Q_LORA, O_LORA = 5120, 512, 128, 1280, 1024
HEADS_PER_RANK, GROUPS_PER_RANK, HALF_WIDTH, EXPERTS = 32, 4, 1152, 384
PROJECTIONS = ('w1', 'w3', 'w2')
# Layers 15..19 all read L14's compressed KV and index selection, the P14 input; L14 itself is a KV source.
FIRST_LAYERS = range(15, 19)
DEFAULT_FIRST = 18
DTYPE_BYTES = {'bfloat16': 2, 'float16': 2, 'float32': 4, 'int16': 2}


@dataclass(frozen=True)
class Span:
    file: BinaryIO
    offset: int
    size: int

    def copy(self, out: BinaryIO) -> None:
        self.file.seek(self.offset)
        left = self.size
        while left:
            raw = self.file.read(min(CHUNK, left))
            if not raw:
                raise ValueError(f'{self.file.name}: truncated payload at {self.file.tell()}')
            out.write(raw)
            left -= len(raw)

    def strips(self, out: BinaryIO, shape: tuple[int, ...]) -> None:
        kt, nt, w16 = shape
        strip = 8 * w16 * 2  # One strip of eight int16 tiles, for one K tile.
        row = nt * w16 * 2
        base = self.offset - self.offset % mmap.ALLOCATIONGRANULARITY
        start = self.offset - base
        # Map just this linear. Emit one N/128 block at a time, in increasing K order.
        with mmap.mmap(self.file.fileno(), start + self.size, access=mmap.ACCESS_READ, offset=base) as view:
            for group in range(nt // 8):
                at = start + group * strip
                out.write(b''.join(view[pos:pos + strip] for pos in range(at, at + kt * row, row)))


@dataclass(frozen=True)
class Payload:
    name: str
    spans: tuple[Span, ...]
    k2: int = 0
    strips_shape: tuple[int, ...] | None = None

    @property
    def size(self) -> int:
        return sum(span.size for span in self.spans)

    def write(self, out: BinaryIO) -> None:
        if self.strips_shape is not None:
            self.spans[0].strips(out, self.strips_shape)
        else:
            for span in self.spans:
                span.copy(out)


def read_json(file: BinaryIO, size: int):
    if not 0 < size <= MAX_JSON:
        raise ValueError(f'{file.name}: invalid JSON length {size}')
    raw = file.read(size)
    if len(raw) != size:
        raise ValueError(f'{file.name}: truncated JSON')
    try:
        return json.loads(raw)
    except ValueError as exc:
        raise ValueError(f'{file.name}: invalid JSON: {exc}') from exc


def make_span(file: BinaryIO, key: str, offset: int, size: int, limit: int) -> Span:
    if type(offset) is not int or type(size) is not int or offset < 0 or size <= 0 or offset + size > limit:
        raise ValueError(f'{file.name}: invalid byte range for {key}')
    return Span(file, offset, size)


def shape_is(shape, expected: tuple[int, ...]) -> bool:
    return isinstance(shape, list) and all(type(d) is int for d in shape) and tuple(shape) == expected


class Rank:
    def __init__(self, file: BinaryIO, first: int = DEFAULT_FIRST):
        self.file = file
        prefixes = tuple(f'layers.{layer}.' for layer in range(first, 21))
        end = os.fstat(file.fileno()).st_size - RANK_FOOTER.size
        if end < 0:
            raise ValueError(f'{file.name}: truncated TFDSRK01 footer')
        file.seek(end)
        offset, tag = RANK_FOOTER.unpack(file.read(RANK_FOOTER.size))
        if tag != b'TFDSRK01' or offset > end:
            raise ValueError(f'{file.name}: expected a TFDSRK01 rank cache')
        self.data_end = offset
        file.seek(offset)
        index = read_json(file, end - offset)
        if not isinstance(index, list):
            raise TypeError(f'{file.name}: expected a TFDSRK01 index array')
        self.items = {}
        for row in index:
            if not isinstance(row, list) or len(row) != 5 or not isinstance(row[0], str):
                raise ValueError(f'{file.name}: invalid TFDSRK01 index row')
            key, *info = row
            if key.startswith(prefixes):
                if key in self.items:
                    raise ValueError(f'{file.name}: duplicate cache key {key}')
                self.items[key] = info

    def info(self, key: str):
        try:
            return self.items[key]
        except KeyError:
            raise ValueError(f'{self.file.name}: missing {key}') from None

    def tensor(self, key: str, dtype: str, shape: tuple[int, ...]) -> Span:
        actual_dtype, actual_shape, at, size = self.info(key)
        if (actual_dtype != dtype or not shape_is(actual_shape, shape) or
                size != math.prod(shape) * DTYPE_BYTES[dtype]):
            raise ValueError(f'{self.file.name}: {key} must be {dtype} {shape} (got {actual_dtype} {actual_shape})')
        return make_span(self.file, key, at, size, self.data_end)

    def plain(self, key: str, dtype: str, shape: tuple[int, ...], *, explicit: bool = False) -> Span:
        # The key suffix is how Torch prints a dtype; the index dtype field is unqualified.
        return self.tensor(key + ('|torch.' + dtype if explicit else '|None'), dtype, shape)

    def trellis(self, key: str, k: int, n: int, allowed: tuple[int, ...]) -> tuple[Span, tuple[int, ...], int]:
        _, shape, _, _ = self.info(key)
        for k2 in allowed:
            expected = (k // 16, n // 16, 8 * k2)
            if shape_is(shape, expected):
                return self.tensor(key, 'int16', expected), expected, k2
        raise ValueError(f'{self.file.name}: invalid trellis shape for {key}: {shape}; '
                         f'expected [{k // 16}, {n // 16}, 8*K2] with K2 in {allowed}')


def linear(dst: str, rank: Rank, src: str, k: int, n: int,
           cols: tuple[int, int] | None = None, rows: tuple[int, int] | None = None) -> Iterator[Payload]:
    key = f'{src}|{cols}|{rows}|'
    span, shape, k2 = rank.trellis(key+'tr', k, n, (8, 10, 12, 16))
    yield Payload(dst+'.tr', (span,), k2, shape)
    for part, width in (('suh', k), ('svh', n)):
        yield Payload(dst+'.'+part, (rank.tensor(key+part, 'float16', (width,)),))


def expert_dims(proj: str, half: tuple[int, int]):
    return (HALF_WIDTH, HIDDEN, None, half) if proj == 'w2' else (HIDDEN, HALF_WIDTH, half, None)


def experts(dst: str, rank: Rank, src: str, half: tuple[int, int]) -> Iterator[Payload]:
    signs = {f'{proj}.{part}': [] for proj in PROJECTIONS for part in ('suh', 'svh')}
    for e in range(EXPERTS):
        widths = []
        for proj in PROJECTIONS:
            k, n, cols, rows = expert_dims(proj, half)
            key = f'{src}.{e}.{proj}|{cols}|{rows}|'
            span, _, k2 = rank.trellis(key+'tr', k, n, (4, 6, 8, 10, 12))
            widths.append(k2)
            yield Payload(f'{dst}.{proj}.tr.{e}', (span,), k2)
            for part, width in (('suh', k), ('svh', n)):
                signs[f'{proj}.{part}'].append(rank.tensor(key+part, 'float16', (width,)))
        if widths[0] != widths[1]:
            raise ValueError(f'{rank.file.name}: {src}.{e}: different gate/up K2 {widths[:2]}')
    for name, spans in signs.items():
        yield Payload(f'{dst}.{name}', tuple(spans))


class Edits:
    def __init__(self, file: BinaryIO):
        self.file = file
        self.end = os.fstat(file.fileno()).st_size
        raw = file.read(8)
        if len(raw) != 8:
            raise ValueError(f'{file.name}: truncated edit header length')
        size, = struct.unpack('<Q', raw)
        self.base = 8 + size
        if self.base > self.end:
            raise ValueError(f'{file.name}: truncated edit header')
        self.header = read_json(file, size)
        if not isinstance(self.header, dict):
            raise TypeError(f'{file.name}: expected a safetensors edit header')

    def identity(self) -> int:
        self.file.seek(0)
        h = hashlib.sha256()
        while raw := self.file.read(CHUNK):
            h.update(raw)
        return int(h.hexdigest()[:16], 16)

    def needs_binding(self) -> bool:
        # The ranks require a bound pack for rank-k anywhere, even if L18/19 are plain.
        return any(key.endswith('.edit.r') and isinstance(item, dict) and
                   isinstance(shape := item.get('shape'), list) and len(shape) == 2 and
                   type(shape[0]) is int and shape[0] > 1 for key, item in self.header.items())

    def projection(self, src: str) -> dict[str, Span]:
        stem = src + '.edit.'
        if not any(stem + part in self.header for part in ('r', 'g', 'alpha')):
            return {}
        out = {}
        for part, width in (('r', HIDDEN), ('g', HIDDEN), ('alpha', 1)):
            key = stem + part
            item = self.header.get(key)
            shape = item.get('shape') if isinstance(item, dict) else None
            if part == 'r' and isinstance(shape, list) and len(shape) == 2 and type(shape[0]) is int and 1 <= shape[0] <= HIDDEN:
                expected = (shape[0], HIDDEN)
            else:
                expected = (width,)
            if not isinstance(item, dict) or item.get('dtype') != 'F32' or not shape_is(shape, expected):
                raise ValueError(f'{self.file.name}: missing or invalid F32 edit {key}, expected {expected}')
            size = 4 * math.prod(expected)
            offsets = item.get('data_offsets')
            if (not isinstance(offsets, list) or len(offsets) != 2 or
                    any(type(o) is not int for o in offsets) or offsets[0] < 0 or offsets[1]-offsets[0] != size):
                raise ValueError(f'{self.file.name}: invalid edit offsets for {key}')
            out[part] = make_span(self.file, key, self.base + offsets[0], size, self.end)
        return out


def span_of(rank: int, width: int) -> tuple[int, int]:
    return rank * width, (rank + 1) * width


def weight_payloads(ranks: list[Rank], edits: Edits | None, first: int = DEFAULT_FIRST) -> Iterator[Payload]:
    def plain(dst, src, dtype, shape, *, explicit=False):
        return Payload(dst, (ranks[0].plain(src, dtype, shape, explicit=explicit),))

    def hc(dst, src, kind):
        for part, shape in (('fn', (24, 4*HIDDEN)), ('scale', (3,)), ('base', (24,))):
            yield plain(f'{dst}.{part}', f'{src}hc_{kind}_{part}', 'float32', shape, explicit=True)
        yield plain(f'{dst}.norm', f'{src}{kind}_norm.weight', 'bfloat16', (HIDDEN,))

    for layer in range(first, 21):
        p = f'layers.{layer}.'
        a = ranks[0]
        yield from hc(f'{layer}.am', p, 'attn')
        if layer == 20:
            yield from linear('20.comp', a, p+'attn.compressor.wkv', HIDDEN, HEAD_DIM)
            yield plain('20.norm', p+'attn.compressor.norm.weight', 'bfloat16', (HEAD_DIM,))
            yield from linear('20.idx', a, p+'attn.indexer.wk', HEAD_DIM, INDEX_DIM)
            yield plain('20.inorm', p+'attn.indexer.k_norm.weight', 'bfloat16', (INDEX_DIM,))
            continue
        yield from hc(f'{layer}.fm', p, 'ffn')
        yield from linear(f'{layer}.qa', a, p+'attn.wq_a', HIDDEN, Q_LORA)
        yield plain(f'{layer}.qn', p+'attn.q_norm.weight', 'bfloat16', (Q_LORA,))
        yield from linear(f'{layer}.kv', a, p+'attn.wkv', HIDDEN, HEAD_DIM)
        yield plain(f'{layer}.kn', p+'attn.kv_norm.weight', 'bfloat16', (HEAD_DIM,))
        yield plain(f'{layer}.gate.weight', p+'ffn.gate.weight', 'float16', (EXPERTS, HIDDEN), explicit=True)
        yield plain(f'{layer}.gate.bias', p+'ffn.gate.bias', 'float32', (EXPERTS,), explicit=True)
        oe = edits.projection(p+'attn.wo_b') if edits else {}
        se = edits.projection(p+'ffn.shared_experts.w2') if edits else {}
        qb_n = HEADS_PER_RANK * HEAD_DIM
        oa_k = qb_n // GROUPS_PER_RANK
        ob_k = GROUPS_PER_RANK * O_LORA
        for r, rank in enumerate(ranks):
            dst = f'{layer}.ranks.{r}'
            half = span_of(r, HALF_WIDTH)
            yield from linear(dst+'.qb', rank, p+'attn.wq_b', Q_LORA, qb_n, cols=span_of(r, qb_n))
            sink = rank.plain(p+'attn.attn_sink', 'float32', (2 * HEADS_PER_RANK,), explicit=True)
            yield Payload(dst+'.sink', (Span(sink.file, sink.offset + r*HEADS_PER_RANK*4, HEADS_PER_RANK*4),))
            for j in range(GROUPS_PER_RANK):
                yield from linear(f'{dst}.oa.{j}', rank, p+f'attn.wo_a.slice.{r*GROUPS_PER_RANK+j}', oa_k, O_LORA)
            yield from linear(dst+'.ob', rank, p+'attn.wo_b', ob_k, HIDDEN, rows=span_of(r, ob_k))
            for edit, parts in (('oe', oe), ('se', se)):
                for part, span in parts.items():
                    yield Payload(f'{dst}.{edit}.{part}', (span,))
            yield from experts(dst+'.experts', rank, p+'ffn.experts', half)
            for proj in PROJECTIONS:
                k, n, cols, rows = expert_dims(proj, half)
                yield from linear(f'{dst}.shared.{proj}', rank, p+'ffn.shared_experts.'+proj, k, n, cols, rows)


def write_pack(out: Path, max_tokens: int, payloads: list[Payload], edit_id: int | None) -> int:
    offset = HEADER.size + (EDIT_ID.size if edit_id is not None else 0) + len(payloads) * ENTRY.size
    entries = []
    for payload in payloads:
        offset += -offset % ALIGN
        size = payload.size
        entries.append((payload.name.encode('ascii'), offset, size, payload.k2, 0))
        offset += size

    # Publish only after writing every payload; leave existing output intact on errors.
    tmp = None
    try:
        fd, name = tempfile.mkstemp(dir=out.parent, prefix='.p14-')
        tmp = Path(name)
        with os.fdopen(fd, 'wb') as file:
            file.write(HEADER.pack(b'TFP14W01' if edit_id is None else b'TFP14W02', max_tokens, len(entries)))
            if edit_id is not None:
                file.write(EDIT_ID.pack(edit_id))
            for entry in entries:
                file.write(ENTRY.pack(*entry))
            for payload, (_, at, _, _, _) in zip(payloads, entries, strict=True):
                file.seek(at)
                payload.write(file)
        os.replace(tmp, out)
        tmp = None
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return offset


def stage(rank_paths: list[Path], rope: Path, edit: Path | None, max_tokens: int, out: Path,
          first: int = DEFAULT_FIRST) -> None:
    if not 0 < max_tokens <= 1 << 32:  # Signed L14 key-address space.
        raise ValueError('max-tokens must be in 1..2^32')
    if first not in FIRST_LAYERS:
        raise ValueError(f'first-layer must be in {FIRST_LAYERS.start}..{FIRST_LAYERS.stop - 1}')
    rope_paths = [rope/f'rope-compressed-{name}.f32' for name in ('cos', 'sin')]
    with ExitStack() as stack:
        def open_input(path: Path) -> BinaryIO:
            if out.exists() and out.samefile(path):
                raise ValueError(f'output aliases input {path}')
            return stack.enter_context(path.open('rb'))

        payloads = []
        for name, path in zip(('cos', 'sin'), rope_paths, strict=True):
            file = open_input(path)
            span = make_span(file, name, 0, max_tokens * 32 * 4, os.fstat(file.fileno()).st_size)
            payloads.append(Payload(name, (span,)))
        ranks = [Rank(open_input(path), first) for path in rank_paths]
        edits = Edits(open_input(edit)) if edit is not None else None
        payloads.extend(weight_payloads(ranks, edits, first))
        edit_id = edits.identity() if edits is not None and edits.needs_binding() else None
        size = write_pack(out, max_tokens, payloads, edit_id)
    print(f'{out}: {len(payloads)} entries, {size} bytes, max_tokens={max_tokens}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--rank', type=Path, nargs=2, required=True, metavar=('RANK0', 'RANK1'))
    parser.add_argument('--rope', type=Path, required=True, metavar='DIR')
    parser.add_argument('--edit', type=Path, metavar='PATH', help='same TF_DS_EDIT file as the ranks (omit for plain)')
    parser.add_argument('--max-tokens', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True, metavar='FILE')
    parser.add_argument('--first-layer', type=int, default=DEFAULT_FIRST, metavar='F',
                        help='first layer the helper runs (15..18; the ranks need the same TF_DS_TAIL_FROM)')
    args = parser.parse_args()
    try:
        stage(args.rank, args.rope, args.edit, args.max_tokens, args.out, args.first_layer)
    except (OSError, ValueError, TypeError, struct.error) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
