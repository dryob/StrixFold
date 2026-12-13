"""P14 raw Unix stream worker for an isolated single-R9700 helper.

One connection owns a cold prompt. Start at row zero with a fresh generation
(strictly increasing for the life of this worker); subsequent batches keep
that generation, slot and extent base, and advance request_id by one. The
worker never installs cache state. EOF or a short reply means the caller must
discard the incomplete batch and close, not retry it on this stream.
"""
import argparse
from collections.abc import Callable, Iterator
from contextlib import contextmanager
import logging
import math
import os
from pathlib import Path
import socket
import stat
import struct
import sys

import torch as t

from gfx import Modules
from replay import weights
from tail import BF, Tail


HEADER = struct.Struct('<8s6Q')
IN_MAGIC, OK_MAGIC = b'TFP14IN1', b'TFP14OK1'
HALF = 2048
BATCH = 2 * HALF
INPUT = (
    (BF, (HALF, 4, 5120), 2),
    (t.float32, (HALF, 4), 4),
    (t.int32, (HALF, 512), 4),
    (t.uint8, (HALF // 2, 256), 1),
    (t.uint8, (HALF // 2, 32), 1),
)
OUTPUT = (
    (t.uint8, (HALF, 256)), (t.uint8, (HALF, 32)),
    (t.uint8, (HALF, 64)), (t.uint8, (HALF, 4)),
    (BF, (2, 144, 512)),  # L18, then L19; physical ring order.
)
LOG = logging.getLogger(__name__)


class ProtocolError(ValueError):
    pass


def receive(conn: socket.socket, view: memoryview, *, allow_eof: bool = False) -> bool:
    read = 0
    while read < len(view):
        n = conn.recv_into(view[read:])
        if not n:
            if allow_eof and not read:
                return False
            raise ProtocolError('truncated frame')
        read += n
    return True


def read_half(conn: socket.socket) -> tuple[t.Tensor, ...]:
    fields = []
    for dtype, shape, width in INPUT:
        # Receive into owned, uninitialized CPU memory; a short read never reaches Tail.
        raw = t.empty(math.prod(shape) * width, dtype=t.uint8, device='cpu')
        receive(conn, memoryview(raw.numpy()))
        fields.append(raw.view(dtype).view(shape))
    return tuple(fields)


def output_parts(results: tuple[tuple[t.Tensor, ...], ...]) -> list[memoryview]:
    if len(results) != 2:
        raise ValueError('expected two output halves')
    parts = []
    for half in results:
        for field, (dtype, shape) in zip(half, OUTPUT, strict=True):
            if field.dtype != dtype or field.shape != shape or field.device.type != 'cpu':
                raise ValueError('bad output plane')
            parts.append(memoryview(field.contiguous().view(t.uint8).numpy()).cast('B'))
    return parts


class Worker:
    """Sequential connection owner; weights/modules are shared, not history."""

    def __init__(self, new_tail: Callable[[], Tail], max_tokens: int):
        if sys.byteorder != 'little':
            raise RuntimeError('P14 requires a little-endian host')
        if not BATCH <= max_tokens <= 1 << 32:
            raise ValueError('max_tokens must fit the signed L14 cidx address space')
        self.new_tail = new_tail
        self.max_tokens = max_tokens
        self.last_generation = -1
        self.rows = t.arange(1, HALF + 1, dtype=t.int64, device='cpu')[:, None]

    @t.inference_mode()
    def serve_connection(self, conn: socket.socket) -> None:
        with conn:
            tail = None
            identity = None
            expected_start = 0
            expected_id = 0
            try:
                raw = bytearray(HEADER.size)
                while receive(conn, memoryview(raw), allow_eof=True):
                    magic, generation, request_id, slot, base, start, count = HEADER.unpack(raw)
                    if magic != IN_MAGIC or count != BATCH:
                        raise ProtocolError('bad request magic or count')
                    if start != expected_start or start + BATCH > self.max_tokens:
                        raise ProtocolError('noncontiguous or oversized cold input')
                    if identity is None:
                        if generation <= self.last_generation:
                            raise ProtocolError('stale generation')
                        # Retire a generation even if its admitted first batch later fails.
                        self.last_generation = generation
                        identity = generation, slot, base
                    elif (generation, slot, base) != identity or request_id != expected_id:
                        raise ProtocolError('stale or out-of-order request')

                    halves = read_half(conn), read_half(conn)
                    for i, half in enumerate(halves):
                        idx = half[2]
                        visible = (start + i * HALF + self.rows) // 2
                        if ((idx < -1) | (idx >= visible)).any().item():
                            raise ProtocolError('invalid L14 key address')
                    if tail is None:
                        tail = self.new_tail()
                    parts = output_parts(tail.batch(start, halves))
                    del halves, half, idx
                    # Check and serialize both halves before publishing any bytes.
                    conn.sendall(HEADER.pack(OK_MAGIC, generation, request_id, slot, base, start, count))
                    for part in parts:
                        conn.sendall(part)
                    expected_start = start + BATCH
                    expected_id = request_id + 1
            except ProtocolError as exc:
                LOG.warning('P14 closed at row %d: %s', expected_start, exc)
            except Exception as exc:
                # No error frame, payload logging, compute retry, or tail reuse.
                LOG.warning('P14 closed at row %d: %s', expected_start, type(exc).__name__)


@contextmanager
def private_listener(path: Path) -> Iterator[socket.socket]:
    parent = path.parent.lstat()
    if (not stat.S_ISDIR(parent.st_mode) or parent.st_uid != os.geteuid()
            or stat.S_IMODE(parent.st_mode) != 0o700):
        raise PermissionError('P14 socket requires an existing owner-only 0700 directory')
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(os.fspath(path))  # Never remove or replace a pre-existing endpoint.
        try:
            path.chmod(0o600)
            listener.listen(1)
            yield listener
        finally:
            path.unlink()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('socket', 'modules', 'rope', 'edit'):
        ap.add_argument('--' + key, type=Path, required=True)
    ap.add_argument('--rank', type=Path, nargs=2, required=True)
    ap.add_argument('--max-tokens', type=int, required=True)
    args = ap.parse_args()
    if not BATCH <= args.max_tokens <= 1 << 32:
        ap.error('--max-tokens must fit the signed L14 cidx address space and hold one batch')
    if not t.version.hip or t.cuda.device_count() != 1 or (
            t.cuda.get_device_properties(0).gcnArchName.split(':')[0] != 'gfx1201'):
        raise RuntimeError('only inside an isolated single-R9700 helper environment')
    model_weights = weights(args, args.max_tokens, 'cuda')
    modules = Modules(args.modules)
    t.cuda.synchronize()
    worker = Worker(lambda: Tail(model_weights, args.max_tokens, kernels=modules), args.max_tokens)
    with private_listener(args.socket) as listener:
        while True:
            conn, _ = listener.accept()
            worker.serve_connection(conn)


if __name__ == '__main__':
    main()
