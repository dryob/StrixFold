"""CPU-only P14 wire tests: literal ABI and a deterministic Tail.batch double."""
import contextlib
import socket
import stat
import struct
import tempfile
import threading
import unittest
from pathlib import Path

import torch as t


HEADER = struct.Struct('<8s6Q')


def header(gen, seq, start=0, *, magic=b'TFP14IN1', slot=3, base=65536, count=4096):
    return HEADER.pack(magic, gen, seq, slot, base, start, count)


def repeated(sock, word, count):
    # Stream the full-size fixture without keeping a second copy of it in RAM.
    window = (128 << 10) // len(word)
    block = word * window
    for _ in range(count // window):
        sock.sendall(block)
    if count % window:
        sock.sendall(word * (count % window))


def send_batch(sock, gen, seq, start=0, tag=1, *, invalid_b=False):
    frame = header(gen, seq, start)
    sock.sendall(frame[:11])
    sock.sendall(frame[11:])
    for half in range(2):
        x = tag + half
        repeated(sock, struct.pack('<H', 0x3f80 + x), 2048 * 4 * 5120)
        repeated(sock, struct.pack('<f', x + 0.25), 2048 * 4)
        pick = start // 2 + half * 1024
        # The first new key is invisible on row 0, visible from row 1.
        row0 = [-1] * 512
        if invalid_b and half:
            row0[-1] = pick
        sock.sendall(struct.pack('<513i', *row0, pick))
        repeated(sock, b'\xff' * 4, 2048 * 512 - 513)
        repeated(sock, bytes([x + 10]), 1024 * 256)
        repeated(sock, bytes([x + 20]), 1024 * 32)


class BatchDouble:
    def __init__(self, fixture):
        self.fixture = fixture
        self.end = 0
        self.calls = []

    def batch(self, start, halves):
        self.calls.append(start)
        assert start == self.end
        output = []
        for half, (h, pre, idx, codes, scales) in enumerate(halves):
            x = h.view(t.int16)[0, 0, 0].item() - 0x3f80
            assert [(v.dtype, tuple(v.shape)) for v in (h, pre, idx, codes, scales)] == [
                (t.bfloat16, (2048, 4, 5120)), (t.float32, (2048, 4)),
                (t.int32, (2048, 512)), (t.uint8, (1024, 256)), (t.uint8, (1024, 32)),
            ]
            assert h.view(t.int16)[-1, -1, -1].item() == 0x3f80 + x
            assert pre[-1, -1].item() == x + 0.25
            assert idx[0, 0].item() == idx[-1, -1].item() == -1
            assert idx[1, 0].item() == start // 2 + half * 1024
            assert codes[-1, -1].item() == x + 10 and scales[-1, -1].item() == x + 20
            if half and self.fixture.failure == 'batch':
                raise RuntimeError('simulated failure after A')
            planes = tuple(t.full((2048, n), x + i, dtype=t.uint8)
                           for i, n in enumerate((256, 32, 64, 4)))
            rings = t.empty(2, 144, 512, dtype=t.bfloat16).view(t.int16)
            rings[0].fill_(0x4000 + x)
            rings[1].fill_(0x4100 + x)
            if half and self.fixture.failure == 'output':
                rings = rings[:, :-1, :]
            output.append((*planes, rings.view(t.bfloat16)))
            self.end += 2048
        return output


class LiveTest(unittest.TestCase):
    def setUp(self):
        import live
        self.live = live
        t.set_num_threads(1)
        self.tails = []
        self.failure = None
        self.worker = live.Worker(self.new_tail, max_tokens=8192)

    def new_tail(self):
        obj = BatchDouble(self)
        self.tails.append(obj)
        return obj

    @contextlib.contextmanager
    def connected(self, listener=None):
        if listener is None:
            server, client = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        else:
            client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            client.settimeout(5)
            client.connect(listener.getsockname())
            server, _ = listener.accept()
        with client, server:
            client.settimeout(5)
            server.settimeout(5)
            thread = threading.Thread(target=self.worker.serve_connection, args=(server,), daemon=True)
            thread.start()
            try:
                yield client
            finally:
                client.close()
                thread.join(6)
                self.assertFalse(thread.is_alive(), 'worker did not close the connection')

    def response(self, sock, request, tag):
        with sock.makefile('rb') as f:
            self.assertEqual(f.read(56), b'TFP14OK1' + request[8:])
            for x in (tag, tag + 1):
                for i, width in enumerate((256, 32, 64, 4)):
                    self.assertEqual(f.read(2048 * width), bytes([x + i]) * (2048 * width))
                for prefix in (0x4000, 0x4100):
                    self.assertEqual(f.read(144 * 512 * 2), struct.pack('<H', prefix + x) * (144 * 512))

    def closed_without_reply(self, sock):
        try:
            self.assertEqual(sock.recv(1), b'')
        except ConnectionResetError:
            pass  # Linux may reset a stream with unread request bytes.

    def test_private_socket_round_trip_and_fresh_tail_per_prompt(self):
        with tempfile.TemporaryDirectory(dir='.', prefix='.p14-') as folder:
            path = Path(folder).relative_to(Path.cwd()) / 'worker.sock'
            with self.live.private_listener(path) as listener:
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
                with self.connected(listener) as sock:
                    for seq, start, tag in ((9, 0, 1), (10, 4096, 3)):
                        send_batch(sock, 27, seq, start, tag)
                        self.response(sock, header(27, seq, start), tag)
                with self.connected(listener) as sock:
                    send_batch(sock, 28, 1, tag=5)
                    self.response(sock, header(28, 1), 5)
            self.assertFalse(path.exists())
        self.assertEqual([tail.calls for tail in self.tails], [[0, 4096], [0]])

    def test_rejects_nonprivate_directory(self):
        with tempfile.TemporaryDirectory(dir='.', prefix='.p14-') as folder:
            path = Path(folder).relative_to(Path.cwd())
            path.chmod(0o755)
            with self.assertRaises(PermissionError), self.live.private_listener(path / 'worker.sock'):
                self.fail('listener opened in a nonprivate directory')

    def test_invalid_header_closes_before_payload(self):
        for bad in (header(2, 1, count=2048), header(2, 1, magic=b'TFP14OK1'),
                    header(2, 1, 4096), struct.pack('<Q', 56) + header(2, 1)):
            with self.subTest(bad=bad), self.connected() as sock:
                sock.sendall(bad)
                self.closed_without_reply(sock)
        self.assertEqual(self.tails, [])

    def test_stale_or_out_of_order_closes_active_prompt(self):
        cases = (('generation', 99), ('request_id', 11), ('request_id', 13),
                 ('slot', 4), ('base', 131072), ('start', 0))
        for gen, (field, value) in enumerate(cases, 5):
            with self.subTest(field=field, value=value), self.connected() as sock:
                send_batch(sock, gen, 11)
                self.response(sock, header(gen, 11), 1)
                args = {'gen': gen, 'seq': 12, 'start': 4096}
                args[{'generation': 'gen', 'request_id': 'seq'}.get(field, field)] = value
                sock.sendall(header(**args))
                self.closed_without_reply(sock)
        self.assertEqual([tail.calls for tail in self.tails], [[0]] * len(cases))

    def test_short_request_retires_generation_without_running_batch(self):
        with self.connected() as sock:
            sock.sendall(header(5, 1) + b'\x00')
            sock.shutdown(socket.SHUT_WR)
            self.closed_without_reply(sock)
        with self.connected() as sock:
            sock.sendall(header(5, 1))
            self.closed_without_reply(sock)
        self.assertFalse(any(tail.calls for tail in self.tails))

    def test_invalid_b_selection_never_runs_a(self):
        with self.connected() as sock:
            send_batch(sock, 5, 1, invalid_b=True)
            self.closed_without_reply(sock)
        self.assertFalse(any(tail.calls for tail in self.tails))

    def test_batch_or_output_failure_writes_no_response_header(self):
        for gen, failure in enumerate(('batch', 'output'), 5):
            self.failure = failure
            with self.subTest(failure=failure), self.connected() as sock:
                send_batch(sock, gen, 1)
                self.closed_without_reply(sock)
        self.failure = None
        with self.connected() as sock:
            send_batch(sock, 7, 1)
            self.response(sock, header(7, 1), 1)
        self.assertEqual([tail.calls for tail in self.tails], [[0], [0], [0]])


if __name__ == '__main__':
    unittest.main()
