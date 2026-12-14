#!/usr/bin/env python3
"""Host-only lifecycle test; build with zig/tests/server/build.sh first."""

from http.client import HTTPConnection
from pathlib import Path
import json
import select
import signal
import socket
import subprocess
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[3]
FAKE = ROOT / "zig-out/server/fake_serve"
NATIVE = ROOT / "zig-out/server/tensorfold-native"
FIXTURES = ROOT / "zig/tests/server/fixtures"


class ShutdownTest(unittest.TestCase):
    def start_server(self, close_mode, **env):
        proc = subprocess.Popen(
            [FAKE, "serve", FIXTURES, "--host", "127.0.0.1", "--port", "0"],
            env={"TF_FAKE_CLOSE": close_mode, **env},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
        self.addCleanup(self.reap, proc)
        assert proc.stdout is not None
        deadline = time.monotonic() + 5
        while select.select([proc.stdout], [], [], max(0, deadline - time.monotonic()))[0]:
            line = proc.stdout.readline()
            if line.startswith(b"PORT "):
                return proc, int(line.split()[1])
            if not line:
                break
        self.fail("fake server did not announce a port")

    @staticmethod
    def reap(proc):
        if proc.poll() is None:
            proc.kill()
        proc.communicate()

    def test_signals_close_with_idle_keepalive(self):
        for sig in (signal.SIGTERM, signal.SIGINT):
            with self.subTest(signal=sig):
                proc, port = self.start_server("report")
                with socket.create_connection(("127.0.0.1", port), timeout=3) as conn:
                    conn.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
                    with conn.makefile("rb") as response:
                        self.assertIn(b" 200 ", response.readline())
                        length = None
                        for line in iter(response.readline, b"\r\n"):
                            self.assertTrue(line, "incomplete response headers")
                            if line.lower().startswith(b"content-length:"):
                                length = int(line.split(b":", 1)[1])
                        self.assertIsNotNone(length)
                        self.assertEqual(len(response.read(length)), length)
                        start = time.monotonic()
                        proc.send_signal(sig)
                        out, _ = proc.communicate(timeout=6)
                        self.assertEqual(proc.returncode, 0, out)
                        self.assertIn(b"CLOSE begin\nCLOSE done\n", out)
                        self.assertLess(time.monotonic() - start, 4)
                        self.assertEqual(response.read(1), b"")

    def test_stalled_close_forces_exit_only_at_deadline(self):
        for override, grace in (({}, 5), ({"TENSORFOLD_SHUTDOWN_GRACE_S": "2"}, 2)):
            with self.subTest(grace=grace):
                proc, _ = self.start_server("stall", **override)
                start = time.monotonic()
                proc.send_signal(signal.SIGTERM)
                # A second stop does not force early exit or restart the deadline.
                time.sleep(1)
                self.assertIsNone(proc.poll())
                proc.send_signal(signal.SIGINT)
                out, _ = proc.communicate(timeout=grace)
                elapsed = time.monotonic() - start
                self.assertEqual(proc.returncode, 1, out)
                self.assertIn(b"CLOSE begin\n", out)
                self.assertNotIn(b"CLOSE done\n", out)
                self.assertGreaterEqual(elapsed, grace - 0.2)
                self.assertLess(elapsed, grace + 0.8)

    def test_invalid_grace_is_rejected_before_engine_open(self):
        for value in ("0", "36", "1.5", "+5", "05", "1_0", "99999999999999999999"):
            with self.subTest(value=value):
                proc = subprocess.run(
                    [NATIVE, "serve", FIXTURES, "--host", "127.0.0.1", "--port", "0"],
                    env={"TENSORFOLD_SHUTDOWN_GRACE_S": value}, capture_output=True, timeout=3,
                )
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertIn(b"TENSORFOLD_SHUTDOWN_GRACE_S must be whole seconds", proc.stderr)

    def test_active_dispatch_drains_past_default_deadline(self):
        with tempfile.TemporaryDirectory() as tmp:
            scripts = Path(tmp) / "scripts.json"
            scripts.write_text(json.dumps({"default": {"delay_ms": 7000, "chunks": [["done"]]}}))
            proc, port = self.start_server(
                "report", TF_FAKE_SCRIPTS=str(scripts), TENSORFOLD_SHUTDOWN_GRACE_S="10",
            )
            with socket.create_connection(("127.0.0.1", port), timeout=3) as conn:
                body = b'{"prompt":"shutdown test","max_tokens":8}'
                conn.sendall(
                    b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(body)}\r\n\r\n".encode() + body
                )
                # Witness the fake engine's submit through the real metrics route before signalling.
                deadline = time.monotonic() + 3
                metrics = HTTPConnection("127.0.0.1", port, timeout=3)
                try:
                    while time.monotonic() < deadline:
                        metrics.request("GET", "/metrics")
                        if b"tensorfold:requests_running 1" in metrics.getresponse().read().splitlines():
                            break
                        time.sleep(0.01)
                    else:
                        self.fail("request never reached engine dispatch")
                finally:
                    metrics.close()
                start = time.monotonic()
                proc.send_signal(signal.SIGTERM)
                self.assertEqual(conn.recv(1), b"", "shutdown did not unblock the active socket")
                out, _ = proc.communicate(timeout=11)
                elapsed = time.monotonic() - start
                print(f"active dispatch: exit={proc.returncode} after {elapsed:.2f}s, close_done={b'CLOSE done' in out}")
                self.assertEqual(proc.returncode, 0, out)
                self.assertIn(b"CLOSE begin\nCLOSE done\n", out)
                self.assertGreater(elapsed, 5.25, "engine closed before its active dispatch drained")


if __name__ == "__main__":
    unittest.main()
