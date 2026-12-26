#!/usr/bin/env python3
"""Host-only lifecycle test; build with zig/tests/server/build.sh first."""

from contextlib import closing
from http.client import HTTPConnection, RemoteDisconnected
import json
from pathlib import Path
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
        startup = []
        deadline = time.monotonic() + 5
        while select.select([proc.stdout], [], [], max(0, deadline - time.monotonic()))[0]:
            line = proc.stdout.readline()
            if line.startswith(b"PORT "):
                return proc, int(line.split()[1])
            if not line:
                break
            startup.append(line)
        self.fail(f"fake server did not announce a port\n{b''.join(startup).decode(errors='replace')}")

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
        proc, _ = self.start_server("stall")
        start = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        # A second stop does not force early exit or restart the deadline.
        time.sleep(1)
        self.assertIsNone(proc.poll())
        proc.send_signal(signal.SIGINT)
        out, _ = proc.communicate(timeout=5)
        elapsed = time.monotonic() - start
        self.assertEqual(proc.returncode, 1, out)
        self.assertIn(b"CLOSE begin\n", out)
        self.assertNotIn(b"CLOSE done\n", out)
        self.assertGreaterEqual(elapsed, 4.8)
        self.assertLess(elapsed, 5.8)

    def test_invalid_grace_is_rejected_before_engine_open(self):
        for value in ("0", "36", "-1", "+5", "05", " 5", "5 ", "1.5", "1_0", "99999999999999999999"):
            with self.subTest(value=value):
                proc = subprocess.run(
                    [NATIVE, "serve", FIXTURES],
                    env={"TENSORFOLD_SHUTDOWN_GRACE_S": value}, capture_output=True, timeout=3,
                )
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertIn(b"TENSORFOLD_SHUTDOWN_GRACE_S must be whole seconds", proc.stderr)

    def stop_during_dispatch(self, *, delay_ms, grace, close_mode="report"):
        # The fake engine can observe cancellation only after its current round.
        with tempfile.NamedTemporaryFile(mode="w") as scripts:
            json.dump({"default": {"delay_ms": delay_ms, "chunks": [["done"]]}}, scripts)
            scripts.flush()
            proc, port = self.start_server(
                close_mode, TF_FAKE_SCRIPTS=scripts.name, TENSORFOLD_SHUTDOWN_GRACE_S=str(grace),
            )
        with closing(HTTPConnection("127.0.0.1", port, timeout=3)) as conn:
            conn.request(
                "POST", "/v1/completions", b'{"prompt":"shutdown test","max_tokens":8}',
                {"Content-Type": "application/json"},
            )
            # Wait for actual engine submission before signalling the process.
            with closing(HTTPConnection("127.0.0.1", port, timeout=3)) as metrics:
                deadline = time.monotonic() + 3
                while time.monotonic() < deadline:
                    metrics.request("GET", "/metrics")
                    if b"tensorfold:requests_running 1" in metrics.getresponse().read().splitlines():
                        break
                    time.sleep(0.01)
                else:
                    self.fail("request never reached engine dispatch")
            start = time.monotonic()
            proc.send_signal(signal.SIGTERM)
            with self.assertRaises(RemoteDisconnected):
                conn.getresponse()
        out, _ = proc.communicate(timeout=grace + 1)
        return proc.returncode, out, time.monotonic() - start

    def test_active_dispatch_drains_past_default_deadline(self):
        code, out, elapsed = self.stop_during_dispatch(delay_ms=7000, grace=10)
        self.assertEqual(code, 0, out)
        self.assertIn(b"CLOSE begin\nCLOSE done\n", out)
        self.assertGreater(elapsed, 6, "closed before the active dispatch drained")

    def test_stalled_close_gets_only_remaining_grace(self):
        code, out, elapsed = self.stop_during_dispatch(delay_ms=1500, grace=3, close_mode="stall")
        self.assertEqual(code, 1, out)
        self.assertIn(b"CLOSE begin\n", out)
        self.assertNotIn(b"CLOSE done\n", out)
        self.assertGreaterEqual(elapsed, 2.8)
        self.assertLess(elapsed, 3.8)

    def test_deadline_with_busy_worker_skips_close(self):
        code, out, elapsed = self.stop_during_dispatch(delay_ms=7000, grace=1)
        self.assertEqual(code, 1, out)
        self.assertNotIn(b"CLOSE begin\n", out)
        self.assertGreaterEqual(elapsed, 0.8)
        self.assertLess(elapsed, 1.8)


if __name__ == "__main__":
    unittest.main()
