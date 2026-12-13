#!/usr/bin/env python3
"""Host-only lifecycle test; build with zig/tests/server/build.sh first."""

from pathlib import Path
import select
import signal
import socket
import subprocess
import time
import unittest

ROOT = Path(__file__).resolve().parents[3]
FAKE = ROOT / "zig-out/server/fake_serve"
FIXTURES = ROOT / "zig/tests/server/fixtures"


class ShutdownTest(unittest.TestCase):
    def start_server(self, close_mode):
        proc = subprocess.Popen(
            [FAKE, "serve", FIXTURES, "--host", "127.0.0.1", "--port", "0"],
            env={"TF_FAKE_CLOSE": close_mode},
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


if __name__ == "__main__":
    unittest.main()
