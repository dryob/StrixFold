#!/usr/bin/env python3
"""Drive the host-only follower_stop_fixture binary with real signals and TCP frames."""

import select
import signal
import socket
import subprocess
import sys
import time


def probe(binary, mode):
    stalled = mode == "stalled"
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(3)
        args = [binary, str(listener.getsockname()[1])]
        if stalled:
            args.append("stall")
        with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0) as proc:
            try:
                with listener.accept()[0] as peer:
                    assert proc.stdout is not None
                    assert select.select([proc.stdout], [], [], 3)[0]
                    assert proc.stdout.readline() == b"ready\n"
                    start = time.monotonic()
                    if mode == "done":
                        peer.sendall(b"\x09\0\0\0\x09" + bytes(8))
                    else:
                        # A partial body must not strand the owner in a blocking recv.
                        peer.sendall(b"\x09\0\0\0\x09")
                        time.sleep(0.1)
                        start = time.monotonic()
                        proc.send_signal(signal.SIGTERM)
                        if stalled:
                            time.sleep(1)
                            assert proc.poll() is None
                            proc.send_signal(signal.SIGTERM)
                    out, err = proc.communicate(timeout=6)
                    elapsed = time.monotonic() - start
                    if stalled:
                        assert proc.returncode == 1 and out == b"stopping\nclose begin\n", (proc.returncode, out, err)
                        assert 4.8 <= elapsed < 5.8, elapsed
                    else:
                        prefix = b"done\n" if mode == "done" else b"stopping\n"
                        assert proc.returncode == 0 and out == prefix + b"close begin\nclose done\n", (proc.returncode, out, err)
                        assert elapsed < 2, elapsed
                        peer.settimeout(1)
                        assert peer.recv(1) == b""
                print(f"{mode}: exit {proc.returncode} in {elapsed:.3f}s")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.communicate()


if __name__ == "__main__":
    for case in ("done", "signal", "stalled"):
        probe(sys.argv[1], case)
