#!/usr/bin/env python3
"""Run the real Tier S rank0 launcher against fake_serve in a no-device sandbox."""

import fcntl
import os
from pathlib import Path
import select
import shlex
import signal
import socket
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
TOOLS = ROOT / "tools/dsv41-hip"
FAKE = ROOT / "zig-out/server/fake_serve"
LOCK = Path("/var/tmp/halo-gpu.lock")


def exercise(home: Path) -> None:
    interfaces = Path("/proc/net/dev").read_text().splitlines()[2:]
    assert {line.split(":")[0].strip() for line in interfaces} == {"lo"}
    assert not LOCK.exists() and not Path("/dev/kfd").exists() and not Path("/dev/dri").exists()
    deploy = home / "tfp/deploy/current"
    (deploy / "tools").mkdir(parents=True)
    (deploy / "tools/dsv41-hip").symlink_to(TOOLS)
    (deploy / "DEPLOY.json").write_text('{"commit":"host-fixture"}\n')
    rope = home / "rope"
    rope.mkdir()
    for table in ("plain-cos", "plain-sin", "compressed-cos", "compressed-sin"):
        (rope / f"rope-{table}.f32").write_bytes(bytes(128 * 64))
    bin_dir = home / "tier-s/bin"
    bin_dir.mkdir(parents=True)
    fake = bin_dir / "tensorfold-native"
    fake.write_text(f'#!/bin/sh\nTF_FAKE_CLOSE=report exec {shlex.quote(str(FAKE))} "$@"\n')
    fake.chmod(0o700)
    conf = home / "tfp/run/conf/my.conf"
    conf.parent.mkdir(parents=True)
    conf.write_text(f"""
DEPLOY_DIR={shlex.quote(str(deploy))}
MODEL_DIR={shlex.quote(str(ROOT / 'zig/tests/server/fixtures'))}
DS_KIT={shlex.quote(str(rope))}
ENGINE_CPUS={min(os.sched_getaffinity(0))}
BUNDLE= RANK_CACHE= ENGRAM_DIR= TOKEN_MAP= RUN_ROOT= KIT_SUBDIR= BUNDLE_SHA256=fixture
MODALITIES=text PARALLEL=1 STREAMS=1 CONTEXT=8 WORLD=2 GRAPHS=0 COLL_KIND=host DRAFTS=0
GPU_STRICT=0 HIP_DEVICE=0 MEMORY_LIMIT_GB=0 ARENA_GIB=0 ROUND_ROWS=1
COLL_STRIPE_MIB=0 COLL_RTO_MIN_US=0 COLL_PROGRESS_MS=0 COLL_STAGING=0
TP_DATA_PORT= TP_STRIPE= ROUND_MS= DRAFT_MS= AUX= MASTER_IP=127.0.0.1 TP_PORT=0
SERVE_HOST=127.0.0.1 SERVE_PORT=0 SERVE_NAME=fixture MAX_TOKENS=8 TEMPERATURE=0
PROMPT_CACHE_GIB=0 THINKING=0 LOOP_GUARD=0
""")
    proc = subprocess.Popen(
        ["/bin/bash", TOOLS / "tier-s/rank.sh", "0", "plain"],
        env={"HOME": str(home), "PATH": "/usr/bin:/bin"},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True, bufsize=0,
    )
    try:
        assert proc.stdout is not None
        assert select.select([proc.stdout], [], [], 5)[0], "launcher not ready"
        line = proc.stdout.readline()
        # The fixture prints startup lines before publishing PORT.
        while line and not line.startswith(b"PORT "):
            assert select.select([proc.stdout], [], [], 5)[0], line
            line = proc.stdout.readline()
        assert line.startswith(b"PORT "), (line, proc.returncode)
        port = int(line.split()[1])
        with LOCK.open("rb") as lock, socket.create_connection(("127.0.0.1", port), 2) as conn:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                raise AssertionError("the running engine did not hold the launcher lock")
            conn.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
            with conn.makefile("rb") as response:
                assert b" 200 " in response.readline()
            # Signal only the launcher PID, not the process group or an inferred child PID.
            proc.send_signal(signal.SIGTERM)
            assert proc.wait(timeout=6) == 0, f"launcher exited {proc.returncode} on SIGTERM"
            out, _ = proc.communicate(timeout=1)
            assert b"CLOSE begin\nCLOSE done\n" in out, out
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        if proc.stdout is not None and not proc.stdout.closed:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate(timeout=2)
    print("rank0 launcher PID received SIGTERM; engine closed and released the lock")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        exercise(Path(sys.argv[1]))
    else:
        with tempfile.TemporaryDirectory(prefix="rank-launcher-") as scratch:
            subprocess.run([
                "bwrap", "--die-with-parent", "--unshare-net", "--ro-bind", "/", "/",
                "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/var/tmp",
                "--bind", scratch, scratch, sys.executable, __file__, scratch,
            ], check=True, timeout=15)
