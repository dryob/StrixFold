"""Host-only first-light lease regressions: python3 tools/dsv41-hip/test_lock_watch.py."""

import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time
import unittest


TOOLS = Path(os.environ.get("TEST_SERVE_TOOLS", Path(__file__).resolve().parent))


class LockWatchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run_dir = Path(self.tmp.name)
        self.lock = self.run_dir / "gpu.lock"
        self.pidfile = self.run_dir / "rank0.pid"
        shim = self.run_dir / "flock"
        shim.write_text(
            '#!/bin/bash\nargs=("$@")\nfor i in "${!args[@]}"; do\n'
            '  [[ ${args[i]} != /var/tmp/halo-gpu.lock ]] || args[i]=$TEST_LOCK\n'
            'done\nexec "$TEST_REAL_FLOCK" "${args[@]}"\n'
        )
        shim.chmod(0o700)
        flock = shutil.which("flock")
        if flock is None:
            self.fail("host regression requires util-linux flock")
        self.env = {
            "PATH": f"{self.run_dir}:{os.defpath}", "HOME": str(self.run_dir),
            "TEST_LOCK": str(self.lock), "TEST_REAL_FLOCK": flock,
        }

    def process(self, *args):
        proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, start_new_session=True, env=self.env)
        self.addCleanup(self.reap, proc)
        return proc

    @staticmethod
    def reap(proc):
        if proc.poll() is None:
            # Each fixture owns a fresh session, including a pre-fix watcher and its sleep.
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)

    def wait_for(self, predicate, message):
        deadline = time.monotonic() + 5
        while not predicate():
            if time.monotonic() >= deadline:
                self.fail(message)
            time.sleep(0.02)

    def available(self):
        with self.lock.open("a") as fd:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            return True

    def watch(self, grace):
        watcher = self.process("flock", "-F", self.lock, TOOLS / "lock_watch.sh", self.pidfile, str(grace))
        self.wait_for(lambda: not self.available(), "watcher never acquired the test lock")
        return watcher

    def rank(self, pidfile=None):
        pidfile = self.pidfile if pidfile is None else pidfile
        rank = self.process(TOOLS / "pidexec.sh", pidfile, "sleep", "60")
        self.wait_for(pidfile.exists, "rank did not publish its PID")
        self.assertEqual(pidfile.read_text().strip(), str(rank.pid))
        return rank

    def serve(self, rank, command, grace, *args):
        rope = self.run_dir / "rope"
        rope.mkdir(exist_ok=True)
        for table in ("plain-cos", "plain-sin", "compressed-cos", "compressed-sin"):
            (rope / f"rope-{table}.f32").write_bytes(bytes(64 * 128))
        conf = self.run_dir / "serve.conf"
        conf.write_text(f'''
DEPLOY_DIR=$HOME/deploy BUNDLE= MODEL_DIR= RANK_CACHE= DS_KIT=$HOME/rope
ENGRAM_DIR= TOKEN_MAP= RUN_ROOT=$HOME KIT_SUBDIR=kit
MODALITIES=text PARALLEL=1 STREAMS=1 CONTEXT=8 WORLD=2 GRAPHS=0 COLL_KIND=host DRAFTS=0
SERVE_HOST=127.0.0.1 SERVE_PORT=0 STOP_TIMEOUT_S=4 SHUTDOWN_GRACE_S={grace}
''')
        return subprocess.run([TOOLS / f"serve-rank{rank}.sh", command, *args],
                              env={**self.env, "TF_SERVE_CONF": str(conf), "RUN_ID": "grace"},
                              capture_output=True, text=True, timeout=5)

    def test_invalid_shutdown_grace_refuses_both_starts(self):
        holder = self.run_dir / "external.pid"
        self.process("flock", "-F", self.lock, TOOLS / "pidexec.sh", holder, "sleep", "60")
        self.wait_for(holder.exists, "external owner did not publish its lock PID")
        for rank in (0, 1):
            for grace, error in ((36, "SHUTDOWN_GRACE_S must be whole seconds"),
                                 (4, "STOP_TIMEOUT_S must be greater than SHUTDOWN_GRACE_S")):
                with self.subTest(rank=rank, grace=grace):
                    start = self.serve(rank, "start", grace, "--external-lock", holder)
                    self.assertNotEqual(start.returncode, 0)
                    self.assertIn(error, start.stderr)
                    self.assertFalse((self.run_dir / "grace" / f"rank{rank}.pid").exists())
                    self.assertFalse(self.available(), "start disturbed the external lock")

    def test_invalid_shutdown_grace_does_not_block_stop(self):
        run = self.run_dir / "grace"
        run.mkdir()
        ranks = [self.rank(run / f"rank{rank}.pid") for rank in (0, 1)]
        for rank, proc in enumerate(ranks):
            with self.subTest(rank=rank):
                stop = self.serve(rank, "stop", 36)
                self.assertEqual(stop.returncode, 0, stop.stderr)
                self.assertEqual(proc.wait(timeout=2), -signal.SIGTERM)
                if rank == 0:
                    self.assertIsNone(ranks[1].poll(), "rank 0 stop signalled rank 1")

    def test_missing_pidfile_expires_and_late_start_is_refused(self):
        # Keep the holder a child of the harness so its actual lifetime and teardown are observable.
        wrapper = self.process("bash", "-c", '''
            set -euo pipefail
            source "$1/serve_lib.sh"
            RANK=0 SPAWN_UNIT=0 LOCK_WAIT_S=4 LOCK_STARTUP_S=2
            serve_lock_hold "$2"
            touch "$2/held"
            wait
        ''', "bash", TOOLS, self.run_dir)
        self.wait_for((self.run_dir / "held").exists, "serve_lock_hold did not acknowledge the lock")
        self.pidfile.touch()  # A present-but-empty file is not a publication either.
        self.assertFalse(self.available(), "holder failed to keep the lock during startup")
        self.wait_for(self.available, "startup with no rank left the lock held")
        self.assertEqual(wrapper.wait(timeout=5), 0)
        late = subprocess.run([
            "bash", "-c", '''
                set -euo pipefail
                source "$1/serve_lib.sh"
                RANK=0 SPAWN_UNIT=0 LOCK_WAIT_S=2
                SERVE_ENV=() SERVE_CMD=(touch "$2/late")
                serve_spawn "$2/rank0.pid" "$2/rank0.log" --locked
            ''', "bash", TOOLS, self.run_dir,
        ], env=self.env, capture_output=True, timeout=5)
        self.assertNotEqual(late.returncode, 0)
        self.assertFalse((self.run_dir / "late").exists(), "late --locked spawn ran without a holder")

    def test_live_rank_outlives_startup_grace(self):
        rank = self.rank()
        self.watch(1)
        time.sleep(2.3)
        self.assertIsNone(rank.poll())
        self.assertFalse(self.available(), "startup deadline released the lock while a rank was alive")

    def test_unlock_refuses_live_rank_without_signalling_it(self):
        holder = self.run_dir / "lock.pid"
        rank = self.rank()
        watcher = self.process("flock", "-F", self.lock, TOOLS / "pidexec.sh", holder,
                               TOOLS / "lock_watch.sh", self.pidfile, "30")
        self.wait_for(holder.exists, "watcher did not publish its lock PID")
        self.assertEqual(holder.read_text().strip(), str(watcher.pid))
        unlock = subprocess.run([
            "bash", "-c", 'source "$1/serve_lib.sh"; RANK=0; serve_lock_release "$2"',
            "bash", TOOLS, self.run_dir,
        ], env=self.env, capture_output=True, timeout=5)
        self.assertNotEqual(unlock.returncode, 0)
        self.assertIsNone(rank.poll())
        self.assertFalse(self.available(), "explicit unlock released a live rank's lock")

    def test_locked_rank_admission_execs_real_pid_under_holder(self):
        holder = self.run_dir / "lock.pid"
        watcher = self.process("flock", "-F", self.lock, TOOLS / "lock_watch.sh", self.pidfile, "5", holder)
        self.wait_for(holder.exists, "watcher did not publish its lock PID")
        rank = self.process(TOOLS / "pidexec.sh", self.pidfile, "--locked", holder, "sleep", "60")
        self.wait_for(self.pidfile.exists, "rank did not publish its PID")
        self.assertEqual(self.pidfile.read_text().strip(), str(rank.pid))
        self.wait_for(lambda: Path(f"/proc/{rank.pid}/comm").read_text().strip() == "sleep",
                      "published PID never became the rank command")
        self.assertIsNone(rank.poll())
        self.assertFalse(self.available())
        rank.kill()
        self.assertEqual(watcher.wait(timeout=5), 0)
        self.assertTrue(self.available())

    def test_start_accepts_explicit_external_lock_receipt(self):
        holder = self.run_dir / "external holder.pid"
        owner = self.process("flock", self.lock, "bash", "-c",
                             'echo "$$" > "$1"; exec sleep 60', "bash", holder)
        self.wait_for(holder.exists, "external owner did not publish its lock PID")
        self.assertFalse(self.available())

        # Use the public launcher; replace only config/model/engine preflight with a synthetic rank.
        launcher = self.run_dir / "serve-rank1.sh"
        launcher.symlink_to(TOOLS / launcher.name)
        (self.run_dir / "serve_lib.sh").write_text('''
            source "$TEST_SERVE_LIB"
            serve_load() { RANK=$1 RUN_ROOT=$HOME SPAWN_UNIT=0 LOCK_WAIT_S=2; }
            serve_check() { :; }
            serve_idle() { :; }
            serve_env() { SERVE_ENV=(); }
            serve_cmd() { SERVE_CMD=(sleep 60); }
            serve_resolved() { :; }
        ''')
        self.env.update(TEST_SERVE_LIB=str(TOOLS / "serve_lib.sh"), RUN_ID="external")
        run = self.run_dir / "external"
        started = self.run_dir / "started"
        wrapper = self.process("bash", "-c", 'source "$0" start "$@"; touch "$HOME/started"; wait',
                               launcher, "--external-lock", holder)
        pidfile = run / "rank1.pid"
        self.wait_for(lambda: started.exists() or wrapper.poll() is not None, "launcher did not settle")
        self.assertTrue(started.exists(), "launcher did not start with a live external GPU lock")
        rank = int(pidfile.read_text())
        self.wait_for(lambda: Path(f"/proc/{rank}/comm").read_text().strip() == "sleep",
                      "published PID never became the rank command")
        os.kill(rank, signal.SIGTERM)
        wrapper.wait(timeout=5)
        self.assertIsNone(owner.poll(), "rank exit stopped the external owner")
        self.assertFalse(self.available(), "rank exit released the externally owned lock")

    def test_expired_rank_refused_before_watcher_polls(self):
        # Freeze the actual watcher at its first poll sleep, outside the admission guard.
        sleep = self.run_dir / "sleep"
        sleep.write_text('''#!/bin/bash
            kill -STOP "$PPID"
            touch "$TEST_LOCK.paused"
            exec /bin/sleep "$@"
        ''')
        sleep.chmod(0o700)
        holder = self.run_dir / "lock.pid"
        watcher = self.process("flock", "-F", self.lock, TOOLS / "lock_watch.sh", self.pidfile, "1", holder)
        paused = self.run_dir / "gpu.lock.paused"
        self.wait_for(paused.exists, "watcher did not reach its first poll sleep")
        time.sleep(1.1)
        self.assertEqual(holder.read_text().strip(), str(watcher.pid))
        self.assertFalse(self.available(), "the expired watcher must still hold its flock")

        marker = self.run_dir / "late-rank"
        late = subprocess.run([TOOLS / "pidexec.sh", self.pidfile, "--locked", holder, "touch", marker],
                              env=self.env, capture_output=True, text=True, timeout=5)
        self.assertNotEqual(late.returncode, 0, "pidexec admitted a rank after the startup deadline")
        self.assertIn("startup deadline expired", late.stderr)
        self.assertFalse(self.pidfile.exists() or marker.exists())
        watcher.send_signal(signal.SIGCONT)
        self.assertEqual(watcher.wait(timeout=5), 0)
        self.assertTrue(self.available())

    def test_killed_unreaped_rank_releases_lock(self):
        rank = self.rank()
        watcher = self.watch(30)
        rank.kill()
        # Observe its exit without reaping it: a zombie still answers kill -0.
        os.waitid(os.P_PID, rank.pid, os.WEXITED | os.WNOWAIT)
        self.wait_for(self.available, "dead but unreaped rank kept the lock")
        self.assertEqual(watcher.wait(timeout=5), 0)

    def test_stale_pid_identity_does_not_watch_replacement(self):
        rank = self.rank()
        identity = Path(f"{self.pidfile}.identity")
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        identity.write_text(f"{rank.pid} 0 {boot}\n")
        watcher = self.process("flock", "-F", self.lock, TOOLS / "lock_watch.sh", self.pidfile, "30")
        self.assertEqual(watcher.wait(timeout=3), 0)
        self.assertIsNone(rank.poll())
        self.assertTrue(self.available())


if __name__ == "__main__":
    unittest.main()
