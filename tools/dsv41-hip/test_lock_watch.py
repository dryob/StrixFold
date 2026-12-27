"""Host-only first-light lease regressions: python3 tools/dsv41-hip/test_lock_watch.py."""

import fcntl
import hashlib
import json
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

    def rank(self):
        rank = self.process(TOOLS / "pidexec.sh", self.pidfile, "sleep", "60")
        self.wait_for(lambda: self.pidfile.exists() and self.pidfile.stat().st_size, "rank did not publish its PID")
        self.assertEqual(self.pidfile.read_text().strip(), str(rank.pid))
        return rank

    def launcher(self, rank):
        # Resolve the real config, input manifest, argv and environment against a scratch deployment.
        home = self.run_dir
        for subdir in ("native-hip/bin", "ds-kit", "cache"):
            (home / subdir).mkdir(parents=True)
        for name in ("config.json", "tokenizer.json", "chat_template.jinja", "ds-kit/engram.json",
                     "dsv41_token_map.json", "manifest.json"):
            (home / name).touch()
        for table in ("plain-cos", "plain-sin", "compressed-cos", "compressed-sin"):
            with (home / f"ds-kit/rope-{table}.f32").open("wb") as f:
                f.truncate(16384 * 128)
        (home / "DEPLOY.json").write_text('{"commit":"fixture"}')
        caches = []
        for r in (0, 1):
            cache = f"rank{r}of2-test.bin"
            (home / "cache" / cache).touch()
            caches.append({"rank": r, "build": {"report": {"file": cache}}})
        manifest = json.dumps({"rank_caches": caches})
        (home / "inputs_manifest.json").write_text(manifest)
        for name in ("tensorfold-native", "tf-dsv41-lanes"):
            exe = home / "native-hip/bin" / name
            exe.write_text('#!/bin/sh\necho "$$" > executed\nexec /bin/sleep 60\n')
            exe.chmod(0o700)
        conf = home / "serve.conf"
        conf.write_text((TOOLS / "serve.conf").read_text() + f'''
            DEPLOY_DIR=$HOME KIT_SUBDIR=. BUNDLE=$HOME MODEL_DIR=$HOME ENGRAM_DIR=$HOME
            RANK_CACHE=$HOME/cache BUNDLE_SHA256={hashlib.sha256(manifest.encode()).hexdigest()} VERIFY_REPORT=0
            RUN_ROOT=$HOME/host$RANK ENGINE_CPUS= SPAWN_UNIT=0 LOCK_WAIT_S=1 LOCK_STARTUP_S=2 STOP_TIMEOUT_S=2
            RANK0_HOST=fixture LOCK_TRIES=1 LOCK_PAIR_S=1
            serve_idle() {{ :; }}  # Host load and physical memory are irrelevant to sleep.
        ''')
        self.env.update(TF_SERVE_CONF=str(conf), RUN_ID="run")
        return TOOLS / f"serve-rank{rank}.sh"

    def background(self, launcher, *args):
        # Keep the nohup job in a session we can reap, including on a failed assertion.
        wrapper = self.process("bash", "-c", '''
            result="$HOME/$1.rc"
            trap 'echo "$?" > "$result"; wait' EXIT
            source "$0" "$@"
        ''', launcher, *args)
        result = self.run_dir / f"{args[0]}.rc"
        self.wait_for(lambda: result.exists() and result.stat().st_size, "launcher did not settle")
        self.assertEqual(result.read_text().strip(), "0")
        return wrapper

    def test_shutdown_grace_validation(self):
        self.launcher(0)
        key = "TENSORFOLD_SHUTDOWN_GRACE_S"

        def check(rank, value):
            env = self.env if value is None else {**self.env, key: value}
            return subprocess.run([TOOLS / f"serve-rank{rank}.sh", "check"], env=env,
                                  text=True, capture_output=True, timeout=5)

        # This fixture's normal stop escalates after two seconds. The default stays implicit.
        for value in (None, ""):
            self.assertNotIn(key, json.loads(check(0, value).stdout)["env"])
        for value in ("2", "3"):
            result = check(0, value)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("STOP_TIMEOUT_S", result.stderr)
        with Path(self.env["TF_SERVE_CONF"]).open("a") as conf:
            conf.write("STOP_TIMEOUT_S=120\n")
        self.assertEqual(json.loads(check(0, "35").stdout)["env"][key], "35")
        for value in ("0", "36", "-1", "+5", "05", " 5", "5 ", "1.5", "1_0", "9" * 30):
            with self.subTest(value=value):
                result = check(0, value)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(key, result.stderr)
        for value in ("1", "bad"):
            self.assertNotIn(key, json.loads(check(1, value).stdout)["env"])

    def test_shutdown_grace_reaches_rank_and_cannot_block_cleanup(self):
        launcher = self.launcher(0)
        run = self.run_dir / "host0/run"
        exe = self.run_dir / "native-hip/bin/tensorfold-native"
        exe.write_text('#!/bin/sh\necho "${TENSORFOLD_SHUTDOWN_GRACE_S-unset} ${UNRELATED-unset}"\nexec /bin/sleep 60\n')
        self.env.update(TENSORFOLD_SHUTDOWN_GRACE_S="1", UNRELATED="discard")
        wrapper = self.background(launcher, "start")
        self.assertEqual((run / "rank0.log").read_text().strip(), "1 unset")
        self.assertFalse(self.available())
        self.env["TENSORFOLD_SHUTDOWN_GRACE_S"] = "invalid"
        (self.run_dir / "curl").symlink_to("/bin/false")
        for action in ("status", "stop", "unlock"):
            subprocess.run([launcher, action], env=self.env, check=True, timeout=5)
        wrapper.wait(timeout=5)
        self.assertTrue(self.available())

    def test_missing_pidfile_expires_and_late_start_is_refused(self):
        launcher = self.launcher(0)
        run = self.run_dir / "host0/run"
        wrapper = self.background(launcher, "lock")
        (run / "rank0.pid").touch()  # A present-but-empty file is not a publication either.
        self.assertFalse(self.available(), "holder failed to keep the lock during startup")
        self.wait_for(self.available, "startup with no rank left the lock held")
        self.assertEqual(wrapper.wait(timeout=5), 0)
        late = subprocess.run([launcher, "start", "--locked"], env=self.env, capture_output=True, timeout=5)
        self.assertNotEqual(late.returncode, 0)
        self.assertFalse((run / "executed").exists(), "late --locked spawn ran without a holder")

    def test_live_rank_outlives_startup_grace(self):
        rank = self.process("sleep", "60")
        self.pidfile.write_text(str(rank.pid))  # Legacy numeric PID with no trailing newline or identity.
        self.watch(1)
        time.sleep(2.3)
        self.assertIsNone(rank.poll())
        self.assertFalse(self.available(), "startup deadline released the lock while a rank was alive")

    def test_concurrent_lock_calls_leave_no_second_watcher(self):
        launcher = self.launcher(1)
        results = [self.run_dir / f"attempt{i}" for i in range(2)]
        wrappers = [self.process("bash", "-c", '''
            result=$1
            trap 'echo "$?" > "$result"; wait' EXIT
            source "$0" lock
        ''', launcher, result) for result in results]
        self.wait_for(lambda: all(p.exists() and p.stat().st_size for p in results), "lock calls did not settle")
        self.assertEqual(sorted(int(p.read_text()) for p in results), [0, 1])
        self.assertFalse(self.available())
        subprocess.run([launcher, "unlock"], env=self.env, check=True, timeout=5)
        for wrapper in wrappers:
            wrapper.wait(timeout=5)
        self.assertTrue(self.available())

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

    def test_launcher_holds_lock_until_rank_stops(self):
        launcher = self.launcher(0)
        run = self.run_dir / "host0/run"
        holder = self.background(launcher, "lock")
        self.assertFalse(self.available())
        rank = self.background(launcher, "start", "--locked")
        self.assertEqual((run / "rank0.pid").read_text(), (run / "executed").read_text())
        deadline = int((run / "lock.pid.deadline").read_text()) / 100
        self.wait_for(lambda: time.clock_gettime(time.CLOCK_BOOTTIME) > deadline + 0.5,
                      "startup grace did not elapse")

        # Run both hosts locally. A second first_light up must not take the original owner down on lock failure.
        (self.run_dir / "tools").mkdir()
        (self.run_dir / "tools/dsv41-hip").symlink_to(TOOLS.resolve(), target_is_directory=True)
        ssh = self.run_dir / "ssh"
        ssh.write_text('#!/bin/bash\n[[ $1 == fixture ]] || exit 2\nshift\nexec bash -c "$*"\n')
        ssh.chmod(0o700)
        duplicate = subprocess.run([TOOLS / "first_light.sh", "up"], env=self.env, capture_output=True, timeout=5)
        self.assertNotEqual(duplicate.returncode, 0)
        self.assertIn(b"run already holds the GPU lock", duplicate.stderr)
        unlock = subprocess.run([launcher, "unlock"], env=self.env, capture_output=True, timeout=5)
        self.assertNotEqual(unlock.returncode, 0)
        self.assertFalse(self.available())
        subprocess.run([launcher, "stop"], env=self.env, check=True, timeout=5)
        rank.wait(timeout=5)
        holder.wait(timeout=5)
        self.assertTrue(self.available())

    def test_start_accepts_explicit_external_lock_receipt(self):
        holder = self.run_dir / "external holder.pid"
        owner = self.process("flock", self.lock, "bash", "-c",
                             'echo "$$" > "$1"; exec sleep 60', "bash", holder)
        self.wait_for(holder.exists, "external owner did not publish its lock PID")
        self.assertFalse(self.available())

        launcher = self.launcher(1)
        run = self.run_dir / "host1/run"
        wrapper = self.background(launcher, "start", "--external-lock", holder)
        self.assertEqual((run / "rank1.pid").read_text(), (run / "executed").read_text())
        subprocess.run([launcher, "stop"], env=self.env, check=True, timeout=5)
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
        subprocess.run(["bash", "-c", 'source "$1/serve_lib.sh"; STOP_TIMEOUT_S=1; serve_stop "$2" rank',
                        "bash", TOOLS, self.pidfile], env=self.env, check=True, timeout=5)
        self.assertIsNone(rank.poll())
        self.assertTrue(self.available())


if __name__ == "__main__":
    unittest.main()
