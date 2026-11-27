#!/usr/bin/env python3
"""Resolve real serving callers with a private deployment, without starting a rank."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
BASE = "89dd6b7"


class Serving(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        deploy = self.root / "deploy"
        (deploy / "ds-kit").mkdir(parents=True)
        (deploy / "DEPLOY.json").write_text('{"commit":"fixture"}')
        for name in ("rope-plain-cos", "rope-plain-sin", "rope-compressed-cos", "rope-compressed-sin"):
            with (deploy / "ds-kit" / (name + ".f32")).open("wb") as f:
                f.truncate(16384 * 128)
        self.conf = self.root / "serve.conf"
        self.baseconf = subprocess.check_output(["git", "show", f"{BASE}:tools/dsv41-hip/serve.conf"], cwd=HERE)
        self.conf.write_bytes(self.baseconf + f"\nDEPLOY_DIR='{deploy}'\n".encode())
        self.oldlib = self.root / "serve_lib.sh"
        self.oldlib.write_bytes(subprocess.check_output(
            ["git", "show", f"{BASE}:tools/dsv41-hip/serve_lib.sh"], cwd=HERE))
        self.lib = Path(os.environ.get("TBS_TEST_SERVE_LIB", HERE / "serve_lib.sh"))

    def resolve(self, rank, extra="", lib=None):
        previous = self.conf.read_bytes()
        self.conf.write_bytes(previous + extra.encode())
        try:
            return subprocess.run(["bash", "-uc", '''
source "$1"
serve_load "$2"
serve_env
serve_cmd
printf '%s\\0' "${SERVE_ENV[@]}" -- "${SERVE_CMD[@]}"
''', "resolve", str(lib or self.lib), str(rank)], env={**os.environ, "TF_SERVE_CONF": str(self.conf)},
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10)
        finally:
            self.conf.write_bytes(previous)

    def enabled(self):
        return ("\nTRANSPORT=tbstream\nTP_STRIPE=\nCOLL_PROXY_STRIPE_KIB=0\n"
                "TBS_DEVICES=/dev/tbstream0,/dev/tbstream1\nTBS_RAILS=2\nTBS_CHUNK_KIB=64\n"
                "TBS_DEADLINE_MS=2000\nTBS_LAYOUT=/run/usb4stream-layout.json\nTBS_CONTROL_IP=192.0.2.10\n")

    def test_legacy_tcp_and_rdma_environment_and_argv_are_byte_identical(self):
        for rank in (0, 1):
            for extra in ("", "\nTRANSPORT=rdma\nTP_STRIPE=\nCOLL_PROXY_STRIPE_KIB=0\n"):
                with self.subTest(rank=rank, transport=extra):
                    old = self.resolve(rank, extra, self.oldlib)
                    new = self.resolve(rank, extra)
                    self.assertEqual(0, old.returncode, old.stderr)
                    self.assertEqual(0, new.returncode, new.stderr)
                    self.assertEqual(old.stdout, new.stdout)
                    fields = new.stdout.split(b"\0")
                    self.assertFalse(any(f.startswith(b"TF_TBS_") for f in fields))

    def test_tbstream_exports_settings_and_lan_control_to_both_ranks(self):
        for rank in (0, 1):
            result = self.resolve(rank, self.enabled())
            self.assertEqual(0, result.returncode, result.stderr)
            fields = result.stdout.split(b"\0")
            for key in (b"TF_COLL_KIND=tbstream", b"TF_TBS_RAILS=2", b"TF_TBS_CHUNK_KIB=64",
                        b"TF_TBS_DEVICES=/dev/tbstream0,/dev/tbstream1", b"TF_TBS_DEADLINE_MS=2000"):
                self.assertIn(key, fields)
            self.assertFalse(any(f.startswith(b"TF_TP_STRIPE=") for f in fields))
            self.assertFalse(any(f.startswith(b"TF_COLL_PROXY_STRIPE_KIB=") for f in fields))
            if rank == 0:
                self.assertIn(b"TF_TP_MASTER=192.0.2.10", fields)
            else:
                self.assertIn(b"192.0.2.10", fields)

    def test_invalid_tbstream_settings_are_rejected_before_launch(self):
        for extra in ("TP_STRIPE=192.0.2.20", "COLL_PROXY_STRIPE_KIB=16", "TBS_RAILS=0", "TBS_RAILS=3",
                      "TBS_CHUNK_KIB=0", "TBS_CHUNK_KIB=1025", "TBS_DEADLINE_MS=600001", "TBS_LAYOUT=relative",
                      "TBS_CONTROL_IP=", "TBS_DEVICES=/dev/tbstream0,/dev/tbstream0"):
            with self.subTest(extra=extra):
                result = self.resolve(0, self.enabled() + extra + "\n")
                self.assertNotEqual(0, result.returncode)
                self.assertEqual(b"", result.stdout)

    def test_conf_hash_is_still_the_original_file_bytes(self):
        result = self.resolve(0)
        self.assertEqual(0, result.returncode, result.stderr)
        expected = b"TF_DS_CONF=" + hashlib.sha256(self.conf.read_bytes()).hexdigest().encode()
        self.assertIn(expected, result.stdout.split(b"\0"))


if __name__ == "__main__":
    unittest.main()
