#!/usr/bin/env python3
"""Offline smoke: staged launcher + actual serve_lib and env -i, fake ranks/lock."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
HEAD = "TF_DS_HEAD_ARGMAX"
BLAS = "TF_DS_SPLIT_BLAS_WS"
INDEXER = "TF_DS_PREFILL_SHARE_INDEXER"
HTTP, CONTROL, DATA = "41880", "42900", "42916"


@contextmanager
def staged_candidate():
    with tempfile.TemporaryDirectory(prefix="rank-candidate-") as tmp:
        root = Path(tmp)
        home = root / "synthetic home"
        live = home / "tier-s"
        deploy = home / "tfp/deploy/current"
        tools = deploy / "tools/dsv41-hip"
        conf = home / "tfp/run/conf/my.conf"
        live_cache = root / "live-cache"
        live_parent = root / "live-prefix-parent"
        old_prefix = live_parent / "prefix-r9-l21"
        protected_alias = root / "live-prefix-target"
        state = root / "cold-state"
        stage = root / "candidate-stage"
        kit = stage / "kit/gfx1151/dsv41"
        wrappers = root / "wrappers"
        for directory in (live, tools, conf.parent, live_cache, old_prefix, protected_alias, kit, wrappers):
            directory.mkdir(parents=True, mode=0o700)
        state.mkdir(mode=0o700)
        live_cache.chmod(0o750)  # A stray serve_env chmod must be observable.
        (tools / "serve_lib.sh").write_text('echo "live lib sourced" >&2; exit 90\n')
        (deploy / "DEPLOY.json").write_text('{"commit":"production-fixture"}')
        (live_cache / "state").write_text("live cache sentinel")
        (live_cache / "namespace").mkdir(mode=0o700)
        (old_prefix / "state").write_text("rollback cache sentinel")
        (old_prefix.parent / "prefix-alias").symlink_to(protected_alias, target_is_directory=True)
        (live / "prefix-root").write_text(f"{live_parent}\n")
        for feature in ("skip", "skip.t", "skip.e", "split-blas-ws", "prefill-share-indexer"):
            (live / feature).touch()
        (live / "head-argmax").write_text("check\n")
        (live / "engine-cpus").write_text("0-3,8\n")
        (live / "keep-grain").write_text("256\n")
        (live / "engram-dir").write_text("host-engram\n")
        (live / "draft-experts").touch()
        # All network fields are inert fixture values; the fake engine opens no sockets.
        conf.write_text((HERE.parent / "serve.conf").read_text() + f"""
SERVE_HOST=0.0.0.0
SERVE_PORT=40880
MASTER_IP=fixture-master
TP_STRIPE=fixture-stripe
TP_PORT=40900
TP_DATA_PORT=
BUNDLE='$HOME/fixture-bundle'
BUNDLE_SHA256=fixture-bundle-hash
PROMPT_CACHE_GIB=2
PROMPT_DISK_GIB=2
PROMPT_DISK_DIR='{live_cache}'
ENGINE_CPUS=9-10
HEAD_ARGMAX=1
SSE_KEEPALIVE=30
RUN='$HOME/live-run'
""")
        conf.chmod(0o400)
        ds_kit = deploy / "ds-kit"
        ds_kit.mkdir()
        for rope in ("plain-cos", "plain-sin", "compressed-cos", "compressed-sin"):
            with (ds_kit / f"rope-{rope}.f32").open("wb") as table:
                table.truncate(16384 * 128)
        (kit / "manifest.json").write_text("{}")
        (stage / "bin").mkdir()
        shutil.copyfile(HERE.parent / "serve_lib.sh", stage / "serve_lib.sh")
        launcher = stage / "rank-candidate.sh"
        shutil.copyfile(HERE / launcher.name, launcher)
        for binary in ("tensorfold-native", "tf-dsv41-lanes"):
            fake = stage / "bin" / binary
            fake.write_text(f"#!{sys.executable}\nimport json, os, sys\n"
                            "print(json.dumps([sys.argv, dict(os.environ), os.getcwd()]))\n")
            fake.chmod(0o700)
        for name, body in {
            "flock": '[[ "$1 $2 $3 $4" == "-n -F /var/tmp/halo-gpu.lock taskset" ]] || exit 97\nshift 3',
            "taskset": '[[ "$1 $2 $3 $4" == "-c $EXPECT_CPU env -i" ]] || exit 98\nshift 2',
        }.items():
            wrapper = wrappers / name
            wrapper.write_text(f'#!/bin/bash\n{body}\nexec "$@"\n')
            wrapper.chmod(0o700)

        def launch(rank, http=HTTP, control=CONTROL, data=DATA, target=state, **overrides):
            parent = {"HOME": str(home), "PATH": f"{wrappers}:/usr/bin:/bin",
                      "EXPECT_CPU": "0-3,8", "R9_PROD": "1", "R9_L2": "1",
                      "R9_DEADLINE_US": "5000", "TF_SERVE_CONF": "/ignored",
                      "TF_DS_PROMPT_DISK_DIR": str(live_cache), "PARENT_ONLY": "present",
                      HEAD: "1", BLAS: "1", INDEXER: "1", **overrides}
            args = ["/bin/bash", str(launcher), str(rank), "r9", http, control, data]
            if target is not None:
                args.append(str(target))
            return subprocess.run(args, env=parent, cwd=root, text=True, capture_output=True, timeout=10)

        yield (launch, state, home, live, deploy, conf, live_cache, live_parent, protected_alias,
               stage, kit, ds_kit, old_prefix)


class CandidateSmoke(unittest.TestCase):
    def test_staged_pair_and_refusals(self):
        with staged_candidate() as fixture:
            (launch, state, home, live, deploy, conf, live_cache, live_parent, protected_alias,
             stage, kit, ds_kit, old_prefix) = fixture
            def snapshot():
                return {p: (p.read_bytes() if p.is_file() else None, p.stat().st_mode, p.stat().st_ctime_ns)
                        for directory in (live, live_cache, live_parent, deploy, conf.parent)
                        for p in (directory, *directory.rglob("*"))}

            frozen = snapshot()
            for rank in (0, 1):
                rank_state = state / f"rank{rank}"
                self.assertFalse(rank_state.exists())
                for head, blas, indexer in ((None, False, False), ("check", True, False),
                                            ("1", False, True), ("0", True, True)):
                    with self.subTest(rank=rank, head=head, blas=blas, indexer=indexer):
                        if head is not None:
                            (rank_state / "head-argmax").write_text(head + "\n")
                            for name, enabled in (("split-blas-ws", blas), ("prefill-share-indexer", indexer)):
                                flag = rank_state / name
                                flag.touch() if enabled else flag.unlink(missing_ok=True)
                            (rank_state / "skip").touch()
                        out = launch(rank)
                        self.assertEqual(out.returncode, 0, out.stderr)
                        argv, env, cwd = json.loads(out.stdout)
                        bundle = home / "fixture-bundle"
                        model = str(bundle / "model")
                        rank_cache = str(bundle / f"rank{rank}/rank-cache")
                        self.assertEqual(cwd, str(live))
                        self.assertEqual(env["TF_DS_DEPLOY"], "production-fixture")
                        self.assertEqual(env["TF_DS_BUNDLE"], "fixture-bundle-hash")
                        self.assertEqual(env["TF_DS_CONF"], hashlib.sha256(conf.read_bytes()).hexdigest())
                        self.assertEqual(env["TF_TP_DATA_PORT"], DATA)
                        self.assertEqual(env["TF_TP_STRIPE"], "fixture-stripe")
                        self.assertEqual(env["TF_DS_PROMPT_DISK_DIR"], str(rank_state / "prefix"))
                        self.assertEqual(env["TF_DS_PROMPT_DISK_GIB"], "2")
                        self.assertEqual((rank_state / "prefix").stat().st_mode & 0o777, 0o700)
                        self.assertEqual(env["TF_DS_R9700_PROBE"], str(rank_state / "skip"))
                        self.assertFalse((rank_state / "skip").exists())
                        self.assertEqual(env["TF_DS_R9700_SLAB"], "/dev/shm/tf-r9700-slab-w61")
                        self.assertEqual(env["TF_DS_R9700_DEADLINE_US"], "5000")
                        self.assertEqual(env["TF_DS_KEEP_GRAIN"], "256")
                        self.assertEqual(env["TF_DS_DRAFT_EXPERTS"], "r9700")
                        self.assertEqual(env.get(HEAD), head if head in ("check", "1") else None)
                        self.assertEqual(env.get(BLAS), "1" if blas else None)
                        self.assertEqual(env.get(INDEXER), "1" if indexer else None)
                        self.assertFalse({"R9_PROD", "PARENT_ONLY", "TF_TFP_RUN"} & env.keys())
                        if rank == 0:
                            self.assertEqual(argv[:8], [str(stage / "bin/tensorfold-native"), "serve", model,
                                                       "--host", "127.0.0.1", "--port", HTTP, "--name"])
                            self.assertEqual((env["TF_TP_MASTER"], env["TF_TP_PORT"]), ("fixture-master", CONTROL))
                            self.assertEqual(env["TF_DS_RANK_CACHE"], rank_cache)
                            self.assertEqual(env["TF_DS_ENGRAM"], "host-engram")
                            self.assertEqual(env["TENSORFOLD_HIP_KERNELS"], str(kit))
                            self.assertEqual(env["ROCR_VISIBLE_DEVICES"], "0")
                            self.assertEqual(env["TF_DS_L2_PREFETCH"], "1")
                        else:
                            self.assertEqual(argv[:8], [str(stage / "bin/tf-dsv41-lanes"), model,
                                                       rank_cache, "1", "2", "fixture-master", CONTROL, str(ds_kit)])
                            self.assertEqual(argv[argv.index("--hip-kit") + 1], str(kit))
                            self.assertEqual(argv[argv.index("--engram") + 1], "host-engram")
                            self.assertEqual(argv[argv.index("--prefetch") + 1], "1")
                            self.assertNotIn("ROCR_VISIBLE_DEVICES", env)
            print("dual-rank fake exec: loopback/TP, cache/skip, identities, CPU/slab/device, head and independent scratch modes", flush=True)

            def reject(reason, **options):
                rank = options.pop("rank", 0)
                with self.subTest(reason=reason, rank=rank, options=options):
                    out = launch(rank, **options)
                    self.assertNotEqual(out.returncode, 0)
                    self.assertFalse(out.stdout, out.stdout)  # fake engine was not invoked
                    self.assertIn(reason, out.stderr)

            reject("usage:", target=None)
            reject("rank must be 0 or 1", rank=2)
            reject("ports must be decimal", data="0")
            reject("port overlaps its TP data block", http=str(int(DATA) + 9))
            reject("port overlaps production", http="40880")
            reject("port overlaps production", data="40924")  # live data+8, implicit TP_PORT+16
            reject("state root must be an owned 0700 directory", target=live_cache)
            for path in (live, old_prefix, protected_alias, live_cache / "namespace"):
                reject("overlapping paths", target=path)
            alias = state / "alias"
            alias.symlink_to(live_parent, target_is_directory=True)
            reject("overlapping paths", target=alias / old_prefix.name)
            prefix = state / "rank0/prefix"
            prefix.rmdir()
            prefix.symlink_to(old_prefix, target_is_directory=True)
            reject("unsafe candidate directory")
            prefix.unlink()
            prefix.mkdir(mode=0o700)
            (prefix / "alias").symlink_to(old_prefix, target_is_directory=True)
            reject("cache contains a symlink or hardlink")
            (prefix / "alias").unlink()
            for rank in (0, 1):
                flag = state / f"rank{rank}/head-argmax"
                flag.write_text("c-h-e-c-k\n")
                reject("HEAD_ARGMAX must be", rank=rank)
            self.assertEqual(snapshot(), frozen)
            (live / "engine-cpus").unlink()
            (state / "rank0/head-argmax").unlink()
            out = launch(0, EXPECT_CPU="9-10", R9_SLAB="/fixture-slab")
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertEqual(json.loads(out.stdout)[1]["TF_DS_R9700_SLAB"], "/fixture-slab")
            print("fail-closed cases: missing inputs, port collisions, live/cache aliases, invalid head; live fixture unchanged", flush=True)


if __name__ == "__main__":
    unittest.main()
