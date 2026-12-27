#!/usr/bin/env python3
"""Run rank.sh on fake homes with real serve_lib and env -i; no engine or GPU lock."""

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
BLAS = "TF_DS_SPLIT_BLAS_WS"
INDEXER = "TF_DS_PREFILL_SHARE_INDEXER"
COPY_ADAPTIVE = "TF_DS_COPY_ADAPTIVE_DEPTH"
FAST_DRAFT_REARM = "TF_DS_R9700_FAST_DRAFT_REARM"
PROBE = "TF_DS_R9700_PROBE"


class RankScratchTest(unittest.TestCase):
    def test_rank_local_flags_only_change_their_own_env(self):
        with tempfile.TemporaryDirectory(prefix="tier-s-rank-test-") as tmp:
            root = Path(tmp)
            wrappers = root / "wrappers"
            wrappers.mkdir()
            mocks = {
                # The baseline launch forks under flock; the integrated launch uses --no-fork.
                "flock": '[[ "$1" == -n ]] || exit 97\nshift\nif [[ "$1" == -F ]]; then shift; fi\n'
                         '[[ "$1" == /var/tmp/halo-gpu.lock && "$2" == taskset ]] || exit 97\nshift\nexec "$@"\n',
                "taskset": '[[ "$1" == -c && "$2" == 0 && "$3" == env && "$4" == -i ]] || exit 98\nshift 2\nexec "$@"\n',
            }
            for name, body in mocks.items():
                mock = wrappers / name
                mock.write_text("#!/bin/bash\n" + body)
                mock.chmod(0o700)

            bundle = root / "bundle"
            (bundle / "model").mkdir(parents=True)
            for leaf in ("config.json", "tokenizer.json", "chat_template.jinja"):
                (bundle / "model" / leaf).touch()
            (bundle / "dsv41_token_map.json").touch()
            caches = []
            for rank in (0, 1):
                name = f"rank{rank}of2-test.bin"
                cache = bundle / f"rank{rank}" / "rank-cache"
                cache.mkdir(parents=True)
                (cache / name).touch()
                caches.append({"rank": rank, "build": {"report": {"file": name}}})
            manifest = json.dumps({"rank_caches": caches}).encode()
            (bundle / "inputs_manifest.json").write_bytes(manifest)
            config = (HERE.parent / "serve.conf").read_text() + (
                f"\nENGINE_CPUS=0\nBUNDLE='{bundle}'\nBUNDLE_SHA256={hashlib.sha256(manifest).hexdigest()}\n"
                "ENGRAM_DIR='$BUNDLE/model'\nKIT_SUBDIR=ds-kit\nVERIFY_REPORT=0\n"
            )
            homes = {}
            for rank, binary in [(0, "tensorfold-native"), (1, "tf-dsv41-lanes")]:
                home = root / f"rank {rank}"
                homes[rank] = home
                deploy = home / "tfp/deploy/current"
                tools = deploy / "tools/dsv41-hip"
                tools.mkdir(parents=True)
                shutil.copyfile(HERE.parent / "serve_lib.sh", tools / "serve_lib.sh")
                conf = home / "tfp/run/conf/my.conf"
                conf.parent.mkdir(parents=True)
                conf.write_text(config)
                (deploy / "DEPLOY.json").write_text('{"commit":"test"}')
                kit = deploy / "ds-kit"
                kit.mkdir()
                (kit / "manifest.json").touch()
                (kit / "engram.json").touch()
                for rope in ("plain-cos", "plain-sin", "compressed-cos", "compressed-sin"):
                    with (kit / f"rope-{rope}.f32").open("wb") as table:
                        table.truncate(16384 * 128)
                fake = home / "tier-s/bin" / binary
                fake.parent.mkdir(parents=True)
                fake.write_text(f"#!{sys.executable}\nimport json, os, sys\nprint(json.dumps([sys.argv, dict(os.environ)]))\n")
                fake.chmod(0o700)

            def launch(rank, script=LAUNCHER, extra_env=None):
                out = subprocess.run(
                    ["/bin/bash", str(script), str(rank)],
                    env={"HOME": str(homes[rank]), "PATH": f"{wrappers}:/usr/bin:/bin",
                         BLAS: "inherited", INDEXER: "inherited", COPY_ADAPTIVE: "1", "PARENT_ONLY": "not forwarded",
                         **(extra_env or {})},
                    text=True, capture_output=True, check=True, timeout=10,
                )
                return json.loads(out.stdout)

            baseline = {rank: launch(rank) for rank in homes}
            if prior := os.environ.get("TIER_S_TEST_BASELINE"):
                for rank in homes:
                    self.assertEqual(launch(rank, Path(prior).resolve()), baseline[rank])
            for argv, env in baseline.values():
                self.assertTrue(argv)
                self.assertFalse({BLAS, INDEXER, COPY_ADAPTIVE, FAST_DRAFT_REARM, "PARENT_ONLY"} & env.keys())
                # the shared-expert skip probe is a measurement: absent unless R9_PROBE=1 asks for it
                self.assertNotIn(PROBE, env)
            for rank in homes:
                argv, env = launch(rank, extra_env={"R9_PROBE": "1"})
                expected = baseline[rank][1].copy()
                expected[PROBE] = str(homes[rank] / "tier-s" / "skip")
                self.assertEqual(baseline[rank][0], argv)
                self.assertEqual(expected, env)
            for rank in homes:
                for value in ("0", "1"):
                    argv, env = launch(rank, extra_env={FAST_DRAFT_REARM: value})
                    expected = baseline[rank][1].copy()
                    if rank == 0 and value == "1":
                        expected[FAST_DRAFT_REARM] = "1"
                    self.assertEqual(baseline[rank][0], argv)
                    self.assertEqual(expected, env)
            for rank, home in homes.items():
                conf = home / "tfp/run/conf/my.conf"
                original = conf.read_text()
                for value in ("0", "01", "1"):
                    with self.subTest(rank=rank, copy_adaptive_depth=value):
                        conf.write_text(original + f"\nCOPY_ADAPTIVE_DEPTH={value}\n")
                        argv, env = launch(rank)
                        expected = baseline[rank][1].copy()
                        expected["TF_DS_CONF"] = env["TF_DS_CONF"]  # hash follows the edited config
                        if rank == 0 and value == "1":
                            expected[COPY_ADAPTIVE] = "1"
                        self.assertEqual(baseline[rank][0], argv)
                        self.assertEqual(expected, env)
                conf.write_text(original)
            for arms in (((True, False), (False, True)), ((False, True), (True, False)),
                         ((True, True), (True, True)), ((False, False), (False, False))):
                for rank, (blas, indexer) in enumerate(arms):
                    with self.subTest(rank=rank, blas=blas, indexer=indexer):
                        expected = baseline[rank][1].copy()
                        for filename, var, enabled in [("split-blas-ws", BLAS, blas),
                                                       ("prefill-share-indexer", INDEXER, indexer)]:
                            flag = homes[rank] / "tier-s" / filename
                            if enabled:
                                flag.touch()
                                # Upstream always shares the scratch. Stale files have no effect.
                            else:
                                flag.unlink(missing_ok=True)
                        argv, env = launch(rank)
                        self.assertEqual(baseline[rank][0], argv)
                        self.assertEqual(expected, env)


LAUNCHER = Path(os.environ.get("TIER_S_TEST_LAUNCHER", HERE / "rank.sh")).resolve()

if __name__ == "__main__":
    unittest.main()
