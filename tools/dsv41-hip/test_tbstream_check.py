#!/usr/bin/env python3
"""Unit tests for tbstream_check.py: temporary layout and configfs trees; node stat/access and memlock are mocked.

No stream device is opened: the probe tests run owned child processes whose code is replaced by a stub.
"""
import contextlib
import io
import json
import os
import resource
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

import tbstream_check as tc

DEV = "/dev/tbstream{}"
GOOD_SOFT = 256 << 20


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.nodes = {}
        node = mock.patch.object(tc, "node_state", side_effect=lambda p: self.nodes.get(p, ("missing", False)))
        node.start()
        self.addCleanup(node.stop)
        self.mem = mock.patch.object(tc, "memlock_bytes", return_value=(GOOD_SOFT, str(GOOD_SOFT)))
        self.mem_mock = self.mem.start()
        self.addCleanup(self.mem.stop)
        self.doc = None

    def group(self, idx):
        return os.path.join(self.root, "configfs", "0-2.0", f"data{idx}")

    def write_attr(self, group, name, value):
        with open(os.path.join(group, name), "w") as f:
            f.write(f"{value}\n")

    def setup_rails(self, rails=2):
        doc = {"version": 2, "topology": {"host": "test"}}
        for idx in range(rails):
            group = self.group(idx)
            os.makedirs(group, exist_ok=True)
            live = dict(ring_size=1024, throttling=8192, busy_poll=0, gpu_direct=0,
                        in_hopid=3 + idx, out_hopid=4 + idx)
            for k, v in live.items():
                self.write_attr(group, k, v)
            dev = DEV.format(idx)
            self.nodes[dev] = ("chardev", True)
            doc[f"0-2.0/data{idx}"] = {
                "device": dev, "configfs": group, "service": "0-2.0", "stream": f"data{idx}", "index": idx,
                "in_hopid": 3 + idx, "out_hopid": 4 + idx,
                "config": dict(ring_size=1024, throttling=8192, busy_poll=0, gpu_direct=0),
                "exists": True, "attached": True, "openable": True, "open_checked": False,
            }
        self.doc = doc
        return doc

    def cli(self, *extra, rails=2, devices=None, text=None):
        path = os.path.join(self.root, "layout.json")
        with open(path, "w") as f:
            f.write(text if text is not None else json.dumps(self.doc))
        devs = devices if devices is not None else ",".join(DEV.format(i) for i in range(rails))
        argv = ["--layout", path, "--devices", devs, "--rails", str(rails), "--json", *extra]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = tc.main(argv)
        return rc, json.loads(out.getvalue())

    def by_name(self, report):
        return {c["name"]: c for c in report["checks"]}

    def assert_fails(self, report, name, *needles):
        check = self.by_name(report).get(name)
        self.assertIsNotNone(check, f"no check {name!r} in {sorted(self.by_name(report))}")
        self.assertFalse(check["ok"], check)
        for needle in needles:
            self.assertIn(needle, check["detail"])


class ValidTests(Base):
    def test_two_rails_pass(self):
        self.setup_rails(2)
        rc, rep = self.cli()
        self.assertEqual(rc, 0, rep)
        self.assertTrue(rep["ok"])
        self.assertTrue(self.by_name(rep)["/dev/tbstream1 configfs"]["ok"])

    def test_four_rails_pass(self):
        self.setup_rails(4)
        rc, rep = self.cli(rails=4)
        self.assertEqual(rc, 0, rep)
        self.assertEqual(len([c for c in rep["checks"] if c["name"].endswith("char node")]), 4)

    def test_normal_mode_never_probes(self):
        self.setup_rails(2)
        with mock.patch.object(tc, "probe_open") as probe:
            rc, rep = self.cli()
        self.assertEqual(rc, 0, rep)
        probe.assert_not_called()

    def test_probe_open_passes_with_owned_child(self):
        self.setup_rails(1)
        with mock.patch.object(tc, "PROBE_CODE", "import sys\n"):
            rc, rep = self.cli("--probe-open", rails=1)
        self.assertEqual(rc, 0, rep)
        self.assertTrue(self.by_name(rep)["/dev/tbstream0 probe-open"]["ok"])

    def test_probe_timeout_kills_and_reaps_child(self):
        spawned = []
        real = subprocess.Popen

        def spy(*args, **kwargs):
            proc = real(*args, **kwargs)
            spawned.append(proc)
            return proc

        with mock.patch.object(tc.subprocess, "Popen", side_effect=spy):
            ok, detail = tc.probe_open("/dev/tbstream0", 200, code="import time\ntime.sleep(60)\n")
        self.assertFalse(ok)
        self.assertIn("timed out after 200 ms", detail)
        self.assertEqual(len(spawned), 1)
        self.assertIsNotNone(spawned[0].returncode)

    def test_probe_timeout_reported_as_fail_through_cli(self):
        self.setup_rails(1)
        with mock.patch.object(tc, "PROBE_CODE", "import time\ntime.sleep(60)\n"):
            rc, rep = self.cli("--probe-open", "--open-timeout-ms", "200", rails=1)
        self.assertEqual(rc, 1)
        self.assert_fails(rep, "/dev/tbstream0 probe-open", "timed out")

    def test_probe_skipped_when_device_checks_fail(self):
        self.setup_rails(1)
        self.nodes.pop(DEV.format(0))
        with mock.patch.object(tc, "probe_open") as probe:
            rc, rep = self.cli("--probe-open", rails=1)
        self.assertEqual(rc, 1)
        probe.assert_not_called()
        self.assert_fails(rep, "/dev/tbstream0 probe-open", "skipped")


class LayoutTests(Base):
    def test_malformed_json(self):
        self.setup_rails(1)
        rc, rep = self.cli(text="{not json", rails=1)
        self.assertEqual(rc, 1)
        self.assert_fails(rep, "layout", "malformed")

    def test_duplicate_top_level_key(self):
        self.setup_rails(1)
        rc, rep = self.cli(text='{"version": 2, "version": 2}', rails=1)
        self.assertEqual(rc, 1)
        self.assert_fails(rep, "layout", "duplicate key 'version'")

    def test_version_one_layout_fails(self):
        self.setup_rails(1)
        v1 = {"0-2.0/data0": {"device": DEV.format(0), "configfs": self.group(0)}}
        rc, rep = self.cli(text=json.dumps(v1), rails=1)
        self.assertEqual(rc, 1)
        self.assert_fails(rep, "layout", "layout version None")

    def test_explicit_version_one_fails(self):
        self.setup_rails(1)
        self.doc["version"] = 1
        rc, rep = self.cli(rails=1)
        self.assertEqual(rc, 1)
        self.assert_fails(rep, "layout", "version 1")

    def test_missing_layout_file(self):
        rc = None
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = tc.main(["--layout", os.path.join(self.root, "absent.json"),
                          "--devices", DEV.format(0), "--rails", "1", "--json"])
        self.assertEqual(rc, 1)
        self.assert_fails(json.loads(out.getvalue()), "layout", "cannot read")

    def test_no_stream_records(self):
        self.setup_rails(1)
        rc, rep = self.cli(text='{"version": 2}', rails=1)
        self.assertEqual(rc, 1)
        self.assert_fails(rep, "layout", "no stream records")

    def test_record_missing_hopid_is_malformed(self):
        self.setup_rails(1)
        del self.doc["0-2.0/data0"]["in_hopid"]
        rc, rep = self.cli(rails=1)
        self.assertEqual(rc, 1)
        self.assert_fails(rep, "layout", "0-2.0/data0", "in_hopid")

    def test_record_not_object_is_malformed(self):
        self.setup_rails(1)
        self.doc["0-2.0/data0"] = "x"
        rc, rep = self.cli(rails=1)
        self.assertEqual(rc, 1)
        self.assert_fails(rep, "layout", "not an object")

    def test_record_config_missing_key_is_malformed(self):
        self.setup_rails(1)
        del self.doc["0-2.0/data0"]["config"]["busy_poll"]
        rc, rep = self.cli(rails=1)
        self.assertEqual(rc, 1)
        self.assert_fails(rep, "layout", "busy_poll")

    def test_extra_stream_record_fails_count(self):
        self.setup_rails(2)
        rc, rep = self.cli(rails=1, devices=DEV.format(0))
        self.assertEqual(rc, 1)
        self.assert_fails(rep, "layout stream count", "2 records, --rails 1")

    def test_missing_record_for_device(self):
        self.setup_rails(2)
        rc, rep = self.cli(devices=f"{DEV.format(0)},{DEV.format(5)}")
        self.assertEqual(rc, 1)
        self.assert_fails(rep, "/dev/tbstream5 layout record", "no layout record")

    def test_duplicate_record_for_device(self):
        self.setup_rails(2)
        self.doc["0-2.0/data1"]["device"] = DEV.format(0)
        rc, rep = self.cli()
        self.assertEqual(rc, 1)
        self.assert_fails(rep, "/dev/tbstream0 layout record", "duplicate")
        self.assert_fails(rep, "/dev/tbstream1 layout record", "no layout record")


class LiveStaleTests(Base):
    def test_missing_node_is_stale(self):
        self.setup_rails(2)
        self.nodes.pop(DEV.format(0))
        rc, rep = self.cli()
        self.assertEqual(rc, 1)
        self.assert_fails(rep, "/dev/tbstream0 char node", "absent")
        self.assert_fails(rep, "/dev/tbstream0 access")
        self.assertTrue(self.by_name(rep)["/dev/tbstream1 char node"]["ok"])

    def test_not_a_character_device(self):
        self.setup_rails(1)
        self.nodes[DEV.format(0)] = ("other", True)
        rc, rep = self.cli(rails=1)
        self.assertEqual(rc, 1)
        self.assert_fails(rep, "/dev/tbstream0 char node", "not a character device")

    def test_no_read_write_access(self):
        self.setup_rails(1)
        self.nodes[DEV.format(0)] = ("chardev", False)
        rc, rep = self.cli(rails=1)
        self.assertEqual(rc, 1)
        self.assert_fails(rep, "/dev/tbstream0 access", "no read/write access")

    def test_removed_configfs_group_is_stale(self):
        self.setup_rails(1)
        shutil.rmtree(self.group(0))
        rc, rep = self.cli(rails=1)
        self.assertEqual(rc, 1)
        self.assert_fails(rep, "/dev/tbstream0 configfs", "absent")

    def test_layout_flags_must_be_true(self):
        self.setup_rails(1)
        self.doc["0-2.0/data0"]["openable"] = False
        self.doc["0-2.0/data0"]["attached"] = False
        rc, rep = self.cli(rails=1)
        self.assertEqual(rc, 1)
        self.assert_fails(rep, "/dev/tbstream0 layout flags", "openable", "attached")


class ConfigfsTests(Base):
    def expect_mismatch(self, needle, **attrs):
        self.setup_rails(1)
        for name, value in attrs.items():
            self.write_attr(self.group(0), name, value)
        rc, rep = self.cli(rails=1)
        self.assertEqual(rc, 1)
        self.assert_fails(rep, "/dev/tbstream0 configfs", needle)

    def test_ring_size_mismatch(self):
        self.expect_mismatch("ring_size live 512 != layout 1024", ring_size=512)

    def test_throttling_mismatch(self):
        self.expect_mismatch("throttling live 4096 != layout 8192", throttling=4096)

    def test_busy_poll_mismatch(self):
        self.expect_mismatch("busy_poll live 1 != layout 0", busy_poll=1)

    def test_gpu_direct_must_be_zero(self):
        self.setup_rails(1)
        self.doc["0-2.0/data0"]["config"]["gpu_direct"] = 1
        self.write_attr(self.group(0), "gpu_direct", 1)
        rc, rep = self.cli(rails=1)
        self.assertEqual(rc, 1)
        self.assert_fails(rep, "/dev/tbstream0 configfs", "gpu_direct live 1, need 0", "gpu_direct layout 1")

    def test_busy_poll_out_of_range(self):
        self.setup_rails(1)
        self.doc["0-2.0/data0"]["config"]["busy_poll"] = 2
        self.write_attr(self.group(0), "busy_poll", 2)
        rc, rep = self.cli(rails=1)
        self.assertEqual(rc, 1)
        self.assert_fails(rep, "/dev/tbstream0 configfs", "busy_poll live 2, need 0 or 1")

    def test_negative_throttling(self):
        self.expect_mismatch("throttling live -1, need >= 0", throttling=-1)

    def test_zero_ring_size(self):
        self.expect_mismatch("ring_size live 0, need > 0", ring_size=0)

    def test_live_hopid_unallocated(self):
        self.expect_mismatch("in_hopid live -1, need > 0", in_hopid=-1)

    def test_layout_hopid_unallocated(self):
        self.setup_rails(1)
        self.doc["0-2.0/data0"]["out_hopid"] = 0
        self.write_attr(self.group(0), "out_hopid", 0)
        rc, rep = self.cli(rails=1)
        self.assertEqual(rc, 1)
        self.assert_fails(rep, "/dev/tbstream0 configfs", "out_hopid layout 0, need > 0")

    def test_unparsable_live_attribute(self):
        self.expect_mismatch("ring_size unreadable or not an integer", ring_size="abc")

    def test_valid_positive_values_within_rules(self):
        self.setup_rails(1)
        self.write_attr(self.group(0), "throttling", 0)
        self.write_attr(self.group(0), "busy_poll", 1)
        self.doc["0-2.0/data0"]["config"].update(throttling=0, busy_poll=1)
        rc, rep = self.cli(rails=1)
        self.assertEqual(rc, 0, rep)


class MemlockTests(Base):
    def test_default_is_shell_256_mib(self):
        self.setup_rails(1)
        rc, rep = self.cli(rails=1)
        self.assertEqual(rc, 0, rep)
        self.mem_mock.assert_called_with("shell")
        self.assertTrue(self.by_name(rep)["memlock"]["ok"])

    def test_default_soft_below_256_mib_fails(self):
        self.setup_rails(1)
        self.mem_mock.return_value = (100 << 20, str(100 << 20))
        rc, rep = self.cli(rails=1)
        self.assertEqual(rc, 1)
        self.assert_fails(rep, "memlock", "shell soft", "< 256 MiB")

    def test_custom_mib_threshold(self):
        self.setup_rails(1)
        self.mem_mock.return_value = (100 << 20, str(100 << 20))
        rc, rep = self.cli("--memlock-mib", "64", rails=1)
        self.assertEqual(rc, 0, rep)

    def test_unit_source_uses_user_manager(self):
        self.setup_rails(1)
        rc, rep = self.cli("--memlock-source", "unit", rails=1)
        self.assertEqual(rc, 0, rep)
        self.mem_mock.assert_called_with("unit")

    def test_unit_without_user_manager_fails(self):
        self.setup_rails(1)
        self.mem_mock.return_value = (None, "(no user manager)")
        rc, rep = self.cli("--memlock-source", "unit", rails=1)
        self.assertEqual(rc, 1)
        self.assert_fails(rep, "memlock", "(no user manager)")

    def test_unlimited_memlock_passes(self):
        self.setup_rails(1)
        self.mem_mock.return_value = (resource.RLIM_INFINITY, "infinity")
        rc, rep = self.cli(rails=1)
        self.assertEqual(rc, 0, rep)

    def test_memlock_query_error_is_a_failure(self):
        self.setup_rails(1)
        self.mem_mock.side_effect = OSError("no systemctl")
        rc, rep = self.cli("--memlock-source", "unit", rails=1)
        self.assertEqual(rc, 1)
        self.assert_fails(rep, "memlock", "no systemctl")


class ArgumentTests(Base):
    def parse_fails(self, argv):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                tc.main(argv)
        self.assertEqual(cm.exception.code, 2)

    def base_argv(self, devices, rails):
        return ["--layout", os.path.join(self.root, "x.json"), "--devices", devices, "--rails", str(rails)]

    def test_rails_out_of_range(self):
        self.parse_fails(self.base_argv(DEV.format(0), 5))

    def test_rails_required(self):
        self.parse_fails(["--layout", "x", "--devices", DEV.format(0)])

    def test_devices_count_must_match_rails(self):
        self.parse_fails(self.base_argv(DEV.format(0), 2))

    def test_duplicate_devices(self):
        self.parse_fails(self.base_argv(f"{DEV.format(0)},{DEV.format(0)}", 2))

    def test_device_must_be_tbstream_node(self):
        self.parse_fails(self.base_argv("/dev/sda", 1))

    def test_probe_open_help_mentions_side_effects(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            with self.assertRaises(SystemExit):
                tc.main(["--help"])
        self.assertIn("CLOSE", out.getvalue())
        self.assertIn("--probe-open", out.getvalue())


if __name__ == "__main__":
    unittest.main()
