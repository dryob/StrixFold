"""Replay only rank 0's EXL3 wo_b at layer 10 (zero-based)."""

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import BinaryIO

from kernel import K2_VALUES

HERE = Path(__file__).resolve().parent
K, N, ROWS = 4096, 5120, 6
KEY = f"layers.10.attn.wo_b|None|(0, {K})|"
MAGIC = b"TFDSRK01"
HEADER = struct.Struct("<8sI")  # See inputs.hpp; followed by strips, svh, xh.
MAX_INDEX = 64 << 20


def read_at(file: BinaryIO, offset: int, length: int) -> bytes:
    file.seek(offset)
    data = file.read(length)
    if len(data) != length:
        raise ValueError("short input read")
    return data


def strips(trellis: bytes, kt: int, nt: int, tile_bytes: int) -> bytearray:
    # weights.zig strips: [kt, nt, tile] -> [nt/8, kt, 8, tile]; each tile is copied verbatim.
    out = bytearray(len(trellis))
    group = 8 * tile_bytes
    for nb, ki in itertools.product(range(nt // 8), range(kt)):
        src = (ki * nt + nb * 8) * tile_bytes
        dst = (nb * kt + ki) * group
        out[dst:dst + group] = trellis[src:src + group]
    return out


def load_cache(path: Path) -> tuple[int, bytearray, bytes]:
    name = re.fullmatch(r"rank0of2-([0-9a-f]{20})\.bin", path.name)
    if not name:
        raise ValueError("expected the rank0of2 content-keyed rank cache filename")
    with path.open("rb") as file:
        end = file.seek(0, os.SEEK_END)
        if end < 16:
            raise ValueError("missing TFDSRK01 footer")
        at, magic = struct.unpack("<Q8s", read_at(file, end - 16, 16))
        if magic != MAGIC or not 0 < end - 16 - at <= MAX_INDEX:
            raise ValueError("invalid TFDSRK01 footer or index extent")
        index = read_at(file, at, end - 16 - at)
        # rank_cache_main.zig names files by the index hash, not a hash of the weight bytes.
        if hashlib.sha256(index).hexdigest()[:20] != name[1]:
            raise ValueError("rank cache index does not match its filename key")
        entries = json.loads(index)
        if not isinstance(entries, list):
            raise TypeError("invalid rank cache index")
        selected = {}
        cursor = 0
        for entry in entries:
            if not isinstance(entry, list) or len(entry) != 5:
                raise ValueError("invalid rank cache index entry")
            key, dtype, shape, offset, length = entry
            if (not isinstance(key, str) or type(offset) is not int or type(length) is not int
                    or cursor != offset or length < 0 or offset + length > at):
                raise ValueError("invalid rank cache tensor extent")
            cursor += length
            if key.startswith(KEY):
                part = key[len(KEY):]
                if part in selected:
                    raise ValueError("duplicate layer-10 wo_b entry")
                selected[part] = (dtype, shape, offset, length)
        if cursor != at or set(selected) != {"tr", "suh", "svh"}:
            raise ValueError("expected exactly the rank-0 layer-10 EXL3 tr/suh/svh entries")
        kt, nt = K // 16, N // 16
        dtype, shape, offset, length = selected["tr"]
        if (dtype != "int16" or not isinstance(shape, list) or len(shape) != 3
                or any(type(dim) is not int for dim in shape) or shape[:2] != [kt, nt]
                or shape[2] not in [8 * k2 for k2 in K2_VALUES] or length != kt * nt * shape[2] * 2):
            raise ValueError("unexpected wo_b trellis dtype or shape")
        for part, size in (("svh", N), ("suh", K)):
            dtype, dims, _, amount = selected[part]
            if dtype != "float16" or dims != [size] or type(dims[0]) is not int or amount != size * 2:
                raise ValueError(f"unexpected wo_b {part} dtype or shape")
        tiles = strips(read_at(file, offset, length), kt, nt, shape[2] * 2)
        _, _, offset, length = selected["svh"]
        return shape[2] // 8, tiles, read_at(file, offset, length)


def load_xh(path: Path) -> bytes:
    with path.open("rb") as file:
        data = file.read(ROWS * K * 2 + 1)
    if len(data) != ROWS * K * 2:
        raise ValueError("xh must be exactly six contiguous FP16 rows in little-endian order")
    earlier: set[tuple[float, ...]] = set()
    for row in range(ROWS):
        values = tuple(entry[0] for entry in struct.iter_unpack("<e", data[row * K * 2:(row + 1) * K * 2]))
        if not all(map(math.isfinite, values)) or not any(values):
            raise ValueError("each xh row must be finite and nonzero")
        if values in earlier:
            raise ValueError("xh fixture rows must be numerically distinct")
        earlier.add(values)
    return data


class InputTests(unittest.TestCase):
    def test_strips_preserve_tiles_and_transpose_strip_order(self) -> None:
        self.assertEqual(strips(bytes(range(32)), 2, 16, 1), bytes([
            *range(8), *range(16, 24), *range(8, 16), *range(24, 32),
        ]))

    def test_rank_cache_reads_only_selected_tensor_extents(self) -> None:
        kt, nt, words = 256, 320, 64
        trellis_bytes = kt * nt * words * 2
        svh = b"\x00\x3c" * N
        entries = [[KEY + "tr", "int16", [kt, nt, words], 0, trellis_bytes],
                   [KEY + "suh", "float16", [K], trellis_bytes, K * 2],
                   [KEY + "svh", "float16", [N], trellis_bytes + K * 2, N * 2]]
        with tempfile.TemporaryDirectory() as directory:
            index = json.dumps(entries).encode()
            key = hashlib.sha256(index).hexdigest()[:20]
            path = Path(directory) / f"rank0of2-{key}.bin"
            with path.open("wb") as fixture:
                fixture.write(b"\x76")
                fixture.seek(nt * words * 2)
                fixture.write(b"\x54")
                fixture.seek((nt + 8) * words * 2)
                fixture.write(b"\x32")
                fixture.seek(trellis_bytes + K * 2)
                fixture.write(svh + index + struct.pack("<Q8s", fixture.tell() + N * 2, MAGIC))
            k2, words_out, scale = load_cache(path)
            self.assertEqual((k2, len(words_out), scale), (8, trellis_bytes, svh))
            self.assertEqual((words_out[0], words_out[1024], words_out[256 * 1024 + 1024]), (0x76, 0x54, 0x32))
            with path.open("r+b") as fixture:
                fixture.seek(trellis_bytes + K * 2 + N * 2)
                fixture.write(b" ")
            with self.assertRaisesRegex(ValueError, "index does not match"):
                load_cache(path)

    def test_xh_rejects_truncated_and_nonfinite_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "xh.f16le"
            valid = b"".join(struct.pack("<e", i + 1) * K for i in range(ROWS))
            path.write_bytes(valid)
            self.assertEqual(load_xh(path), valid)
            path.write_bytes(valid[:-2])
            with self.assertRaisesRegex(ValueError, "exactly six"):
                load_xh(path)
            path.write_bytes(struct.pack("<e", float("nan")) + valid[2:])
            with self.assertRaisesRegex(ValueError, "finite and nonzero"):
                load_xh(path)


class RunnerTests(unittest.TestCase):
    def test_checks_survive_late_unsupported_return(self) -> None:
        # Compile the real runner, replacing only HIP. No code objects or model files are opened.
        abi = HERE.parents[3] / "zig/kernels/hip/dsv41"
        k2 = K2_VALUES[0]
        payload = b"".join((HEADER.pack(b"WOBDOT01", k2), bytes((K // 16) * (N // 16) * 16 * k2),
                            struct.pack("<e", 1) * N,
                            b"".join(struct.pack("<e", i + 1) * K for i in range(ROWS))))
        with tempfile.TemporaryDirectory() as directory:
            runner = Path(directory) / "wo-b-dot2-test"
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-Wall", "-Wextra", "-Werror",
                            "-I", str(HERE / "test_shim"), "-I", str(abi), str(HERE / "main.cpp"),
                            "-o", str(runner)], check=True, timeout=60)
            for corrupt in (False, True):
                with self.subTest(corrupt=corrupt):
                    env = {"WOB_TEST_CORRUPT_FIRST_RETURN": "1"} if corrupt else {}
                    proc = subprocess.run([str(runner), "--run-gpu", "0", "1", "unused", "unused", "0", "1", "0"],
                                          input=payload, capture_output=True, env=env, timeout=10, check=False)
                    lines = proc.stdout.decode().splitlines()
                    checks = [line for line in lines if line.startswith("check HIP-P2P ")]
                    failed = [line for line in lines if line.startswith("check ") and line.endswith(" pass=0")]
                    timed = [line.split()[1] for line in lines if line.startswith("latency ")]
                    observed = (proc.returncode, len(checks), len(failed), sorted(timed))
                    expected = (1, 2, 1, []) if corrupt else (0, 2, 0, ["8060S-local"] * ROWS + ["pinned-host"] * ROWS)
                    self.assertIn("unavailable HIP-P2P: hipMemcpyPeerAsync: hipErrorNotSupported", lines)
                    self.assertEqual(observed, expected, proc.stderr.decode())
                    self.assertTrue(checks[1].startswith("check HIP-P2P vs-8060S-solo rows=1 row=1 "))
                    if corrupt:
                        self.assertTrue(failed[0].startswith("check HIP-P2P vs-8060S-solo rows=1 row=0 "))
                        self.assertIn(b"correctness failed; no timing", proc.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run synthetic host tests without ROCm or any GPU")
    parser.add_argument("--run-gpu", action="store_true", help="opt in to both GPUs; S1 only, with explicit permission")
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--rank-cache", type=Path, help="verified S1 rank0of2-<key>.bin; opened read-only")
    parser.add_argument("--xh", type=Path, help="S1-only raw [6,4096] rotated FP16 fixture")
    parser.add_argument("--local-device", type=int, help="8060S HIP device ordinal")
    parser.add_argument("--remote-device", type=int, help="R9700 HIP device ordinal")
    parser.add_argument("--warmups", type=int, default=30)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--correctness-only", action="store_true")
    args = parser.parse_args()
    gpu_args = (args.build_dir, args.rank_cache, args.xh, args.local_device, args.remote_device)
    if args.self_test:
        if args.run_gpu or any(item is not None for item in gpu_args):
            parser.error("--self-test cannot take GPU or fixture arguments")
        suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(case)
                                   for case in (InputTests, RunnerTests))
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            return 1
        with tempfile.TemporaryDirectory() as directory:
            test = Path(directory) / "metrics-test"
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-Wall", "-Wextra", "-Werror",
                            str(HERE / "metrics_test.cpp"), "-o", str(test)], check=True, timeout=60)
            subprocess.run([str(test)], check=True, timeout=10)
        return 0
    if not args.run_gpu or any(item is None for item in gpu_args):
        parser.error("use --self-test or supply --run-gpu and all GPU and fixture arguments")
    if not (0 <= args.local_device <= 1023 and 0 <= args.remote_device <= 1023) or (
            args.local_device == args.remote_device):
        parser.error("use two distinct device ordinals in 0..1023")
    if not (0 <= args.warmups <= 1000 and 1 <= args.samples <= 5000):
        parser.error("warmups must be 0..1000 and samples must be 1..5000")
    if any(key.startswith("HSA_OVERRIDE_GFX_VERSION") for key in os.environ):
        parser.error("unset HSA_OVERRIDE_GFX_VERSION overrides before selecting physical GPUs")
    build = args.build_dir.resolve()
    xh = load_xh(args.xh)
    k2, tiles, svh = load_cache(args.rank_cache)
    payload = b"".join((HEADER.pack(b"WOBDOT01", k2), tiles, svh, xh))
    proc = subprocess.run([str(build / "wo-b-dot2"), "--run-gpu", str(args.local_device), str(args.remote_device),
                           str(build / "gfx1151.hsaco"), str(build / "gfx1201.hsaco"),
                           str(args.warmups), str(args.samples), str(int(args.correctness_only))],
                          input=payload, timeout=600, check=False)
    return proc.returncode if proc.returncode >= 0 else 128 - proc.returncode


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, TypeError, subprocess.SubprocessError) as exc:
        # File paths and model data are not included in diagnostics.
        if type(exc) in (ValueError, TypeError):
            sys.exit(str(exc))
        sys.exit(f"input or subprocess failure: {type(exc).__name__}")
