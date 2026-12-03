#!/usr/bin/env python3
"""Offline CLI check: two prompts, including a chunk boundary with no stored lookahead."""

import json
import math
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

GRADER = Path(__file__).resolve().with_name("llink_tfgrade.py")
VOCAB = 32


def dump(directory: Path, k: int, start: int, rows: int, penalized: bool) -> None:
    # FillChunk only sees tokens through its last row, so even a nonfinal chunk ends in -1.
    with (directory / f"{k:03d}-{start}-{rows}.bin").open("wb") as out:
        out.write(struct.pack("<IIQ", rows, VOCAB, start))
        out.write(np.array([0] * rows + [-1], dtype="<i4").tobytes())
        logits = np.zeros((rows, VOCAB), dtype="<f4")
        if penalized:
            # Position 15 (chunk boundary) and later rows lose log 2 on the target.
            logits[max(0, 15 - start):, 0] = -math.log(2)
        out.write(logits.tobytes())


def main() -> None:
    with TemporaryDirectory() as temp:
        off, on = Path(temp) / "off", Path(temp) / "on"
        for path, penalized in ((off, False), (on, True)):
            path.mkdir()
            dump(path, 1, 0, 16, penalized)
            dump(path, 2, 16, 17, penalized)
            dump(path, 3, 0, 24, False)
        cli = [sys.executable, "-I", str(GRADER), str(off), str(on), "--metrics-only", "--first", "16"]
        result = subprocess.run(cli, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        report = json.loads(result.stdout)
        # 17 penalized positions out of 55; the unconditioned last row of each prompt is not scored.
        delta = math.log(63 / 32)
        kl = delta - 31 / 32 * math.log(2)
        p = 17 / 55
        mean = p * delta
        radius = 1.96 * delta * math.sqrt(p * (1 - p) / 54)
        for key, expected in {"positions": 55, "nll_off": math.log(32), "nll_on": math.log(32) + mean,
                              "dnll_mean": mean, "kl_mean": p * kl, "top1": 1 - p}.items():
            assert math.isclose(report[key], expected, rel_tol=1e-7), (key, report[key], expected)
        for actual, expected in zip(report["dnll_ci95"], (mean - radius, mean + radius), strict=True):
            assert math.isclose(actual, expected, rel_tol=1e-7)
        first, second = report["per_prompt"]
        assert (first["positions"], second["positions"]) == (32, 23)
        assert math.isclose(first["dnll_early"]["mean"], delta / 16, rel_tol=1e-7)
        assert math.isclose(first["dnll_late"]["mean"], delta, rel_tol=1e-7)
        assert math.isclose(report["dnll_early"]["mean"], delta / 32, rel_tol=1e-7)
        assert math.isclose(report["dnll_late"]["mean"], delta * 16 / 23, rel_tol=1e-7)
        assert "pass" not in report
        print(json.dumps(report, sort_keys=True))

        # Same-size corruption: a paired prompt token changes, not the file shape.
        with (on / "002-16-17.bin").open("r+b") as out:
            out.seek(16)
            out.write(struct.pack("<i", 1))
        bad = subprocess.run(cli, capture_output=True, text=True)
        assert bad.returncode != 0 and "token IDs differ" in bad.stderr and not bad.stdout
        print("PASS: paired token mismatch refused")


if __name__ == "__main__":
    main()
