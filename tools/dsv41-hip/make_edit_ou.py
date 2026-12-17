#!/usr/bin/env python3
"""Convert OpenUncensored's 1214 edit.safetensors into a StrixFold rank-2 edit.

Decode only the named EXL3 mul1 weights. Each projection gets the donor's basis
and strength, and row-norm gains computed against the exact selected base pack.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import sys
from pathlib import Path
from typing import BinaryIO

import numpy as np

if sys.flags.safe_path:  # python3 -I does not add the script directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_edit import PROJ, Source, exl3_weight, write

DONOR = "OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored@bdef624f9ddf196a50fbd6c9dd8653d01c84a932"
FORMULA = "W' = W - s B B^T W (np: row-norm preserving)"
LAYERS = 40
MUL1 = struct.pack("<I", 0x83DCD12D)
MAX_HEADER = 1 << 20  # These files carry at most a few hundred small tensor descriptors.


def read_f32(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    """Read the small F32-only safetensors used for output edits, not a weight shard."""
    with path.open("rb") as f:
        return read_f32_file(f)


def read_f32_file(f: BinaryIO) -> tuple[dict, dict[str, np.ndarray]]:
    raw = f.read(8)
    if len(raw) != 8:
        raise ValueError(f"{f.name}: truncated header length")
    n, = struct.unpack("<Q", raw)
    end = f.seek(0, 2) - 8 - n
    if not 0 < n <= MAX_HEADER or end < 0:
        raise ValueError(f"{f.name}: invalid header size")
    f.seek(8)
    header = json.loads(f.read(n))
    metadata = header.pop("__metadata__", {})
    tensors = {}
    for name, item in header.items():
        shape = item["shape"]
        lo, hi = item["data_offsets"]
        if (item["dtype"] != "F32" or len(shape) > 2 or
                any(type(d) is not int or d <= 0 for d in shape) or
                not (0 <= lo <= hi <= end and hi - lo == 4 * math.prod(shape))):
            raise ValueError(f"{name}: invalid F32 edit tensor")
        f.seek(8 + n + lo)
        value = np.frombuffer(f.read(hi - lo), dtype="<f4").reshape(shape)
        if not np.isfinite(value).all():
            raise ValueError(f"{name}: nonfinite edit tensor")
        tensors[name] = value
    return metadata, tensors


def read_donor(path: Path) -> dict[tuple[int, str], tuple[np.ndarray, float]]:
    metadata, tensors = read_f32(path)
    if metadata.get("formula") != FORMULA:
        raise ValueError(f"{path}: not a row-norm-preserving OU edit")
    bases, strengths = {}, {}
    for name, value in tensors.items():
        match = re.fullmatch(r"(basis|strength)\.layer(0|[1-9][0-9]*)(?:\.(.+))?", name)
        if match is None or int(match[2]) >= LAYERS:
            raise ValueError(f"{name}: unknown donor tensor")
        kind, layer, projection = match[1], int(match[2]), match[3]
        if kind == "basis" and projection is None:
            if value.ndim != 2 or value.shape[1] != 2 or not np.allclose(
                    value.T @ value, np.eye(2), rtol=0, atol=1e-5):
                raise ValueError(f"{name}: expected two orthonormal F32 columns")
            bases[layer] = value
        elif kind == "strength" and projection in PROJ and value.shape in ((), (1,)):
            strengths[layer, projection] = float(value.item())
        else:
            raise ValueError(f"{name}: invalid donor tensor")
    if not strengths or any(layer not in bases for layer, _ in strengths):
        raise ValueError(f"{path}: missing strengths or basis")
    return {key: (bases[key[0]], strengths[key]) for key in sorted(strengths)}


def exl3_parts(base: Source, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Admit mul1 only, in the base pack's original tile layout."""
    marker = name + ".mul1"
    if not base.has(marker) or base.has(name + ".mcg") or base.has(name + ".3inst"):
        raise ValueError(f"{name}: expected EXL3 mul1 marker")
    dtype, shape, raw = base.tensor(marker)
    if dtype != "I32" or shape not in ([], [1]) or raw != MUL1:
        raise ValueError(f"{name}: expected EXL3 mul1 marker")
    dtype, shape, raw = base.tensor(name + ".trellis")
    if (dtype != "I16" or len(shape) != 3 or shape[0] <= 0 or shape[0] % 8 or
            shape[1] <= 0 or shape[1] % 8 or shape[2] not in (16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128)):
        raise ValueError(f"{name}: invalid EXL3 trellis shape or type: {shape}, {dtype}")
    signs = []
    for part, width in zip(("suh", "svh"), (shape[0] * 16, shape[1] * 16), strict=True):
        dtype, dims, sign = base.tensor(f"{name}.{part}")
        if dtype != "F16" or dims != [width] or len(sign) != 2 * width:
            raise ValueError(f"{name}.{part}: expected F16 [{width}]")
        signs.append(np.frombuffer(sign, dtype="<f2"))
    return np.frombuffer(raw, dtype="<i2").reshape(shape), signs[0], signs[1]


def row_gain(w: np.ndarray, basis: np.ndarray, strength: float) -> np.ndarray:
    """g_i = ||W_i|| / ||(W - s B(B^T W))_i||, with 0/0 left unchanged."""
    b = basis.astype(np.float64)
    if w.ndim != 2 or w.shape[0] != b.shape[0]:
        raise ValueError(f"weight {w.shape} does not match donor basis {b.shape}")
    dots = b.T @ w
    gain = np.empty(w.shape[0], dtype="<f4")
    # Work on a few rows at a time to avoid a second full float64 weight.
    for i in range(0, len(gain), 256):
        rows = w[i:i+256]
        before = np.linalg.norm(rows, axis=1)
        after = np.linalg.norm(rows - strength * (b[i:i+256] @ dots), axis=1)
        if np.any((after == 0) & (before != 0)):
            raise ValueError("cannot preserve the norm of an annihilated nonzero row")
        gain[i:i+256] = np.divide(before, after, out=np.ones_like(before), where=after != 0)
    if not np.isfinite(gain).all():
        raise ValueError("nonfinite row gains")
    return gain


def convert(donor: Path, base: Source, base_id: str, out: Path) -> None:
    tensors = []
    for (layer, projection), (basis, strength) in read_donor(donor).items():
        name = f"layers.{layer}.{projection}"
        try:
            w = exl3_weight(*exl3_parts(base, name))
            gain = row_gain(w, basis, strength)
        except (ValueError, KeyError) as exc:
            raise ValueError(f"{name}: {exc}") from exc
        prefix = name + ".edit"
        tensors.extend(((prefix + ".r", basis.T), (prefix + ".g", gain),
                        (prefix + ".alpha", np.array([strength]))))
        del w
        print(f"{name}: rank 2, alpha {strength:.6g}", flush=True)
    write(str(out), tensors, DONOR, base_id, format_version=2)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"wrote {out}: {len(tensors)} tensors; sha256 {digest} (serve.conf EDIT_SHA256)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--donor", required=True, type=Path, help="local OU edit.safetensors")
    parser.add_argument("--base", required=True, help="EXL3 checkpoint folder or Hugging Face REPO@REV")
    parser.add_argument("--base-id", help="identity of a local --base, REPO@REV")
    args = parser.parse_args()
    local = Path(args.base).is_dir()
    base_id = args.base_id if local else args.base
    if not base_id or not re.fullmatch(r"[^@\s]+/[^@\s]+@[^@\s]+", base_id):
        parser.error("use --base REPO@REV, or name a local pack with --base-id REPO@REV")
    if not local and args.base_id is not None and args.base_id != base_id:
        parser.error("--base-id does not match --base")
    if args.out.resolve() == args.donor.resolve():
        parser.error("output must not overwrite the donor")
    try:
        convert(args.donor, Source(args.base), base_id, args.out)
    except (KeyError, ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
