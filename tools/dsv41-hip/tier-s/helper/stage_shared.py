#!/usr/bin/env python3
"""Stage the Tier S decode helper's whole shared experts from a mul1 EXL3 pack.

TFP5WG02 (little-endian): magic, u32 layers, D, W, reserved=0, u64 edit ID
(first 16 hex digits of SHA-256, 0 if no edit). Per layer:
u32 edit rank (0=plain), then w1, w3, w2, each with u32 K2, trellis, suh,
svh. Plain layers carry checkpoint tiles; edited layers carry glinear
strips. A positive rank is followed by F32 r[k,D], g[D], alpha[1].
"""
import argparse
import hashlib
import os
from pathlib import Path
import struct
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from make_edit import PROJ, Source
from make_edit_ou import LAYERS, exl3_parts, read_f32_file

D, W = 5120, 2304


def shared_edits(metadata: dict, tensors: dict, base_id: str) -> dict:
    if metadata.get("base") != base_id:
        raise ValueError("edit metadata names a different base pack")
    out = {}
    for layer in range(LAYERS):
        for projection in PROJ:
            prefix = f"layers.{layer}.{projection}.edit."
            r, g, alpha = (tensors.pop(prefix + part, None) for part in ("r", "g", "alpha"))
            if r is g is alpha is None:
                continue
            if r is None or g is None or alpha is None or g.shape != (D,) or alpha.shape != (1,):
                raise ValueError(f"{prefix}: incomplete or malformed edit")
            if r.shape == (D,):
                r = r.reshape(1, D)
            if r.ndim != 2 or r.shape[1] != D or not 1 <= r.shape[0] <= D:
                raise ValueError(f"{prefix}: expected F32 [k,{D}]")
            if projection == PROJ[1]:
                out[layer] = (r, g, alpha)
    if tensors:
        raise ValueError(f"unexpected edit tensor: {next(iter(tensors))}")
    return out


def stage(base: Source, base_id: str, edit: Path | None, output: Path) -> None:
    edit_id, edits = 0, {}
    if edit is not None:
        with edit.open("rb") as f:
            metadata, tensors = read_f32_file(f)
            f.seek(0)
            edit_id = int(hashlib.file_digest(f, "sha256").hexdigest()[:16], 16)
        edits = shared_edits(metadata, tensors, base_id)
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".shared-", delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(struct.pack("<8s4IQ", b"TFP5WG02", LAYERS, D, W, 0, edit_id))
            for layer in range(LAYERS):
                vectors = edits.get(layer)
                rank = vectors[0].shape[0] if vectors else 0
                f.write(struct.pack("<I", rank))
                gate_k2 = None
                for projection in ("w1", "w3", "w2"):
                    name = f"layers.{layer}.ffn.shared_experts.{projection}"
                    trellis, suh, svh = exl3_parts(base, name)
                    k, n = (W, D) if projection == "w2" else (D, W)
                    kt, nt, words = trellis.shape
                    k2 = words // 8
                    if (kt * 16, nt * 16) != (k, n) or k2 not in (8, 10):
                        raise ValueError(f"{name}: expected [{n},{k}] at helper K2 8 or 10")
                    if projection == "w1":
                        gate_k2 = k2
                    if projection == "w3" and gate_k2 != k2:
                        raise ValueError(f"{name}: gate/up K2 mismatch")
                    f.write(struct.pack("<I", k2))
                    if rank:
                        trellis = trellis.reshape(kt, nt // 8, 8, words).transpose(1, 0, 2, 3)
                    f.write(trellis.tobytes())
                    f.write(suh.tobytes())
                    f.write(svh.tobytes())
                if vectors:
                    for tensor in vectors:
                        f.write(tensor.tobytes())
            f.close()
            os.replace(tmp, output)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"wrote {output}: {len(edits)} shared projection edits")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--base", type=Path, required=True, help="local EXL3 checkpoint directory")
    p.add_argument("--base-id", required=True, help="checkpoint identity, REPO@REV")
    p.add_argument("--edit", type=Path, help="same TF_DS_EDIT file as the ranks (omit for plain)")
    args = p.parse_args()
    if not args.base.is_dir() or "@" not in args.base_id:
        p.error("a local --base and its --base-id REPO@REV are required")
    if args.edit and args.edit.resolve() == args.output.resolve():
        p.error("output must not overwrite the edit")
    try:
        stage(Source(str(args.base)), args.base_id, args.edit, args.output)
    except (OSError, KeyError, ValueError) as exc:
        p.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
