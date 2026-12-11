#!/usr/bin/env python3
"""Recount W61 launch metadata and model selector widths. No tensor data or GPU timing."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "zig/src/families/dsv41/fixtures"
TILE, K, FUSED_MAX = 64, 512, 4096  # tri_index.zig, DS41 config
BLOCK, POOL = 8, 2048                 # candidate pool, not selector tiles


def ceildiv(n, d):
    return (n + d - 1) // d


def final_mode(n, k):
    if n <= FUSED_MAX and n & (n - 1) == 0 and k & (k - 1) == 0:
        return "fused"
    return "radix+finish"


def geometry(tag, rows, n, use_tiles, pool_only=False):
    k, nt = min(n, K), ceildiv(n, TILE)
    gathered = use_tiles and n > FUSED_MAX and nt > k
    final_n = k * TILE if gathered else POOL * BLOCK if pool_only else n
    tmax_bytes = rows * nt * 8 if use_tiles and n > FUSED_MAX else 0
    cand_bytes = rows * final_n * 8 if gathered else 0
    print(f"{tag}\t{rows}\t{n}\t{nt}\t{tmax_bytes}\t"
          f"{final_mode(nt, k) if gathered else '-'}\t{cand_bytes}\t"
          f"{final_n}\t{rows * final_n * 8}\t{final_mode(final_n, k)}")


def main():
    columns = ("case", "R", "n", "nt", "tmax_B", "tile_select",
               "gather_write_B", "final_n", "final_input_B", "final_select")
    print("\t".join(columns))
    for name in ("launches.json", "derived_launches.json"):
        data = json.loads((FIXTURES / name).read_text())
        label = name.removesuffix("_launches.json").removesuffix(".json")
        for c in data.get("_gather_tiles", []):
            r, n = c["tensors"]["KEYS"][1]
            assert c["grid"] == [r, K, 1] and c["consts"]["BN"] == TILE
            assert c["tensors"]["OUT"][1] == [r, K * TILE]
            geometry(f"{label}/{c['phase']}/gather", r, n, True)
        for c in data.get("_index_score_cand", []):
            r, width = c["tensors"]["OUT"][1]
            assert width == c["scalars"]["nout"] == POOL * BLOCK
            geometry(f"{label}/{c['phase']}/pool", r, c["scalars"]["n"], False, True)
    # Synthetic widths: full-context capacity, not observed live VIS or score distributions.
    for deepest in (11_000, 22_000, 65_536, 65_537, 524_288):
        bucket = min(max(1024, 1 << (deepest - 1).bit_length()), 524_288)
        for r in (1, 4):
            geometry(f"synthetic/{deepest}/pre-source", r, bucket // 2, True)
            geometry(f"synthetic/{deepest}/source", r, bucket, True)
            geometry(f"synthetic/{deepest}/post-source", r, bucket,
                     bucket <= POOL * BLOCK, bucket > POOL * BLOCK)


if __name__ == "__main__":
    main()
