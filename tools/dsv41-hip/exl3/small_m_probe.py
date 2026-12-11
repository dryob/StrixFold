#!/usr/bin/env python3
"""Compare source-level rank EXL3 shapes without HIP or checkpoint data."""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

D, I, SK_GU = 5120, 1152, 4  # DS41 TP2 half, not the helper's full width.
EXACT_ROWS, MEMBER_TILE = 64, 16
ROUTED, TOP_K = 384, 6
ROWS = (1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 63, 64)
RECORD = Path(__file__).resolve().parents[3] / "zig/src/families/dsv41/exl3_experts_rec.zig"
CASE = re.compile(
    r"\.\{ \.r = (\d+), \.e = (\d+), \.slots = (\d+), \.k2 = \.\{ (\d+), (\d+) \}, \.rec =\n(.*?)\n    \},",
    re.S,
)


def div_up(n: int, d: int) -> int:
    return (n + d - 1) // d


def decode_shapes(r: int, slots: int, experts: int) -> list[tuple[tuple[int, int, int], tuple[int, int, int], int]]:
    if not 1 <= r < EXACT_ROWS:
        raise ValueError("not a decode window")
    p = r * slots
    places = min(p, experts)
    mt = div_up(r, MEMBER_TILE)
    return [
        ((1 + div_up(p * (D // 128) * 2, 8), 1, 1), (256, 1, 1), 8 * p),
        ((places, I // 128, 2 * SK_GU * mt), (128, 1, 1), 0),
        ((places, D // 128, mt), (128, 1, 1), 0),
    ]


def k2_range(lo: int, hi: int) -> tuple[int, int]:
    return (8, 8) if lo == hi == 8 else (2, 10) if 2 <= lo and hi <= 10 else (2, 16)


def check_recorded_shapes() -> int:
    text = RECORD.read_text(encoding="utf-8")
    cases = CASE.findall(text)
    if len(cases) != text.count(".rec =") or not cases:
        raise ValueError("recorded launch cases not fully parsed")
    for r, experts, slots, lo, hi, body in cases:
        records = [json.loads(line.lstrip().lstrip("\\")) for line in body.splitlines()]
        observed = [(tuple(x["grid"]), tuple(x["block"]), x["smem"]) for x in records]
        if observed != decode_shapes(int(r), int(slots), int(experts)):
            raise ValueError(f"recorded grid/block/LDS mismatch at r={r} e={experts} slots={slots}")
        k_lo, k_hi = k2_range(int(lo), int(hi))
        if "decode_prep_kernel" not in records[0]["name"] or any(
            f"grouped_cp_kernelILi2ELi8ELi4ELi3ELi{k_lo}ELi{k_hi}ELi{epi}E" not in records[epi]["name"]
            for epi in (1, 2)
        ):
            raise ValueError(f"recorded kernel or K2 bucket mismatch at r={r} e={experts} slots={slots}")
    return len(cases)


def picks(r: int, shared: bool, routing: str) -> list[list[int]]:
    out = []
    for row in range(r):
        if routing == "spread":
            ids = [(row * TOP_K + slot) % ROUTED for slot in range(TOP_K)]
        elif routing == "mixed":
            ids = [3 * (row // 4) + q for q in range(3)] + [192 + 3 * row + q for q in range(3)]
        elif routing == "hot":
            ids = list(range(TOP_K))
        elif routing == "masked":
            ids = [0, -1, ROUTED + 1, 4 + row, -1, -1] if row % 2 == 0 else [-1] * TOP_K
        else:
            raise ValueError(routing)
        out.append(ids + ([ROUTED] if shared else []))
    return out


def per_expert(rows: list[list[int]], experts: int) -> Counter[int]:
    counts: Counter[int] = Counter()
    for row in rows:
        valid = [e for e in row if 0 <= e < experts]
        if len(valid) != len(set(valid)):
            raise ValueError("decode members assume unique expert IDs within a row")
        counts.update(valid)
    return counts


def rm4_match(r: int, n: int) -> bool:
    return 2 <= n <= r <= 4


def strips(n: int, match: bool) -> tuple[int, int]:
    if n == 1:
        return (1, 8)  # strip_tiles_1row
    if n <= 4 and match:
        return (4, 8)
    return (8, 8) if n <= 8 else (16, 4)


def check_edges() -> None:
    counts = per_expert(picks(4, False, "masked"), ROUTED + 1)
    if counts != {0: 2, 4: 1, 6: 1} or per_expert([[-1] * TOP_K], ROUTED + 1):
        raise ValueError("invalid slots should not make an expert live")
    expected = [(1, 8), (4, 8), (4, 8), (8, 8), (8, 8), (16, 4), (16, 4)]
    points = ((1, 1), (2, 2), (4, 4), (5, 4), (8, 8), (9, 9), (16, 16))
    if [strips(n, rm4_match(r, n)) for r, n in points] != expected or strips(4, False) != (8, 8):
        raise ValueError("strip boundary or default fallback mismatch")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rm4", action="store_true", help="model the gfx1151 rank EPI2 candidate; default off")
    args = parser.parse_args()
    records = check_recorded_shapes()
    check_edges()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("window_R", "slots", "table_E", "k2_routed/shared", "routing", "dispatch", "active_E",
                     "member_tiles_n:count", "down_blocks_grid/live", "down_trellis_payload_bytes",
                     "rm4_eligible_tiles", "rm4_selected_tiles"))
    cases = [(r, shared, routing, 6, 10) for r in ROWS for shared in (False, True)
             for routing in ("spread", "mixed", "hot")]
    cases += [(4, True, "mixed", 4, 8), (4, False, "masked", 6, 10)]
    total_eligible = total_selected = matching_cases = decode_cases = 0
    for r, shared, routing, k2_routed, k2_shared in cases:
        slots, experts = TOP_K + int(shared), ROUTED + 1
        counts = per_expert(picks(r, shared, routing), experts)
        base = (r, slots, experts, f"{k2_routed}/{k2_shared}", routing)
        if r >= EXACT_ROWS:
            writer.writerow((*base, "prompt", len(counts), "-", "-", "-", 0, 0))
            continue
        decode_cases += 1
        hist: Counter[int] = Counter()
        payload = 0
        eligible = selected = 0
        for e, count in counts.items():
            for start in range(0, count, MEMBER_TILE):
                n = min(count - start, MEMBER_TILE)
                hist[n] += 1
                match = rm4_match(r, n)
                eligible += match
                rm, tt = strips(n, args.rm4 and match)
                selected += rm == 4
                k2 = k2_shared if e == ROUTED else k2_routed
                # Each live member tile streams the same expert's down matrix once, regardless of row-strip capacity.
                payload += D * I * k2 // 16
                if 8 % tt or n > rm:
                    raise ValueError(f"strip does not cover member tile: n={n} RM={rm} TT={tt}")
        total_eligible += eligible
        total_selected += selected
        matching_cases += eligible > 0
        gx, gy, gz = decode_shapes(r, slots, experts)[2][0]
        lo, hi = k2_range(k2_routed, k2_shared)
        writer.writerow((*base, f"grouped_cp[{lo},{hi}]", len(counts), ";".join(f"{n}:{hist[n]}" for n in sorted(hist)),
                         f"{gx * gy * gz}/{hist.total() * gy}", payload, eligible, selected))
    print(f"recorded launch shapes: {records} windows / {3 * records} launches matched; "
          f"synthetic: {len(cases)} cases, {decode_cases} decode, {matching_cases} matching, "
          f"{total_eligible} eligible and {total_selected} selected member tiles (not CTAs)", file=sys.stderr)


if __name__ == "__main__":
    main()
