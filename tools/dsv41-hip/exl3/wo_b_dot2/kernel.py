"""Emit the pinned glinear decode subset, without compiling WMMA paths."""

import argparse
import hashlib
from pathlib import Path

SOURCE_SHA256 = "a7ca8eab12c1c539cb45d0be0af4be605d4bbb2860c9ef014614e90f01cc7219"
SOURCE = Path(__file__).resolve().parents[4] / "zig/kernels/hip/dsv41/exl3.hip"
K2_VALUES = (4, 6, 8, 10, 12, 16)


def emit(source: bytes) -> str:
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("exl3.hip differs from the pinned source; re-audit the dot2 subset")
    lines = source.decode("utf-8").splitlines(keepends=True)
    # Keep the original lines and diagnostics; the intervening WMMA, wide and other entry points are not emitted.
    sections = (
        (1, 90),     # Original attribution, includes, stores and address-space conversion
        (91, 92),    # Split-K coherent reads
        (96, 215),   # Epilogue and trellis decode
        (266, 461),  # Dot2 strips, rotations used by the shared epilogue, and finish_store
        (590, 618),  # Glinear grid and local storage
        (625, 704),  # Dot2 dispatch and unchanged reductions
        (724, 727),  # Production entry point ABI
    )
    subset = "".join(f'#line {lo} "exl3.hip"\n' + "".join(lines[lo - 1:hi]) for lo, hi in sections)
    # RDNA4 gives LDS its own completion counter; the legacy LGKM wait still assembles but does not wait for DS.
    fence = '    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");'
    if subset.count(fence) != 1:
        raise ValueError("expected one LDS fence")
    subset = subset.replace(fence, f'''#if defined(__gfx1201__)
    asm volatile("s_wait_dscnt 0" ::: "memory");
#else
{fence}
#endif
#line 269 "exl3.hip"''')
    return subset + '#line 1 "wo_b_dot2_subset.hip"\n' + "".join(
        f"TF_DS_EXL3_GLINEAR({k2}, 4)\n" for k2 in K2_VALUES
    ) + "#undef TF_DS_EXL3_GLINEAR\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(emit(SOURCE.read_bytes()), encoding="utf-8")


if __name__ == "__main__":
    main()
