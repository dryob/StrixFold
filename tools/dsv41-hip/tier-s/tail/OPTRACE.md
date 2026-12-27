# Offline P14 operator comparison

`opdiff.py` reads an existing PR #29 trace of one cold 4,096-row ZIP batch at the default L18 cut.
Supply three directories from the same batch, one from each rank and one from the card replay.
Python 3 and NumPy are sufficient. The tool reads files locally and writes JSON statistics to stdout.

```sh
python3 -B tools/dsv41-hip/tier-s/tail/opdiff.py --r0 "$RANK0" --r1 "$RANK1" --card "$REPLAY"
```

Keep captures and reports private. The files can contain prompt and routing data. Use `umask 077`
if saving the report. The report includes coordinates and error magnitudes and omits raw tensor values.

This tree has no per-operator capture or helper replay mode from PR #29. Rank 0's existing
`TF_DS_TAIL_CAPTURE` produces `.in` and `.out` files alone. Only the L18 `.out` halves match this
comparison, and `opdiff.py` ignores `.in`. For other cuts or whole-batch `.res` files from
`TF_DS_TAIL_RESULT_DUMP`, use [compare_cut.py](compare_cut.py) with the corresponding first layers.

## Operator files

Each file is a headerless, row-major array of little-endian elements. The two half starts are
`0` and `2048`. Each array has 2,048 rows except the second half's `window`, which has 2,175
rows including 127 preceding rows.

- Each rank directory holds `<start>.<layer>.<tag>.r<rank>`, for example `0.18.am.pre.r1`.
- The card directory holds one `<start>.<layer>.<tag>` for both ranks' shared tensors, for example
  `0.18.am.pre`. Rank-local tensors keep the suffix, for example `2048.19.qb.r0` and `2048.19.qb.r1`.
- The rank-local tags are `qb qrope att inv oa ob oe order xg xu xd z routed gate up act down moe`.

The table gives elements per row. The format codes are `bf` (BF16), `hf` (FP16), `fp` (FP32),
`i` (32-bit integer), `long` (64-bit integer) and `byte` (8 bits). The mix rows apply to tags
prefixed by `am.` on L18–20 and `fm.` on L18–19. See [opdiff.py](opdiff.py) for the comparison order.

| Layers or group | Format | Tags and widths |
| --- | --- | --- |
| L18 inputs | fp, long, byte | `pre_in` 4 fp, `selection` 512 long, `codes14` 128 bytes, `scales14` 16 bytes |
| Mix | bf | `h` 20480, `cc` and `x` 5120 |
| Mix | fp | `part` 1280, `pre` and `post` 4, `comb` 16 |
| L18–19 attention | hf | `qa_rot` and `kv_rot` 5120 |
| L18–19 attention | bf | `qa` and `qn` 1280, `kv` and `window` 512, `qb`, `qrope`, `att` and `inv` 16384, `oa` 4096 |
| L18–19 attention | fp | `ob` and `oe` 5120 |
| L18–19 experts | i | `ids` and `order` 6 |
| L18–19 experts | hf | `xg` and `xu` 30720, `xd` 6912 |
| L18–19 experts | bf | `act` 1152 |
| L18–19 experts | fp | `logits` 384, `wts` 6, `z` 30720, `routed`, `down` and `moe` 5120, `gate` and `up` 1152 |
| L20 | bf | `comp`, `norm` and `krope` 512, `idx`, `inorm` and `irope` 128 |

## Input and output halves

For reference, rank 0's `0.in` and `2048.in` each contain 92,602,368 bytes. At L18 the planes
in order are the hidden state (20,480 BF16 elements per row), `pre_in`, `selection`, `codes14`
and `scales14` with the widths above. The disk capture keeps 64-bit selection indices. The live
helper protocol narrows these to 32 bits.

Rank 0 and the card each supply `0.out` and `2048.out`. Each file is exactly 1,024,000 bytes.
It concatenates the following planes without headers or padding.

| Plane in file order | Rows | Elements per row |
| --- | ---: | --- |
| L20 KV `codes` | 2048 | 256 bytes |
| L20 KV `scales` | 2048 | 32 bytes |
| L20 `idx_codes` | 2048 | 64 bytes |
| L20 `idx_scales` | 2048 | 4 bytes |
| `ring18`, then `ring19` | 144 each | 512 BF16 each |

## Reading the report

Check `unavailable` first. Missing, unreadable or incorrectly sized files produce `diff: null`.
A bad output half makes all six of its planes unavailable. `comparisons` counts 396 operator
comparisons followed by 12 output planes. `differing` counts comparisons with observed changes.
`first_observed` follows this schedule and can be null even for incomplete captures. It identifies
where a difference was observed, without establishing its cause or end-to-end parity.

Each result counts changed bit patterns and affected rows. `first` gives the zero-based row and column
within the file or plane. For HC `part`, it gives row, group and lane. Only lanes 0–24 of each of 40
groups of 32 floats are initialized and compared. The floating-point maxima `max_abs` (absolute error)
and `max_finite_ulp` (distance in representable steps) use finite pairs only.
Opposite signed zeros count as a difference with zero ULP distance. `nonfinite_diff` counts changed
pairs involving a NaN or infinity. For `ids`, `expert_set_changed_rows` counts rows whose sorted IDs
differ, so a permutation alone changes `diff` without changing membership.
