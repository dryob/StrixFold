# Native P14 operator trace

Capture one full cold ZIP batch on both HIP ranks with P14 live off. Set `TF_DS_P14_OP_DIR` on each rank to its own new private directory; on rank 0 also set `TF_DS_TAIL_CAPTURE` to that directory. Use a public synthetic text prompt long enough for the full 4,096-row batch and keep the captures local. Check for both input halves (`0.in` and `2048.in`) and both reference output halves before stopping the ranks.

After the normal helper and ranks have stopped, replay the saved data on the isolated `gfx1201` device using the helper and P14 objects from this build:

```sh
TF_P5_PREFILL_PCI="$GPU_PCI" TF_P5_PREFILL_PACK="$PACK" \
  TF_P5_OP_INPUT="$RANK0" TF_P5_OP_OUTPUT="$REPLAY" \
  "$HELPER" optrace unused "$KIT"
python3 -B tools/dsv41-hip/tier-s/tail/opdiff.py --r0 "$RANK0" --r1 "$RANK1" --card "$REPLAY"
```

Use private directories and `umask 077`; the replay output directory must already exist and be empty. This mode exits after one two-shard batch. It does not start a server, map the decode slab or install replay output. Inspect the report locally: it contains token/routing data. Do not share raw traces, input tensors, packs, or per-operator records.

The comparison checks typed differences, finite ULPs, routing order and membership, and the returned wire planes. HC partials compare only initialized values. Missing or malformed taps are listed as unavailable, not equal. The first observed difference is a boundary, not necessarily the causal instruction. This is not a serving benchmark or an end-to-end parity test.

Unset `TF_DS_P14_OP_DIR` and `TF_DS_TAIL_CAPTURE` before restarting ordinary serving. The previous host-specific run controller is not required or included.
