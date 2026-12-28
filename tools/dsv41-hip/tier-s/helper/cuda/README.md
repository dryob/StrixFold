# P14 CUDA helper

Build with CUDA 12, cuBLAS and a C++20 host compiler. Put nvcc on PATH.
For a separate cuBLAS wheel, set CUBLAS_HOME to its directory containing
`include/` and `lib/libcublas.so.12`. From the helper directory run

```sh
./build-cuda.sh "$OUT"
"$OUT/p14-cuda" warmup "$PACK"
"$OUT/p14-cuda" replay "$PACK" "$CAPTURE" "$RESULTS" > times.csv
python3 ../tail/compare_cut.py kv "$CAPTURE" 18 "$RESULTS" 18
```

Use matching cuts and a cold prompt starting at zero. The example assumes
an L18 pack and L18 captures. A capture is a numbered `<start>.in` with
int64 L14 indices or `<start>.wire` with int32 indices. Each file represents
2,048 rows. Replay writes one `<start>.out` per half. The CSV uses CUDA
events on one stream, with H2D, individual layers, compute including L20,
D2H and total. File reads, index conversion, writes and the two warm-up
halves are excluded. The first layer includes expanding the new L14 keys.
The serving protocol groups two consecutive halves in a 4,096-row request.

## Serving or replaying L15 with pinned expert weights

Set `TF_DS_P14_STREAM_EXPERTS=1` **on the CUDA helper only** with a full,
ordered L15 pack produced by `stage_p14.py`. Leave it unset for resident
packs and intermediate passes. The pack, edit identity, rank executables
and wire protocol stay the same.

```sh
TF_DS_P14_STREAM_EXPERTS=1 "$OUT/p14-cuda" replay "$PACK15" "$CAP15" "$OUT/results15"
TF_DS_P14_STREAM_EXPERTS=1 "$OUT/p14-cuda" serve "$PACK15" "$ENDPOINT"
```

For the measured pack this pins an extra 5,535 MiB of host memory and
saves 4,320 MiB of VRAM. A dedicated stream refills one device buffer per
layer while attention and the first shard run. The layer and compute
times include any wait for weights. Input H2D covers only the request.
`TF_P5_PREFILL_SINGLE_STREAM=1` serializes the refills too. See the
[L15 report](../../../../../REPORT-L15.md) for measurements, admission
and live launch commands.

## Replaying L15 captures in separate passes

A cut preserves cos, sin, the edit identity, capacity and every retained
payload in its staged order. Only the directory, offsets and padding change.
To create a normal L17 pack from an L15 pack run

```sh
python3 cut_p14.py "$PACK15" 17 "$OUT/from17.bin"
```

With `--stop`, the pack is an intermediate for offline replay. Each pass
processes the complete prompt in order, retaining its window and L14 history.
It applies the last MoE post exactly once, saving the updated h and carried
pre with unchanged picks and compressed keys. The next pass starts from
these bytes. For example, with a verified L15 pack and matching L18 pack,
set CAP15 to the cold L15 capture directory and use fresh output directories.

```sh
input="$CAP15"
for layer in 15 16 17; do
    end=$((layer+1))
    python3 cut_p14.py "$PACK15" "$layer" "$OUT/part.bin" --stop "$end"
    "$OUT/p14-cuda" replay "$OUT/part.bin" "$input" "$OUT/in$end" "$end" > "$OUT/l$layer.csv"
    input="$OUT/in$end"
done
"$OUT/p14-cuda" replay "$PACK18" "$input" "$OUT/results" > "$OUT/l18.csv"
python3 ../tail/compare_cut.py kv "$CAP15" 15 "$OUT/results" 18
```

The intermediate directories also hold `<start>.rings`, one 144 × 512 BF16
ring per executed layer. To compare all five rings, insert the three earlier
rings in layer order after the first 2,048 × 356 bytes of each final reply
and use first layer 15 for both sides. These are CUDA-derived L18 inputs.
Errors in the comparison include differences accumulated in layers 15–17.

The CUDA executable shares the HIP backend's pack loader, schedule, edits,
P14 math and KV layout. It runs both shards of each tail layer on one GPU.
It has no shared decode slab, drafter or logits head. The normal HIP build
continues to use its own modules and build script.

## Serve and verify a round trip

`p14-cuda serve PACK ENDPOINT` warms the two halves, prints READY, accepts
one admitted client and exits after disconnect. ENDPOINT is a Unix socket
path in an owner-only 0700 directory or `tcp://host:port` (IPv4).
Set rank 0's `TF_DS_TAIL_SOCKET` to the address it can reach. With an
external TCP tunnel, the helper binds `tcp://<bind-host>:<helper-port>`
and rank 0 dials `tcp://<forward-host>:<forward-port>` on its side of
the tunnel. The two ports can differ. P14 uses a plain TCP byte stream
and leaves tunnel setup to the operator. Have the forward ready before
rank 0 starts, since it dials once at startup.

Pass `TF_DS_TAIL_LIVE=1` and the matching `TF_DS_TAIL_FROM` to both ranks,
and the pack capacity in `TF_DS_TAIL_LIMIT` to rank 0. These variables
must reach the final rank environment. The stock tail-live launcher still
selects the local Unix socket.

For TCP, supply the same nonempty `TF_DS_TAIL_TOKEN` in the helper and
rank 0 environments. The client sends `TFP14TK1`, a little-endian u64
token byte count, then those bytes. The token and tensors travel in cleartext.
Use a trusted network. After admission the existing UP2/3/4, IN2 and OK2
frames are unchanged. Unix sockets have no token prelude. TCP can send
completed snapshots on a separate thread while the next batch runs. The
rank scheduler retains its existing single exchange and two staging slots.
A failed TCP connection leaves the helper unavailable for that boot. A
failed exchange still closes the stream and rewinds to the last commit.

To benchmark without running the ranks, use the replay inputs in wire
format and the matching offline output directory. From the repository root
build the client with the repository's pinned Zig and point it at a fresh
server with the same token and endpoint settings as rank 0.

```sh
zig build-exe -lc -O ReleaseFast --dep ipc \
  -Mroot=tools/dsv41-hip/tier-s/helper/cuda/roundtrip.zig \
  -Mipc=zig/src/families/dsv41/tail_ipc.zig -femit-bin="$OUT/roundtrip"
P14_INPUT="$OUT/in18" P14_EXPECTED="$OUT/results" P14_BATCHES=1 \
  P14_EDIT_ID="$EDIT_HEX" "$OUT/roundtrip" 2> "$OUT/roundtrip.csv"
```

P14_EDIT_ID is the bound pack edit ID as hex digits. Omit the variable
for an unbound pack. The client checks every byte and times 4,096-row
requests from submission to full reply, excluding file I/O and admission.

## Private TP2 run without an R9700

Use a private copy of the Tier S launcher, a separate prefix directory
and mode `newkit` on both ranks. This selects the staged gfx1151 kit
without enabling shared decode. Copy `pair-env.sh` beside the private
`rank.sh`. Replace its final exec with the following, keeping the existing
lock, CPU affinity and engine arguments. Pass P14_FIRST to both launchers.
Only rank 0 needs P14_LIMIT, P14_ENDPOINT and P14_TOKEN_FILE. These are
launcher inputs. The helper still takes TF_DS_TAIL_TOKEN in its environment.

```bash
p14=(/bin/bash "$here/pair-env.sh" "$RANK" "$P14_FIRST")
if [[ $RANK == 0 ]]; then
    p14+=("$P14_LIMIT" "$P14_ENDPOINT" "$P14_TOKEN_FILE")
fi
exec flock -n -F /var/tmp/halo-gpu.lock taskset -c "$ENGINE_CPUS" \
    env -i "${SERVE_ENV[@]}" "${extra[@]}" "${p14[@]}" "${SERVE_CMD[@]}"
```

The wrapper sets the wide split, ZIP, inline keep and grain on both ranks
after the launcher clears the environment. It removes R9700 and capture
settings. With drafts enabled, the ranks load their own drafter experts.
In dual-model mode it enables the helper for edited requests only. Both
ranks need the same edit used when staging a bound pack. The token file
contains a single line, read after `env -i` on rank 0. Keep it private.

Start the helper and any tunnel before rank 0. Use a cold text prompt
with at least 8,192 rows before the replay boundary, without phase timing.
Look for matching `P14 submit` and `P14 d2h_done` batch numbers on the
helper and a positive `tail committed slot=... rows=...` on rank 0.
Startup messages alone do not show that the ranks installed a reply.

- [RESULTS-4090.md](RESULTS-4090.md): live TP2 + RTX 4090 tail results (cut 16 / 18 vs pure TP2) and how to reproduce.
