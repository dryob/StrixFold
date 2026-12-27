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

## Replaying L15 captures with limited VRAM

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
