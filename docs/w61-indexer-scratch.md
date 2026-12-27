> Historical experiment. Upstream now shares this scratch automatically. The old rank flag has no effect.

# Split-prefill indexer scratch

`TF_DS_PREFILL_SHARE_INDEXER=1` lets the second half of a zipped HIP TP2 prompt chunk borrow five arena addresses from the first half. Unset, `0`, and all other values leave it off. No split means no second chunk; sequential split (`TF_DS_PREFILL_SPLIT_ZIP=0`), phase timing, CUDA, and mismatched compute handles or allocation shapes keep private storage. The flag changes no launches, gathers, or wire fields; the two ranks can choose it independently. Unset it and restart the test pair to roll back.

In an isolated Tier S launch, create `$HOME/tier-s/prefill-share-indexer` on each rank where indexer borrowing should be on. `rank.sh` sets `TF_DS_PREFILL_SHARE_INDEXER=1` inside `env -i` only where that file exists. Remove the file for the unset arm. It is independent of [`split-blas-ws`](split-prefill-blas.md); neither file changes argv or enables split prefill on its own.

## Lifetime proof

- `Model.open` gives `Engine.s` and `Engine.t.stream` the same non-blocking HIP stream. `fillSplit` submits `attention(A)` then `attention(B)` per encoder layer, and only B enters decoder attention after `replayCut`. `fillWhole` uses only A. For each row block, `prompt.indexer` writes `keys`/`tmax` or `score`. On the keyed path, fused selection or `torchTopk` is the last reader of unpruned keys; on the pruned path tile selection reads `tmax`, `_gather_tiles` last reads `keys`/`tpos` and writes `cand`, and the final selection last reads `cand`. On the score path `blockMax` and `applyPool` may read it, but `topkIndices` is the final reader. Both the native HIP and Triton wrappers issue ordinary HIP launches on `Engine.t.stream`; `torchTopk` and the score ops launch on `Engine.s`. Thus the last reader completes before the next block/half/layer/chunk can write, by GPU compute-stream FIFO, not by order between host calls to different streams.
- The copy stream in `TcpColl.gatherBegin/End` waits on the compute stream's `start` event, touches only the gather's `send`/`recv` plus staging, and records `uploaded`, which the compute stream waits on. The proxy's stage/collect kernels use the caller's stream or fall back to that same host gather. Neither receives any of the five addresses. `pa`/`ga`, `pm`/`gm`, and Engram sends/destinations remain private, including HIP in-place rank slices. So do `cidx`/`cidxp` (sparse attention and later layers reuse the selection), `ktop`, the mask/maxima/top blocks (`pool`/`bmax`/`pidx`), `every`, and position/query/KV buffers.
- `Lanes.fillSlice` schedules only at chunk boundaries: rank 0 drains at pause, and the follower handles `fill_chunk`, pause, decode and resume frames serially. On resume it need not have drained at `fill_pause`: its next prompt write is queued on the same compute stream. Cut-in saves the paused pass's slot, positions, sequence and cache state, not an indexer continuation; resume or reuse after cancel starts a new chunk with fresh temporaries. Cancellation is checked between chunks. If an error leaves indexer work queued and the rank continues, later writers still enqueue on that same stream; fatal device/collective failure follows the existing termination path. Engram read-ahead does not submit indexer work. `round.Graphs` and `draft.PassGraphs` do not capture prompt indexer addresses (round selection uses `Round` buffers); queued graph work and forked side work do not read this workspace. The arena owns the addresses until model teardown, with no per-chunk free.
- Both halves reserve for the same `cap` and `max_comp`, independent of absolute cache extent, half length, and replay truncation. `indexer` checks `n_comp_end <= max_comp`, the row block's `rb * n_comp_end <= key_elems`, and the pruned row/availability and pool limits before using the corresponding buffers. The allocations and checks are the same as on the private path. At cap 1,024, `key_elems` saturated and `index_topk=512`, the five omitted allocations sum to 339,746,816 bytes (about 324 MiB/rank), matching the shape of Oren's `b5b791901` estimate. Without pruning, only the first three are omitted. Arena `used` measures allocations; arena `reserved`, steady GTT and host headroom are separate measurements.

## Host check

From the repo root with Zig 0.17.0, use the real HIP and CUDA facades with a synthetic arena block. The tests cover all four flag combinations, the absent second half, private indexer fallback, and the byte deltas. They do not call a device driver. The no-emit command analyzes the HIP serving path without linking the ROCm device-property C shim. The launcher test uses fake engines and the real `env -i`.

```sh
set -eu
z="$HOME/opt/zig-0.17.0/zig"
tmp=$(mktemp -d "$TMPDIR/w61-indexer.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
"$z" translate-c zig/kernels/hip/dsv41/abi.h > "$tmp/dsv41_abi.zig"
"$z" test --test-filter 'split scratch' --test-filter 'split prefill BLAS' -lc --dep gpu \
  -Mroot=zig/src/families/dsv41/prompt.zig --dep dsv41_abi \
  -Mgpu=zig/src/gpu/hip_facade.zig -Mdsv41_abi="$tmp/dsv41_abi.zig"
"$z" test --test-filter 'split scratch' --test-filter 'split prefill BLAS' -lc --dep gpu \
  -Mroot=zig/src/families/dsv41/prompt.zig --dep cuda -Mgpu=zig/src/gpu/cuda_facade.zig \
  --dep stagger -Mcuda=zig/src/cuda/root.zig -Mstagger=zig/src/core/stagger.zig
"$z" test -fno-emit-bin --test-filter 'a HIP rank' -lc \
  --dep gpu --dep lanes --dep core --dep verbs --dep dsv41_registry \
  -Mroot=zig/src/families/dsv41/hip_test.zig --dep dsv41_abi \
  -Mgpu=zig/src/gpu/hip_facade.zig -Mdsv41_abi="$tmp/dsv41_abi.zig" \
  -Mlanes=zig/src/core/lanes/lanes.zig --dep tokenizer -Mcore=zig/src/core/root.zig \
  -Mtokenizer=zig/src/core/tokenizer/tokenizer.zig -Mverbs=zig/src/fabric/verbs.zig \
  -Mdsv41_registry=zig/kernels/hip/dsv41/registry.json
bash -n tools/dsv41-hip/tier-s/rank.sh
python3 tools/dsv41-hip/tier-s/test_rank_scratch.py
git diff --check 87b3b1ec
```

## GPU A/B — not run

Use an isolated TP2 HIP pair with identical model/kit, collective mode, seeds, token ID fixtures, arena settings and fresh engines per arm. Compare base `87b3b1ec` with the candidate arms (BLAS, indexer) off/off, on/off, off/on and on/on; keep `PREFILL_SPLIT=256`, zip on unless the row specifies otherwise. For the long profile set `PREFILL_SPLIT_LARGE=1` and confirm the split is active. Where the pruned shape in the lifetime proof applies, expect independent, additive arena `used` savings on each opted-in rank: 33,554,432 bytes for BLAS, 339,746,816 for indexer, and 373,301,248 together.

Use greedy decoding with up to 64 tokens unless the row specifies otherwise. Compare full FP32 prompt/window logit bytes per vocabulary shard (the rank-0 gathered dump contains both ranks' columns; set `TF_DS_WINDOW_LOGITS` on **both** ranks in the parity run), generated token IDs/hashes, and completion/cancel outcomes. Require bit parity for each rank's shard against the matched baseline, not rank 0's shard against rank 1's. Compare per-request/chunk results, not filenames or timing order. For queued-work cases, repeat without dumps, which synchronize, and check output hashes and the intended trace ordering.

With 2,048-row chunks, `ROUND_ROWS=16`, and two extra rows, each request reserves `align_up(prompt_tokens + max_tokens + 16 + 2, 2048)` positions. At `CONTEXT=98304`, the usable prompt-plus-output limit is 98,286: a 98,240-token prompt allows at most 46 output tokens. Use `max_tokens=32` for every 98,240-token run (cold, resumed, or queued-work); it still reserves 98,304 positions. For D/L/C below, the per-request `CONTEXT=8192` stays independent of the shared `POOL`: D (`512/512`) reserves 2,048 positions, L (`6145/64`) 8,192, and C (`2048/64`) 4,096. Their live extents need at least 14,336 shared positions, with at least three lanes/requests.

| Case | Exact input / schedule |
| --- | --- |
| Short / replay / multiple chunks | Context 8,192. Cold prompt lengths `1, 15, 16, 17, 511, 512, 1023, 1024, 1025, 2047, 2048, 2049, 4096, 6145`; repeat the 6,145-token prompt after seeding and confirming a 4,096-token retained prefix in every arm. |
| Long / near-full | Context 98,304, enough pool to keep the context; cold `16383, 16384, 16385, 32767, 32768, 32769, 65535, 65536, 65537, 65538, 98240` tokens. Include the ratio-2 keyed path passing 32,768 compressed keys and the ratio-1 score/pool path past its 16,384-key boundary; trace/confirm actual pruned work and multiple row blocks, not just lengths. Repeat 98,240 with a retained 65,536-token prefix. |
| Pause / preempt / cut-in | `CONTEXT=8192`, `POOL=14336` or larger, `STREAMS=PARALLEL=3` or larger; rank 0 `TF_FILL_SLICE_MS=1`, `TF_FILL_CUT_IN=2048`. Start D, then L while D is decoding. Let a decode round run at L's first pause without a cut-in. Queue cold text-only C before L's second pause is serviced. Require pause → verify/pass → next slice, then pause → cut-in → verify/pass → `fill_resume` → next chunk; compare D/C/L results across arms. |
| Cancel / resume | Same schedule; cancel C after its split chunk was submitted but before first-token publication, then require L to resume and match. Separately cancel paused L during C, finish C, require `fill_end` without resuming the cancelled pass, then submit a fresh L on a reusable slot and compare it with the fresh baseline. Drive by trace barriers rather than sleep alone. |
| Queued commands / graphs | Repeat cold 6,145 and near-full 98,240 with unsliced prefill, graphs off and on, and generation that hits warmed verify/drafter graph buckets; confirm graph hits. Cover the collective proxy and the host DMA copy-stream mode, and HIP aux vs Triton indexer (`TF_DS_AUX=hip` vs `triton`), comparing only within matched settings. |
| Fallback / rank-local control | On 4,096 tokens compare off/on with split unset (neither switch saves bytes). With `TF_DS_PREFILL_SPLIT_ZIP=0` or phase-timed `--profile 2` on both lanes ranks, require parity and no indexer savings; BLAS remains independent. On enabled zipped HIP, run each flag with only rank 0 on, then only rank 1 on; only the enabled rank should show that flag's allocation delta. |

For performance and memory, turn off dump, tracing and phase timers. On each rank log arena `used`/`reserved` at startup; run at least five paired cold 6,145- and 98,240-token prefill runs per arm, alternate order and report median prefill tokens/s (candidate at least 98% of baseline; repeat if baseline spread exceeds 2%). On each host sample `/proc/meminfo:MemAvailable` and the **serving GPU's** `mem_info_gtt_used` at 1 Hz for 60 seconds after identical warmup and for 60 seconds of matched steady mixed traffic. Compare medians and MemAvailable minima to OFF/base on each host; require no adverse shift beyond OFF/OFF repeat noise, no sustained growth or new memory pressure, and report actual deltas separately from arena savings. If the long profile or either stream path cannot be exercised, leave that row open rather than substituting a short run.
