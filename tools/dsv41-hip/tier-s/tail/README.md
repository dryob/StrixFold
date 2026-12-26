# P14 v3 native prefill — frozen, W61 isolated benchmark only

Read [P14-V3-WINDOW.md](P14-V3-WINDOW.md) first. Its safety and memory settings override earlier recipes. Both arms use a pinned profile throughout the window and the private `p14-helper.conf` drop-in. The helper's own phase timestamps stay enabled; rank profilers stay off. For B pass `TF_P5_PREFILL_SINGLE_STREAM=0` explicitly (1 for the serialized variant). Never use an old runner unchanged.

A = P12 `384c281` + drafter `2_16`. B = this commit's matched `native-hip` binaries + gfx1151 kit on both ranks and the **replacement** Tier S helper with its matching KIT_DIR. Keep P12 WIDE, ZIP/split 256, grain 256/inline, JM, edit, corpus and drafter recipe. No BF16-arm settings, rank trace, rank phase timings, capture or PF_HIST in B. Do not share disk-prefix directories between A and B. No candidate production recommendation follows from a build.

## Single owner (mandatory)

The existing `helper serve WEIGHTS KIT_DIR` is the only R9700 process. No second helper, standalone replay, Python worker, torch or other device probe alongside it. Keep W61's current single-device isolation, power/guard procedure and SDMA settings. No extra GPU in either rank. Do not start a second process to prewarm. One device selection; same runtime primary context; decode keeps its graphs, slab, streams and heartbeat. After graph capture, the helper loads `KIT_DIR/p14/{exl3,exl3_pf,aux_attn,aux_gate,aux_hc,p14_math}.hsaco` with a fixed module table. It warms both halves on private inputs, clears request history and only then starts listening and reports READY. The `TFP14IN2` opcode uses an in-process Unix listener thread, independent device scratch, distinct input slots, and a copy stream with event dependencies on its compute stream. A is queued immediately after A arrives: copy A → event A → compute A, without waiting for B. The listener then receives B and queues copy B → event B → compute B, on the same ordered compute FIFO. D2H and `TFP14OK2` follow both halves. A truncated second half drains outstanding first-half work, publishes neither half and retires this owner. No change to the 16-row decode ABI. OFF: leave all P14 helper variables and both rank flags unset.

## Boot lifecycle v2 — do not run the old B→B shortcut

For W61’s supervised private pair only. One boot owns one new helper, one new decode slab and one rank0 connection. The helper and its six P14 objects must come from this same build (the normalization and rotation arguments changed). The legacy TFP14W01 weight pack is unchanged. The `r9_tail_v2=1` handshake/disk namespace excludes the previous experiment.

* Before **every** B, even consecutive B slots, use the existing owner maintenance transition with both old ranks drained and the previous helper stopped. Rotate the old slab before launching the new helper. Start the new pair only after the new helper is ready. Do not connect to test the endpoint: the first connection consumes this boot. Rank0 claims the connection with `TFP14UP2` before registering the decode slab. No reconnection, socket probe, extra GPU process or separate restart of a rank inside a B boot.
* **Planned stop:** after the last request, use the existing W61 supervised helper-change procedure for the entire B teardown, starting before terminating rank0. Its EOF makes the helper retire, not return to accept. Drain both ranks, stop/reap that helper and confirm *no* former holders, then rotate the slab and start the selected replacement. Resume normal monitoring on the fresh owner before traffic. The original `all_idle()` expects a running helper and is not a valid check in the retired-owner interval. Do not treat an unexpected loss as planned maintenance: leave kernel alerts, UPS and degraded handling intact. On a fault, no automated retry. A lone helper restart does not restore a valid B boot.
* Same-boot cold prompts use increasing generations at row zero. A pause drains any pending reply, then both ranks begin the next slice at the acknowledged offset, even after a local-only cut-in. Only an idle scheduler lets an expired slice pipeline another full batch; pending work gets its turn. The helper keeps L14 and both rings across those slices. A prefix cache restore never creates a continuation. No transport retry on a failed connection.
* For a 128-row replay, expected cumulative `tail committed` rows: 20,000 → 16,384 (4 batches); W61’s 20,696 → 20,480 (5); 75,087 → 73,728 (18); 159,997 → 159,744 (39). The short remainder and replay stay local. Use the actual token count, not the fixture label. Report any fallback/missing evidence, not an inferred success.

## Prepare (S1 only, CPU, outside scoring)

Run in S1's own filesystem, offline. Never copy model files or activations through the controller. Set `PKG` to this version's private package, use a local regenerable destination for `PACK` with space. Use the same TFDSRK01 shards and edit as the paired ranks. Only the preparation tool reads the two rank caches; no model reads on the request path.

```sh
TP="$HOME/models/tf-port"
C="$TP/inputs-tp2-1m"
python3 -B "$PKG/stage_p14.py" --max-tokens 163840 --out "$PACK" \
  --rope "$C/kit" --edit "$TP/edit-uncensored-89af9bf1.bin" \
  --rank "$C/rank0/rank-cache/rank0of2-07aebb3f372c40cfc047.bin" \
         "$C/rank1/rank-cache/rank1of2-4f1433d690cae303f7ce.bin"
```

For rank-k edits such as 1214, substitute the exact `TF_DS_EDIT` file used by both ranks. `stage_p14.py` writes
`TFP14W02` for any rank-k edit in that file, even when both replayed layers (18–19) are unedited. Only those layers'
`wo_b` and shared `w2` are packed; omitted projections run unchanged. Rank 0 requires the pack's SHA-256 prefix
in the `TFP14UP3` boot greeting. `TFP14IN2` / `TFP14OK2` batch frames are unchanged. Legacy rank-1 packs keep
`TFP14W01` / `TFP14UP2`; omit `--edit` to stage a plain pack.

### Earlier cut (`TF_DS_TAIL_FROM`)

The helper can start at L15, L16 or L17 instead of L18. Layers 15–19 are all ratio-2 layers that read L14's
compressed KV and top-k, so the `TFP14IN2` input is unchanged; the reply carries one window ring per helper layer
(2,048,000 bytes at L18, 2,932,736 at L15). Stage the pack with `--first-layer F` (the helper takes F from the pack's
layer names) and give both ranks `TF_DS_TAIL_FROM=F` (or the `tail-from` file next to `tail-live` on both hosts).
A helper whose first layer is not 18 greets `TFP14UP4` (first layer, bound flag, edit identity); rank 0 refuses a
helper with another first layer, and the handshake plan carries ` r9_tail_from=F`, which also keeps its disk
namespace apart. Default 18 sends exactly the old bytes. `TF_DS_TAIL_RESULT_DUMP=DIR` (rank 0) writes each installed
reply to `DIR/<start>.res` in the layout of `TF_DS_TAIL_CAPTURE`'s `.out` files, for comparing cuts. A pack for
L15 includes three more layers than L18; check the staged pack size and available VRAM before loading it.

## Run and compare

On rank 0, include `TF_DS_TAIL_LIMIT=163840` in the final `env -i` for the pack above. Match the pack header's
`limit` (`stage_p14.py --max-tokens`, logged by the helper as `capacity`). With live P14 enabled, rank 0 sends
only complete 4,096-row batches with `start + 4096 <= limit`. The remaining prompt runs on TP2. A closed client
also prevents further offloads. This leaves the model context limit unchanged. Unset means no rank-side bound,
so an overrun can close the helper connection. The stock `tail-live` marker supplies the live and socket settings
below but does not forward `TF_DS_TAIL_LIMIT` from the parent environment.

1. Within W61 isolation, use `$PKG/helper/helper` with `$PKG/helper` as `KIT_DIR`, unchanged shared weights and drafter pack. Replace, never overlap, A's helper. Mount `PACK` read-only in this single existing helper. Share one fresh owner-only 0700 directory with rank0 (same uid, private bind mount). Set `TF_P5_PREFILL_PACK` to the in-container pack path and `TF_P5_PREFILL_SOCKET` to `<shared-dir>/tail.sock` on the helper. Record `P14 same-owner` and READY, startup time and the original decode counters. A and B can use different container paths to the same socket.
2. Both ranks' final `env -i`: `TF_DS_TAIL_LIVE=1`. Rank0 only: `TF_DS_TAIL_SOCKET=<shared-dir>/tail.sock`. Alternatively use `tail-live` on both private launchers with the shared directory at `$HOME/tier-s/p14` in rank0. Keep experimental disk prefixes private. Rank0's two CPU staging buffers alternate; a network thread sends the previous 176,816,128-byte batch while the next L0–17 runs. Synchronous APU D2H into these buffers and final rank1 publication still cost time. No cross-device pointer is shared. This is not zero-copy.
3. Three interleaved boots each, cold synthetic 20K/75K/160K text, code/prose decode, 1,818 restart/warm prefix and disk resume. Report wall TTFT, exact outputs, reuse, tail committed rows and fallback messages alongside A. Normal final partial and bounded replay remain TP2. Stale/short responses restore the previous committed snapshot on both ranks, then replay only the suffix locally. A damaged TP pair follows its existing error handling. A fallback is not proof of acceleration. Compare against A, not diagnostic replay: run-672e1cda's last A/B images differed by 61,149 bytes; native precision has not been established on-device.
4. Rollback: use the planned teardown above, remove P14 options, return to A helper/kit/weights and both A ranks/launchers. Do not import B prefix data into production. No concurrent R9700 process during handback.

## Measured cold prefill by first helper layer

These run labels apply only to this benchmark. All three runs used the same seven prompts with no cache hits
(three per size below plus one fixed prompt). A and B used the R9700 with a 256 MiB BAR, `profile_peak` and the
drafter. B is the successful retry after the rank 1 reply length fix.

The prompt columns show median TTFT (s) / prefill tokens per second. Each helper run processed 67 batches.
The two stage medians are durations. For each batch, compute time is the compute completion offset minus the H2D completion offset.

| Run | Revision | 17,838 tokens | 70,158 tokens | H2D / compute duration (ms) | Pack (bytes) |
| --- | --- | ---: | ---: | ---: | ---: |
| C · plain TP2 | `dbab3d2c` | 12.957 / 1376.7 | 51.108 / 1372.7 | — | — |
| A · L18 (default) | `dbab3d2c` | 11.894 / 1499.8 | 45.256 / 1550.2 | 46.2 / 232.4 | 8,250,652,160 |
| B · L15 | `ed665fd1` | 10.898 / 1636.8 | 39.812 / 1762.2 | 46.2 / 577.8 | 23,955,557,120 |

At 17,838 and 70,158 tokens, L15 reduced median TTFT by 8.4% and 12.0% versus L18, respectively.
After B, the R9700 used 33,754,570,752 of 34,208,743,424 bytes of VRAM, leaving about 433 MiB.

`compare_cut.py` compared 938 window logit rows including the sanity run. Cache comparisons cover only the final
long prompt (34 matching halves of 2,048 rows each).

| Runs | Top-1 agreement | KL median / max | L20 KV code bytes equal | L19 ring bytes equal |
| --- | ---: | ---: | ---: | ---: |
| C → A | 933/938 (99.47%) | 1.48e-6 / 0.140 | 95.64% | 95.11% |
| C → B | 929/938 (99.04%) | 1.62e-6 / 0.284 | 89.95% | 84.63% |
| A → B | 928/938 (98.93%) | 1.85e-6 / 0.257 | 89.93% | 84.66% |

On 930 teacher-forced next-token targets, C and B each matched 767 and A matched 768. The runs differed
numerically. This sample excludes L16 and L17 and does not establish general quality or deployment readiness.

## Historical diagnostic (not part of the serving recipe)

`492b190` standalone replay is only for W61's mutually exclusive diagnostic window while the normal helper is absent. The old `42dc1c5` dual-process recipe is withdrawn. Never start the replay alongside a running helper. No new serving deployment uses replay.py or gfx.py.