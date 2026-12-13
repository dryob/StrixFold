# P14 native prefill — W61 isolated benchmark only

A = P12 `384c281` + drafter `2_16`. B = this commit's matched `native-hip` binaries + gfx1151 kit on both ranks and the **replacement** Tier S helper with its matching KIT_DIR. Keep P12 WIDE, ZIP/split 256, grain 256/inline, JM, edit, corpus and drafter recipe. No BF16-arm settings, trace, phase timings, capture or PF_HIST in B. Do not share disk-prefix directories between A and B. No candidate production recommendation follows from a build.

## Single owner (mandatory)

The existing `helper serve WEIGHTS KIT_DIR` is the only R9700 process. No second helper, standalone replay, Python worker, torch or other device probe alongside it. Keep W61's current single-device isolation, power/guard procedure and SDMA settings. No extra GPU in either rank. Do not start a second process to prewarm. One device selection; same runtime primary context; decode keeps its graphs, slab, streams and heartbeat. After graph capture, the helper loads `KIT_DIR/p14/{exl3,exl3_pf,aux_attn,aux_gate,aux_hc,p14_math}.hsaco` with a fixed module table. It warms both halves on private inputs, clears request history and only then starts listening and reports READY. The `TFP14IN1` opcode uses an in-process Unix listener thread, independent device scratch, distinct input slots, and a copy stream with event dependencies on its compute stream. A is queued immediately after A arrives: copy A → event A → compute A, without waiting for B. The listener then receives B and queues copy B → event B → compute B, on the same ordered compute FIFO. D2H and `TFP14OK1` follow both halves. A truncated B drains outstanding A work before reuse and never publishes A. No change to the 16-row decode ABI. OFF: leave both P14 helper variables and both rank flags unset.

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

## Run and compare

1. Within W61 isolation, use `$PKG/helper/helper` with `$PKG/helper` as `KIT_DIR`, unchanged shared weights and drafter pack. Replace, never overlap, A's helper. Mount `PACK` read-only in this single existing helper. Share one fresh owner-only 0700 directory with rank0 (same uid, private bind mount). Set `TF_P5_PREFILL_PACK` to the in-container pack path and `TF_P5_PREFILL_SOCKET` to `<shared-dir>/tail.sock` on the helper. Record `P14 same-owner` and READY, startup time and the original decode counters. A and B can use different container paths to the same socket.
2. Both ranks' final `env -i`: `TF_DS_TAIL_LIVE=1`. Rank0 only: `TF_DS_TAIL_SOCKET=<shared-dir>/tail.sock`. Alternatively use `tail-live` on both private launchers with the shared directory at `$HOME/tier-s/p14` in rank0. Keep experimental disk prefixes private. Rank0's two CPU staging buffers alternate; a network thread sends the previous 176,816,128-byte batch while the next L0–17 runs. Synchronous APU D2H into these buffers and final rank1 publication still cost time. No cross-device pointer is shared. This is not zero-copy.
3. Three interleaved boots each, cold synthetic 20K/75K/160K text, code/prose decode, 1,818 restart/warm prefix and disk resume. Report wall TTFT, exact outputs, reuse, tail committed rows and fallback messages alongside A. Normal final partial and bounded replay remain TP2. Stale/short responses restore the previous committed snapshot on both ranks, then replay only the suffix locally. A damaged TP pair follows its existing error handling. A fallback is not proof of acceleration. Compare against A, not diagnostic replay: run-672e1cda's last A/B images differed by 61,149 bytes; native precision has not been established on-device.
4. Rollback: end private ranks, stop **that** helper using W61's guard procedure, remove P14 options, return to A helper/kit/weights and both A ranks/launchers. Do not import B prefix data into production. No concurrent R9700 process during handback.

## Historical diagnostic (not part of the serving recipe)

`492b190` standalone replay is only for W61's mutually exclusive diagnostic window while the normal helper is absent. The old `42dc1c5` dual-process recipe is withdrawn. Never start the replay alongside a running helper. No new serving deployment uses replay.py or gfx.py.
