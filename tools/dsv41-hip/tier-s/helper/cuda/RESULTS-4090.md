# P14 tail on an RTX 4090 over TCP — live results

Live serving test of the P14 tail on a CUDA GPU in another machine, reached over the LAN. Two Strix Halo hosts
run DSV41 as TP2 for the front layers; from the cut layer on, every 4,096-row prefill batch is sent over TCP to the
CUDA helper (`p14-cuda serve`), which runs the remaining layers and the L20 KV path and sends the KV rows back.
Decode stays on TP2.

## Setup

| | |
|---|---|
| Ranks | 2 × AMD Ryzen AI Max+ 395 (Strix Halo, gfx1151, 128 GB unified memory), TP2 over a 40 Gb/s USB4 network link (unchanged) |
| Engine | this branch: `tensorfold-native` / `tf-dsv41-lanes` built from `5863cadd` on top of `dd02c4f7` (gfx1151 kit from `dd02c4f7`) |
| Rank settings | the production configuration of `dd02c4f7` (argv and environment copied from the running production processes); only the binaries and `TF_DS_TAIL_LIVE`, `TF_DS_TAIL_FROM`, `TF_DS_TAIL_SOCKET`, `TF_DS_TAIL_TOKEN`, `TF_DS_TAIL_LIMIT=163840` differ |
| Helper | NVIDIA RTX 4090 24 GB (sm_89), Windows 11 + WSL2 Ubuntu 24.04, CUDA 12, power limit 300 W |
| Packs | `from16.bin` (layers 16–19 + L20 KV, 18.7 GB, 19.6 GiB VRAM resident) and the L18 pack (layers 18–19 + L20 KV) |
| Transport | plain P14 TCP (token admission) carried through an SSH local forward (aes128-gcm) over the LAN (10 GbE on the rank-0 side); measured ~182 MB/s through the forward; a 4,096-row request is ~177 MB |
| Other load | rank 0's host also served an unrelated model on a separate GPU throughout (all three runs alike) |

## Method

- One session, back to back (2026-12-28 05:26–05:37 JST): pure TP2 (same binaries, tail off), then cut 16, then cut 18.
  Each cut is its own rank boot with a freshly started helper; the helper is started before rank 0 (rank 0 dials once).
- Rank 0 listened on a separate port, so no other clients shared the pair while measuring.
- Per configuration: two cold 75,029-token prompts, two cold 32,029-token prompts, one code and one prose decode run,
  then correctness prompts (two model names, a numeric question, a short essay, two image questions).
- TTFT is client-side time to first token; prefill t/s = prompt tokens / TTFT. Decode is client-side tokens/s.
- Helper columns come from the helper's own `P14 submit / h2d_done / compute_done / d2h_done` log
  (receive = submit→h2d_done, which includes reading the request off the socket).

## Results

| | pure TP2 | 4090, cut 16 | 4090, cut 18 |
|---|---|---|---|
| 75K cold TTFT (run 1 / 2) | 44.89 / 45.24 s | **38.43 / 38.44 s (−14.7 %)** | 42.55 / 42.26 s (−5.8 %) |
| 75K prefill | 1,671 / 1,658 t/s | **1,952 / 1,952 t/s (+17 %)** | 1,763 / 1,775 t/s |
| 32K cold TTFT (run 1 / 2) | 19.17 / 19.10 s | **16.94 / 17.01 s (−11.3 %)** | 18.71 / 18.52 s (−2.7 %) |
| 32K prefill | 1,670 / 1,677 t/s | 1,891 / 1,883 t/s (+13 %) | 1,712 / 1,730 t/s |
| decode, code / prose | 80.0 / 41.4 tok/s | 79.4 / 41.0 | 80.3 / 41.2 |
| correctness prompts | reference | identical answers (text and image) | identical answers |
| `tail committed` on rank 0 | 0 | 8 | 8 |
| helper batches (4,096 rows) | — | 50 | 50 |
| helper receive, median (range) | — | 511 ms (477–545) | 469 ms (459–528) |
| helper compute | — | 118 ms (109–121) | 59 ms (57–60) |
| helper D2H | — | 0.4 ms | 0.4 ms |
| batch cycle (front time per batch on TP2) | — | 1,993 ms | 2,226 ms |
| helper busy (receive + compute) | — | 32 % (idle 68 %) | 24 % (idle 76 %) |

Notes

- Decode is unchanged with the tail on: the TCP client only touches the prefill path.
- The transfer is overlapped with the next front batch (one exchange in flight on a CPU thread), so neither the link
  nor the 4090 is the bottleneck at cuts 16–18; the TP2 front is. An earlier cut would help most, but the L15 pack
  (22.31 GiB) does not fit a 24 GB card.
- Earlier offline replay on the same 4090 (450 W): L18 64.8 ms, L17 99.7 ms, L16 133.8 ms per 2,048 rows; 102 outputs
  byte-identical to the 150 W runs; KV code agreement with TP2 89.97 % (the R9700 HIP helper: 89.95 %).
- Fallback: killing the tunnel during a 44K-token request (an earlier run) logged `Disconnected; rewind TP2` and the
  request still answered correctly on pure TP2.

## Reproduce

1. Build the helper (`./build-cuda.sh "$OUT"`, see README.md) and stage the pack for the cut you want
   (`cut_p14.py PACK15 16 from16.bin`, or the L18 pack directly).
2. On the helper machine:
   `TF_DS_TAIL_TOKEN="$(cat token)" "$OUT/p14-cuda" serve from16.bin tcp://<bind-host>:<helper-port>` and wait for `READY`.
3. If the helper is not directly reachable, open the forward first, e.g.
   `ssh -N -L 127.0.0.1:<forward-port>:127.0.0.1:<helper-port> <user>@<helper-host>` on rank 0's host.
4. Start both ranks with their normal configuration plus `TF_DS_TAIL_LIVE=1 TF_DS_TAIL_FROM=16`;
   rank 0 also gets `TF_DS_TAIL_SOCKET=tcp://127.0.0.1:<forward-port>`, `TF_DS_TAIL_TOKEN` (same token) and
   `TF_DS_TAIL_LIMIT=<pack capacity>`. For the baseline, start the same binaries without these variables.
5. Send cold prompts (no prefix cache) and compare TTFT; confirm `P14 compute_done` lines on the helper and
   `tail committed slot=... rows=...` on rank 0.
