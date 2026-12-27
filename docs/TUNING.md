# Tuning the two boxes

What we changed on two Ryzen AI Max+ 395 boxes linked by two USB4 cables, and what each change measured. This page covers
the settings we have measured. [serve.conf](../tools/dsv41-hip/serve.conf) explains every setting beside its key.

## The link

- **Two cables, two jobs.** `thunderbolt0` carries the engine's control and per-token traffic, and `thunderbolt1` the
  bulk copies and the stripe. With bulk copies on the per-token cable, a reply's p95 step time rose to 41–165 ms, with
  one at 2.4 s.
- **MTU 1500, not the 65520 maximum.** On thunderbolt_net the big MTU lost packets under bulk load:

  | MTU | One-way bulk | Packets missed |
  |---:|---:|---:|
  | 65520 | 28.0 Gb/s | 4.7% |
  | 9000 | 30.9 Gb/s | 0.22% |
  | 1500 | 31.0 Gb/s | 0.04% |

  At MTU 1500 a striped 2,048-row prompt chunk went from 942 ms to 512 ms, and DwarfStar's prompt reading rose 13%
  (from 264 and 255 tok/s to 292 and 296 at 8,159 tokens). Set it on both boxes' network profiles so it survives a
  reboot.
- **A fast link can still lose packets.** With AMD's host-to-host setting on, a pair of Minisforum MS-S1 MAXes (Linux
  7.2.7, MTU 1500) lost 582–975 of every million packets with both cables busy both ways. `thunderbolt_net` uses rings of
  256 frames. With 1,024 these counts stayed at 0 in seven 6-second runs (one of them limited to 22 Gb/s), and a cable
  carried 22.7 Gb/s each way on average instead of 18.3. With the small ring at 16 Gb/s a cable nothing was
  lost either, so a slower link has no use for this. To see whether you lose packets, compare the counts before and
  after some traffic, on both boxes:

  ```bash
  grep . /sys/class/net/thunderbolt*/statistics/rx_{missed,length}_errors
  ```

  The size is fixed in the driver. [tbnet-ring](https://github.com/dturini12/tbnet-ring) has the one-line patch
  and scripts to build, install and undo it. It is optional and tested only on that pair, and you build it again after
  every kernel update. What it does to StrixFold's own speed isn't measured.
- **Split the traffic over both cables.** A second proxy thread and a 16 KiB stripe (`COLL_PROXY_STRIPE_KIB=16`) gave
  one chat +6.6% and four chats +8.9%, with identical output.
- **Both directions share the bandwidth.** Expect about 44.5 Gb/s in total, both directions together, not twice the
  one-way number.
- **One cable costs more than its bandwidth.** On a pair of Bosgame M5s, one cable (`TP_STRIPE` empty,
  `COLL_PROXY_STRIPE_KIB=0`) lost 6–7% decode and 14–16% prompt reading against two. Each cable gets its own proxy thread,
  and one thread moves about 1.6 GB/s.
- **Link speed barely matters.** Raising the M5 pair's links from 19 to 51 Gb/s (Gen 2 to Gen 3 plus AMD's host-to-host
  setting) gave +1–2% decode and +6% prompt reading. Decode is limited by latency on small exchanges, not bandwidth.
  Details: [BOSGAME-M5.md](BOSGAME-M5.md#the-usb4-links).
- **RDMA over USB4 hasn't beaten TCP.** On a pair of Minisforum MS-S1 MAXes, HIM0413 ran the whole pair over USB4 RDMA
  (`thunderbolt_ibverbs`, neuhaus/donnerkeule) in eight configurations
  ([#83](https://github.com/Shoestring-dev/StrixFold/issues/83)). TCP with the two-cable stripe stayed ahead on decode
  (code 63.8 against 57.3–58.1 tok/s); AMD's host-to-host setting brought RDMA's prompt reading level with TCP (1,420
  against 1,418 tok/s) but not its decode. RDMA over a network card is another matter: see
  [COMMUNITY-RESULTS.md](COMMUNITY-RESULTS.md).
- **A decode round sends 8 bytes a greedy row and at most 528 bytes a sampled row, not the head's logits.** By
  default (`HEAD_ARGMAX` empty or 1) each rank works from its own vocabulary half. A greedy row's half argmax is
  all-gathered as one (value, id) pair (8 bytes) and the ranks merge it with the same comparison `argmaxRows` makes
  over `[rank 0 half | rank 1 half]` (larger value, lower id on a tie, a NaN never larger, 0 when the row's first
  value is NaN). A sampled row with `top_k > 0` sends each half's top `top_k + 8` candidates (at most 64), a fixed
  528-byte row (a NaN flag, 64 (value, local id) pairs, padding); the host merges the two lists with the sampler's
  `before` order (larger value, lower global id) and feeds `sampleRow` exactly the candidates it would have taken from
  the full row. A round that mixes greedy and sampled streams sends the widest row's candidate count for every row;
  a greedy row uses its first candidate (the same token the 8-byte path gives). The head GEMM and every logit are
  unchanged: where the round used to all-gather R × 64,640 fp32 (258 KiB a rank at one row, 1.5 MiB at six, 4.1 MiB
  at sixteen), it now sends R × 8 bytes for greedy rows or R × 528 bytes for sampled rows.

  The full gather stays for: `temperature <= 0` rows with no sampled row in the round (the 8-byte argmax path),
  `top_k == 0` (the nucleus path, which `sampleRow` refuses), `top_k + 8 > 64` (the sampler's `TooManyCandidates`),
  grammar/constrained rows, probes (the layer harness), `LOGITS_SHA`/`ROUND_LOGITS_SHA`, and `TRACE_ROUNDS >= 2`.
  Today's sampler lets a NaN among a row's first `top_k + 8` values contaminate its candidate list; when rank 0's half
  holds such a NaN the round runs the full gather instead, so even that behavior is unchanged. `HEAD_ARGMAX=0` is the
  old full path. `HEAD_ARGMAX=check` runs both paths on every row and fails the round, with a log line naming the row
  and the differing token or candidate, if the halves' merge (greedy) or the candidate draw and set (sampled) differs
  from the full logits — the way to prove the paths exact on speed runs, since the SHA gates themselves force the full
  gather. It changes the handshake's plan text (`head_argmax=0|check`), so the two ranks must agree and sf-disk keeps
  the paths' caches apart. `tools/dsv41-hip/bench_sample.py` sends fixed-seed sampled requests (temperature 0.6,
  top_k 40) and can compare a server's replies byte for byte with a full-path or check-mode server while reporting
  tok/s.

## Greedy decode head exchange

`HEAD_ARGMAX=1` (HIP TP2) keeps the head GEMM but exchanges each rank's best `(f32 logit, u32 local id)`: eight
payload bytes per rank per row, excluding transport framing. The merge prefers the lower global token id on a tie
and agrees with the full-head argmax on signed zeros, infinities and NaNs (including a leading NaN returning token 0).
Mixed greedy/sampled rounds and rounds with a grammar use full logits. All-sampled rounds can use
[`SAMPLED_HEAD`](#sampled-decode-head-exchange) independently. `LOGITS_SHA=1`,
`ROUND_LOGITS_SHA=1` and `TRACE_ROUNDS=2` also force full logits in mode `1`; `TRACE_ROUNDS=1` does not.

`HEAD_ARGMAX=check` runs both gathers for eligible greedy windows, including with full-logit diagnostics. Both ranks
compare every merged id against their full-head result. Rank 0 waits for rank 1's verdict for that verify or redo
step, including the final round, before reading or publishing tokens. Rank 0 reads the verdict with a 30-second
deadline after its local verify succeeds or requests a redo. A mismatch, other negative verdict, malformed frame,
disconnect or timeout fails the round and the pair. The rank that detects a mismatch logs the row and both ids.
Check mode negotiates `head_ack=1`, so an older check rank is refused at the handshake. With `HEAD_ARGMAX` off
(unset, empty or `0`) and `SAMPLED_HEAD` unset or empty, the engine adds no head records, verify-frame bytes
or plan token. Both ranks must agree before the first frame. Changing only the mode on the same build and kit
leaves the sf-disk namespace and chain seed unchanged. A different deployment or kit manifest can still
invalidate the cache. Enabled greedy modes need the `glue.argmax_half` and `glue.head_merge` kit entries.

### Runtime parity on a common window

Use the same input bundle, kit, deterministic greedy request bytes, seed, token limit, cache preparation and routing
for every arm. Serialize requests when comparing logs, and hold graphs, draft width/schedule and shared-expert mode
fixed. Use `TRACE_ROUNDS=1` to capture input and drawn token ids. Use both one-row rounds (e.g. `FIX_K=0` with drafts
enabled) and multirow windows (e.g. a nonzero `FIX_K`); verify the actual widths in the logs. Keep a greedy constrained
case that masks the unconstrained winner separate from the compact-window test.

| Arm | Diagnostic settings | Required result |
| --- | --- | --- |
| OFF baseline | `LOGITS_SHA=1`, `ROUND_LOGITS_SHA=1`, `TRACE_ROUNDS=1` | Save prompt SHA, per-row decode SHA, window input/drawn ids, reply bytes, finish reason and usage. |
| `check` | Same as OFF | The same records on the common windows. Both ranks report `mode=check`, `pairs_bytes=8*rows` and a nonzero `full_bytes`; no mismatch. |
| `1` with logits diagnostics | Same as OFF | The same records, but both ranks report `mode=full`, `pairs_bytes=0`. This is fallback, not fast-path evidence. |
| `1` without logits diagnostics | `TRACE_ROUNDS=1` only; clear `LOGITS_SHA` and `ROUND_LOGITS_SHA` | The same drawn tokens, reply bytes, finish reason and usage. Both ranks report `mode=argmax`, `pairs_bytes=8*rows`, `full_bytes=0`, including on multirow windows. The constrained case stays `mode=full`. |

Compare full-logit hashes only for windows with identical positions and input ids; a changed or missing window is
not a match. The head records report per-rank gather payload after successful verify, for the first window of each
width/mode and every 100 successful verifies per mode (`calls_total`, `rows_total`, and byte totals). Check that
`pairs_bytes_total=8*rows_total` for `argmax` and `check`. Exercise graph hits with repeated widths and buckets, and
include a compact and a full window of the same width/bucket in one `1` start so the final-stretch graph keys cannot
alias. In a separate start, use differing mode overrides with an identical config on the two ranks and require a
`head_argmax` handshake refusal before any verify. Run the GPU glue test's `head_argmax` case for deterministic ties
and edge values; ordinary generated windows need not contain a tie.

## Sampled decode head exchange

Use the same `SAMPLED_HEAD` setting on both ranks. It controls the exchange independently of `HEAD_ARGMAX`
and leaves the request's sampling settings and sf-disk namespace unchanged.

- Empty or unset (default) leaves `TF_DS_SAMPLED_HEAD` out of `env -i`.
- `SAMPLED_HEAD=0` enables head counters with full logits for sampling (`mode=full`, `candidate_bytes=0`).
  On HIP TP2 with `aux.head_topk` it reserves the same candidate buffers as `1` for comparison.
- `SAMPLED_HEAD=1` enables counters and candidate exchange on HIP TP2. It requires the kit's `aux.head_topk`
  kernel and adds `sampled_head=1` to the handshake only. A peer without it is refused.

For candidate exchange, every window in the verify round must have positive temperature, `top_k` from 1 to 56
and no grammar. Any of `LOGITS_SHA=1`, `ROUND_LOGITS_SHA=1` or `TRACE_ROUNDS >= 2` forces full logits.
Each rank selects `max(top_k) + 8` candidates per row from its half of the vocabulary. Rank 0 merges by
descending logit, breaking ties by lower global token id, then samples from each request's own top k.

Compare the same seeded requests with `0` and `1` using `TRACE_ROUNDS=1`. Check drawn ids and reply bytes.
In `mode=candidates` each rank reports `candidate_bytes=528*rows` regardless of k (8-byte flag, 64 slots of
`f32` logit and `u32` local id, 8 bytes of padding), `pairs_bytes=0` and normally `full_bytes=0`. A NaN in
rank 0's first 64 logits flags a second gather for the whole round. The mode stays `candidates` and
`full_bytes` also counts the full payload (64,640 × 4 = 258,560 bytes per row per rank). Check
`candidate_bytes_total` and `full_bytes_total` by mode to spot fallbacks between log lines.

## TCP retransmits

The engine's small per-token messages need a short retransmit floor, so a lost packet doesn't stall a reply. With the
same short floor (the kernel's `TCP_RTO_MIN_US` socket option at 8000) on a socket carrying 42 MB prompt exchanges,
three of five 8K prompt reads stalled: the receiver ended 3–7 MB short and hit its deadline. The fix is a short floor for
the small messages (`COLL_RTO_MIN_US=8000`) and a 200 ms floor during bulk phases.

## When a pair exits with `Timeout`

Two deadlines end a pair with the same `Timeout`, so the error alone doesn't say which one fired:

- `COLL_PROGRESS_MS` (2 s): an exchange whose bytes stopped moving.
- `COLL_GPU_WAIT_S` (10 s): a GPU wait inside a collective, such as the device waiting for a free slot or for the
  peer's block.

The rank log says which. Every wait or exchange longer than `COLL_GPU_WARN_S` (2 s by default) logs one line as it
ends, with the rank, the site, the bytes and how it ended. With no such line before the exit, it was the progress
deadline.

One report ([#98](https://github.com/Shoestring-dev/StrixFold/issues/98)) traced a `Timeout` deep into a 125K-token
prompt to a badly seated cable: one cable ran about 5% behind the other, and both warnings named it. Reseating both
ends fixed it, and 20 trials of 199K-token prompts then passed. In the same test, MTU 9000 cost 4–6 times as many
missed frames as 1500 but didn't end a pair on its own. `first_light.sh` now warns at start-up when a USB4 interface's
MTU isn't 1500.

## Power

The boxes serve at the default balanced power setting. The CPU's performance setting is faster: DwarfStar went from
13.3 to 14.7 tok/s. It costs more power, so it is off by default here.

- **Cool a Bosgame M5 before you give it more power.** Its stock fan curve lets the GPU sit at 84–88 °C at 85 W. With
  the fans driven harder (the EC's duty override), the same load gave 4% more output at 64–70 °C. Its performance mode
  with the stock fans was 9% slower, at 95–100 °C; with the faster fans a GPU still held 95 °C for 30 s within 91 s.
  Details: [BOSGAME-M5.md](BOSGAME-M5.md#cooling).

## Several chats

With drafting on, identical prompts decode in lockstep, and leftover drafts break that. Turning drafting off from six
chats at once (`DRAFT_BYPASS_AT=6`) raised eight chats from 97.8 to 108 tok/s, with the output unchanged.

A long new prompt beside chats that are answering is read in slices (`FILL_SLICE_MS`, 1,000 by default), with a round
for the others between slices. Beside three answering chats, a 100K prompt left them waiting at most 2 s at a time,
against 71 s when read whole, and itself took 76 s instead of 72. A shorter slice gives the others more rounds, down to
one chunk a slice (where 500 and 1,000 already are); 2,000 reads a little faster and makes them wait up to 3 s. 0 reads
every prompt whole.

`FILL_ROUNDS` sets how many of those rounds run between two slices; 1, the default, is a round a slice. A round is tens
of milliseconds beside a slice's 1,000, so at 1 the others move a little during a read and at 8 they keep most of their
speed, at the cost of the read's first token coming later by about that many rounds a slice (the read itself ends up
slightly slower too, since the pair does more work beside it). The prompt still reads its next slice after at most that
many rounds, so a long read always ends.

A request that arrives while such a prompt is being read waits for the whole read, minutes for a very long one.
`FILL_CUT_IN=4096` lets a waiting request with at most that many tokens to read, without images, go first: between two
slices its prompt is read whole and it starts answering, then the long read goes on. The tokens to read are the prompt
past the longest state the prompt cache resumes for it, so an agent's next turn on a long kept history counts only its
new tail; a turn whose state went stale, or is lost when its pass is placed, waits for the long read instead. One
request cuts in per round between two slices (one per slice while `FILL_ROUNDS` is 1), so the long read never stops, and
it needs a free stream slot and room in the pool like any request. The others wait for the short prompt's read on top of
the slice, so keep the size small. With it set, a long prompt is read in slices even when nothing else is answering, so
that a request can cut in. It is off by default and needs `FILL_SLICE_MS` above 0.

## Prompt reading and the drive

Prompt reading also reads each token's Engram rows from the tables on the drive, two 4 KiB page reads a row unless the
page cache has them, so a drive whose random reads slow down, or a box with little page cache left, makes it swing.
`ENGRAM_ROW_CACHE_MIB=512` keeps rows in memory dense (264 bytes a row against a page), so a text read again (a second
question on a long document, a turn whose kept state went) skips the drive: on a pair with DRAM-less drives a 25K
re-read took 14.0 s with it against 23.6 s without, the same logits either way. It costs that much host memory on each
rank and does little for a text read for the first time. Empty or 0: off.

## Pictures

Five settings for requests with images, all off by default; each leaves the output unchanged.

**Don't set `IMAGE_ROWS_CACHE_MIB` and `IMAGE_ROWS_BUDGET_MIB` together for now.** With both on, a request whose pictures
are partly in the cache can reserve memory ahead of an earlier one, and then neither goes on until a client gives up
([#136](https://github.com/Shoestring-dev/StrixFold/issues/136)). Either one alone can't stall this way.

- `FILL_IMAGES=1` reads a prompt with pictures in `FILL_SLICE_MS` slices like a text prompt, so the chats that are
  answering keep getting rounds while it is read, and a short request (`FILL_CUT_IN`) may cut in on it. Off, such a
  prompt is read whole and the others wait for it. It needs `FILL_SLICE_MS` above 0.
- `TOWER_SLICE_MS=200` lets the vision tower run only between the answering chats' rounds, about that long each
  time, instead of beside them: a round then waits for at most one tower block, not a whole picture (3-4 s). A
  picture takes a little longer to encode while others answer; with nothing answering the tower runs free.
- `IMAGE_ROWS_CACHE_MIB=64` keeps the tower's output for recent pictures in rank 0's RAM (about 10.5 MiB a
  full-size picture), so a turn that repeats a picture does not run the tower for it again.
- `IMAGE_ROWS_BUDGET_MIB=1280` bounds the tower output that rank 0's encoder holds for requests: an encode that would
  pass it waits, holding no memory, until earlier requests' rows are freed (one request alone, or one a prompt pass
  waits for, always runs). It bounds host memory when several screenshot-heavy requests arrive at once.
  The warning in `serve.conf` applies to builds before the [encoder fix](https://github.com/Shoestring-dev/StrixFold/pull/146).
  On those builds, enable at most one of the cache and budget to avoid a stall. With the fix, a partially cached request
  waits its turn before reserving rows, so you can enable both.
- `IMAGE_MEMO=65536` makes the server remember each picture's preparation by its bytes, and prepare a picture's
  payload only when the tower encodes it, which saves time and host memory on long screenshot histories.
