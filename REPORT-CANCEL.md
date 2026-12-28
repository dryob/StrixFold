# W552 · DS41 HTTP disconnect cancellation

Based on `dd02c4f7`. This changes the native HTTP server and the shared lane host on rank 0. No TP2 protocol,
kernel, sampler, draft, prompt algorithm, launcher or configuration change is required. Nothing was deployed.

## What the base build did

Both OpenAI chat modes already checked the socket. In `zig/src/server/openai.zig`, `Run.whole` and
`Run.stream` pass the same `Gone` probe to `chat.zig`. Generation checks it before submission, between
token chunks and on mailbox wakeups, including a 50 ms timed wait when the engine is quiet. JSON writes
only at the end. SSE also detects failed delta and keepalive writes. The base probe used a zero-time
poll followed by a one-byte nonblocking peek. **A plain TCP close or reset already stopped both modes
in the direct loopback tests.**

There was a reproducible blind spot. Send more bytes after admission, then close. Linux reports the
hangup or reset, but the old probe ignored the event flags and kept peeking at the same unread byte.
A non-streaming generation could run to completion. In a CPU-only replay with 35 chunks at 40 ms each,
closing after 150 ms with a second request pending produced `done ... tokens=35 ... finish=stop` on
the base build for both FIN and RST. Both cases cancelled at 4 tokens with the patch. A socket kept open
without reading ran all 35 chunks on both builds with the same token hash. The precise cancellation
token count depends on timing.

**What 13 means.** Previously, `Generation.cancel` incremented `tensorfold:client_disconnections_total`
only after the engine reported `.cancelled` and only if the HTTP generation had no local stop or length
reason. It was a cumulative count of that path. Pre-submit departures, races with normal completion and
a failed final JSON write escaped the counter. Error cleanup and server shutdown could also enter that
path. Look for `ended <id> reason=client-left` in old logs. There was no `cancel` or `abort` log label.
The `done` line records generation finishing before final response delivery.

The reported 180 s retries alone cannot identify which connections closed or attribute the 13 counts
to individual requests. The supplied evidence does not establish unread data on production sockets.
A caller can abandon a result while its HTTP library or a proxy keeps the server-facing connection
open. Rank 0 cannot detect that from TCP. Compare the direct test below with the same test through
the actual client path. If only the direct test cancels, check when the intermediary closes its upstream
connection. No timeout, duplicate-prompt heuristic or extra HTTP bytes were added.

## Changes and lane lifetime

- `http_conn.zig` uses Linux `POLLRDHUP` and the error/hangup flags. A connected socket costs one
  zero-time poll per probe. Pipelined input stays unread. Other platforms retain the non-consuming
  EOF probe. SSE waits also wake on a peer close under backpressure, with nonblocking sends after poll.
  As with the previous EOF probe, a TCP write-half shutdown is treated as departure. Clients that need
  the result should leave both directions open.
- `chat.zig`, `errors.zig`, `openai.zig` and `log.zig` separate HTTP disconnect reporting from engine
  cleanup. A submitted request keeps its mailbox alive through the final callback. The HTTP handler
  logs `cancel id=<reply-id> reason=client_disconnect tokens=N` and increments the counter once.
  N includes tokens delivered to the mailbox by an in-flight round, or zero before submission. A failed
  final write can be detected after a generation's `done` line. Local server shutdown is excluded.
- `core/lane_host.zig` checks for pending cancellations before further admissions and before the
  next decode step, including cancellations that arrived while admitting a prompt. It also handles
  cancellations between a decode step and resuming a paused fill. A running GPU operation finishes
  normally. The existing `takeCancels` removes queued or admitted jobs, calls `Engine.discard` for a
  live stream and delivers a terminal event. Discard removes the stream from the round and releases
  backend state. The DS41 `Lanes.releaseFn` removes its live KV extent and clears the slot's used bit.
  The pool is reusable. Its device allocation and separately cached prompt states may remain.
- **Rank 1 needs no new message.** In `families/dsv41/lanes.zig`, `startVerify` supplies the participating
  slots, extents and token windows for each step. The follower runs only those windows. The cancelled
  slot disappears from later work and its next fill replaces the old sequence. A cancelled paused
  prompt already has `dropFill` and `fill_end`. Cancellation never interrupts a collective.
- `docs/api.md` describes the log and counter. New tests exercise real TCP connections, failed SSE
  output after an engine finish, and a two-lane fake backend with a third request waiting.

## Host verification

Zig 0.17.0 on Linux. All the following passed.

| Check | Result |
| --- | --- |
| `zig build test-server --summary all` | 181 passed |
| `bash zig/tests/server/zig_test.sh` | Server and engine API suites, 181 and 106 passed |
| `bash zig/tests/server/build.sh` then `python3 zig/tests/server/shutdown_test.py -v` | 10 passed, including FIN, RST, unread bytes, connected HTTP pipelining, SSE and shutdown |
| Host CI follower fixture and `follower_stop_test.py` | Normal completion, signal and stalled-close checks passed |
| Host CI Zig lanes, DS41 CPU and R9700 tests | 84, 35 and 8 passed |
| W557 device-free `hip.sh` with the supplied headers | 429 passed, 20 skipped, 0 failed. Skips include optional objects and RDMA hardware |
| Five-second curl probes below on the scripted server | Each went 0 → 1 → 0 running, one cancel at 125 tokens, counter 0 → 1 → 2. The short follow-up returned HTTP 200 |
| Eight concurrent requests on the scripted server | Closing four clients gave four cancels. Running went 8 → 4 → 8 with four replacements, then back to zero. All four survivors matched the solo token hash |

No GPU, live pair, production network path or ROCm container run. The device-free HIP checks use
the SDK headers. No family or HIP kernel source changed. `git diff --check` passed. Zig's formatter
also flags seven pre-existing one-line test imports in `lane_host.zig` on `origin/next`. Those unrelated
lines were left alone.

## Rank build

Built both rank binaries from a Git archive with W557's `build-pair.sh`, redirecting its staging and
output directories to `zig-out/w557`. The temporary build step installs only the two executables.
The script used the W557 SDK headers, Zig 0.17.0, `-j8`, `-Dtarget=x86_64-linux-gnu.2.35`,
`-Dcpu=znver5` and `-Dhip-arch=gfx1151`. The binaries, `SOURCE_SHA` and `SHA256SUMS` are local
in `zig-out/w557/bin/`. Both passed `sha256sum -c SHA256SUMS`.

| Executable | SHA-256 |
| --- | --- |
| `tensorfold-native` | `1dc9855a1b0ae41c6521283d983cf35bf99392af59220e03841b7cbdd3441176` |
| `tf-dsv41-lanes` | `8f07c8c9e236609367dd7811615b350067eabfff29ede8f5c40f0bbee59e362c` |

The unstripped rank 1 file differs from the W557 artifact. Copies compared byte-for-byte equal after
`objcopy --strip-all` removed debug and symbol metadata. The rank 0 files still differ after stripping.
The installed outputs retain their debug information.

## Hardware check

Use a quiet pair running the patched build. In Bash, set `BASE_URL` to rank 0's direct HTTP origin
including port, without a trailing slash or `/v1`, and `RANK0_LOG` to its readable stdout log. Set
`TENSORFOLD_API_KEY` if authentication is enabled. The commands assume the model name `dsv41` and
room for 4,096 output tokens. They sample before, during and one second after killing each curl.

```bash
set -euo pipefail
: "${BASE_URL:?Set BASE_URL to the rank 0 HTTP origin}" "${RANK0_LOG:?Set RANK0_LOG to its stdout log}"
auth=()
if [[ -n ${TENSORFOLD_API_KEY:-} ]]; then
    auth=(-H "Authorization: Bearer $TENSORFOLD_API_KEY")
fi
stats() {
    curl --noproxy '*' -fsS "${auth[@]}" "$BASE_URL/metrics" |
        grep -E '^tensorfold:(requests_running |requests_waiting |generation_tokens_running |client_disconnections_total |kv_cache_usage_ratio\{)'
}
probe() {
    local stream=$1 first pid watcher
    stats
    first=$(( $(wc -c < "$RANK0_LOG") + 1 ))
    curl --noproxy '*' -fsSN "${auth[@]}" -H 'Content-Type: application/json' \
        "$BASE_URL/v1/chat/completions" -o /dev/null \
        -d '{"model":"dsv41","messages":[{"role":"user","content":"Write a long history of astronomy."}],"temperature":0,"max_tokens":4096,"ignore_eos":true,"stream":'"$stream"'}' &
    pid=$!
    (sleep 2; stats) &
    watcher=$!
    sleep 5
    kill -TERM "$pid"
    wait "$pid" || true
    wait "$watcher"
    sleep 1
    stats
    tail -c "+$first" "$RANK0_LOG" | grep -E 'cancel id=chatcmpl-[0-9a-f]+ reason=client_disconnect tokens=[0-9]+'
}
probe false
probe true
curl --noproxy '*' -fsS "${auth[@]}" -H 'Content-Type: application/json' \
    "$BASE_URL/v1/chat/completions" \
    -d '{"model":"dsv41","messages":[{"role":"user","content":"Say hello."}],"max_tokens":8}'
```

For each probe expect exactly one new cancel line, one more disconnect, running 0 → 1 → 0 and
waiting at zero. On an idle pair the live token and KV gauges should return to idle. Allow a current
round or prefill chunk to finish if necessary. The final short request should complete on the same
pair. Check for rank errors or a restart if it fails. For a busy pair, a waiting request may occupy
the freed lane immediately, so also watch the waiting gauge and the reply IDs.
