# Copy-corpus / adaptive depth A/B

The collector's `--arm` is a result label. It does not set or check any engine flags or manage the server. PR #17 alone supplies neither feature nor the `serve.conf` wiring below.

## Build and configure the HIP pair

- For `off` vs. `corpus`, use the [#1 engine and launcher](https://github.com/dryob/StrixFold/tree/b76e65973bdc8b2772ef2388f86508a0b2118ef3) (`public/copy-corpus`).
- To include `adaptive`, use the [#2 engine and launcher](https://github.com/dryob/StrixFold/tree/c16600ccb3dc8824134da6042762bbc9ad9edf26) (`public/copy-adaptive`, which includes #1) **for all arms**, including `off`. Keep the binary, model, kit, and other serving settings fixed across arms.

Follow [Build and run](BUILD_AND_RUN.md) from the chosen feature checkout. Deploy both ranks from that same commit into an isolated deployment root (`deploy_rank0.sh --dest`); set `DEPLOY_DIR` in the test config to the resulting `<commit12>` directory, not `current`. Use a separate `RUN_ROOT` for the test pair. Keep the #17 collector in its own checkout on rank 0.

Set these keys in the feature checkout's `serve.conf` (or a copy selected with `TF_SERVE_CONF`). Use the same config on both boxes; the launcher forwards the copy settings only to rank 0.

| Arm label | `COPY_CORPUS` | `COPY_ADAPTIVE_DEPTH` |
| --- | --- | --- |
| `off` (baseline) | `0` | `0` |
| `corpus` | `1048576` | `0` |
| `adaptive` (#2 only) | `1048576` | `1` |

`serve_lib.sh` forwards `COPY_CORPUS` as `TENSORFOLD_COPY_CORPUS`. The [HIP engine](https://github.com/dryob/StrixFold/blob/b76e65973bdc8b2772ef2388f86508a0b2118ef3/zig/src/native/hip.zig#L210-L216) reads it as the number of generated tokens to retain across requests (unset or `0` disables it). In #2, `COPY_ADAPTIVE_DEPTH=1` forwards `TF_DS_COPY_ADAPTIVE_DEPTH=1`, which the [DeepSeek-V4.1 native backend](https://github.com/dryob/StrixFold/blob/c16600ccb3dc8824134da6042762bbc9ad9edf26/zig/src/families/dsv41/native.zig#L232-L234) reads on HIP. For `0` the launcher leaves it unset. Omit the adaptive key on #1.

The launchers use `env -i`, so set the keys in the config, not in the calling shell. On #17, Tier S `rank.sh` can forward the `copy-corpus` file, but the engine does not read the flag and the wrapper has no adaptive-depth file. For this recipe use the matching feature checkout's `first_light.sh` and `serve_lib.sh`.

For the repeated suites, use these settings in addition to your normal pair and bundle settings:

```bash
DRAFTS=1
COPY_NO_HEAD=0
BENCH=0
PROMPT_DISK_GIB=0
CONTEXT=32768
SERVE_HOST=127.0.0.1
SERVE_PORT=18080
SERVE_NAME=dsv41
```

`BENCH=0` skips `first_light.sh`'s extra benchmark; its normal readiness probe still runs. `PROMPT_DISK_GIB=0` prevents cache carryover between boots. For the standalone workload (omit `--suite`), use `CONTEXT=98304` and a bundle prepared with 131072 RoPE rows for the 75K prefill case; see [Longer context](../../docs/GETTING-STARTED.md#longer-context).

## Collect and compare

For each suite and block, start a fresh isolated pair for each arm. On rank 1, from the feature deployment's `tools/dsv41-hip`, run `TF_SERVE_CONF="$HOME/tfp/run/conf/copy-off.conf" ./first_light.sh up` (substitute the arm's config). Run the collector once on rank 0, then run `./first_light.sh down` on rank 1 with the same `TF_SERVE_CONF` before the next arm. `code` repeats file edits, `agent` and `chat` replay each arm's actual answers, and `prose` is the unrelated control. Each collection sends its warm-up and workload in order. Use `TF_BENCH_API_KEY` only if the isolated listener requires bearer auth.

```bash
# From the collector checkout on rank 0; set ARM to match the running pair.
ARM=off  # use corpus or adaptive on those boots
python3 -B tools/dsv41-hip/bench_copy_corpus.py collect \
  --suite code --block 1 --arm "$ARM" --model dsv41 --port 18080 > "code-1-$ARM.json"
# After both runs:
python3 -B tools/dsv41-hip/bench_copy_corpus.py compare --baseline off \
  code-1-off.json code-1-corpus.json > comparison.json
```

When measuring adaptive against corpus-only, use `--baseline corpus code-1-corpus.json code-1-adaptive.json`. The comparison records TTFT (first text or reasoning delta), native decode tok/s, output hash equality and per-suite median decode ratios (turns 2–6 for repeated suites, median within each block then across blocks). A mismatch, noisy block, missing metric, or stream anomaly is recorded, not a veto. No tokenizer preflight, completion marker, prior-arm file, receipt, tree verification, or TCP attribution is needed.

Focused local smoke: `python3 -B tools/dsv41-hip/test_bench_copy_corpus.py -v`.
