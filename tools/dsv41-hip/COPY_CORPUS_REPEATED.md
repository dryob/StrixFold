# Copy-corpus / adaptive depth A/B

Build the engine using the repository's normal build procedure. Start one isolated boot per arm and run the collector against rank 0's loopback port. Keep the normal model, kit, and serving settings; only change the setting under test. This collector does not start, stop, inspect, or police other processes.

| Arm label | Rank 0 `COPY_CORPUS` | Rank 0 `COPY_ADAPTIVE_DEPTH` |
| --- | --- | --- |
| `off` (baseline) | `0` | `0` |
| `corpus` | `1048576` | `0` |
| `adaptive` (optional third arm, adaptive-capable engine) | `1048576` | `1` |

Choose the same suite and block for each arm in a comparison. `code` is the repeated file/edit loop, `agent` and `chat` replay each arm's actual answers, and `prose` is the unrelated control. Omitting `--suite` uses the original standalone workload, including long prefill. One collect sends the warm-up and then the workload in order without restarting. Use `TF_BENCH_API_KEY` only if the isolated listener requires bearer auth.

```bash
# With each arm running, set ARM=off, corpus, or adaptive and run once:
python3 -B tools/dsv41-hip/bench_copy_corpus.py collect \
  --suite code --block 1 --arm "$ARM" --model "$MODEL" --port "$PORT" > "code-1-$ARM.json"
# Repeat with the desired blocks/suites; then compare once (list the files you collected):
python3 -B tools/dsv41-hip/bench_copy_corpus.py compare --baseline off code-1-*.json > comparison.json
```

Use `--baseline corpus` instead when measuring adaptive against corpus-only. The comparison records TTFT (first text or reasoning delta), native decode tok/s, output hash equality and per-suite median decode ratios (turns 2–6 for repeated suites, median within each block then across blocks). A mismatch, noisy block, missing metric, or stream anomaly is recorded, not a veto. No tokenizer preflight, completion marker, prior-arm file, receipt, tree verification, or TCP attribution is needed.

Focused local smoke: `python3 -B tools/dsv41-hip/test_bench_copy_corpus.py -v`.
