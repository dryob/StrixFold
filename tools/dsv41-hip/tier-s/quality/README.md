# DSv4.1 paired long-context quality probe

This tool generates fictional correction, retrieval and summary requests at approximately 20k, 75k and 160k tokens (three per length). It collects generated token IDs, visible answers and two kinds of native logit observations. It does not start or change services and is not a promotion gate.

Use a compatible local `tokenizer.json` and the repository chat template. Only the generator requires `jinja2` and `tokenizers`; collection and scoring use the Python standard library. Use a dedicated test instance and an owner-only directory per arm. Set `TF_DS_WINDOW_LOGITS` for both ranks; rank 0 writes the native window files. Serve one request at a time without other traffic while capturing. Enable normal streaming usage and token-ID metadata. Keep the optional `TF_BENCH_API_KEY` in the environment, not in a command or report.

```sh
Q=tools/dsv41-hip/tier-s/quality
python3 -B "$Q/make_cases.py" --tokenizer "$TOKENIZER" --out cases
python3 -B "$Q/collect_quality.py" collect --arm A --port "$BASE_PORT" \
  --requests cases/requests.jsonl --logits "$BASE_LOGITS" --output A/collection.jsonl
python3 -B "$Q/collect_quality.py" collect --arm B --port "$CANDIDATE_PORT" \
  --requests cases/requests.jsonl --logits "$CANDIDATE_LOGITS" --output B/collection.jsonl \
  --baseline A/collection.jsonl
python3 -B "$Q/quality.py" --baseline A --candidate B --key cases/key.json
```

Create `A`, `B` and the two private logit directories before collecting. Do not reuse an arm’s prefix or logit files across arms. The cold last prompt row predicts the first answer token. The separate teacher-forced request extends the same rendered prompt with the baseline’s first 15 generated IDs at most; compare up to 16 positions on that shared history. Those probe requests can reuse a prefix, so they are not cold timing samples. Comparison yields the first difference in generated IDs, paired literal/regex scores, top-1 agreement, top-5 overlap, top-two logit margins, and baseline-token logprob deltas. Missing rows remain unobserved, and an equal correct count does not establish equivalence. Inspect outputs locally for unsupported additions and valid paraphrases.

Rollback: stop running the collector, unset `TF_DS_WINDOW_LOGITS` on both ranks before ordinary serving, and retire only your test directories when no longer needed. No fixtures, key files, model dumps, responses, or service configuration are installed or bundled. Keep collection data and detailed reports local; share reviewed aggregates only.
