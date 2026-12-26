# DSv4.1 paired long-context quality probe

This tool generates fictional correction, retrieval and summary requests at approximately 20k, 75k and 160k tokens (three per length). It collects generated token IDs, visible answers and two kinds of native logit observations. It does not start or change services or decide whether to deploy.

Use a compatible local `tokenizer.json` and the repository chat template. Only the generator requires `jinja2` and `tokenizers`. Collection and scoring use the Python standard library and the repository's `bench_stream.py`.

## Capture

Use a dedicated test instance on loopback. Give each arm a fresh prefix cache and a private logit directory. Both ranks must run with `TF_DS_WINDOW_LOGITS` enabled (`WINDOW_LOGITS` in the launcher configuration). Rank 0 writes the files. Serve one request at a time without other traffic so the collector can attribute new files to each request.

For a server with authentication, export `API_KEY_FILE` in the collector's environment with the path to a locally readable key file. The collector uses `bench_stream.key_headers()` for chat, tokenization and completion requests. It sends the first key (`KEY` or `LABEL:KEY`, skipping blank lines and `#` comments) and omits the authorization header when the variable is unset or empty. Keep keys out of commands and reports. The generated `cases/key.json` contains only grading rules and case metadata.

Run from the repository root with fresh output paths. Set `TOKENIZER`, both ports and the corresponding rank-0 logit directory paths for the test instances.

```sh
Q=tools/dsv41-hip/tier-s/quality
umask 077
mkdir A B
python3 -B "$Q/make_cases.py" --tokenizer "$TOKENIZER" --out cases
python3 -B "$Q/collect_quality.py" collect --arm A --port "$BASE_PORT" \
  --requests cases/requests.jsonl --logits "$BASE_LOGITS" --output A/collection.jsonl
python3 -B "$Q/collect_quality.py" collect --arm B --port "$CANDIDATE_PORT" \
  --requests cases/requests.jsonl --logits "$CANDIDATE_LOGITS" --output B/collection.jsonl \
  --baseline A/collection.jsonl
python3 -B "$Q/quality.py" --baseline A --candidate B --key cases/key.json
```

## Reading the results

`Model.dumpWindow` writes `<k>-<start>-<n>.bin` with a little-endian header (`u32 n`, `u32 vocab`, `u64 start`), `i32 ids[n+1]` and row-major `f32 logits[n][vocab]`. Row `j` predicts `ids[j+1]`. A value of `-1` marks the end of the prompt. The collector reads the requested rows across window boundaries.

The cold last prompt row predicts the first answer token. The separate teacher-forced request extends the same rendered prompt with up to 15 of the baseline’s generated IDs. This compares up to 16 positions on a shared history. Probe requests can reuse a prefix, so exclude them from cold timings.

Comparison yields the first difference in generated IDs, paired literal/regex scores, top-1 agreement, top-5 overlap, top-two logit margins and baseline-token logprob deltas. Missing rows remain unobserved. Equal correct counts alone do not establish equivalence. Inspect outputs locally for unsupported additions and valid paraphrases.

After testing, stop the collector and disable window dumps on both ranks before ordinary serving. Retire only your test directories when no longer needed. Keep collection data and detailed reports local and share reviewed aggregates only.

## Offline tests

The tests use synthetic dumps and mock HTTP responses. They require no model, tokenizer, server or GPU.

```sh
python3 -m unittest discover -s tools/dsv41-hip/tier-s/quality -p "test_*.py" -v
```
