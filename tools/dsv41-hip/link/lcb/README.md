# DSV41 LiveCodeBench paired run

Compare depth 1 (no adapter) with real R5-A@300 depth 2 on the same 20
LiveCodeBench code-generation-lite problems. This is a local Python benchmark
with a shared 3,000-token ceiling, not an official LiveCodeBench score.

## Prepare on Hermes, before the window

From this directory, run with Python 3.10+ and a local Linux Docker daemon:

```sh
umask 077
DATA=/mnt/tamadeshare-mesugaki/llm-models/hub/lcb-code-generation-lite/test6.jsonl
stat -c '%s' "$DATA"  # expect 134303240
printf '%s  %s\n' bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5 "$DATA" | sha256sum -c -
RUN=$(mktemp -d "$HOME/strix-lcb.XXXXXX")
printf '%s\n' 3697 3714 3750 3751 3764 3770 3783 abc388_c abc388_e abc389_f abc394_f abc396_g abc397_c abc397_g abc398_c abc400_c arc193_a arc194_e arc195_c arc196_c > "$RUN/lcb20.txt"
python3 -I lcb_prep.py "$DATA" "$RUN/lcb20.txt" --out-dir "$RUN"
sha256sum "$RUN/prompts.jsonl"
docker image inspect --format '{{.Id}}' python:3.12-slim
```

Stop if either data check disagrees. Pull `python:3.12-slim` before grading only
if it is absent. Record the image ID. Transfer only `lcb_gen.py` and
`prompts.jsonl` to a fresh private working directory on S1. Verify the prompt
checksum there. `items.jsonl` contains private tests and stays on Hermes.

## Generate in the approved maintenance window

Follow the paired service start/restore procedure in [LOOP-EVAL.md](../LOOP-EVAL.md),
without enabling any logit dumps. Use the same executable, weights, context
(verify it fits each prompt plus 3,000 tokens), and common settings in both
arms: `WORLD=2`, `MODALITIES=text`, `PREFILL_BOUNDED_REPLAY=0`,
`PREFILL_SPLIT=0`, `DRAFTS=0`, `GRAPHS=0`, `PROMPT_CACHE_GIB=0`,
`PROMPT_DISK_GIB=0`, `THINKING=0`, `WINDOW_LOGITS=`, `ROUND_LOGITS_SHA=`,
`LOOP_CD_OMEGA=0`, `LOOP_CD_REF=prev`.
Use byte-identical trial configs on both ranks within each arm. Exclude other
chat traffic and check `/health` before collecting. From the S1 working directory:

1. Control: `LOOP_DEPTH=1`, `LOOP_DIR=`, `LOOP_ZERO=0`.
   Run `python3 -I lcb_gen.py prompts.jsonl control.results.jsonl`.
2. Loop: `LOOP_DEPTH=2`, `LOOP_DIR=/llm/strixfold/loop-adapter-r5a-000300`,
   `LOOP_ZERO=0`; use the verified bundle on both nodes. Run
   `python3 -I lcb_gen.py prompts.jsonl loop.results.jsonl`.

Default endpoint: `http://10.40.0.2:18080/v1/chat/completions`; use `--url`
if rank 0 binds elsewhere. At 7 tok/s, 20 × 3,000 loop tokens alone take
about 2 h 23 min; allow for prefill, retries, control and restoration, or
resume across windows. An interrupted or nonzero run can be resumed with
exactly the same arm, prompts, URL, parameters and journal path. Failed
requests remain in the journal as `error` records, not wrong answers. Do not
mix journals from different configurations. After both arms complete,
restore the original service and check `/health`. Copy both `*.results.jsonl`
files back to `$RUN` on Hermes.

## Grade and compare on Hermes

```sh
python3 -I lcb_grade.py "$RUN/items.jsonl" \
  --arm "$RUN/control.results.jsonl" "$RUN/control.graded.jsonl" \
  --arm "$RUN/loop.results.jsonl" "$RUN/loop.graded.jsonl"
python3 -I lcb_stats.py "$RUN/control.graded.jsonl" "$RUN/loop.graded.jsonl" \
  > "$RUN/paired.json" 2> "$RUN/paired.txt"
```

The grader refuses incomplete arms before running Docker. It uses a fresh,
networkless, read-only unprivileged container for each answer with code, no
bind mounts, and a 3 s per-case / 12 s per-question wall budget. Private test
pickles are decoded only in the container and only as data. Candidate output
is compared there; scripts never run generated code on the host. A daemon
or data error stops grading rather than counting as a miss. Keep Docker and
its host kernel patched; use a dedicated VM for intentionally hostile inputs.

The report includes pass counts, Wilson 95% intervals, cap hits, mean
completion tokens with their coverage, and the exact paired McNemar test.
A completed but truncated answer is still graded. Use new output paths for a
regrade. Prompt and scoring conventions follow [the upstream reference](https://raw.githubusercontent.com/jasontitus/dsv41-loop-eval/main/bench_data/lcb_eval.py).
