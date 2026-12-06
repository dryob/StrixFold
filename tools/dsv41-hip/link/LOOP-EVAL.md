# DSV41 loop teacher-forced evaluation

1. **Prepare the window.** On both hosts use the same build and a byte-identical
   trial `serve.conf` for each arm. In all arms set `WORLD=2`, `MODALITIES=text`,
   `PREFILL_BOUNDED_REPLAY=0`, `PREFILL_SPLIT=0`, `DRAFTS=0`, `GRAPHS=0`,
   `PROMPT_CACHE_GIB=0`, `PROMPT_DISK_GIB=0` and `THINKING=0`. Run depth 1 without
   an adapter, then depths 2 and 3 with the same real `LOOP_DIR` bundle and
   `LOOP_ZERO=0`. Keep other settings fixed.
2. **Start each arm.** Set `WINDOW_LOGITS` in `serve.conf` to a fresh empty
   directory (`/data/loop-eval/d1`, `d2`, or `d3`, for example). Use the same
   literal absolute path on both hosts, with no `$HOME` or rank substitution.
   `serve_lib.sh` exports it to both ranks and the config hash participates in
   the peer handshake. Both ranks compute the gathered head; only rank 0
   writes. Start via `serve-rank1.sh start` and `serve-rank0.sh start` under
   the usual maintenance-window procedure. Use `/health`, not the `ready`
   chat probe, and keep all other chat traffic out of the trial.
3. **Collect** on rank 0 (or where its dump filesystem is mounted):

   ```sh
   python3 -I loop_tf.py --text-dir /data/corpus --dump-dir /data/loop-eval/d1 > d1.jsonl
   ```

   Run from `tools/dsv41-hip/link`. Use the same UTF-8 corpus for every arm:
   `prose.txt` (English, ≥30,000 chars), `code.txt` (≥18,000), `zh.txt` (Chinese,
   ≥8,000). Defaults take six nonoverlapping 8–10K-character slices. Dense
   defaults are shortened as needed by `/v1/tokenize` (at most 3,100 prompt
   tokens); repeat `--slice FILE START CHARS` to replace the defaults. `--url`
   overrides `http://10.40.0.2:18080/v1/chat/completions` (use loopback if the
   server binds there). The client checks free space before generating and sends
   one `max_tokens=1` chat request per prompt. Compare the JSONL prompt hashes
   and token counts across arms. Logits take `rows × 129,280 × 4` bytes plus
   small headers and token IDs: ~1.4 GB at 2,700 rows, ≤9.62 GB per default arm.
   Budget disk for all retained arms, not just the next one.
4. **Grade** with NumPy, comparing each adapter depth against the same control:

   ```sh
   python3 -I llink_tfgrade.py /data/loop-eval/d1 /data/loop-eval/d2 --metrics-only > d1-vs-d2.json
   python3 -I llink_tfgrade.py /data/loop-eval/d1 /data/loop-eval/d3 --metrics-only > d1-vs-d3.json
   ```

   One JSON report gives pooled and per-prompt NLL, paired ΔNLL (`on − off`) and
   its normal 95% CI, KL(off‖on) and top-1 agreement, with no pass rule. `--first`
   sets the early/late boundary (512 scored positions per prompt by default).
   Chunk boundaries are scored using the next chunk's first token; only the
   last row of each prompt lacks a teacher-forced target. For an offline check,
   run `python3 -I test_loop_tfgrade.py`.
5. **Clean up.** Keep the JSON/JSONL reports, delete the trial dumps, restore
   the original serve config (`WINDOW_LOGITS=` when off), and check `/health`.

## Single-pass LoRA control

Keep depth 1 and point `LOOP_DIR` at the adapter on each rank. For a regular
bundle (such as R5-A@300), set `LOOP_CONTROL=1`; a manifest with `control:true`
opts in on its own. Use `LOOP_CD_OMEGA=0` and `LOOP_ZERO=0`. The same 40 layers
run once: LoRA is active on L24–35 and the declared coda layers only. The entry
file must pass bundle validation but is not uploaded or executed. There is no
LoopCD or separate pass ring. Use the loop-capable HIP TP2 kit with `GRAPHS=0`,
`PREFILL_SPLIT=0`, `PREFILL_BOUNDED_REPLAY=0` and `PROMPT_DISK_GIB=0`.
Eager DSpark is supported;
keep drafts off for the teacher-forced comparison above. Use a fresh dump
directory and compare against the same adapter-free depth-1 arm.
