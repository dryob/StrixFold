# DeepSeek-V4.1-Flash-1214

DeepSeek-V4.1-Flash-1214 is DeepSeek's December release of the model StrixFold serves. It has the same architecture,
config and tokenizer as 1017; the weights are new. StrixFold serves it with no engine change, from
[nixlab's EXL3 2.9 bpw pack](https://huggingface.co/nixlab/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw), whose layout and bit
allocation follow the 1017 pack's. What you need is a different checkpoint lock for the input tools, a new input
bundle and a new vision sidecar.

## What differs from 1017

I compared the safetensors headers of all four checkpoints (both DeepSeek releases, both EXL3 packs) and hashed the
tensors that matter here one by one.

| Part | 1214 against 1017 |
| --- | --- |
| Config, tokenizer, `inference/model.py` | the same files |
| Trunk weights | all new; in the EXL3 packs every tensor has the same name, shape and bits (experts 3 bpw, 2 in layers 18-22; attention 5, layer 0's `wkv`/`wq_a` 6; indexer `wk` 8; head 6) |
| Drafter (`mtp.0`-`mtp.2`) | new weights; its 46 dense projections are 4 bpw in nixlab's pack (6 in LibertAI's 1017 pack); experts 4 bpw in both |
| Vision tower and aligner | retrained: all 266 tensors differ. nixlab's copies are DeepSeek's, byte for byte |
| Image routing biases (`ffn.gate.bias_vl`) | unchanged: `gate_bias_vl.safetensors` comes out the same file (`4745da4b...`) |
| Routing biases (`ffn.gate.bias`) | unchanged; nixlab keeps the trunk's in F32 as DeepSeek ships them (LibertAI's are F16; the engine reads both) |
| Engram shards 47/48 | new tables, the same names, shapes and offsets |
| Extra tensors | nixlab's pack has four `layers.{2,8,14,20}.attn.compressor.ape` (exllamav3 1.7.4). All four are zero and DeepSeek's reference has no such weight, so nothing reads them |

The tensor count is 192,499 (1017: 192,495, the four `ape`), with 47,900 EXL3 tensors. Every K2 has its kernels
already: the kit has K2 8 kernels both for dense projections and for the routed experts, so the drafter's 4 bpw
projections need nothing new.

## Setting it up

The steps are [GETTING-STARTED.md](GETTING-STARTED.md)'s, with 1214's files, its lock and its vision assets. The
commands below make the 1M-token inputs (`R=1048576`, as in GETTING-STARTED's
[Longer context](GETTING-STARTED.md#longer-context)); leave `R` out of `prepare_inputs.sh`, and the last argument out
of `verify_inputs.sh`, for the default 65,536 rows. On node1, from your checkout:

1. Download, and copy to node0 (it checks its own copy of the inputs against them):

   ```bash
   ~/venvs/tfp-inputs/bin/hf download nixlab/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw \
       --revision 307f7d7c14d2973adad44f476dbf84d3acca9b91 --local-dir ~/models/tf-port/nixlab-1214-2.9bpw-307f7d7c
   ~/venvs/tfp-inputs/bin/hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
       model-00047-of-00048.safetensors model-00048-of-00048.safetensors \
       --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 --local-dir ~/models/tf-port/ds1214-1589ebaa
   rsync -a ~/models/tf-port/nixlab-1214-2.9bpw-307f7d7c ~/models/tf-port/ds1214-1589ebaa node0:models/tf-port/
   ```

   That is 211 GB and 203 GB. The 1017 Engram shards do not work with 1214's weights: use 1214's.

2. Prepare the inputs with the 1214 lock and check node1's copy. `TFP_INPUT_LOCK` names the lock; it must lie inside
   the input tools' directory. Without it the tools check against the 1017 pack, as before.

   ```bash
   export TFP_INPUT_LOCK=$PWD/tools/dsv41-hip/locks/nixlab-1214-307f7d7c.json
   R=1048576
   B=~/models/tf-port/inputs-tp2-nixlab1214-307f7d7c
   tools/dsv41-hip/prepare_inputs.sh ~/models/tf-port/nixlab-1214-2.9bpw-307f7d7c ~/models/tf-port/ds1214-1589ebaa $B $R
   H=$(sha256sum $B/inputs_manifest.json | cut -d' ' -f1); echo $H
   rsync -a --exclude rank1/ $B node0:models/tf-port/
   tools/dsv41-hip/verify_inputs.sh $B 1 ~/models/tf-port/nixlab-1214-2.9bpw-307f7d7c ~/models/tf-port/ds1214-1589ebaa \
       $H $((R - 49))
   ```

   Each required file is authenticated against the lock's manifests (an LFS file by its SHA-256, a git file by its
   blob id, both as the Hub lists them), and the tensor count and K2 histogram must be the pack's. A 1017 file, or a
   1214 file from another pack, stops it there. The verify report records which lock it used.

3. Vision assets, if you serve images. DeepSeek retrained the tower, so the 1017 sidecar must not be reused. Make the
   sidecar from the 1214 pack and copy it to node0, which runs the tower. `--expect` is the identity of DeepSeek's own
   1214 tower (I hashed it from DeepSeek's shards), so anything else is refused:

   ```bash
   python3 tools/dsv41-zig/kit/make_vision_sidecar.py ~/models/tf-port/nixlab-1214-2.9bpw-307f7d7c \
       ~/models/tf-port/vision-nixlab1214-307f7d7c --expect 83509aecc36dc4adf053ca2721b3a687059f578536885e08f668a7ff6bbef238
   rsync -a ~/models/tf-port/vision-nixlab1214-307f7d7c node0:models/tf-port/
   python3 tools/dsv41-zig/kit/make_bias_vl.py ~/models/tf-port/nixlab-1214-2.9bpw-307f7d7c $B/kit/vision/gate_bias_vl.safetensors
   ```

   The image routing biases did not change: `make_bias_vl.py` prints `4745da4b...`, the same file as 1017's, so
   `VISION_BIAS_SHA256` stays. It goes into the kit before the deploy, so both boxes get it.

4. Deploy with the new kit, then check node0's copy with the same lock (the deployed copy of it, set inside the remote
   command):

   ```bash
   C=$(git rev-parse HEAD)
   tools/dsv41-hip/deploy_rank0.sh --native zig-out/native-hip --bin-commit $C --ds-kit $B/kit
   tools/dsv41-hip/deploy_rank0.sh --host local --native zig-out/native-hip --bin-commit $C --ds-kit $B/kit
   ssh node0 "TFP_BIN=\$HOME/tfp/bin TFP_INPUT_LOCK=\$HOME/tfp/deploy/current/tools/dsv41-hip/locks/nixlab-1214-307f7d7c.json \
       ~/tfp/deploy/current/tools/dsv41-hip/verify_inputs.sh ~/models/tf-port/inputs-tp2-nixlab1214-307f7d7c 0 \
       ~/models/tf-port/nixlab-1214-2.9bpw-307f7d7c ~/models/tf-port/ds1214-1589ebaa $H $((R - 49))"
   ```

5. In your configuration, on both boxes:

   ```
   BUNDLE='$HOME/models/tf-port/inputs-tp2-nixlab1214-307f7d7c'
   BUNDLE_SHA256=<$H>
   ENGRAM_DIR='$HOME/models/tf-port/ds1214-1589ebaa'
   VISION_DIR='$HOME/models/tf-port/vision-nixlab1214-307f7d7c'
   ```

   and `CONTEXT` at most `R - 49`. sf-disk keeps each bundle's prompt states apart (its namespace holds the bundle's
   and the Engram's identities), so `PROMPT_DISK_DIR` can stay; a new folder only makes the old states easy to delete.
   The chat template stays the pinned one. 1214 ships a `chat_template.jinja` of its own, but DeepSeek's 1214
   `encoding.py` renders the same prompt text as 1017's in all 21,360 cases I compared (tools, thinking, efforts,
   multi-turn, images), so the bundle's template needs no change.

Going back to 1017 is the old values of those lines and a deploy with the old kit.

## Results

My pair: two Minisforum MS-S1 MAX, two USB4 cables, ROCm 10.0. The engine was main `89dd6b715` with my pull requests
#67, #75, #76, #80, #81 and #91 merged, the same engine code for both models (I haven't measured 1214 on plain main).
Both runs used one `serve.conf` (1M context, four streams, drafts on, images on, `L2_PREFETCH=1`,
`ENGRAM_ROW_CACHE_MIB=512`) apart from the model lines above, the deployment directory, and an empty `PROMPT_DISK_DIR`
of each run's own. The same suite ran against each model:

| | 1017 | 1214 |
| --- | --- | --- |
| 54K OpenCode turn, cold: prompt / decode | 1,355 / 65.9 tok/s | 1,391 / 70.5 tok/s |
| 76K turn, cold: prompt / decode | 1,386 / 82.2 tok/s | 1,385 / 81.6 tok/s |
| 278K turn, cold: prompt / decode | 1,306 / 46.8 tok/s | 1,350 / 51.1 tok/s |
| Resumed, first token at the server, 54K / 76K / 278K | 0.91 / 0.67 / 1.62 s | 0.97 / 0.68 / 1.67 s |
| Four streams at once, delivered | 76.1 tok/s | 75.6 tok/s |
| Draft acceptance on the real turns | 76.2% | 76.5% |
| Short code prompt, temperature 1 | 69.5 tok/s, 70.2% accepted | 55.0 tok/s, 57.2% accepted |
| Short code prompt, greedy | 76.3 tok/s, 78.4% accepted | 102.2 tok/s, 95.6% accepted |
| Short chat prompt, temperature 1 / greedy | 52.9 / 57.0 tok/s | 54.3 / 55.6 tok/s |

Both models also passed the same checks: drafts on and off give the same text (greedy and seeded, up to a 54K
prompt), OpenCode tool calls (parallel and multi-turn, OpenAI and Anthropic APIs), five image prompts, thinking and
every `reasoning_effort`, and no errors in either rank's log.

The short code prompt at temperature 1 is the one case that got slower. All three seeds were lower, and I can't
tell whether that is the 4 bpw drafter or how 1214 samples that prompt; on real turns acceptance did not drop.

## Known limits

- DeepSeek's 1214 `encoding.py` tokenizes text that happens to spell a special token as plain text, wherever it sits
  (messages, tool calls and results, schemas), except eight grounding markers it keeps special in the assistant's own
  text. StrixFold's tokenizer, like 1017's reference, still reads such text as the special token (and the image
  placeholder stays refused in text, as before). This matters only when a prompt contains those spellings literally.
- `tools/strixfold/doctor.py` checks the downloads against the 1017 pack's file list. Before your 1214 inputs are
  made, it reports the 1214 files as missing; once the bundle's check has passed, its report is right.
- A discussion on DeepSeek's 1214 repository reports a regression with several borderless single-colour pictures in
  one prompt. That is the model's own, not StrixFold's; my image checks used outlined shapes and a chart.

## Credit

[nixlab](https://huggingface.co/nixlab) made the EXL3 pack from
[deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214). StrixFold
redistributes neither: the lock holds their files' names, sizes and hashes only.
