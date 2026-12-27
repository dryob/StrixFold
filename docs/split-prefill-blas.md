> Historical experiment. Upstream now shares this scratch automatically. The old rank flag has no effect.

# Split-prefill BLAS workspace

`TF_DS_SPLIT_BLAS_WS=1` lets the second DeepSeek-V4.1 split-prefill chunk reuse the first chunk's BLAS workspace. `Model` opens one BLAS handle per rank on the first chunk's workspace in both modes. Unset or `0` keeps the separate allocations. Any other value (including an empty string) is rejected with `BadSetting`. With split prefill disabled (`TF_DS_PREFILL_SPLIT` unset or `0`), a valid setting does not change the single chunk's allocation.

In an isolated Tier S launch, create `$HOME/tier-s/split-blas-ws` on each rank where BLAS borrowing should be on. `rank.sh` sets `TF_DS_SPLIT_BLAS_WS=1` inside `env -i` only where that file exists. Remove it for the unset arm; exporting a variable in the parent shell has no effect. This switch is independent of [`prefill-share-indexer`](w61-indexer-scratch.md). No kit change is needed.

## A/B check on an isolated pair

- Start the same binary, kit and weights twice with split prefill enabled at the same threshold, once with BLAS borrowing off and once on both ranks. Keep chunk rows, context/pool/streams, other flags (including indexer sharing), helper mode and background load fixed. Use independent prompt caches in the isolated environment. See the [combined matrix](w61-indexer-scratch.md#gpu-ab--not-run) for testing both switches together.
- At matching pre-start, loaded-idle and prefill points, record `/proc/meminfo` `MemAvailable` and each serving GPU's `mem_info_gtt_used`; repeat the pair to distinguish run-to-run noise. Compare the same points per rank, using `arena_used` and `arena_reserved` where exposed. Expect `arena_used` to fall by exactly 32 MiB per rank. The arena reserves blocks, so GTT use, `arena_reserved` and `MemAvailable` need not move by 32 MiB.
- With `TF_DS_LOGITS_SHA=1`, run identical cold 11K, 22K and 50K token prompts that exceed the split threshold, using fixed request settings and deterministic decoding. Confirm the split path ran, and compare the prefill logits SHA and emitted token IDs or reply bytes for each matched pair. Record prefill latency and check for startup or request errors and helper trips before interpreting a mismatch.
