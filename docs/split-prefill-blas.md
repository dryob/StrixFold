# Split-prefill BLAS workspace

`TF_DS_SPLIT_BLAS_WS=1` lets the second DeepSeek-V4.1 split-prefill chunk reuse the first chunk's BLAS workspace. `Model` opens one BLAS handle per rank on the first chunk's workspace in both modes. Unset or `0` keeps the separate allocations. Any other value (including an empty string) is rejected with `BadSetting`. With split prefill disabled (`TF_DS_PREFILL_SPLIT` unset or `0`), a valid setting does not change the single chunk's allocation.

Set the variable in each engine process's environment to test both ranks. The Tier S `rank.sh` uses `env -i` and does not forward this setting; exporting it in the parent shell is not enough. Use an isolated launch that explicitly passes it. No kit change is needed.

## A/B check on an isolated pair

- Start the same binary, kit and weights twice with split prefill enabled at the same threshold, once with `TF_DS_SPLIT_BLAS_WS=0` and once with `=1` on both ranks. Keep chunk rows, context/pool/streams, other flags, helper mode and background load fixed. Use independent prompt caches in the isolated environment.
- At matching pre-start, loaded-idle and prefill points, record `/proc/meminfo` `MemAvailable` and each serving GPU's `mem_info_gtt_used`; repeat the pair to distinguish run-to-run noise. Compare the same points per rank, using `arena_used` and `arena_reserved` where exposed. Expect `arena_used` to fall by exactly 32 MiB per rank. The arena reserves blocks, so GTT use, `arena_reserved` and `MemAvailable` need not move by 32 MiB.
- With `TF_DS_LOGITS_SHA=1`, run identical cold 11K, 22K and 50K token prompts that exceed the split threshold, using fixed request settings and deterministic decoding. Confirm the split path ran, and compare the prefill logits SHA and emitted token IDs or reply bytes for each matched pair. Record prefill latency and check for startup or request errors and helper trips before interpreting a mismatch.
