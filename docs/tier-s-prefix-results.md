# Tier S and prefix reuse: measured configuration notes

Hardware: two Strix Halo ranks and an external Radeon AI PRO R9700. The numbers below describe separate runs; do not add the percentages or treat them as a ranking against a different machine or checkpoint.

| Area | Configuration and result |
| --- | --- |
| Tier S | `TF_DS_R9700=shared` and `TF_DS_DRAFT_EXPERTS=r9700` are opt-in. A historical same-boot shared-offload comparison at fixed L2 settings measured 69.6→74.5 tok/s code and 38.0→43.3 tok/s prose. |
| CPU affinity | Use the optional `engine-cpus` override to keep rank work off the selected helper CPU. Leave the actual CPU list host-specific; it is not a source default. The observed trip counts were 11 shared / 14 drafter in 24 hours before the change and 1 / 0 in a subsequent five-hour window. These were not matched loads and do not establish causality. |
| Engram | `TF_DS_ENGRAM_READERS` defaults to 64; `TF_DS_ENGRAM_EARLY` is off unless enabled. The historical unseen 11K/22K/50K tests did not show a gain for the optional tuning. |
| Prefix retention | `TF_DS_KEEP_GRAIN` defaults to 2048. With each setting applied to both ranks, median restart prefill for a 1,818-token prompt was 1097.8 tok/s at grain 256 and 1277.6 tok/s at grain 2048 (three runs per grain, zero cached tokens). Warm repeats of that prompt reused 1536 tokens at grain 256 and zero at grain 2048. Outputs matched across settings on the tested cases. Cold 20K/75K/160K TTFT (grain 256 → 2048): 14.846→14.862 / 53.988→53.489 / 117.418→117.360 s. |

## Upstream issue #97 workload context

With grain 256 and corpus off, five local warm repeats gave median code/prose decode of 75.15/43.06 tok/s. Upstream [issue #97](https://github.com/Shoestring-dev/StrixFold/issues/97) reported a five-run warm code median of 70.54 tok/s, and restart results of 63.13/39.61 tok/s code/prose and 1316.6 tok/s prefill at 1,818 tokens. Upstream prose and prefill are not five-repeat warm medians. Hardware, context capacity, L2 prefetch, and offload settings differ; these are workload references, not an apples-to-apples speedup.
