# Results from your hardware

StrixFold's published numbers come from one pair of boxes. This page collects runs on other people's: other Strix Halo
brands, other cables, network cards instead of USB4, other ROCm and kernel versions. Numbers from hardware we don't own
are the best check on ours.

## Add yours

Open an issue with the **Results from your hardware** form (New issue on GitHub), or post the same details in the
`#benchmarks` channel on the [Discord](https://discord.gg/D4FgAJnKd9). We add each run here with your name or handle,
unless you ask us not to.

What to run, on the build you serve:

1. `tools/dsv41-hip/serve-rank0.sh bench`: the code, prose and prompt-reading cases (`RUN/bench.json`).
2. `python3 tools/dsv41-hip/ctx_sweep.py http://127.0.0.1:18080 dsv41 zig/src 0,2000,8000,32000 2 sweep.json RUN/rank0.log`:
   writing speed against context length.
3. Optional: the full prompt set with `tools/dsv41-hip/qual/qual_bench.sh` (BUILD_AND_RUN.md section 6), the method
   behind the published table.

Say which settings you served with. `DRAFTS` matters most: drafting on (the default) roughly doubles writing speed and
gives exactly the same text.

## Runs

| Who | Boxes | Link | GPU stack | Settings | Code, prose (tok/s) | Prompt reading | Notes |
|---|---|---|---|---|---:|---:|---|
| StrixFold (6 Nov 2026) | 2 × AMD Ryzen AI Halo, 128 GB | 2 × USB4, MTU 1500 | ROCm 10.0.0-4, kernel 7.2.7 | `serve.conf` defaults, `DRAFTS=1` | 74.5, 42.4 | 1,381 at 1,818 tokens | balanced power; the bench cases above |
| StrixFold (12 Nov 2026) | 2 × Bosgame M5, 128 GB | 2 × USB4 at Gen 3 with the host-to-host setting, MTU 1500 | ROCm 10.0.0-4, kernel 7.2.7 | `serve.conf` defaults, `DRAFTS=1` | 70.7, 41.1 | 1,284 at 1,818 tokens | stock power (85 W); `first_light.sh`; [BOSGAME-M5.md](BOSGAME-M5.md#speed-on-a-pair-of-m5s) |
| derekwheel (18 Nov 2026, [#36](https://github.com/Shoestring-dev/StrixFold/pull/36)) | Framework Desktop + Minisforum MS-S1 Max, 128 GB each | 2 × USB4 into the MS-S1 Max's USB4 v2 ports, MTU 1500 | ROCm 10.1.0 (HIP 7.16) in Podman, kernel 7.3.3 | `serve.conf` as shipped, `DRAFTS=1` | 72.2, 41.9 | 1,363 at 1,818 tokens | Fedora 44/45; `first_light.sh` at 93d2845; [FEDORA-PODMAN.md](FEDORA-PODMAN.md) |
| dineshr93 (19 Nov 2026, [#50](https://github.com/Shoestring-dev/StrixFold/pull/50)) | 2 × Framework Desktop, 128 GB | 2 × USB4, MTU 1500 | ROCm 10.1.0 (HIP 7.16), kernel 7.3.0-10 | `serve.conf` + `CONTEXT=1048576`, `DRAFTS=1` | 71.7, 41.7 | 1,258 at 1,818 tokens | Ubuntu 26.10; BIOS 3.06 + `amd_iommu=pt`; at 8K: 70.8, 41.9, 1,260; staggered start (load wedge, guide §9); [FRAMEWORK-DESKTOP.md](FRAMEWORK-DESKTOP.md) |
| willaien (19 Nov 2026, Discord `#benchmarks`) | 2 × GMKtec EVO-X2, 128 GB | 2 × USB4, front to front and back to back, both at Gen 2 (10 Gb/s per lane) | not given | `serve.conf` with 256K context; other settings not given | 72.2, 40.5 | 1,222 at 1,818 tokens | balanced power on both boxes; the bench cases above |
| jabata (24 Nov 2026, [#73](https://github.com/Shoestring-dev/StrixFold/issues/73)) | 2 × Minisforum MS-S1 MAX, 128 GB each | 1 × ConnectX-5 (MCX555A, PCIe 3.0 x4) per box, direct cable, RoCE v2 (`TRANSPORT=rdma`), MTU 9000 | ROCm 10.1.0 (TheRock), Ubuntu 26.04.1, kernel 7.0.0-38 | `CONTEXT=524288`, `STREAMS=16`, `DRAFTS=1`, `COLL_SLOT_KIB=26624`; thinking off per request | 74.3, 42.0 | 1,685 at 1,818 tokens | BIOS performance mode, CPU boost off; a local build on `01aa7d6` (in the issue) |
| Jeepmb (27 Nov 2026, [#82](https://github.com/Shoestring-dev/StrixFold/issues/82)) | 2 × Framework Desktop (Ryzen AI Max+ 395), 128 GB | 2 × USB4, MTU 1500, about 9 Gb/s per link | ROCm 10.1 (HIP 7.16), kernel 7.3.5-2-cachyos | `serve.conf` at `7260ac4` | 70.5, 41.9 | 1,298 at 1,818 tokens | balanced power; a context sweep in the issue |
| enncoded (8 Dec 2026, [#93](https://github.com/Shoestring-dev/StrixFold/pull/93)) | Acemagic F9A + Bosgame M5, 128 GB each | 2 × USB4 at Gen 2 (10 Gb/s per lane), MTU 1500 | ROCm 10.1.0 (HIP 7.16) in Podman, kernel 7.3.5 | `serve.conf` + `CONTEXT=1048576`, `DRAFTS=1`, thinking off for the bench | 69.8, 40.9 | 1,282 at 1,844 tokens | Void Linux with runit, no systemd; balanced power; `first_light.sh` at 89dd6b7; cold prompt reading, 1,423 at 5,839 and 1,462 at 11,637; cold prefill receipt at 2k/8k/32k/64k/128k/window: 1,239, 1,429, 1,480, 1,473, 1,439, 1,123 tok/s, `cached_tokens` 0 throughout; [ACEMAGIC-F9A.md](ACEMAGIC-F9A.md), [VOID-RUNIT.md](VOID-RUNIT.md) |
| freemangordon (9 Dec 2026, [#94](https://github.com/Shoestring-dev/StrixFold/issues/94)) | 2 × Bosgame M5, 128 GB | 2 × USB4 at Gen 2 (10 Gb/s per cable), MTU 1500 | ROCm 10.1.0-3 (HIP 7.16), Ubuntu 26.04, kernel 7.0.0-44 | `CONTEXT=524288`, `POOL=4194304`, `STREAMS=8`, `DRAFTS=1`, `MODALITIES=text_image` | 72.9, 40.9 | 1,223 at 1,818 tokens | stock power (85 W); `first_light.sh` at `e2b71165`; GRUB `kho=off`; six days of multi-user serving without an error (in the issue) |
| z13-halo-lab (11 Dec 2026, [#97](https://github.com/Shoestring-dev/StrixFold/issues/97)) | ASUS ROG Flow Z13 (GZ302EA) + GMKtec EVO-X2, 128 GB each | 2 × USB4, two lanes at 10 Gb/s per cable, MTU 1500 | ROCm 7.2.4 runtime (kit built with HIP 7.13), kernel 7.0.0-44 | `CONTEXT=8192`, `STREAMS=8`, `DRAFTS=1` | 63.1, 39.6 | 1,317 at 1,818 tokens | performance profile; a local copy of `89dd6b7`; the code case warmed up, median of 5: 70.5 |
| Bearith (19 Dec 2026, Discord `#benchmarks`) | 2 × Bosgame M5, 128 GB | 2 × USB4 at Gen 2 (10 Gb/s per lane), MTU 1500 | ROCm 10.1.0-3, kernel 7.0.0-31 | 1214 pack (LibertAI 2.9 bpw), `CONTEXT=262095`, `POOL=262144`, `STREAMS=4`, `DRAFTS=1`, `L2_PREFETCH=1`, `HIPBLASLT=1`; thinking off | 75.1, 43.8 | 1,278 at 1,818 tokens | GPU clocks capped at 2,200 / 2,600 MHz; main at `a208894`, median of 5 (`cb56a79`: 74.4, 42.6, 1,271); context sweep with drafts on: 73.0–78.9 tok/s to 8K, 70.2–70.9 at 32K (drafts off about 33); 4 × 62K prompts at once, 2 × 152K and five 248K-token needle prompts pass |
| orialmog (24 Dec 2026, [#145](https://github.com/Shoestring-dev/StrixFold/issues/145)) | 2 × GMKtec EVO-X2, 128 GB | 2 × USB4 at Gen 3 (20 Gb/s per lane) with the host-to-host setting, MTU 1500 | ROCm 10.1.0-3 (HIP 7.16), Ubuntu 26.04.1, kernels 7.0.0-56 and 7.0.0-48 | 1214 pack (nixlab EXL3 2.9 bpw), `CONTEXT=500000`, `POOL=2000000`, `STREAMS=4`, `DRAFTS=1`; thinking off | 81.1, 41.9 | 1,470 at 1,818 tokens | performance profile on both boxes; main at `01422f1`; the last of 13 starts that day (code 79.8-81.7, prose 41.5-42.2) |
