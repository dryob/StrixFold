> **Fork notes (dryob/StrixFold).** This is a working fork of
> [Shoestring-dev/StrixFold](https://github.com/Shoestring-dev/StrixFold) kept for one two-box Strix Halo deployment.
> Upstream's README follows unchanged. Nothing here is endorsed by upstream; the code is Apache-2.0 like upstream.
>
> **`main` is the deployed build:** upstream `main` (`89dd6b7`) + upstream PR #76 (`TF_LOG_TIME`) + **Tier S** + a
> permanent-deployment kit. Tier S offloads each decode round's MoE shared expert to a discrete Radeon AI PRO R9700
> (gfx1201, in a USB4 eGPU dock) through a shared-memory slab and a separate helper process. It is off unless
> `TF_DS_R9700=shared` is set; a missing helper, a missed deadline or a non-finite reply makes rank 0 replay the round
> without it, and the pair keeps serving at the plain speed. Measured on the pair this fork runs on (greedy, drafts on,
> `L2_PREFETCH=1` in both arms of the comparison it was tuned in): code 69.6 -> 74.5 tok/s, prose 38.0 -> 43.3, prefill
> unchanged. The kit (systemd units, guard, helper build, rules and rollback) is in `tools/dsv41-hip/tier-s/`; read its
> README first, the eGPU path has hung hosts before.
>
> | branch | what it is |
> |---|---|
> | `main` (default) | the deployed build: a commit whose tests passed and that was chosen for deployment (moved only by the operator; see `AGENTS.md`) |
> | `next` | the integration branch: open pull requests here; it may be ahead of `main` by changes not deployed yet |
> | `w61-safety` | the same engine code without the deployment kit (`0687c24`) |
> | `r9700-tier-s`, `w61-tierh` | earlier Tier S step, and `w61-safety` plus a measurement-only hot-expert skip switch (default off) |
> | `prod-log-time` | the previous production build: upstream plus PR #76 only (`0337c21`) |
> | `feat/tbstream-transport` | experimental `tbstream` USB4 transport backend (HIP/TP2); not hardware-qualified |
> | `ds41-prod` | superseded by `main`; kept as it was |
>
> Host-specific values (addresses, paths, model locations, the UPS host) live outside the repository: `my.conf`
> (documented in `tools/dsv41-hip/serve.conf`) and `/etc/tier-s/tier-s.env` (example: `tools/dsv41-hip/tier-s/tier-s.env.example`).
> The tree carries no machine names, addresses or keys. Hardware-test runbooks for the experimental branches are kept
> privately, so `TBSTREAM-TEST.md` there is only an outline.

# StrixFold

[![Discord](https://img.shields.io/badge/Discord-StrixFold-5865F2?logo=discord&logoColor=white)](https://discord.gg/D4FgAJnKd9)
[![X](https://img.shields.io/badge/X-@Shoestring__Dev-000000?logo=x&logoColor=white)](https://x.com/Shoestring_Dev)

TensorFold for AMD Strix Halo: DeepSeek-V4.1-Flash on two Strix Halo boxes, split across both over plain USB4
networking.

This is a fork of [TensorFold](https://github.com/ashhart/TensorFold) by way of
[Bertholomus AI's DeepSeek fork](https://github.com/bertholomus/TensorFold). It adds an AMD HIP backend, kernels
written for Strix Halo (gfx1151), and tensor parallel across two boxes over their USB4 ports. On two Ryzen AI Max+ 395
machines it runs DeepSeek-V4.1-Flash at about 72% of the speed of two NVIDIA DGX Sparks, with the same output quality.

![One chat: 52.8 tokens per second, against 13.3 for the previous engine and about 73 for two DGX Sparks](docs/img/one-chat.svg)

![Prompt reading: 1,543 tokens per second, against about 270 for the previous engine and 2,180 for two DGX Sparks](docs/img/prompt-reading.svg)

![Several chats at once: from 52.8 tokens per second for one chat to 108 for eight](docs/img/several-chats.svg)

## Results

| | One chat | Prompt reading | Eight chats at once |
|---|---:|---:|---:|
| DwarfStar, the previous two-box engine (18 Oct 2026) | 13.3 tok/s | ~270 tok/s | |
| This port, first run (19 Oct) | 20.6 tok/s | 829 tok/s | |
| This port now | **52.8 tok/s** | **1,543 tok/s** | **108 tok/s** |
| 2 × DGX Spark, same weights (reference) | ≈73 tok/s | 2,180 tok/s | |

- One chat is 72.3% of two DGX Sparks; prompt reading is 70.8%.
- Writing speeds are with drafting on, the shipped default (`DRAFTS=1` in `serve.conf`). With it off, one chat writes
  about 32 tok/s. Drafting gives exactly the same text either way.
- Writing speed holds at long context: from an empty prompt to 48K tokens of context it drops about 4%
  ([Speed at long context](docs/RESULTS.md#speed-at-long-context)).
- Quality matches the Spark build: MMLU-Pro 84.8%, HumanEval+ 92%.
- Context windows from 16K up to 1M tokens.
- How each number was measured, with the raw tables: [docs/RESULTS.md](docs/RESULTS.md).
- Numbers from other people's boxes: [docs/COMMUNITY-RESULTS.md](docs/COMMUNITY-RESULTS.md). Add yours.

Setting up with an AI coding tool? Read [docs/AI-SETUP.md](docs/AI-SETUP.md) yourself first: it says what changes on your boxes and
has the lines to give the tool. **New (November 2026):** tested on made-up boxes and on our own pair of Bosgame M5s, not yet on a
fresh pair. Tell us where it gets stuck.

New boxes? [docs/GETTING-STARTED.md](docs/GETTING-STARTED.md) goes step by step from two AMD Ryzen AI Halo boxes
or two Bosgame M5s to a first answer and a benchmark. Owners also run it on Framework Desktops, Minisforum MS-S1 Maxes,
GMKtec EVO-X2s and Beelink GTR9 Pros: [docs/HARDWARE.md](docs/HARDWARE.md) lists each and what to watch for.

## Tested on

| | |
|---|---|
| Boxes | 2 × AMD Ryzen AI Max+ 395 (Radeon 8060S, gfx1151), 128 GB unified memory each |
| Link | two USB4 cables (thunderbolt_net), MTU 1500 on both |
| GPU stack | ROCm 10.0.0-4 (HIP 7.15, clang 23), Linux kernel 7.2.7 |
| Toolchain | Zig 0.17.0, Python 3.13 |
| Model | DeepSeek-V4.1-Flash-1017 as an EXL3 2.9 bpw pack (211 GB), plus its Engram shards (203 GB). Not included: download them yourself. |

No NVIDIA driver, CUDA or NCCL is used. Text is the default; image input runs on the GPU with `MODALITIES=text_image`
(the model's vision tower on the first box; setup and limits in
[tools/dsv41-hip/ADAPTER.md](tools/dsv41-hip/ADAPTER.md) 8.1). Images can also go through a small local vision model:
[docs/LOOK-AT-IMAGE.md](docs/LOOK-AT-IMAGE.md).

## What this fork adds

- An AMD HIP backend for the DeepSeek-V4.1 family. The branch this fork started from had no HIP code; TensorFold's main
  line has its own HIP backend, and the DeepSeek and two-box USB4 changes are being moved onto it as small pull requests
  ([#2065](https://github.com/ashhart/TensorFold/issues/2065), [#2066](https://github.com/ashhart/TensorFold/issues/2066)).
- Strix Halo kernels for the EXL3 weights, sparse attention, top-k and the routed experts.
- Tensor parallel across two boxes over plain USB4 networking, with prompt reading running while data moves between
  them, and the traffic split over both cables.
- Drafting that gives exactly the same text with drafts on or off, and switches itself off when six or more chats are
  running.
- Long context up to 1M tokens, and a fix for a crash between the two boxes on long prompts.
- Output checks (logits hashes and decode receipts) and the benchmark tools, so you can verify your own build.

The full list, file by file, is in [CHANGES.md](CHANGES.md).

## Build and run

The commands this port runs, in order (build, prepare the inputs, serve, check, benchmark), are in
[tools/dsv41-hip/BUILD_AND_RUN.md](tools/dsv41-hip/BUILD_AND_RUN.md). From new boxes, start with
[docs/GETTING-STARTED.md](docs/GETTING-STARTED.md): it puts the setup guides and these commands in order.

On a Bosgame M5 (same chip, ships with Windows), first follow [docs/BOSGAME-M5.md](docs/BOSGAME-M5.md): BIOS, Debian
13, the 7.2.7 kernel with Secure Boot on, ROCm 10.0, and the fans for long loads.

Driving it from an agent harness (tool calls, and keeping agents out of repeat loops):
[docs/AGENTS.md](docs/AGENTS.md).

Images: natively with `MODALITIES=text_image` (tools/dsv41-hip/ADAPTER.md 8.1), or for a text-only server through a
small local vision model that describes them and answers follow-up questions:
[docs/LOOK-AT-IMAGE.md](docs/LOOK-AT-IMAGE.md).

## Tuning the two boxes

What made the link between the boxes fast and steady (MTU, which traffic goes on which cable, TCP retransmit floors,
power settings) is in [docs/TUNING.md](docs/TUNING.md). Most of it applies to any two-box Strix Halo setup.

## Known limits

- Our numbers come from this exact setup. Other Strix Halo boxes, ROCm versions and cables may behave differently;
  what owners have found so far is in [docs/HARDWARE.md](docs/HARDWARE.md).
- Images are off unless `MODALITIES=text_image` is set. A request then takes at most 32 images (`MAX_IMAGES`),
  134,217,728 decoded pixels and 4,096 uncached image tokens (`MAX_IMAGE_TOKENS` raises the last, up to 65,536;
  images inside a resumed prompt prefix do not count against it); past any of them it is refused with a 400.
- Provided as-is. Issues are welcome; support is best effort.

## Community

Setup help, benchmarks, model recipes and two-box tuning are on the [StrixFold Discord](https://discord.gg/D4FgAJnKd9).
Bug reports are welcome there or as GitHub issues. Measured StrixFold on your own boxes? Send the numbers with the
**Results from your hardware** issue form and they go on [docs/COMMUNITY-RESULTS.md](docs/COMMUNITY-RESULTS.md).
News and releases are also posted on X as [@Shoestring_Dev](https://x.com/Shoestring_Dev).

## Credits and licence

Apache-2.0, as upstream. TensorFold is by Ash Hart and the TensorFold contributors. The DeepSeek-V4.1 family this
builds on is by Bertholomus AI (Albert Lee). The EXL3 weight format follows ExLlamaV3 (MIT), credited in the kernel
files. Upstream's LICENSE and notices are unchanged; this fork's changes are listed in [CHANGES.md](CHANGES.md) and
the NOTICE file. Upstream's own README is kept at [docs/UPSTREAM-README.md](docs/UPSTREAM-README.md).
