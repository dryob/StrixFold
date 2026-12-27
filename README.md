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
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue)](LICENSE)

**Run DeepSeek-V4.1-Flash on two AMD Strix Halo mini PCs.** StrixFold splits the model across both boxes over plain
USB4 networking or RDMA, with an AMD HIP backend and kernels written for Strix Halo (gfx1151).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/today-dark.svg">
    <img src="docs/img/today-light.svg" width="860" alt="DeepSeek-V4.1-Flash on two AMD Strix Halo boxes, December 2026: on twotwenty's pair of Framework Desktops with the 1214 model, one chat 77.1 tokens per second writing code and prompt reading 1,524 tokens per second on a 64K-token prompt; on our pair of Bosgame M5s with the 1017 model, eight chats at once 104 tokens per second in total">
  </picture>
</p>

<p align="center">
  <a href="docs/GETTING-STARTED.md"><b>Get started</b></a> ·
  <a href="docs/HARDWARE.md">Hardware</a> ·
  <a href="docs/RESULTS.md">Results</a> ·
  <a href="docs/COMMUNITY-RESULTS.md">Owners' numbers</a> ·
  <a href="https://discord.gg/D4FgAJnKd9">Discord</a>
</p>

## What it does

- **DeepSeek-V4.1-Flash, 1214 and 1017,** from the published EXL3 packs: [docs/DEEPSEEK-1214.md](docs/DEEPSEEK-1214.md).
- **Up to 1M tokens of context.** Prompt states are kept in memory, on disk if you turn it on, and as an opt-in inside
  replies, so long conversations and agents pick up where they left off instead of reading everything again.
- **Drafting that never changes the text.** Drafts on or off, the reply is the same token for token; on is faster.
- **Images,** read on the GPU with `MODALITIES=text_image`.
- **OpenAI and Anthropic APIs** with tool calls and structured output, and a guard against thinking loops for agent
  harnesses: [docs/AGENTS.md](docs/AGENTS.md).
- **Two ways to link the boxes:** plain USB4 networking over both cables, or RDMA through network cards or over the
  USB4 cables themselves: [docs/TUNING.md](docs/TUNING.md).
- **Checked builds.** An engine change merges only after a two-box run gives the same logits and replies as main.

## Speed

| | Tokens per second | Pair | Model |
|---|---:|---|---|
| One chat, writing code | **77.1** | twotwenty's two Framework Desktops | 1214 |
| Prompt reading, a 64K-token prompt, cold | **1,524** | twotwenty's two Framework Desktops | 1214 |
| Eight chats at once, in total | **104** | our two Bosgame M5s | 1017 |

- **twotwenty's numbers** were posted on the [Discord](https://discord.gg/D4FgAJnKd9) on 18 December 2026. The full
  row, with prose and a longer prompt, is in [docs/COMMUNITY-RESULTS.md](docs/COMMUNITY-RESULTS.md#runs).
- **Our own pair,** the same day, on 1017: one chat writes 59.5 tok/s on average over eight kinds of text, and 81.2 on
  code. It reads an 11,594-token prompt at 1,424 tok/s
  ([the December run](docs/RESULTS.md#december-on-two-bosgame-m5s)).
- The rows come from different boxes, models and prompts, so don't compare one with another.
- Drafting is on in all of them, as shipped (`DRAFTS=1` in `serve.conf`).
- The same weights give the published two-DGX-Spark build's quality: MMLU-Pro 84.8%, HumanEval+ 92%.
- How our own numbers were measured, and the history since the first run in October: [docs/RESULTS.md](docs/RESULTS.md).
- Numbers from owners' boxes: [docs/COMMUNITY-RESULTS.md](docs/COMMUNITY-RESULTS.md). Add yours with the
  **Results from your hardware** issue form.

## Built with the community

Most of what has made StrixFold steadier and more capable since November came from its contributors: 78 merged
pull requests from people other than us, up to 21 December.

- **A pair that fails cleanly instead of hanging.** A lost or failed box now ends the pair rather than leaving the other
  one waiting: rank 0 watches the control links while idle ([derekwheel](https://github.com/derekwheel)), keepalive probes on the control link
  ([TheBeaninator](https://github.com/TheBeaninator)), a follower whose GPU failed stops at once and a late peer is waited for
  ([dturini12](https://github.com/dturini12)), and clean exits on a stop or a failed pair ([TheBeaninator](https://github.com/TheBeaninator), [jabata](https://github.com/jabata)).
- **A server that holds up under load.** A cap on queued requests that answers 429 with Retry-After, idle connections
  that give their memory back ([TheBeaninator](https://github.com/TheBeaninator)), and a failed round that ends every job it holds, plus the
  robustness fixes ported from upstream TensorFold ([dturini12](https://github.com/dturini12)).
- **Safer inputs.** Pictures checked and size-bounded before they are decoded, and a refused Engram row that no longer
  leaks its buffers ([dturini12](https://github.com/dturini12)).
- **More to run.** 1214 support, images on the GPU, prompt states on disk and inside replies, and a longer-reaching
  thinking-loop guard ([dturini12](https://github.com/dturini12)); EXL3 packs with odd bit widths, such as 2.5 bpw
  ([jonathanbweeks](https://github.com/jonathanbweeks)); RDMA ([TheBeaninator](https://github.com/TheBeaninator)), with Intel E810 cards and both cables at once
  ([tibcsi0407](https://github.com/tibcsi0407)).
- **Faster and leaner.** Faster decode, a faster start-up and about a quarter less GPU memory for prompt reading
  ([derekwheel](https://github.com/derekwheel), with Oren Aksakal and Jose Mejia-Perez), plus prompt and decode trims ([dturini12](https://github.com/dturini12), [jabata](https://github.com/jabata), [StormstoutLau](https://github.com/StormstoutLau)) and
  idle proxy threads that stop burning CPU ([cc-bjojac](https://github.com/cc-bjojac), [dturini12](https://github.com/dturini12)).
- **More places to run it.** Fedora in rootless Podman ([derekwheel](https://github.com/derekwheel)), Framework Desktops on Ubuntu
  ([dineshr93](https://github.com/dineshr93)), Void Linux and the Acemagic F9A ([enncoded](https://github.com/enncoded)), and the cache and timing counters that help
  debug a pair ([jabata](https://github.com/jabata), [TheBeaninator](https://github.com/TheBeaninator)).

Thanks also to everyone who sent results, bug reports and test runs, on GitHub and in the
[Discord](https://discord.gg/D4FgAJnKd9).

## Runs on

Seven kinds of Strix Halo box so far: AMD Ryzen AI Halo, Bosgame M5, Framework Desktop, Minisforum MS-S1 Max, GMKtec
EVO-X2, Beelink GTR9 Pro and Acemagic F9A, on Debian, Ubuntu, Fedora and Void Linux. [docs/HARDWARE.md](docs/HARDWARE.md)
lists each and what to watch for.

## Get started

1. **New boxes:** [docs/GETTING-STARTED.md](docs/GETTING-STARTED.md) goes step by step to a first answer and a
   benchmark. On Bosgame M5s, start with [docs/BOSGAME-M5.md](docs/BOSGAME-M5.md).
2. **With an AI coding tool:** read [docs/AI-SETUP.md](docs/AI-SETUP.md) yourself first. It says what changes on your
   boxes and has the lines to give the tool.
3. **Check your downloads** with `tools/strixfold/doctor.py`.

Every guide and reference page is listed in [docs/README.md](docs/README.md).

StrixFold is built for systemd distributions. Void Linux with runit works too, as a worked example rather than a
supported platform: [docs/VOID-RUNIT.md](docs/VOID-RUNIT.md).

## Tested on

The pair our own December numbers come from:

| | |
|---|---|
| Boxes | 2 × Bosgame M5: AMD Ryzen AI Max+ 395 (Radeon 8060S, gfx1151), 128 GB unified memory each, in their stock power mode |
| Link | two USB4 cables (thunderbolt_net) at 20 Gb/s per lane, MTU 1500 on both |
| GPU stack | ROCm 10.0.0-4 (HIP 7.15, clang 23), Linux kernel 7.2.7 |
| Toolchain | Zig 0.17.0, Python 3.13 |
| Model | DeepSeek-V4.1-Flash-1214 or 1017 as an EXL3 2.9 bpw pack (about 211 GB), plus its Engram shards (203 GB). Not included: download them yourself ([docs/DEEPSEEK-1214.md](docs/DEEPSEEK-1214.md)). |

No NVIDIA driver, CUDA or NCCL is used. Text is the default; image input runs on the GPU with `MODALITIES=text_image`
(the model's vision tower on the first box; setup and limits in
[tools/dsv41-hip/ADAPTER.md](tools/dsv41-hip/ADAPTER.md) 8.1). Images can also go through a small local vision model:
[docs/LOOK-AT-IMAGE.md](docs/LOOK-AT-IMAGE.md).

## What this fork adds

- An AMD HIP backend for the DeepSeek-V4.1 family. The branch this fork started from had no HIP code; TensorFold's main
  line has its own HIP backend, and the DeepSeek and two-box USB4 changes are being moved onto it as small pull requests
  ([#2065](https://github.com/ashhart/TensorFold/issues/2065), [#2066](https://github.com/ashhart/TensorFold/issues/2066));
  five are merged so far.
- Strix Halo kernels for the EXL3 weights, sparse attention, top-k and the routed experts.
- Tensor parallel across two boxes over plain USB4 networking, with prompt reading running while data moves between
  them, and the traffic split over both cables. RDMA too, over the USB4 cables or through network cards.
- Drafting that gives exactly the same text with drafts on or off, and switches itself off when six or more chats are
  running.
- Long context up to 1M tokens, and a fix for a crash between the two boxes on long prompts.
- Kept prompt states, in memory and on disk, so a returning conversation skips re-reading what it already sent.
- Both DeepSeek-V4.1-Flash releases (1017 and 1214) and image input.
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

- Our own numbers come from the setup under [Tested on](#tested-on). Other Strix Halo boxes, ROCm versions and cables may behave differently;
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

Made by the community: [Strixscope](https://github.com/dturini12/strixscope), a desktop app by dturini12 that reads a pair's
logs over ssh, read-only, and charts its requests, speed, caches and memory. It has its own repository; we haven't run it.

## Credits and licence

Apache-2.0, as upstream. TensorFold is by Ash Hart and the TensorFold contributors. The DeepSeek-V4.1 family this
builds on is by Bertholomus AI (Albert Lee). The EXL3 weight format follows ExLlamaV3 (MIT), credited in the kernel
files. Upstream's LICENSE and LICENSES/ are unchanged. NOTICE and THIRD_PARTY_NOTICES.md keep all of upstream's text and
gain this fork's. The changes are listed in [CHANGES.md](CHANGES.md). TensorFold's own README and documents are kept in
[docs/upstream/](docs/upstream/README.md).
