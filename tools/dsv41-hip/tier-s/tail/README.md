# P14 native prefill tail

P14 offloads layers 18–19 and the layer-20 pre-attention cut on full cold 4,096-row ZIP batches to the existing isolated `gfx1201` decode helper. Rank 0 stages two 2,048-row inputs. Both tensor-parallel ranks must install and acknowledge the returned cache state before the scheduler publishes it. Ineligible work and a failed live tail use the ordinary TP2 path. An enabled rank uses a separate disk-prefix namespace and requires an enabled peer.

## Opt in and roll back

- Build the helper with `TF_BUILD_P14=1 bash tools/dsv41-hip/tier-s/helper/build.sh OUT`. The extra device objects are not built by default. Do not mix helpers and P14 objects from different builds. `helper/stage_p14.py --help` lists the inputs for assembling the local `TFP14W01` pack; do not publish checkpoint data or packs.
- On both ranks use `TF_DS_TAIL_LIVE=1` with wide, split ZIP and 256-row inline keeps. On rank 0 set `TF_DS_TAIL_SOCKET` to the helper socket. On the helper set `TF_P5_PREFILL_PACK`, `TF_P5_PREFILL_SOCKET` and `TF_P5_PREFILL_PCI` (the selected GPU’s canonical domain:bus:device.0). Use a fresh owner-only `0700` socket directory and one isolated GPU at `profile_peak`. `TF_P5_PREFILL_SINGLE_STREAM=1` selects the serialized helper path; the default is pipelined.
- Use a single helper per rank-pair boot. Wait for the helper's READY log, not a socket probe: the first client claims the boot. Drain both ranks and retire the helper before starting another boot.
- For wrappers that clear the environment, put the rank flags in the final rank process environment explicitly; exporting them before the wrapper is not enough.
- To roll back, drain, unset the above runtime flags, and restart both ranks with the ordinary helper and ordinary cache namespace. Do not reuse experimental prefix files as baseline files.

## Optional Linux window supervisor

`p14_window.py --help` describes its explicit GPU, pin-script, cgroup and telemetry inputs. Use only on a dedicated, operator-owned test window. Send `BOOT` before each rank/helper boot and `WINDOW` before the first workload. Wait for the corresponding `ready` event. Drain stdout continuously. After a clean teardown, send `END` and require `clean` and exit zero. On any `abort`, EOF or nonzero exit, stop and inspect the machine; only `END` restores the saved settings automatically. A new MES/TLB fault returns 42. Keep telemetry local.
