# Setting up a Bosgame M5 for StrixFold

The Bosgame M5 has the same chip as the boxes StrixFold was measured on, AMD's Ryzen AI Halo developer boxes: an AMD
Ryzen AI Max+ 395 with the Radeon 8060S (gfx1151) and 128 GB of memory. It ships with Windows, though, and its Secure
Boot firmware doesn't trust the kernel the tested boxes run. These steps take a new M5 to the same Linux, kernel and
GPU stack as the tested boxes (see [Tested on](../README.md#tested-on)), with Secure Boot left on.

We set up our own M5s this way in November 2026 and measured a pair of them: see
[Speed on a pair of M5s](#speed-on-a-pair-of-m5s), [Cooling](#cooling) for the fans, and
[The USB4 links](#the-usb4-links) for what the link speed does and doesn't change. If you measure yours, please post
your numbers (see [COMMUNITY-RESULTS.md](COMMUNITY-RESULTS.md)).

**You need:** a USB stick of 1 GB or more with the Debian 13 netinst image for amd64
([cdimage.debian.org](https://cdimage.debian.org/debian-cd/current/amd64/iso-cd/)) written to it, a monitor and a USB
keyboard, an Ethernet cable, and about 30 minutes per box. The monitor and keyboard are needed for steps 1 and 2 and
for the restart in step 6; the rest can be done over SSH.

## 1. BIOS

Turn the box on and tap **Del** to open the setup (AMI Aptio). The labels below are the usual ones; yours may differ
slightly.

| Setting | Where to look | Set to |
|---|---|---|
| UMA Frame Buffer Size (iGPU memory) | Advanced | the smallest value (512M or 1G). Linux gives the GPU its memory instead (step 5) |
| Restore on AC power loss / AC Loss Control | Advanced | Power On (optional; the box starts again after a power cut) |
| Fast Boot | Boot | Disabled, so the box sees the USB stick at start-up |
| Secure Boot | Security | leave it on |

Then go to **Save & Exit**, choose **Save Changes**, and under **Boot Override** pick the entry starting with
"UEFI:" and naming your USB stick.

## 2. Install Debian 13

The box starts the installer from the stick. Choose **Install** (the text installer).

- **Root password:** leave it empty. Your user is then allowed to use `sudo`.
- **Partitioning:** Guided, use entire disk. Pick the internal NVMe disk, not the USB stick. All files in one
  partition. This removes Windows.
- **Software selection:** untick "Debian desktop environment" and "GNOME", and tick **SSH server**.

When it finishes, remove the stick and let the box restart.

## 3. AMD's package repository

The Ryzen AI Halo boxes run Debian 13 with an extra repository, built by Collabora. It carries the kernel, firmware
and ROCm that StrixFold was tested with. The repository is AMD and Collabora's, made for their own boxes; it isn't a
supported path for the M5, though it worked on ours.

Its signing key comes as a small package; check its hash before installing it, then the key itself:

```bash
cd /tmp
wget https://debs.ryai.dev/pool/main/r/ryai-archive-keyring/ryai-archive-keyring_0.2~0.1+1+ge0afb86bvdebian13.1_all.deb
echo "0fcf1e841ae13f85fc5d1e0b836db1260e5fa07ebe1c90ff1836139bb7f49e49  ryai-archive-keyring_0.2~0.1+1+ge0afb86bvdebian13.1_all.deb" | sha256sum -c
sudo apt install gpg ./ryai-archive-keyring_0.2~0.1+1+ge0afb86bvdebian13.1_all.deb
gpg --show-keys /usr/share/keyrings/ryai-archive-keyring.gpg
```

`gpg` must show "Nimbus archive key" with the fingerprint `B83B6BF3716E12EE71BEA0EEDD4539D281C3A637`. If it doesn't,
stop. The keyring package also links the key into `/etc/apt/trusted.gpg.d`, so apt trusts it for every source, not
only the two ryai entries below.

Add the repository:

```bash
sudo tee /etc/apt/sources.list.d/ryai.sources >/dev/null <<'EOF'
Types: deb
URIs: https://debs.ryai.dev/
Suites: rex
Components: main non-free
Signed-By: /usr/share/keyrings/ryai-archive-keyring.gpg
EOF
sudo tee /etc/apt/sources.list.d/ryai-security.sources >/dev/null <<'EOF'
Types: deb
URIs: https://security.ryai.dev/
Suites: rex-security
Components: main
Signed-By: /usr/share/keyrings/ryai-archive-keyring.gpg
EOF
sudo apt update
```

Install only the packages named below: the repository also rebuilds desktop packages you don't need.

## 4. Kernel 7.2.7 and firmware

```bash
sudo apt install linux-image-7.2.7+rex-amd64=7.2.7-1+rex1bvdebian13.1 \
  firmware-amd-graphics=20260519-1~bpo13+1+rex1bvdebian13.1 \
  amd64-microcode=3.20251202.1~bpo13+0+nimbus1bvdebian13.1
sudo apt-mark hold linux-image-7.2.7+rex-amd64 firmware-amd-graphics amd64-microcode
```

The hold keeps the box on the tested stack, but it also stops security updates to these three packages. To take one,
run `sudo apt-mark unhold linux-image-7.2.7+rex-amd64 firmware-amd-graphics amd64-microcode`, upgrade, and hold them
again.

Don't restart yet: with Secure Boot on, the M5 won't start this kernel until step 6.

## 5. Give the GPU 124 GiB

Set the kernel options in `/etc/default/grub` and rebuild the boot menu. The `sed` replaces the whole
`GRUB_CMDLINE_LINUX_DEFAULT` line, which holds only `quiet` after a fresh install:

```bash
sudo sed -i 's/^GRUB_CMDLINE_LINUX_DEFAULT=.*/GRUB_CMDLINE_LINUX_DEFAULT="quiet amdgpu.gttsize=126976 ttm.pages_limit=32505856"/' /etc/default/grub
grep ^GRUB_CMDLINE_LINUX_DEFAULT /etc/default/grub
sudo update-grub
sudo grep -c gttsize /boot/grub/grub.cfg    # a number above 0
```

Also stop the box from going to sleep:

```bash
sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target
```

## 6. Secure Boot: trust the kernel's key

The 7.2.7 kernel is signed with "Collabora Rex secure boot - CA 2026". The Ryzen AI Halo's firmware has that
certificate built in; the M5's doesn't, so it refuses the kernel. Adding the certificate as a Machine Owner Key keeps
Secure Boot on and trusts only this one extra signer. The certificate is taken from the signature on the kernel that
step 4 installed (`linux-image-7.2.7+rex-amd64` depends on `linux-binary-7.2.7+rex-amd64`, which holds the kernel
file), then checked against its known fingerprint:

```bash
sudo apt install sbsigntool mokutil openssl
mkdir -p /tmp/rexca && cd /tmp/rexca
sbattach --detach sig.p7 /usr/lib/modules/7.2.7+rex-amd64/vmlinuz
openssl pkcs7 -inform DER -in sig.p7 -print_certs -out certs.pem
csplit -s -z -f cert- certs.pem '/-----BEGIN CERTIFICATE-----/' '{*}'
for c in cert-*; do openssl x509 -in "$c" -noout -subject 2>/dev/null | grep -q "CA 2026" \
  && openssl x509 -in "$c" -outform DER -out rex-ca.der; done
openssl x509 -inform DER -in rex-ca.der -noout -subject -fingerprint -sha256
echo "301f7c933d86c0d0dd684c2824f589c89bb366e359870798ba3665b361ee36b0  rex-ca.der" | sha256sum -c
```

It must print `subject=CN=Collabora Rex secure boot - CA 2026` and
`sha256 Fingerprint=30:1F:7C:93:3D:86:C0:D0:DD:68:4C:28:24:F5:89:C8:9B:B3:66:E3:59:87:07:98:BA:36:65:B3:61:EE:36:B0`,
the same certificate the Ryzen AI Halo's firmware holds, and `rex-ca.der: OK` (the same hash, of the file). If it doesn't,
stop. Otherwise:

```bash
sudo mokutil --import rex-ca.der   # asks you to make up a one-time password
sudo reboot
```

At the restart a blue **MOK management** screen appears for a few seconds. Press a key, then choose **Enroll MOK →
Continue → Yes**, type the one-time password and choose **Reboot**. If you miss the screen, run `mokutil --import`
again and restart.

The box now starts the new kernel. Check it:

```bash
uname -r                     # 7.2.7+rex-amd64
mokutil --sb-state           # SecureBoot enabled
cat /sys/class/drm/card*/device/mem_info_gtt_total   # 133143986176 (124 GiB)
```

(Turning Secure Boot off in the BIOS would also work, but you lose its protection against a tampered kernel.)

## 7. ROCm 10.0

```bash
sudo apt install amdrocm-core-sdk10.0-gfx1151=10.0.0-4 amdrocm-core10.0-gfx1151=10.0.0-4 \
  therock-gfx1151=10.0+rex1bvdebian13.1
sudo apt-mark hold $(dpkg-query -W -f '${Package}\n' 'amdrocm*') therock-gfx1151
sudo ldconfig
sudo usermod -aG render,video "$USER"
```

Log out and back in (or open a new SSH session) so the new groups apply. Until then the GPU device `/dev/kfd` is
denied and `rocminfo` fails. Then check:

```bash
/opt/rocm/core-10.0/bin/rocminfo | grep -m1 gfx1151
/opt/rocm/core-10.0/bin/hipconfig --version   # 7.15...
/sbin/ldconfig -p | grep libamdhip64.so.7     # => /opt/rocm/lib/libamdhip64.so.7
```

`therock-gfx1151` is small but needed: it registers ROCm's libraries with the system. Without it `rocminfo` still
works, but StrixFold's programs stop with `DriverUnavailable` because they can't load the GPU runtime.

On one M5 we built StrixFold's GPU tests
(`tools/dsv41-hip/zig_build.sh test test-dsv41-hip-host native-hip dsv41-hip-gpu-test`, then
`tools/dsv41-hip/run_gpu_tests.sh`): smoke 14 of 14, ABI 6 of 6, glue 9 of 10. The one failure is expected on this
box: the GPU's timer runs at 100 MHz while ROCm reports 99.81 MHz (the Ryzen AI Halo's timer really runs at 99.81), so
the `clock` check sees about 0.2% more time than the host. The engine uses that rate only for timings and GPU wait
deadlines, so on an M5 they run about 0.2% short.

That's the stack in [Tested on](../README.md#tested-on). From here, link the two boxes with two USB4 cables and
continue at [step 3 of GETTING-STARTED.md](GETTING-STARTED.md#3-link-the-two-boxes). Each M5 has two USB4 ports, so a
pair uses both.

## Speed on a pair of M5s

Two M5s linked by two USB4 cables, DeepSeek V4.1 Flash (the 2.9-bit EXL3 pack), first light's prompts (`first_light.sh`:
a code and a prose reply, then a 1,818-token prompt), drafting on, at the M5's stock power. The Ryzen AI Halo row is the
same test on the boxes StrixFold was measured on.

| Pair | Code | Prose | Prompt reading |
|---|---:|---:|---:|
| Bosgame M5, links at Gen 3 (below) | 70.7 tok/s | 41.1 tok/s | 1,284 tok/s |
| Ryzen AI Halo | 74.5 tok/s | 42.4 tok/s | 1,381 tok/s |

Longer prompts read faster: 1,302 tok/s at 2,952 tokens and 1,476 at 11,594. One chat across the prompt set: 58.2 tok/s.

**Power is the limit, not the link.** The M5's BIOS ships in its Balance power mode (Power Mode Select): 85 W sustained,
with bursts to about 117 W for the first few seconds of each load. Through a long prompt read the GPU sits at the 85 W
limit with its clock pulled down to about 2,170 MHz (about 2,590 MHz while decoding). We raised the limit at runtime to
see what it costs:

| Sustained limit | Decode, sustained | Prompt reading at 11,594 tokens | GPU temperature |
|---|---:|---:|---|
| 85 W (stock) | 74–79 tok/s | 1,446 tok/s | up to about 85 °C |
| 105 W | 80 tok/s | 1,519 tok/s | 100–104 °C after about 2 minutes of load |
| 120 W | 85 tok/s | 1,600 tok/s | 101 °C after a minute, then it throttles |

We went back to stock: the gain is 5–10% and the GPU runs hot without more cooling. The performance power mode, set
through the fan driver, is in [Cooling](#cooling): with the stock fans it was slower than the default mode.

## Cooling

The M5's fans follow a curve in its embedded controller (EC) that is tuned to stay quiet. Under a long load the two CPU
fans stay near 2,120 and 2,360 rpm, and the GPU sits at 84–88 °C at the 85 W limit with its clock at about 2,330 MHz.
The same fans can run at 4,500 rpm and more.

**What we measured.** One M5 pair, in the stock balanced mode and in performance mode, with the same load for 4 minutes
per run (the last run was stopped early): four requests at a time, each a new 360-line log to summarise in 600 tokens,
so every prompt was read cold. Output is the pair's total; the other columns are each box's median over the run's last
2 minutes (sampled every 2 s), with the peak in brackets.

| Fans | Power mode | Output | GPU temperature | GPU clock | Power | Fan 1 / fan 2 |
|---|---|---:|---|---|---:|---|
| Stock | Balanced | 45.7 tok/s | 84 °C (87–88) | 2,330 MHz | 85 W | 2,120 / 2,360 rpm |
| A steeper curve, set through the driver | Balanced | 45.6 tok/s | 86 °C (88–92) | 2,360–2,390 MHz | 85 W | 2,120 / 2,370 rpm |
| The same | Performance | 41.8 tok/s | 95 °C (100) | 2,320 and 2,690 MHz | 120–123 W | 2,850–3,020 / 3,050–3,210 rpm |
| **Boost (below)** | **Balanced** | **47.4 tok/s** | **64–65 °C (69–70)** | **2,510 MHz** | **85 W** | **4,390–4,530 / 4,470–4,510 rpm** |
| Boost | Performance | 52.8 tok/s for 91 s, then stopped | 87 and 94 °C (99 and 102) | 2,740 MHz | 138 W | 4,720 / 4,720 and 2,550 / 4,610 rpm |

- **The EC ignores the fan curve.** On our M5s' BIOS (3.11), the community driver's fan mode, level and curve
  settings don't move the fans: the steeper curve left them where they were. (They ran faster in performance mode
  because the firmware's own curve does.)
- **Boost:** 4% more output than stock, the GPU 20 °C cooler, and 180 MHz more clock, at the same 85 W.
- **Performance mode needs more cooling than the stock fans give.** With them it was 9% slower than balanced: both
  GPUs sat at 95 °C, and one box's clock fell to 2,320 MHz at 123 W. With boost, it gave 11% more than balanced with
  boost (52.8 against 47.4 tok/s), but only for 91 s from the start of the load: our test stops a run when a GPU holds
  95 °C for 30 s, and this one did. In this mode the EC also took fan 1 back on one box (2,550 rpm, against 4,610 for
  its fan 2).
- We run balanced with boost. Over two hours of use afterwards (13 November, a reading every 10 s), the four M5s'
  GPUs peaked at 73–84 °C, with no reading at 90 °C or above, and their median clock while busy was 2,420–2,560 MHz.
  For comparison, our Ryzen AI Halo pair on its performance profile (about 120–130 W while busy) ran at 2,730–2,760 MHz
  but peaked at 97 and 100 °C, with 3% and 12% of its readings at 90 °C or above.

**How boost works.** The M5 is built on Sixunited's AXB35-02 board, with an ITE IT5570 EC. Besides the curve, the EC
has a duty override for each CPU fan: register `0x33` for fan 1 and `0x34` for fan 2. Writing `0x80` plus a percentage
sets that fan's duty; writing `0x00` hands the fan back to the firmware. These registers were found in the board's ACPI
tables by [nathanmarlor/strix-halo-fan-control](https://github.com/nathanmarlor/strix-halo-fan-control).

- **The driver:** our change to the community EC driver
  [cmetz/ec-su_axb35-linux](https://github.com/cmetz/ec-su_axb35-linux) adds `/sys/class/ec_su_axb35/fan1/duty` and
  `fan2/duty`: `auto`, or 0 to 100. It's offered upstream as
  [cmetz/ec-su_axb35-linux#40](https://github.com/cmetz/ec-su_axb35-linux/pull/40); until it's merged, build the PR's
  branch.
- **The curve:** [tools/m5-fans/m5-fan-boost](../tools/m5-fans/m5-fan-boost) sets both fans once a second from the EC's
  temperature: below 45 °C 50%, below 50 °C 60%, below 55 °C 70%, below 60 °C 85%, below 65 °C 95%, and 100% above
  that or when the temperature can't be read. It writes the duty again every 5 s, since the firmware can take a fan
  back, and hands both fans back to the firmware when it stops. Fan 3, the system fan, is left to the firmware. (Our
  runs above used the same curve run inside the driver; the script does the same from user space.)

If you'd rather not build a module at all, nathanmarlor's script drives the same registers from user space, off the GPU
and CPU temperatures. We haven't measured it.

**Setting it up**, with the driver from #40. With Secure Boot on, the kernel loads the module only
if it is signed with a key it trusts, so first make your own key and enrol it the way step 6 enrolled the kernel's
certificate:

```bash
cat /sys/class/dmi/id/board_name   # AXB35-02; on any other board, stop
sudo apt install build-essential linux-headers-7.2.7+rex-amd64
openssl req -new -x509 -newkey rsa:2048 -nodes -days 3650 -subj "/CN=my module key/" -keyout MOK.priv -outform DER -out MOK.der
sudo mokutil --import MOK.der      # restart and enrol it at the blue MOK screen, as in step 6
```

Keep `MOK.priv` private: your kernel will load any module it signs. Then, in the driver's folder, build, sign and load
it, and turn boost on:

```bash
make
/usr/src/linux-headers-$(uname -r)/scripts/sign-file sha256 MOK.priv MOK.der ec_su_axb35.ko
sudo install -D -m 644 ec_su_axb35.ko /usr/local/lib/ec_su_axb35/ec_su_axb35.ko
sudo insmod /usr/local/lib/ec_su_axb35/ec_su_axb35.ko
cat /sys/class/ec_su_axb35/fan1/duty   # "auto": the driver has the duty override
```

Then the curve, from this repository, as a service that loads the driver and runs the script at every start:

```bash
sudo install -m 755 tools/m5-fans/m5-fan-boost /usr/local/sbin/m5-fan-boost
sudo install -m 644 tools/m5-fans/m5-fans.service /etc/systemd/system/m5-fans.service
sudo systemctl enable --now m5-fans.service
cat /sys/class/ec_su_axb35/fan1/rpm /sys/class/ec_su_axb35/fan2/rpm   # about 4,500 under load
```

The fans are louder: about 4,500 rpm under load, and 50% even when idle. The driver writes to the EC; a register that
other EC firmware uses differently could do something else, so use it only on the AXB35-02 board.

## The USB4 links

StrixFold talks between the two boxes over TCP on Linux's USB4 networking (`thunderbolt_net`, an IP link per cable), not
RDMA. Two users who ran StrixFold over ConnectX RDMA cards instead saw about +2% (ConnectX-4 Lx) and one chat going from
60 to 63 tok/s (ConnectX-6), with prompt reading unchanged ([issue #2](https://github.com/Shoestring-dev/StrixFold/issues/2)).

**The M5's links come up at Gen 2.** With the BIOS ours have (AMI 3.11), every USB4 cable between two M5s trains at
10 Gb/s per lane (Gen 2), where the same cables between two Ryzen AI Halos run at 20 (Gen 3). One end of each link
never offers Gen 3. Unplugging *both* ends of a cable for about ten seconds and plugging them back in brings it up at
Gen 3 (it took two tries on one of ours); a restart puts it back to Gen 2. `cat /sys/bus/thunderbolt/devices/*/rx_speed`
shows the speed of each link.

**Gen 3 alone doesn't move more data.** A single TCP stream stayed at about 9 Gb/s per cable (19 Gb/s on both) at either
speed. AMD's firmware has a host-to-host setting that lifts this ("USB4 H2H Enhancement"); it is off in our M5s' BIOS
and not shown in its menus. We turn it on from Linux with a small kernel module (optional and advanced:
[The host-to-host setting](#optional-the-host-to-host-setting)). With it, one cable carried 30 Gb/s and both 51 Gb/s.

**What 2.7 times the bandwidth did to StrixFold** (same build and settings, stock power, Gen 2 links before, Gen 3 with
the host-to-host setting after):

| | Gen 2, 19 Gb/s | Gen 3 + host-to-host, 51 Gb/s | Change |
|---|---:|---:|---:|
| Code | 70.0 tok/s | 70.7 tok/s | +1% |
| Prose | 40.2 tok/s | 41.1 tok/s | +2% |
| One chat, prompt set | 56.3 tok/s | 58.2 tok/s | +3% |
| Prompt reading, 2,952 tokens | 1,230 tok/s | 1,302 tok/s | +6% |
| Prompt reading, 11,594 tokens | 1,393 tok/s | 1,476 tok/s | +6% |

Decode exchanges small messages (about 100 KB) between the boxes at each step, so the link costs latency, not bandwidth:
a few percent of each token's time. Don't chase link speed; do keep both cables (next).

**Keep both cables.** On one cable (`TP_STRIPE` empty, `COLL_PROXY_STRIPE_KIB=0`) the same pair lost 6–7% decode and
14–16% prompt reading, run before and after a two-cable run that matched within 0.5%:

| | Two cables | One cable |
|---|---:|---:|
| Code, median of 5 | 82.1 tok/s | 76.4 tok/s |
| Prose | 41.2 tok/s | 39.3 tok/s |
| Prompt reading, 1,818 tokens | 1,298 tok/s | 1,085 tok/s |
| Prompt reading, 11,594 and 23,406 tokens | about 1,440 tok/s | about 1,245 tok/s |

That isn't the cable's bandwidth: one cable still carries about 30 Gb/s. Each cable gets its own proxy thread on the CPU,
and one thread moves about 1.6 GB/s; with two cables the 16 KiB stripe also splits the drafting's gathers between them. (These two
columns are a later build than the tables above, which is why the decode numbers are higher.)

### Keep the USB4 controllers awake

Linux lets idle USB4 controllers and routers sleep. On one of our M5s that meant it didn't notice its partner coming
back after the partner restarted, and the link stayed down until this box was restarted too. We now keep them awake on
both boxes, at every start (the service in the next section does this, or run these lines from a boot script of your
own):

```bash
for f in /sys/bus/pci/drivers/thunderbolt/0000:*/power/control /sys/bus/thunderbolt/devices/[0-9]-0/power/control; do
  echo on | sudo tee "$f" >/dev/null
done
```

### Optional: the host-to-host setting

This is advanced and optional. With the links at Gen 3, it lifted one TCP stream (iperf3) from 8.8 to 30.2 Gb/s per
cable, and both cables together from 19 to 51.4 Gb/s. For StrixFold that was +1–2% decode and +6% prompt reading (the
table above): decode is limited by latency, not bandwidth.

Bosgame's BIOS 1.10 (4 November 2026) carries the setting (`FchHNUsb4H2HEnhanceEnable` in AMD's code); we haven't
installed it. On our BIOS, a small kernel module sends the message BIOS 1.10 sends at start-up: SMU message `0x2C` (USB
config update), once for each of the two USB4 routers. The routers read it only while they start, so applying it
means:

1. stop the model on the pair;
2. unload `thunderbolt_net` and `thunderbolt`;
3. load the module (it sends the message; unload it again straight away);
4. reset both USB4 controllers through ACPI (`0000:c5:00.5` and `0000:c5:00.6` on the M5);
5. load the drivers back. The cables drop for about 10–20 s.

A restart loses it, so it has to be applied again at every start. The module's source, a script that does these steps
(it runs only on an AXB35-02 board or a GMKtec EVO-X2, and only loads a module whose SHA-256 you've pinned) and a service that applies it at
boot are in [tools/m5-usb4/](../tools/m5-usb4/README.md), with build, signing and install steps.

**The risk.** The module talks to the chip's system management unit (SMU) through the mailbox the BIOS uses. It sends a
test message first and stops if the answer isn't the expected one, but a wrong message to the SMU can hang the box
until a power cycle. On another board, or another BIOS, the router numbers it uses may be wrong. Under full load the
faster link also drops a few packets (the `thunderbolt` interfaces' RX missed counter rose by about 1.2% of packets in
iperf3, with TCP retransmits). We use it on our own M5s; if you'd rather not, the links work without it.

## If something goes wrong

- **The box doesn't see the USB stick:** Fast Boot is still on, or the stick is in a front port; try a rear USB-A port.
- **It starts Windows instead of the installer:** use Boot Override (step 1) rather than changing the boot order.
- **`DriverUnavailable` from StrixFold's programs:** `therock-gfx1151` is missing, or run `sudo ldconfig` (step 7).
- **The GPU shows about 62 GiB instead of 124:** the options from step 5 aren't in the boot menu. Run
  `sudo update-grub` again and restart.
- **The USB4 links show 10 Gb/s (Gen 2):** unplug both ends of each cable, wait about ten seconds, plug them back in
  ([The USB4 links](#the-usb4-links)). It is slower but works.
- **The GPU sits at 85 °C or more under load:** the stock fan curve; see [Cooling](#cooling).
- **A box doesn't see its partner after the partner restarts:** keep the USB4 controllers awake
  ([Keep the USB4 controllers awake](#keep-the-usb4-controllers-awake)), or restart this box too.
- **"bad shim signature" or the kernel won't start:** the certificate isn't enrolled. In the GRUB menu choose
  **Advanced options** and the Debian kernel, then repeat step 6.
