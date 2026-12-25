#!/bin/bash
# test_m5_usb4.sh: m5-usb4 finds the two USB4 controllers by PCI ID, whatever their addresses, resets only those, and
# stops before unloading the driver when something is off. Host only: a copy of the script with its /sys paths pointed
# at a scratch folder and modprobe, insmod and the rest replaced by stubs; it touches nothing on this machine.
# Run: tools/m5-usb4/test_m5_usb4.sh (exit 0 when every case passes).
set -u
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
pass=0 fail=0

mkdir -p "$tmp/bin"
for c in modprobe insmod rmmod; do printf '#!/bin/bash\necho "%s $*" >>"%s/calls"\n' "$c" "$tmp" >"$tmp/bin/$c"; done
printf '#!/bin/bash\necho root:644\n' >"$tmp/bin/stat"
printf '#!/bin/bash\necho "cafe  $1"\n' >"$tmp/bin/sha256sum"
printf '#!/bin/bash\nexit 0\n' | tee "$tmp/bin/sleep" >"$tmp/bin/ifup"
printf '#!/bin/bash\ncat "%s/dmesg"\n' "$tmp" >"$tmp/bin/dmesg"
chmod +x "$tmp/bin/"*

# device ADDRESS VENDOR DEVICE [DOMAIN PARTNER]: one PCI function, with a cable's partner on it when given
device() {
  local d=$tmp/sys/bus/pci/devices/$1
  mkdir -p "$d/power"
  echo "$2" >"$d/vendor"; echo "$3" >"$d/device"; echo "acpi pm" >"$d/reset_method"; echo untouched >"$d/reset"
  echo auto >"$d/power/control"; echo active >"$d/power/runtime_status"
  [ $# -ge 4 ] || return 0
  mkdir -p "$tmp/sys/bus/pci/drivers/thunderbolt/$1" "$d/domain$4/$4-0/$4-0:2.1"
  [ $# -ge 5 ] || return 0
  local p=$d/domain$4/$4-0/$4-2
  mkdir -p "$p/$4-2.0"; echo "$5" >"$p/device_name"; echo "20.0 Gb/s" >"$p/rx_speed"; echo 2 >"$p/rx_lanes"
  ln -s "$p" "$tmp/sys/bus/thunderbolt/devices/$4-2"
}

# chip ANSWER ANSWER: what the module logs for the two routers (a real M5's lines)
chip() {
  echo "[    1.000000] bos_usb4h2h: SMU test message: response 0x1, arg0 0x1234 -> 0x1235 (expect 0x1235)" >"$tmp/dmesg"
  echo "[    1.000000] bos_usb4h2h: router 0x1500003: USB config update 0xD44EC mask 0xC000 value 0xc000 -> response $1, args back 000d44ec" >>"$tmp/dmesg"
  echo "[    1.000000] bos_usb4h2h: router 0x1700003: USB config update 0xD44EC mask 0xC000 value 0xc000 -> response $2, args back 000d44ec" >>"$tmp/dmesg"
}

# box BOARD: start a fresh fake machine
box() {
  chip 0x1 0x1
  rm -rf "$tmp/sys"; : >"$tmp/calls"
  mkdir -p "$tmp/sys/class/dmi/id" "$tmp/sys/bus/thunderbolt/devices"
  echo "$1" >"$tmp/sys/class/dmi/id/board_name"
  sed -e "s#/sys/#$tmp/sys/#g" -e "s#^PATH=.*#PATH=$tmp/bin:$PATH#" -e 's/^SHA=.*/SHA=cafe/' "$here/m5-usb4" >"$tmp/m5-usb4"
}
run() { out=$(bash "$tmp/m5-usb4" "$@" 2>&1); rc=$?; }
was_reset() { [ "$(cat "$tmp/sys/bus/pci/devices/$1/reset")" = 1 ]; }
check() {  # check NAME CONDITION...
  local name=$1; shift
  if "$@"; then pass=$((pass + 1)); else fail=$((fail + 1)); printf 'FAIL %s (exit %s)\n%s\n' "$name" "$rc" "$out"; fi
}
has() { case "$out" in *"$1"*) return 0 ;; *) return 1 ;; esac; }
ok() { [ "$rc" = 0 ]; }
refused() { [ "$rc" = 2 ] && has "$1" && [ ! -s "$tmp/calls" ]; }

box AXB35-02
device 0000:c5:00.5 0x1022 0x158d 0 node1; device 0000:c5:00.6 0x1022 0x158e 1 node1
run status
check "M5 status" ok
check "M5 cable 0" has "cable 0: node1 20.0 Gb/s x2"
check "M5 cable 1" has "cable 1: node1 20.0 Gb/s x2"
run h2h
check "M5 h2h" ok
check "M5 resets both" eval 'was_reset 0000:c5:00.5 && was_reset 0000:c5:00.6'
check "reset_method put back" [ "$(cat "$tmp/sys/bus/pci/devices/0000:c5:00.5/reset_method")" = "acpi pm" ]
check "driver out, module in and out, driver back" [ "$(head -5 "$tmp/calls" | cut -d' ' -f1-3 | sed "s#$tmp##; s# /usr.*##" | tr '\n' ';')" = \
  "modprobe -r thunderbolt_net;insmod;rmmod bos_usb4h2h;modprobe thunderbolt;modprobe thunderbolt_net;" ]

# the second EVO-X2 of issue #145: controllers at c7:00.5/.6, and its sound chip at c5:00.6
box GMKtec
device 0000:c5:00.6 0x1022 0x15e3
device 0000:c7:00.5 0x1022 0x158d 0 node0; device 0000:c7:00.6 0x1022 0x158e 1
run status
check "EVO-X2 cable 0" has "cable 0: node0 20.0 Gb/s x2"
check "EVO-X2 cable 1 unplugged" has "cable 1: no partner"
run h2h
check "EVO-X2 h2h" ok
check "EVO-X2 resets both" eval 'was_reset 0000:c7:00.5 && was_reset 0000:c7:00.6'
check "EVO-X2 leaves the sound chip alone" eval '! was_reset 0000:c5:00.6'

box SHWSA
device 0000:c5:00.5 0x1022 0x158d 0; device 0000:c5:00.6 0x1022 0x158e 1
run h2h; check "another board" refused "not an AXB35-02"

box GMKtec
device 0000:c5:00.5 0x1022 0x1234 0; device 0000:c5:00.6 0x8086 0x158e 1
run h2h; check "a GMKtec box without these controllers" refused "found neither"

box AXB35-02
device 0000:c5:00.5 0x1022 0x158d 0 node1
run h2h; check "one controller missing: no h2h" refused "found: 0000:c5:00.5"
run awake; check "one controller missing: awake still works" eval 'ok && [ "$(cat "$tmp/sys/bus/pci/devices/0000:c5:00.5/power/control")" = on ]'

box AXB35-02
device 0000:c5:00.5 0x1022 0x158d 0 node1; device 0000:c5:00.6 0x1022 0x158e 1 node1
echo pm >"$tmp/sys/bus/pci/devices/0000:c5:00.6/reset_method"
run h2h; check "no ACPI reset: refused with the driver still loaded" refused "0000:c5:00.6 has no ACPI reset"

m5() { box AXB35-02; device 0000:c5:00.5 0x1022 0x158d 0 node1; device 0000:c5:00.6 0x1022 0x158e 1 node1; }
none_reset() { ! was_reset 0000:c5:00.5 && ! was_reset 0000:c5:00.6; }
driver_back() { [ "$(tail -2 "$tmp/calls" | tr '\n' ';')" = "modprobe thunderbolt;modprobe thunderbolt_net;" ] && grep -q '^rmmod bos_usb4h2h' "$tmp/calls"; }

m5; chip 0x1 0xfe
run h2h; check "a refused message: no reset, driver back" eval '[ "$rc" = 2 ] && has "did not accept" && none_reset && driver_back'
m5; : >"$tmp/dmesg"
run h2h; check "no word from the module: no reset, driver back" eval '[ "$rc" = 2 ] && has "did not accept" && none_reset && driver_back'

m5; echo "Fast Disk" >"$tmp/sys/bus/pci/devices/0000:c5:00.6/domain1/1-0/1-2/device_name"
echo 1 >"$tmp/sys/bus/pci/devices/0000:c5:00.6/domain1/1-0/1-2/authorized"
run h2h; check "a disk on a port: refused with the driver still loaded" refused "Fast Disk is plugged into 0000:c5:00.6"

m5; rm "$tmp/sys/bus/pci/devices/0000:c5:00.6/reset"; mkdir "$tmp/sys/bus/pci/devices/0000:c5:00.6/reset"  # writing to it fails
run h2h; check "a failed reset: reset_method and driver back" eval '[ "$rc" != 0 ] && driver_back && [ "$(cat "$tmp/sys/bus/pci/devices/0000:c5:00.6/reset_method")" = "acpi pm" ]'

echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
