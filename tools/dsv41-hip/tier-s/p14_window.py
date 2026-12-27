#!/usr/bin/env python3
"""Host-side P14 supervisor (root, with a trusted Tier S r9-pin.sh).

Run: python3 -B p14_window.py --telemetry NEW_JSONL_PATH
Keep one instance and both pipes open across all rank boots and idle gaps.
Send a line BOOT before *each* rank/helper boot and WINDOW before the first
workload window. Wait for {"event":"ready","for":"BOOT"} (or "WINDOW") before
proceeding. After the workload and its teardown finish cleanly, send END
and wait for {"event":"clean"} and exit 0. BOOT means a rank/helper boot on
this host, not an OS reboot. Send one command at a time.

Drain stdout continuously on a separate reader, even while work is active.
Keep the ready records as per-boot pin evidence. Any {"event":"abort",...}, pipe loss, or nonzero exit means stop the run,
with no retry. A new kernel fault yields reason=kernel_fault, the original
message and journal cursor, and exit 42; other supervisor errors exit 1.
Only END restores saved settings; EOF, interruption and errors do not.
Telemetry is private JSONL, separate from the control pipe, at nominal 1 Hz
from the first successful pin. A level drift aborts rather than repinning
an active run. Unavailable counters are null, not zero.
"""

import argparse
from collections.abc import Callable, Iterable, Iterator
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from queue import Queue
import re
import signal
import subprocess
import sys
from threading import Event, Lock, Thread
import time
from typing import TextIO


BDF = '0000:05:00.0'
PEAK = 'profile_peak'
PIN = Path('/usr/local/libexec/tier-s/r9-pin.sh')
CGROUP = Path('/sys/fs/cgroup/system.slice/tier-s-helper.service')
INTERVAL = 1.0
# Stop at the first new MES/TLB line, even without a known failure suffix.
KERNEL_FAULT = re.compile(r'(?<![a-z0-9])(?:MES|TLBS?)(?![a-z0-9])', re.IGNORECASE)


def read(path: Path) -> str:
    return path.read_text().strip()


def optional_read(path: Path) -> str | None:
    try:
        return read(path)
    except (FileNotFoundError, ProcessLookupError):
        return None


def check_stopped(stop: Event) -> None:
    if stop.is_set():
        raise RuntimeError('supervisor stopped')


def emit(stream: TextIO, event: dict) -> None:
    stream.write(json.dumps(event, separators=(',', ':')) + '\n')
    stream.flush()


def raw_lines(fd: int) -> Iterator[str]:
    # A daemon blocked on buffered stdin can hang or crash interpreter shutdown.
    pending = b''
    while chunk := os.read(fd, 8192):
        *lines, pending = (pending + chunk).split(b'\n')
        for line in lines:
            yield line.decode('utf-8')
    if pending:
        yield pending.decode('utf-8')


class Host:
    def __init__(self, bdf: str = BDF, pin: Path = PIN, cgroup: Path = CGROUP) -> None:
        self.bdf = bdf
        self.pin_script = pin
        self.device = Path('/sys/bus/pci/devices') / bdf
        self.level = self.device / 'power_dpm_force_performance_level'
        self.proc = Path('/proc')
        self.kfd = Path('/sys/class/kfd/kfd/proc')
        self.cgroup = cgroup
        self.pin_child: subprocess.Popen[str] | None = None
        self.pin_lock = Lock()
        self.pin_note = ''

    def snapshot(self) -> dict[Path, str]:
        # Match the volatile files r9-pin.sh writes. Restore the GPU level last.
        return {path: read(path) for path in [*self.controls(), self.level]}

    def controls(self) -> list[Path]:
        gpu = self.device.resolve(strict=True)
        audio = self.device.with_name(self.bdf[:-1] + '1') / 'power/control'
        controls = [audio] + [p / 'power/control' for p in (gpu, *gpu.parents)
                              if p.name.startswith(self.bdf[:5])]
        return [path for path in controls if os.access(path, os.W_OK)]

    def stop_pin(self) -> None:
        with self.pin_lock:
            if self.pin_child is not None and self.pin_child.returncode is None:
                try:
                    os.killpg(self.pin_child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    def run_pin(self, stop: Event, *args: str) -> tuple[int, str]:
        with self.pin_lock:
            check_stopped(stop)
            child = self.pin_child = subprocess.Popen(
                ['/usr/bin/bash', '--', str(self.pin_script), *args], stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, start_new_session=True)
        try:
            output, _ = child.communicate(timeout=15)
            return child.returncode, output
        except subprocess.TimeoutExpired:
            self.stop_pin()
            child.wait(timeout=1)
            raise
        finally:
            with self.pin_lock:
                self.pin_child = None

    def pin(self, stop: Event) -> None:
        # show may exit 1 if the previous performance level is not peak.
        _, show = self.run_pin(stop, 'show')
        if not show.startswith(f'r9-pin: {self.bdf} driver=amdgpu level='):
            raise RuntimeError(f'r9-pin.sh did not identify amdgpu at {self.bdf}: {show.strip()}')
        status, output = self.run_pin(stop)
        check_stopped(stop)
        if status or read(self.level) != PEAK:
            raise RuntimeError(f'{PEAK} not confirmed at {self.bdf}: {output.strip()}')
        self.pin_note = output.strip()
        for path in self.controls():
            check_stopped(stop)
            if read(path) != 'on':
                raise RuntimeError(f'r9-pin.sh did not set {path} to on')

    def restore(self, original: dict[Path, str], stop: Event) -> None:
        for path, value in original.items():
            check_stopped(stop)
            if read(path) == value:
                continue
            check_stopped(stop)
            path.write_text(value + '\n')
            check_stopped(stop)
            if read(path) != value:
                raise RuntimeError(f'could not restore {path} to {value}')

    def sample(self, stop: Event) -> dict:
        check_stopped(stop)
        level = read(self.level)
        check_stopped(stop)
        try:
            pci = subprocess.run(['lspci', '-Dvv', '-s', self.bdf], capture_output=True,
                                 text=True, check=True, timeout=0.75).stdout
            match = re.search(r'^[ \t]*LnkSta:[ \t]*(.+)$', pci, re.MULTILINE)
            link = match[1] if match else None
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
            link = None
        evicted = {}
        for path in self.kfd.glob('[0-9]*/stats_*/evicted_ms'):
            check_stopped(stop)
            value = optional_read(path)
            if value is not None:
                evicted.setdefault(path.parent.parent.name, {})[path.parent.name] = int(value)
        memory = optional_read(self.cgroup / 'memory.stat')
        charges = {key: optional_read(self.cgroup / key) for key in ('memory.current', 'memory.peak')}
        rss = {}
        members = optional_read(self.cgroup / 'cgroup.procs') or ''
        for pid in members.split():
            proc = self.proc / pid
            if optional_read(proc / 'comm') == 'helper':
                status = optional_read(proc / 'status') or ''
                match = re.search(r'^VmRSS:\s+(\d+)\s+kB$', status, re.MULTILINE)
                if match:
                    rss[pid] = int(match[1])
        return {
            'level': level, 'lnksta': link, 'evicted_ms': evicted,
            'helper_rss_kib': rss or None,
            'helper_cgroup_bytes': {key: int(value) if value else None for key, value in charges.items()},
            'helper_memory_stat': ({key: int(value) for key, value in
                                    (line.split() for line in memory.splitlines())}
                                   if memory is not None else None),
        }


def supervise(host: Host, commands: Iterable[str], journal: Iterable[str],
              control: TextIO, sample_out: Callable[[dict], None], since_us: int = 0) -> int:
    events: Queue[tuple[str, str | None]] = Queue()
    stop = Event()
    stop_samples = Event()
    fault: dict[str, str | None] = {}

    def worker(action: Callable[[], None]) -> Thread:
        def run() -> None:
            try:
                action()
            except Exception as exc:
                if not stop.is_set():
                    stop.set()
                    events.put(('error', str(exc)))

        thread = Thread(target=run, daemon=True)
        thread.start()
        return thread

    def follow() -> None:
        for line in journal:
            record = json.loads(line)
            if int(record.get('__MONOTONIC_TIMESTAMP', 0)) < since_us:
                continue
            message = record.get('MESSAGE', '')
            if isinstance(message, list):  # journalctl JSON encodes non-UTF-8 as bytes.
                message = bytes(message).decode('utf-8', errors='replace')
            if KERNEL_FAULT.search(message):
                fault.update(message=message, cursor=record.get('__CURSOR'))
                stop.set()
                events.put(('fault', None))
                return
        raise RuntimeError('kernel journal follower closed')

    def read_commands() -> None:
        for command in commands:
            events.put(('command', command.strip()))
            if command.strip() == 'END':
                return
        raise RuntimeError('W61 command pipe closed without END')

    def sample_loop() -> None:
        due = time.monotonic()
        while not stop_samples.is_set() and not stop.is_set():
            ts = datetime.now(timezone.utc).isoformat(timespec='milliseconds')
            sample = host.sample(stop)
            if sample['level'] != PEAK:
                raise RuntimeError(f'GPU level changed to {sample["level"]!r}')
            sample_out({'ts': ts, 'mono_ns': time.monotonic_ns(), **sample})
            due += INTERVAL
            now = time.monotonic()
            if due < now:
                due += (int((now - due) / INTERVAL) + 1) * INTERVAL
            stop_samples.wait(due - now)

    original = None
    sampler = None
    pending = None
    window_started = False
    boot = 0

    def prepare(stage: str) -> None:
        nonlocal original
        check_stopped(stop)
        if original is None:
            original = host.snapshot()
        host.pin(stop)
        check_stopped(stop)
        events.put(('ready', stage))

    def finish() -> None:
        stop_samples.set()
        if sampler is not None:
            sampler.join()
        if original is not None:
            host.restore(original, stop)
        events.put(('clean', None))

    worker(follow)
    worker(read_commands)
    try:
        while True:
            kind, data = events.get()
            if kind == 'fault':
                emit(control, {'event': 'abort', 'reason': 'kernel_fault', **fault})
                return 42
            if fault or (stop.is_set() and kind != 'error'):
                continue  # Prefer a latched kernel fault over queued work.
            if kind == 'command':
                if pending is not None:
                    kind, data = 'error', 'send one command at a time'
                elif data == 'BOOT' or (data == 'WINDOW' and original is not None
                                        and not window_started):
                    pending = data
                    worker(lambda stage=data: prepare(stage))
                elif data == 'END' and original is not None:
                    pending = data
                    worker(finish)
                else:
                    kind, data = 'error', f'unexpected W61 command: {data!r}'
            if kind == 'ready':
                pending = None
                window_started |= data == 'WINDOW'
                if sampler is None:
                    sampler = worker(sample_loop)
                boot += int(data == 'BOOT')
                emit(control, {'event': 'ready', 'for': data, 'boot': boot, 'level': PEAK,
                               'mono_ns': time.monotonic_ns(), 'pin': host.pin_note})
            elif kind == 'clean':
                emit(control, {'event': 'clean'})
                return 0
            elif kind == 'error':
                emit(control, {'event': 'abort', 'reason': 'supervisor_error', 'message': data})
                return 1
    finally:
        stop.set()
        stop_samples.set()


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--telemetry', required=True, type=Path, metavar='NEW_JSONL_PATH')
    parser.add_argument('--gpu-bdf', default=BDF, help='isolated GPU PCI address (default %(default)s)')
    parser.add_argument('--pin-script', default=PIN, type=Path,
                        help='trusted root-owned r9-pin.sh (default %(default)s)')
    parser.add_argument('--helper-cgroup', default=CGROUP, type=Path,
                        help='helper cgroup directory (default %(default)s)')
    args = parser.parse_args(argv)
    if not re.fullmatch(r'[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.0', args.gpu_bdf):
        parser.error('--gpu-bdf requires a canonical lowercase PCI address for GPU function 0')
    return args


def main() -> int:
    args = parse_args(sys.argv[1:])
    host = Host(args.gpu_bdf, args.pin_script, args.helper_cgroup)
    journal = None
    try:
        if os.geteuid() != 0:
            raise RuntimeError('run as root on the rank host')
        # Unbuffered output keeps shutdown off the telemetry disk/flush path.
        with open(args.telemetry, 'xb', buffering=0,
                  opener=lambda path, flags: os.open(path, flags, 0o600)) as telemetry:
            # Replay from a bounded start timestamp instead of a bare -n0 follow:
            # that would lose kernel messages emitted while journalctl initializes.
            since_us = time.clock_gettime_ns(time.CLOCK_MONOTONIC) // 1000
            since = f'@{int(time.time()) - 1}'
            journal = subprocess.Popen(
                ['journalctl', '-k', '-b', '--since', since, '-n', 'all', '-f',
                 '--no-pager', '-o', 'json'], stdout=subprocess.PIPE, bufsize=0)
            assert journal.stdout is not None

            def write_sample(event: dict) -> None:
                line = (json.dumps(event, separators=(',', ':')) + '\n').encode('utf-8')
                if telemetry.write(line) != len(line):
                    raise OSError('short telemetry write')

            return supervise(host, raw_lines(sys.stdin.fileno()),
                             raw_lines(journal.stdout.fileno()), sys.stdout, write_sample, since_us)
    except (OSError, RuntimeError, KeyboardInterrupt) as exc:
        emit(sys.stdout, {'event': 'abort', 'reason': 'supervisor_error', 'message': str(exc)})
        return 1
    finally:
        host.stop_pin()
        if journal is not None:
            journal.kill()
            try:
                journal.wait(timeout=1)
            except subprocess.TimeoutExpired:
                print('journalctl did not exit after SIGKILL', file=sys.stderr)


if __name__ == '__main__':
    sys.exit(main())