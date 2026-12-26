"""Offline tests for the W61-facing supervisor and host read boundaries."""

import io
import json
import queue
import subprocess
import threading
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import p14_window as window

FIXTURE_BDF = '000a:bc:1f.0'


class Lines:
    def __init__(self):
        self.pending = queue.Queue()

    def send(self, line):
        self.pending.put(line + '\n')

    def __iter__(self):
        while (line := self.pending.get(timeout=3)) is not None:
            yield line


class Output(io.StringIO):
    def __init__(self):
        super().__init__()
        self.events = queue.Queue()

    def write(self, value):
        self.events.put(json.loads(value))
        return super().write(value)


class FakeHost:
    def __init__(self):
        self.level = 'auto'
        self.pins = []
        self.pin_note = 'fixture pin'
        self.restored = []
        self.sampled = threading.Event()
        self.release_sample = threading.Event()

    def snapshot(self):
        return {'level': self.level, 'bridge': 'auto'}

    def pin(self, stop):
        self.pins.append(self.level)
        self.level = 'profile_peak'

    def sample(self, stop):
        self.sampled.set()
        self.release_sample.wait(3)
        return {'level': self.level, 'evicted_ms': {}}

    def restore(self, original, stop):
        self.restored.append(original)
        self.level = original['level']


class SupervisorTest(unittest.TestCase):
    def start(self, host):
        commands, journal, out = Lines(), Lines(), Output()
        telemetry, result = Output(), []
        thread = threading.Thread(target=lambda: result.append(window.supervise(
            host, commands, journal, out, lambda record: window.emit(telemetry, record),
            since_us=100)), daemon=True)
        thread.start()
        self.addCleanup(host.release_sample.set)
        self.addCleanup(journal.pending.put, None)
        self.addCleanup(commands.pending.put, None)
        return commands, journal, out.events, telemetry, thread, result

    def test_pin_before_each_boot_and_first_window_restore_once_on_end(self):
        host = FakeHost()
        host.release_sample.set()
        commands, _, events, telemetry, thread, result = self.start(host)
        for stage, boot in [('BOOT',1), ('WINDOW',1), ('BOOT',2)]:
            commands.send(stage)
            response = events.get(timeout=2)
            self.assertEqual((response['event'], response['for'], response['boot'], response['level']),
                             ('ready', stage, boot, 'profile_peak'))
            self.assertEqual(host.level, 'profile_peak')
        samples = [telemetry.events.get(timeout=2) for _ in range(2)]
        first, second = (datetime.fromisoformat(sample['ts']) for sample in samples)
        self.assertAlmostEqual((second - first).total_seconds(), 1.0, delta=0.2)
        self.assertEqual(host.restored, [])
        commands.send('END')
        self.assertEqual(events.get(timeout=2), {'event': 'clean'})
        thread.join(2)
        self.assertEqual(result, [0])
        self.assertEqual(host.pins, ['auto', 'profile_peak', 'profile_peak'])
        self.assertEqual(host.restored, [{'level': 'auto', 'bridge': 'auto'}])
        sample = json.loads(telemetry.getvalue().splitlines()[0])
        self.assertTrue(sample['ts'].endswith('+00:00'))
        self.assertEqual(sample['level'], 'profile_peak')

    def test_first_journal_fault_exits_while_telemetry_is_blocked(self):
        host = FakeHost()
        commands, journal, events, _, thread, result = self.start(host)
        commands.send('BOOT')
        self.assertEqual(events.get(timeout=2)['event'], 'ready')
        self.assertTrue(host.sampled.wait(2))
        first = f'amdgpu {FIXTURE_BDF}: MES(1) unexpected response'
        for index, (timestamp, message) in enumerate([
            (99, 'amdgpu: old TLB flush timeout'),
            (100, 'acpi: firmware tables loaded'),
            (101, first), (102, 'amdgpu: TLB flush timeout'),
        ]):
            journal.send(json.dumps({'MESSAGE': message, '__CURSOR': f's={index}',
                                     '__MONOTONIC_TIMESTAMP': str(timestamp)}))
        event = events.get(timeout=1)
        self.assertEqual(event, {'event': 'abort', 'reason': 'kernel_fault',
                                 'message': first, 'cursor': 's=2'})
        thread.join(1)
        self.assertEqual(result, [42])
        self.assertFalse(host.release_sample.is_set())
        self.assertEqual(host.pins, ['auto'])
        self.assertEqual(host.restored, [])

    def test_pipe_loss_does_not_restore(self):
        host = FakeHost()
        commands, _, events, _, thread, result = self.start(host)
        commands.send('BOOT')
        self.assertEqual(events.get(timeout=2)['event'], 'ready')
        commands.pending.put(None)
        self.assertEqual(events.get(timeout=2)['message'], 'W61 command pipe closed without END')
        thread.join(1)
        self.assertEqual(result, [1])
        self.assertEqual(host.level, 'profile_peak')
        self.assertEqual(host.restored, [])


class HostTest(unittest.TestCase):
    def test_supervisor_arguments(self):
        required = ['--telemetry', 'log.jsonl']
        args = window.parse_args(required)
        self.assertEqual((args.gpu_bdf, args.pin_script, args.helper_cgroup),
                         (window.BDF, window.PIN, window.CGROUP))
        args = window.parse_args(required + ['--gpu-bdf', FIXTURE_BDF, '--pin-script', '/test/pin.sh',
                                             '--helper-cgroup', '/test/cgroup'])
        self.assertEqual((args.gpu_bdf, args.pin_script, args.helper_cgroup),
                         (FIXTURE_BDF, Path('/test/pin.sh'), Path('/test/cgroup')))
        for bad in ('bc:1f.0', '000A:bc:1f.0', '000a:bc:20.0', '000a:bc:1f.1', '/tmp', '000a:bc:1f.0/..'):
            with self.subTest(bdf=bad), patch.object(window.sys, 'stderr', io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    window.parse_args(required + ['--gpu-bdf', bad])
                self.assertEqual(error.exception.code, 2)

    def test_pin_script_must_identify_selected_card_before_writes(self):
        host = window.Host(FIXTURE_BDF, Path('/test/pin.sh'))
        with patch.object(window.subprocess, 'Popen') as popen:
            popen.return_value.communicate.return_value = (
                f'r9-pin: {window.BDF} driver=amdgpu level=profile_peak', None)
            with self.assertRaisesRegex(RuntimeError, 'did not identify amdgpu'):
                host.pin(threading.Event())
            popen.assert_called_once()
            self.assertEqual(popen.call_args.args[0], ['/usr/bin/bash', '--', '/test/pin.sh', 'show'])

    def test_pin_and_clean_restore_include_bridge_and_audio(self):
        host = window.Host(FIXTURE_BDF)
        bridge = Path('/sys/devices/pci000a:00/000a:00:01.0')
        gpu = bridge / host.bdf
        controls = [host.device.with_name('000a:bc:1f.1') / 'power/control',
                    gpu / 'power/control', bridge / 'power/control']
        files = {**dict.fromkeys(controls, 'auto'), host.level: 'low'}
        calls = []

        def pin_fixture(stop, *args):
            calls.append(args)
            if not args:
                files.update(dict.fromkeys(controls, 'on'))
                files[host.level] = 'profile_peak'
            return (0 if not args else 1,
                    f'r9-pin: {host.bdf} driver=amdgpu level={files[host.level]}')

        def write_fixture(path, value):
            files[path] = value.strip()

        with (patch.object(Path, 'read_text', autospec=True, side_effect=files.__getitem__),
              patch.object(Path, 'write_text', autospec=True, side_effect=write_fixture),
              patch.object(Path, 'resolve', return_value=gpu),
              patch.object(window.os, 'access', side_effect=lambda path, mode: path in files),
              patch.object(host, 'run_pin', side_effect=pin_fixture)):
            stop = threading.Event()
            saved = host.snapshot()
            host.pin(stop)
            self.assertEqual(calls, [('show',), ()])
            self.assertEqual(files, {**dict.fromkeys(controls, 'on'), host.level: 'profile_peak'})
            host.restore(saved, stop)
            self.assertEqual(files, {**dict.fromkeys(controls, 'auto'), host.level: 'low'})

    def test_samples_real_formats_and_idle_without_system_io(self):
        host = window.Host(FIXTURE_BDF, cgroup=Path('/test/helper-cgroup'))
        self.assertEqual(host.cgroup, Path('/test/helper-cgroup'))
        self.assertEqual(host.device, Path('/sys/bus/pci/devices/000a:bc:1f.0'))
        eviction = host.kfd / '120/stats_701/evicted_ms'
        files = {
            host.level: 'profile_peak\n', eviction: '53\n',
            host.cgroup / 'memory.current': '50000', host.cgroup / 'memory.peak': '55555',
            host.cgroup / 'memory.stat': 'anon 16384\nfile 32768\n',
            host.cgroup / 'cgroup.procs': '120\n121\n',
            host.proc / '120/comm': 'helper\n', host.proc / '121/comm': 'podman\n',
            host.proc / '120/status': 'Name:\thelper\nVmRSS:\t4321 kB\n',
        }

        def read_fixture(path):
            if path not in files:
                raise FileNotFoundError(path)
            return files[path]

        def glob_fixture(path, pattern):
            self.assertEqual((path, pattern), (host.kfd, '[0-9]*/stats_*/evicted_ms'))
            return [eviction] if eviction in files else []

        command = ['lspci', '-Dvv', '-s', FIXTURE_BDF]
        output = '\t\tLnkSta: Speed 16GT/s, Width x8\n\t\tLnkSta2: irrelevant\n'
        with (patch.object(Path, 'read_text', autospec=True, side_effect=read_fixture),
              patch.object(Path, 'glob', autospec=True, side_effect=glob_fixture),
              patch.object(window.subprocess, 'run', return_value=subprocess.CompletedProcess(
                  command, 0, stdout=output)) as pci):
            self.assertEqual(host.sample(threading.Event()), {
                'level': 'profile_peak', 'lnksta': 'Speed 16GT/s, Width x8',
                'evicted_ms': {'120': {'stats_701': 53}}, 'helper_rss_kib': {'120': 4321},
                'helper_memory_stat': {'anon': 16384, 'file': 32768},
                'helper_cgroup_bytes': {'memory.current': 50000, 'memory.peak': 55555},
            })
            self.assertEqual(pci.call_args.args[0], command)
            files = {host.level: 'profile_peak\n'}
            idle = host.sample(threading.Event())
            self.assertEqual((idle['evicted_ms'], idle['helper_rss_kib'],
                              idle['helper_memory_stat']), ({}, None, None))


if __name__ == '__main__':
    unittest.main()