#!/usr/bin/env python3
"""Offline adapter smoke: canonical HEAD pairs and one injected SSE/cache failure."""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from cand6_ab import CASES, make_plan, request_bytes
import cand6_head_pair as runner

HERE = Path(__file__).resolve().parent
FAKE = r'''
import hashlib, json, os, pathlib, shlex, subprocess, sys
root = pathlib.Path(os.environ['FIXTURE'])
args = sys.argv[1:]
name = pathlib.Path(sys.argv[0]).name
if name == 'remote':
    rank = int(args.pop(0))
    env = dict(os.environ, RANK=str(rank))
    os.execve('/bin/bash', shlex.split(args[0]), env)
if name == 'root':
    os.environ['RANK'] = '0'
    os.execv('/bin/bash', ['bash', '-s'])
if name == 'gate':
    assert os.environ['OUTAGE_MIN'] == '10' and os.environ['QUIET_MIN'] == '3'
    assert pathlib.Path(os.environ['SPEED_LOG']).is_file()
    (root / 'route').write_text('cloud')
    try:
        rc = subprocess.call(args)
    finally:
        (root / 'route').write_text('production')
    sys.exit(rc)
if name == 'route':
    assert (root / 'route').read_text() == 'production'
    print('production routing restored')
    sys.exit(0)
rank = int(os.environ['RANK'])
host = root / str(rank)
state = host / 'status'
old, serial, mode = state.read_text().split()
serial = int(serial)
inv = f'{((rank + 1) << 64) + serial:032x}'
if name == 'systemctl':
    if args[0] == '--user':
        args.pop(0)
    act, unit, *opts = args
    keys = [opts[i + 1] for i, v in enumerate(opts) if v == '-p']
    assert len(keys) == len(set(keys))
    if unit.startswith('fn-'):
        assert act == 'show' and len(keys) == 1
        print(dict(LoadState='masked', ActiveState='inactive')[keys[0]])
    elif act == 'show':
        def exec_prop(path, argv, running):
            started = f'Fri 2026-12-11 21:{serial:02d}:15 JST'
            stopped = 'n/a' if running else f'Fri 2026-12-11 21:{serial:02d}:16 JST'
            pid = 682941 + serial
            code, status = ('(null)', '0/0') if running else ('exited', f'{serial % 2}/FAILURE')
            return (f'{{ path={path} ; argv[]={argv} ; ignore_errors=no ; start_time=[{started}] ; '
                    f'stop_time=[{stopped}] ; pid={pid} ; code={code} ; status={status} }}')
        stopped = old in ('inactive', 'failed')
        vals = dict(InvocationID=inv, ActiveState=old, MainPID='0' if stopped else '123',
                    NRestarts='0', Result='exit-code' if old == 'failed' else 'success',
                    ExecMainStatus='143' if old == 'failed' else '0', ExecMainCode='1',
                    ExecStart=exec_prop('/usr/bin/podman', f'/usr/bin/podman run --cgroups=split '
                                        f'{host}/live/rank.sh {rank} r9', True),
                    ExecStop=exec_prop('/usr/bin/podman', '/usr/bin/podman stop --time 30 rank', False))
        for k in keys:
            print(vals[k] if '--value' in opts else f'{k}={vals[k]}')
    elif act == 'is-active':
        assert old == 'active'
        if '--quiet' not in args:
            print('active')
    elif act == 'stop':
        assert (root / 'route').read_text() == 'cloud'
        stopped_state = 'failed' if mode == 'original' else 'inactive'
        state.write_text(f'{stopped_state} {serial} {mode}')
        print(f'stopped {unit}')
    elif act == 'start':
        if rank == 0:
            assert (root / '1/status').read_text().split()[0] == 'active'
        raw = (host / 'live/rank.sh').read_text()
        if 'original' in raw:
            mode = 'original'
        else:
            command = shlex.split(next(line for line in raw.splitlines() if line.startswith('state=')))
            window = pathlib.Path(command[0].split('=', 1)[1])
            slot = (window / 'slot').read_text().strip()
            rs = window / slot / f'rank{rank}'
            assert rs.is_dir() and not (rs / 'prefix').exists()
            mode = 'on' if (rs / 'head-argmax').exists() else 'off'
            assert mode == slot.split('-')[-1]
            (host / 'current-root').write_text(str(rs))
        state.write_text(f'active {serial + 1} {mode}')
        with (root / 'events').open('a') as f:
            f.write(f'{rank} {mode}\n')
    else:
        raise AssertionError(args)
elif name == 'id':
    assert args == ['-u']
    print(0)
elif name == 'ss':
    assert '-ltn' in args
elif name == 'pgrep':
    if old in ('inactive', 'failed'):
        sys.exit(1)
    print(123)
elif name == 'curl':
    assert mode in ('off', 'on') and old == 'active'
    assert args[-1].startswith('http://127.0.0.1:')
    print('{"data":["dsv41"]}')
elif name == 'power':
    (root / 'power-state').write_text(args[0])
    print('level=profile_peak confirmed' if args[0] == 'peak' else 'level=auto confirmed')
elif name == 'journalctl':
    assert old == 'inactive'
    assert (('--user-unit' in args) if rank else ('--unit' in args))
    assert f'_SYSTEMD_INVOCATION_ID={inv}' in args
    key = '_SYSTEMD_USER_INVOCATION_ID' if rank else '_SYSTEMD_INVOCATION_ID'
    print(json.dumps({key: inv, 'MESSAGE': 'clean stop'}))
    if mode == 'on':
        print(json.dumps({key: inv, 'MESSAGE': f'dsv41: head rank={rank} mode=argmax rows=1 pairs_bytes=8 full_bytes=0'}))
elif name == 'python3':
    if 'os.sched_getaffinity' in ' '.join(args):
        rs = pathlib.Path((host / 'current-root').read_text())
        cfg = hashlib.sha256((host / 'config').read_bytes()).hexdigest()
        env = dict(TF_DS_CONF=cfg, TF_DS_R9700_PROBE=str(rs / 'skip'), TF_DS_PROMPT_DISK_DIR=str(rs / 'prefix'))
        if mode == 'on':
            env['TF_DS_HEAD_ARGMAX'] = '1'
        if rank == 0:
            env['TENSORFOLD_SSE_KEEPALIVE'] = '30'
        print(json.dumps(dict(env=env, argv=[args[-1], '--host', '127.0.0.1', '--port', os.environ['FAKE_PORT']],
                              affinity=[0], cwd=str(host / 'live'))))
    else:
        os.execv(REAL_PYTHON, [REAL_PYTHON, *args])
else:
    raise AssertionError(name)
'''


class HeadPairSmoke(unittest.TestCase):
    def test_adapter_and_restore(self):
        with tempfile.TemporaryDirectory(prefix='cand6-head-smoke-') as tmp:
            root = Path(tmp)
            bin_dir = root / 'bin'
            bin_dir.mkdir()
            for name in ('remote', 'root', 'gate', 'route', 'systemctl', 'ss', 'pgrep', 'curl', 'power',
                         'journalctl', 'python3', 'id'):
                path = bin_dir / name
                path.write_text(f'#!{sys.executable}\nREAL_PYTHON = {sys.executable!r}\n' + FAKE)
                path.chmod(0o700)
            plan = make_plan(5, 10)
            plan_path, req = root / 'plan.json', root / 'requests'
            plan_path.write_text(json.dumps(plan))
            req.mkdir()
            bodies = {case: request_bytes(case) for case in CASES}
            for case, body in bodies.items():
                (req / f'{case}.json').write_bytes(body)

            calls = []
            class SSE(BaseHTTPRequestHandler):
                def log_message(self, format, *args):
                    pass

                def do_POST(self):
                    raw = self.rfile.read(int(self.headers['Content-Length']))
                    case = next(key for key, value in bodies.items() if value == raw)
                    mode = (root / '0/status').read_text().split()[-1]
                    fail = (root / 'inject').exists()
                    calls.append((mode, case))
                    count = plan['cases'][case]['target_prompt_tokens']
                    usage = dict(prompt_tokens=count, completion_tokens=64, total_tokens=count + 64,
                                 prompt_tokens_details=dict(cached_tokens=int(fail)),
                                 completion_tokens_details=dict(reasoning_tokens=1))
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/event-stream')
                    self.end_headers()
                    for packet in (b': keepalive\n\n', b'data: {"choices":[{"delta":{"content":"first"}}]}\n\n',
                                   b'data: {"choices":[{"delta":{"content":"last"},"finish_reason":"length"}]}\n\n',
                                   b'data: ' + json.dumps(dict(choices=[], usage=usage)).encode() + b'\n\n',
                                   b'data: [DONE]\n\n'):
                        self.wfile.write(packet)
                        self.wfile.flush()
                        time.sleep(.004)

            stage_contents = {p: b'fake immutable artifact\n' for p in runner.PINS}
            stage_contents['serve_lib.sh'] = b'''serve_load() { RANK=$1; WORLD=2; }
serve_env() {
    SERVE_ENV=(TF_DS_CONF="$(sha256sum "$TF_SERVE_CONF" | cut -d' ' -f1)")
    if [[ $RANK == 0 ]]; then SERVE_ENV+=(TENSORFOLD_SSE_KEEPALIVE=30); fi
}
'''
            manifest = ''.join(f'{hashlib.sha256(raw).hexdigest()}  {path}\n' for path, raw in stage_contents.items())
            fake_pins = {path: hashlib.sha256(raw).hexdigest() for path, raw in stage_contents.items()}
            hosts = []
            site = dict(control_port=39000, data_port=39016, root0=[str(bin_dir / 'root')],
                        power0=[str(bin_dir / 'power')], hold=str(root / 'hold'), gate=[str(bin_dir / 'gate')],
                        route_restored=[str(bin_dir / 'route')], hosts=hosts)
            for rank in (0, 1):
                home = root / str(rank)
                host: dict = {p: str(home / p) for p in ('stage', 'live', 'backup', 'config', 'scratch')}
                for key in ('stage', 'live', 'backup', 'scratch'):
                    Path(host[key]).mkdir(parents=True)
                for path, raw in stage_contents.items():
                    artifact = Path(host['stage']) / path
                    artifact.parent.mkdir(parents=True, exist_ok=True)
                    artifact.write_bytes(raw)
                (Path(host['stage']) / 'SHA256SUMS').write_text(manifest)
                raw = b'#!/bin/bash\n# original production launcher\n'
                (Path(host['live']) / 'rank.sh').write_bytes(raw)
                (Path(host['backup']) / 'rank.sh').write_bytes(raw)
                (Path(host['backup']) / 'production.sha').write_text(f'{hashlib.sha256(raw).hexdigest()}  rank.sh\n')
                (home / 'status').write_text('active 1 original')
                Path(host['config']).write_text('unchanged exact config\n')
                host.update(remote=[str(bin_dir / 'remote'), str(rank)], unit=f'rank{rank}.service', launch_cwd=host['stage'],
                            health='echo production-healthy', helper_health='echo helper-active')
                hosts.append(host)
            site_path = root / 'site.json'
            site_path.write_text(json.dumps(site))
            # Test-only entry swaps artifact expectations and uses an ephemeral loopback port.
            entry = root / 'test-entry.py'
            entry.write_text(f'import os, sys\nsys.path.insert(0, {str(HERE)!r})\nimport cand6_head_pair as r\n'
                             f'r.PINS = {fake_pins!r}\n'
                             'sys.exit(r.main(synthetic_port=int(os.environ["FAKE_PORT"]), entry=__file__))\n')
            with ThreadingHTTPServer(('127.0.0.1', 0), SSE) as server:
                env = dict(os.environ, PATH=str(bin_dir) + ':' + os.environ['PATH'], FIXTURE=str(root),
                           FAKE_PORT=str(server.server_port), PYTHONDONTWRITEBYTECODE='1')
                worker = threading.Thread(target=server.serve_forever)
                worker.start()
                try:
                    def invoke(out, *options):
                        return subprocess.run([sys.executable, '-B', str(entry), str(site_path), str(plan_path),
                                               str(req), str(out), *options], env=env, text=True,
                                              capture_output=True, timeout=50)

                    seen = set()
                    for name, options, pair, arms, cases in (
                        ('good', (), ('01-head-r1-off', '02-head-r1-on'), ('off', 'on'), ('20k', '75k')),
                        ('reversed', ('--pair', 'head-r2'), ('03-head-r2-on', '04-head-r2-off'),
                         ('on', 'off'), ('75k', '20k')),
                        ('third', ('--pair', 'head-r3'), ('05-head-r3-off', '06-head-r3-on'),
                         ('off', 'on'), ('20k', '75k')),
                        ('bad', (), ('01-head-r1-off', '02-head-r1-on'), ('off',), ('20k',)),
                    ):
                        out = root / name
                        calls.clear()
                        (root / 'events').write_text('')
                        if name == 'bad':
                            (root / 'inject').touch()
                        result = invoke(out, *options)
                        log = out / 'window.log'
                        debug = (result.stdout + result.stderr + (log.read_text() if log.is_file() else '') +
                                 '\n'.join(p.read_text() for p in out.rglob('*.stderr') if p.stat().st_size))
                        self.assertEqual(result.returncode, int(name == 'bad'), debug)
                        receipt = json.loads((out / 'window.json').read_text())
                        self.assertEqual(receipt['pair'], list(pair))
                        self.assertEqual(receipt['work_deadline'], receipt['start_monotonic'] + 380)
                        self.assertEqual(receipt['restore_deadline'], receipt['start_monotonic'] + 600)
                        self.assertTrue(json.loads((out / 'restore.json').read_text())['production_healthy'])
                        self.assertEqual((root / 'route').read_text(), 'production')
                        self.assertEqual((root / 'power-state').read_text(), 'auto')
                        self.assertFalse((root / 'hold').exists())
                        self.assertEqual(calls, [(arm, case) for arm in arms for case in cases])
                        self.assertEqual((root / 'events').read_text().splitlines(),
                                         [f'{rank} {arm}' for arm in (*arms, 'original') for rank in (1, 0)])
                        for rank in (0, 1):
                            home = root / str(rank)
                            self.assertEqual((home / 'live/rank.sh').read_bytes(), raw)
                            self.assertEqual((home / 'status').read_text().split()[::2], ['active', 'original'])
                        first, second = pair
                        records = out / 'records.jsonl'
                        if name != 'bad':
                            rows = list(map(json.loads, records.read_text().splitlines()))
                            self.assertEqual([r['run_id'] for r in rows], [first, second])
                            ids = {i for r in rows for i in r['invocation_ids']}
                            self.assertEqual(len(ids), 4)
                            self.assertFalse(seen & ids)
                            seen.update(ids)
                            self.assertTrue(all(r['synthetic'] for r in rows))
                        else:
                            self.assertFalse(records.exists())
                            self.assertFalse((out / second).exists())
                            failed = json.loads((out / first / 'measurement.jsonl').read_text().splitlines()[-1])
                            self.assertIn('invalid or cached usage', failed['error'])
                            self.assertTrue((out / first / 'rank1.journal.jsonl').is_file())
                        if name == 'good':
                            first_raw, second_raw = [(out / run / 'rank0.effective.txt').read_text()
                                                     for run in (first, second)]
                            self.assertIn('start_time=[Fri 2026-12-11 21:02:15 JST]', first_raw)
                            self.assertIn(' ; pid=682943 ; code=(null) ; status=0/0 }', first_raw)
                            self.assertIn('start_time=[Fri 2026-12-11 21:03:15 JST]', second_raw)
                            self.assertIn(' ; pid=682944 ; code=exited ; status=1/FAILURE }', second_raw)
                            common = json.loads((out / second / 'effective-common.json').read_text())
                            self.assertEqual(common['ranks'][0]['supervisor'], {
                                'ActiveState': 'active',
                                'ExecStart': '{ path=/usr/bin/podman ; argv[]=/usr/bin/podman run --cgroups=split '
                                             f'{root}/0/live/rank.sh 0 r9 ; ignore_errors=no }}',
                                'ExecStop': '{ path=/usr/bin/podman ; argv[]=/usr/bin/podman stop --time 30 rank ; '
                                            'ignore_errors=no }',
                            })
                    rejected = root / 'non-head'
                    result = invoke(rejected, '--pair', 'blas-r1')
                    self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                    self.assertIn('not a canonical HEAD pair', result.stderr)
                    self.assertFalse(rejected.exists())
                finally:
                    server.shutdown()
                    worker.join()


if __name__ == '__main__':
    unittest.main()