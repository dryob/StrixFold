#!/usr/bin/env python3
"""Parent-side adapter for one supervised cand6 HEAD pair per invocation."""
import argparse
from contextlib import contextmanager
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import tarfile
import time
import uuid

import cand6_collect as collect
from cand6_ab import CASES, STAGE, make_plan, require

HERE = Path(__file__).resolve().parent
FIRST_PAIR = 'head-r1'
PINS = {
    'rank-candidate.sh': STAGE['launcher_sha256'],
    'bin/tensorfold-native': '5cab160f0e7b3c64b36c324d11d7a3f4d948a9fd2f787b1fc85f3ab78c734399',
    'bin/tf-dsv41-lanes': '35782948d3c38d029e89ef423a9c4ce292032cfeebb04bdf7a66db295859dfaf',
    'kit/gfx1151/dsv41/manifest.json': 'bf2d1482f362e3ad5bf4775919b783cf889ee649264851047e472bf3f384a573',
    'serve_lib.sh': '1a29493d60c0a7011855a72f2ed4e6b665cb2854ddde3a7e8068d5614ebb6d0d',
}
RANK_EXE = ('bin/tensorfold-native', 'bin/tf-dsv41-lanes')
COMM = ('tensorfold-nati', 'tf-dsv41-lanes')
FAILURES = (*collect.INPUT_ERRORS, subprocess.SubprocessError)
TRIPPED = re.compile(r'HeadArgmaxMismatch|offload failed|offload.*(?:fallback|tripp)|'
                     r'drafter pass.s request.*failed|PeerLost|Killing process .*SIGKILL', re.I)
DIAGNOSTICS = ('TF_DS_COLL_TIME', 'TF_DS_TRACE_ROUNDS', 'TF_DS_LOGITS_SHA', 'TF_DS_ROUND_LOGITS_SHA',
               'TF_DS_WINDOW_LOGITS', 'TF_LANES_FROZEN_TIMING', 'TF_DS_TEST_FAULT')
# systemctl show appends execution metadata after the configured command fields.
EXEC_RUNTIME = re.compile(r' ; start_time=\[[^\]]*\] ; stop_time=\[[^\]]*\] ; pid=\d+'
                          r' ; code=[^ ;{}]+ ; status=[^ ;{}]+(?= }(?:\s|$))')
CLOCK = "import time; print(open('/proc/sys/kernel/random/boot_id').read().strip(), " \
        "time.clock_gettime(time.CLOCK_MONOTONIC))"
SNAPSHOT = r'''
import json, os, sys
pid, exe = int(sys.argv[1]), sys.argv[2]
p = f'/proc/{pid}'
def values(name):
    with open(f'{p}/{name}', 'rb') as f:
        return [os.fsdecode(entry) for entry in f.read().rstrip(b'\0').split(b'\0')]
assert os.readlink(p + '/exe') == os.path.realpath(exe), 'process is not the pinned stage binary'
env = dict(entry.split('=', 1) for entry in values('environ'))
print(json.dumps(dict(env=env, argv=values('cmdline'), affinity=sorted(os.sched_getaffinity(pid)),
                      cwd=os.readlink(p + '/cwd'))))
'''


class Interrupted(OSError):
    pass


@contextmanager
def signals(handler):
    old = {sig: signal.signal(sig, handler) for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    try:
        yield
    finally:
        for sig, func in old.items():
            signal.signal(sig, func)


def interrupt(sig, _):
    raise Interrupted(f'signal {sig}')


def q(*items):
    return shlex.join(map(str, items))


def archive(files):
    buf = BytesIO()
    with tarfile.open(fileobj=buf, mode='w') as tar:
        for name, raw in files.items():
            entry = tarfile.TarInfo(name)
            entry.mode, entry.size = 0o600, len(raw)
            tar.addfile(entry, BytesIO(raw))
    return buf.getvalue()


def write(path, obj):
    with path.open('x') as output:
        collect.row(output, obj)


def pair_inputs(plan_path, requests, pair_id=FIRST_PAIR):
    raw = plan_path.read_bytes()
    plan = collect.receipt(raw)
    require(plan == make_plan(plan['ttft_margin_pct'], plan['decode_gain_pct']), 'not a canonical cand6 plan')
    boots = [boot for boot in plan['boots'] if boot['flag'] == 'head' and boot['pair_id'] == pair_id]
    require(len(boots) == 2, f'{pair_id!r}: not a canonical HEAD pair')
    bodies = {case: (requests / f'{case}.json').read_bytes() for case in CASES}
    for case, body in bodies.items():
        require(collect.sha(body) == plan['cases'][case]['request_sha256'], f'{case}: wrong request bytes')
    return raw, boots, bodies


class Window:
    def __init__(self, site, out, name, *, synthetic_port=None):
        self.site, self.out = site, out
        self.hosts = site['hosts']
        for prefix in ('gate', 'route_restored', 'root0', 'power0'):
            argv = site[prefix]
            require(isinstance(argv, list) and argv and all(isinstance(arg, str) for arg in argv),
                    f'{prefix}: expected a command argv array')
        require(isinstance(self.hosts, list) and len(self.hosts) == 2, 'need rank 0 and rank 1 site wiring')
        self.port = synthetic_port or 18870
        self.synthetic = synthetic_port is not None
        self.ports = (self.port, site['control_port'], site['data_port'])
        require(all(type(p) is int and 0 < p <= 65535 for p in self.ports) and self.ports[2] <= 65526 and
                len({*self.ports[:2], *range(self.ports[2], self.ports[2] + 10)}) == 12, 'invalid candidate ports')
        self.limit, self.clock_id, self.taken, self.peak, self.hold_fd = None, None, False, False, None
        self.hold = Path(site['hold'])
        require(self.hold.is_absolute(), 'hold must be absolute')
        for host in self.hosts:
            require(isinstance(host['remote'], list) and host['remote'] and
                    all(isinstance(arg, str) for arg in host['remote']), 'remote: expected a command argv array')
            require(all(isinstance(host[k], str) and host[k].strip() for k in ('health', 'helper_health')),
                    'both production and helper health checks are required')
            for key in ('stage', 'live', 'backup', 'config', 'scratch', 'launch_cwd'):
                require(Path(host[key]).is_absolute(), f'{key} must be absolute')
            require(re.fullmatch(r'[a-zA-Z0-9_.@-]+\.service', host['unit']), 'expected a service name')
        self.root = [Path(host['scratch']) / name for host in self.hosts]
        self.running_receipt = None
        self.pair_stopped = False

    def cmd(self, argv, *, data=None, save=None, cap=30, check=True):
        delay = min(cap, self.limit - time.monotonic()) if self.limit is not None else cap
        require(delay > 0, 'local window guard expired')
        with subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              start_new_session=True) as proc:
            try:
                stdout, stderr = proc.communicate(data, timeout=delay)
            except (Interrupted, subprocess.TimeoutExpired):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    # The child completed while cancellation was being delivered.
                    pass
                stdout, stderr = proc.communicate()
                raise
            finally:
                if save is not None and proc.returncode is not None:
                    (self.out / save).write_bytes(stdout)
                    (self.out / f'{save}.stderr').write_bytes(stderr)
        if check and proc.returncode:
            raise OSError(f'{save or argv[0]}: rc={proc.returncode}: {stderr.decode(errors="replace").strip()[-800:]}')
        return proc.returncode, stdout

    def remote(self, rank, script, *, root=False, **kw):
        script = 'set -euo pipefail\numask 077\n' + script
        if root:
            require(rank == 0 and 'data' not in kw, 'root helper takes a rank-0 script on stdin')
            return self.cmd(self.site['root0'], data=script.encode(), **kw)
        return self.cmd([*self.hosts[rank]['remote'], q('bash', '-c', script)], **kw)

    def unit(self, rank):
        return ('systemctl',) if rank == 0 else ('systemctl', '--user')

    def clock(self):
        local = time.monotonic()  # conservative watchdog anchor; not evidence
        boot_id, now = self.remote(0, q('python3', '-c', CLOCK), cap=8)[1].decode().split()
        require(re.fullmatch(r'[0-9a-f-]{36}', boot_id) and (self.clock_id is None or boot_id == self.clock_id),
                'rank-0 boot clock changed')
        self.clock_id = boot_id
        return collect.timestamp(float(now)), local

    def retired(self, rank):
        return self.remote(rank, '''for u in fn-watch.service fn-halogen.service fn-api-proxy.service; do
    load=$(systemctl --user show "$u" -p LoadState --value)
    active=$(systemctl --user show "$u" -p ActiveState --value)
    printf '%s %s %s\n' "$u" "$load" "$active"
    test "$load/$active" = masked/inactive
done''', save=f'rank{rank}.retired.txt')

    def health(self, tag, *, candidate=False):
        for rank, host in enumerate(self.hosts):
            script = q(*self.unit(rank), 'is-active', host['unit']) + '\n' + host['helper_health' if candidate else 'health']
            self.remote(rank, script, cap=10, save=f'{tag}.rank{rank}.health.txt')

    def preflight(self, rank):
        host = self.hosts[rank]
        self.retired(rank)
        pinned = ''.join(f'{digest}  {path}\n' for path, digest in PINS.items())
        sockets = (*self.ports, *range(self.ports[2] + 1, self.ports[2] + 10))
        script = f'''
cd {q(host['live'])}
sha256sum -c {q(Path(host['backup']) / 'production.sha')}
cmp -- rank.sh {q(Path(host['backup']) / 'rank.sh')}
test ! -e rank.sh.w61candidate && test ! -L rank.sh.w61candidate
test ! -e rank.sh.w61restore && test ! -L rank.sh.w61restore
cd {q(host['stage'])}
sha256sum SHA256SUMS
cat SHA256SUMS
sha256sum -c SHA256SUMS
printf %s {q(pinned)} | sha256sum -c -
test -d {q(host['scratch'])} && test -w {q(host['scratch'])}
test ! -e {q(self.root[rank])} && test ! -L {q(self.root[rank])} || exit 1
for p in {q(*sockets)}; do
    bound=$(ss -H -ltn "sport = :$p")
    test -z "$bound"
done
if test {rank} = 0; then
    python3 -c 'import sys, time; assert sys.version_info >= (3, 9); time.clock_gettime(time.CLOCK_MONOTONIC)'
fi
{q(*self.unit(rank), 'show', host['unit'], '-p', 'InvocationID', '-p', 'ExecStart', '-p', 'ExecStop')}
export TF_SERVE_CONF={q(host['config'])}
unset HEAD_ARGMAX RUN
cd {q(host['launch_cwd'])}
source {q(Path(host['stage']) / 'serve_lib.sh')}
serve_load {rank}
test "$WORLD" = 2
test -z "${{COLL_TIME:-}}${{WINDOW_LOGITS:-}}${{FROZEN_TIMING:-}}${{TEST_FAULT:-}}"
for v in "${{TRACE_ROUNDS:-0}}" "${{ROUND_LOGITS_SHA:-0}}" "${{LOGITS_SHA:-0}}"; do test "$v" = 0; done
# This preview must not mkdir/chmod the production prefix path.
# Only inspect the two unchanged post-build env values, not this preview's cache settings.
PROMPT_DISK_GIB=0
serve_env
printf 'launch-env %s\n' "${{SERVE_ENV[@]}}" | grep -E '^launch-env (TF_DS_CONF|TENSORFOLD_SSE_KEEPALIVE)='
'''
        raw = self.remote(rank, script, cap=90, save=f'rank{rank}.preflight.txt')[1].decode()
        require(f"{host['live']}/rank.sh {rank} r9" in raw and 'ExecStop=' in raw,
                f'rank{rank}: installed supervisor is not wired to the expected shim entry/stop hook')
        env = dict(line.removeprefix('launch-env ').split('=', 1) for line in raw.splitlines()
                   if line.startswith('launch-env '))
        require(collect.digest(env['TF_DS_CONF']), f'rank{rank}: missing actual config hash')
        if rank == 0:
            require(0 < int(env['TENSORFOLD_SSE_KEEPALIVE']) < 55, 'rank 0 staged keepalive must be in (0,55)')
        return env

    def prepare(self, rank, boots, files):
        host, root = self.hosts[rank], self.root[rank]
        script = f'mkdir -m 700 -- {q(root)}\ncd {q(root)}\n'
        for boot in boots:
            run, rs = boot['run_id'], Path(boot['run_id']) / f'rank{rank}'
            script += f'mkdir -m 700 -- {q(run)} {q(rs)}\n'
            for name, raw in boot['rank_files'][f'rank{rank}'].items():
                script += f'printf %s {q(raw)} > {q(rs / name)}\n'
        shim = f'''#!/usr/bin/env bash
set -euo pipefail
state={q(root)}
read -r slot < "$state/slot"
case $slot in {'|'.join(boot['run_id'] for boot in boots)}) ;; *) exit 64 ;; esac
[[ $# == 2 && $1 == {rank} && $2 == r9 ]]
exec bash {q(Path(host['stage']) / 'rank-candidate.sh')} "$1" "$2" {q(*self.ports)} "$state/$slot"
'''
        script += f'printf %s {q(shim)} > shim.sh\nbash -n shim.sh\n'
        if rank == 0:
            script += 'tar -xf -\n'
        self.remote(rank, script, data=archive(files) if rank == 0 else None, save=f'rank{rank}.prepare.txt')

    def install(self, rank, boot, directory):
        host, root = self.hosts[rank], self.root[rank]
        run = root / boot['run_id']
        rs = run / f'rank{rank}'
        inspect = ('import json, pathlib, sys; p=pathlib.Path(sys.argv[1]); '
                   'assert p.is_dir() and not p.is_symlink() and p.stat().st_mode & 511 == 448; '
                   'print(json.dumps({f.name: f.read_bytes().decode() for f in p.iterdir() '
                   'if f.is_file() and not f.is_symlink() and f.stat().st_nlink == 1})); '
                   'assert all(f.is_file() and not f.is_symlink() and f.stat().st_nlink == 1 for f in p.iterdir())')
        raw = self.remote(rank, q('python3', '-c', inspect, rs), save=directory / f'rank{rank}.files.json')[1]
        files = collect.receipt(raw)
        require(files == boot['rank_files'][f'rank{rank}'], f'rank{rank}: wrong or nonfresh feature root')
        self.remote(rank, f'''cd {q(root)}
printf '%s\n' {q(boot['run_id'])} > slot.new
mv -Tf slot.new slot
cd {q(host['live'])}
cp {q(root / 'shim.sh')} rank.sh.w61candidate
mv -Tf rank.sh.w61candidate rank.sh''', save=directory / f'rank{rank}.install.txt')
        return files

    def power(self, state):
        raw = self.remote(0, q(*self.site['power0'], state), root=True, cap=30, save=f'power-{state}.txt')[1]
        expected = b'profile_peak' if state == 'peak' else b'auto'
        require(re.search(rb'^level=' + expected + rb'(?: |$)', raw, re.M), f'power {state} not confirmed')

    def stop(self, tag):
        errors = []
        for rank, host in enumerate(self.hosts):
            ctl = q(*self.unit(rank))
            unit = q(host['unit'])
            try:
                self.remote(rank, f'''{ctl} stop {unit}
{ctl} show {unit} -p InvocationID -p MainPID -p ActiveState -p Result -p ExecMainCode -p ExecMainStatus
pid=$({ctl} show {unit} -p MainPID --value)
state=$({ctl} show {unit} -p ActiveState --value)
# A stopped old production unit can retain its 143/1 exit result. For rollback,
# also allow an exited candidate to be replaced; measurement admission below
# still requires a successful candidate stop with its invocation journal.
[[ "$pid" = 0 && ( "$state" = inactive || "$state" = failed ) ]]
! pgrep -x {COMM[rank]} >/dev/null''', root=rank == 0, cap=95, save=f'{tag}.rank{rank}.stop.txt')
            except FAILURES as exc:
                errors.append(str(exc))
        require(not errors, '; '.join(errors))
        self.pair_stopped = True

    def start(self, tag):
        self.pair_stopped = False
        for rank in (1, 0):
            self.remote(rank, q(*self.unit(rank), 'start', self.hosts[rank]['unit']), root=rank == 0,
                        cap=35, save=f'{tag}.rank{rank}.start.txt')

    def wait(self, probe, seconds):
        end = time.monotonic() + seconds
        if self.limit is not None:
            end = min(end, self.limit)
        outer = self.limit
        self.limit = end
        try:
            while True:
                require(time.monotonic() < end, 'readiness/health budget expired')
                try:
                    probe()
                    return
                except (OSError, subprocess.TimeoutExpired) as exc:
                    if isinstance(exc, Interrupted) or time.monotonic() + 3 >= end:
                        raise
                    time.sleep(3)
        finally:
            self.limit = outer

    def snapshot(self, rank, boot, directory, preflight):
        host = self.hosts[rank]
        exe = Path(host['stage']) / RANK_EXE[rank]
        ctl = q(*self.unit(rank))
        unit = q(host['unit'])
        script = f'''{ctl} show {unit} -p InvocationID -p ActiveState -p NRestarts -p ExecStart -p ExecStop
{ctl} is-active --quiet {unit}
pid=$(pgrep -x {COMM[rank]})
{q('python3', '-c', SNAPSHOT)} "$pid" {q(exe)}
{ctl} show {unit} -p InvocationID --value'''
        lines = self.remote(rank, script, save=directory / f'rank{rank}.effective.txt')[1].decode().splitlines()
        unit_props = dict(line.split('=', 1) for line in lines[:-2])
        invocation = unit_props.pop('InvocationID')
        require(invocation == lines[-1] and re.fullmatch(r'[0-9a-f]{32}', invocation) and int(invocation, 16),
                f'rank{rank}: invocation changed or invalid')
        actual = collect.receipt(lines[-2])
        env = actual['env']
        require(all(env.get(k) == v for k, v in preflight.items()), f'rank{rank}: config/keepalive drift')
        expected = '1' if boot['arm'] == 'on' else None
        require(env.get('TF_DS_HEAD_ARGMAX') == expected and not any(k in env for k in
                ('TF_DS_SPLIT_BLAS_WS', 'TF_DS_PREFILL_SHARE_INDEXER')), f'rank{rank}: unexpected active switches')
        require(not any(env.get(k) not in (None, '0') for k in DIAGNOSTICS), f'rank{rank}: enabled diagnostics')
        if rank == 0:
            argv = actual['argv']
            require(argv[argv.index('--host') + 1] == '127.0.0.1' and argv[argv.index('--port') + 1] == str(self.port),
                    'candidate is not on the isolated loopback endpoint')
        env.pop('TF_DS_HEAD_ARGMAX', None)
        rs = self.root[rank] / boot['run_id'] / f'rank{rank}'
        for key, tail in (('TF_DS_R9700_PROBE', 'skip'), ('TF_DS_PROMPT_DISK_DIR', 'prefix')):
            require(env.get(key) == str(rs / tail), f'rank{rank}: unexpected {key} path')
            env[key] = f'<fresh-rank-state>/{tail}'
        require(unit_props.pop('NRestarts') == '0', f'rank{rank}: restarted before readiness')
        # Keep the original systemctl receipt in rankN.effective.txt; compare only stable settings.
        for key in ('ExecStart', 'ExecStop'):
            unit_props[key] = EXEC_RUNTIME.sub('', unit_props[key])
        return invocation, dict(actual, supervisor=unit_props)

    def journal(self, rank, invocation, directory):
        user = ('--user',) if rank else ()
        unit_filter = ('--user-unit',) if rank else ('--unit',)
        match = (f'_SYSTEMD_INVOCATION_ID={invocation}',)
        if rank:
            match += ('+', f'_SYSTEMD_USER_INVOCATION_ID={invocation}')
        return self.remote(rank, q('journalctl', *user, *unit_filter, self.hosts[rank]['unit'],
                                   *match, '--no-pager', '-o', 'json'),
                           cap=12, save=directory / f'rank{rank}.journal.jsonl')[1]

    def boot(self, boot, window, preflight, previous):
        run = boot['run_id']
        print(f'cand6: {run}', flush=True)
        directory = Path(run)
        local_dir = self.out / directory
        local_dir.mkdir()
        work = window['work_deadline']
        admission = self.clock()[0]
        require(work - admission >= 120, f'{run}: no 120 s start budget')
        files = {f'rank{rank}': self.install(rank, boot, directory) for rank in (0, 1)}
        require(work - self.clock()[0] >= 120, f'{run}: no 120 s start budget after install')
        self.start(run)
        ready_probe = ('body=$(curl -fsS -m 3 ' + q(f'http://127.0.0.1:{self.port}/v1/models') +
                       "); grep -q dsv41 <<<\"$body\"; printf '%s\\n' \"$body\"")
        def probe():
            self.remote(0, ready_probe, save=directory / 'readiness.txt', cap=6)
        self.wait(probe, min(145, work - 45 - self.clock()[0]))
        ready_at = self.clock()[0]
        self.health(run, candidate=True)
        ids, common = map(list, zip(*(self.snapshot(rank, boot, directory, preflight[rank]) for rank in (0, 1))))
        write(local_dir / 'effective-common.json', {'ranks': common})
        common_raw = (local_dir / 'effective-common.json').read_bytes()
        ready = dict(run_id=run, rank_files=files, invocation_ids=ids, startup_only_warmup=True, diagnostics=False,
                     ready_monotonic=ready_at, config_sha256=collect.sha(common_raw),
                     rank0_config_sha256=preflight[0]['TF_DS_CONF'], keepalive_s=window['keepalive_s'])
        collect.ready_for(json.dumps(ready), boot, window)
        self.running_receipt = (directory, ids)
        if previous is not None:
            require(not set(ids) & set(previous['invocation_ids']) and ready['config_sha256'] == previous['config_sha256'],
                    'second boot invocation reuse or effective config drift')
        write(local_dir / 'ready.json', ready)
        deadline = min(ready_at + 78, work - 25)
        remote_out = self.root[0] / 'evidence'
        remote_code = self.root[0] / 'code'
        transfer = ['set -C']
        if previous is None:
            transfer.append(f'printf %s {q((self.out / "window.json").read_text())} > {q(remote_out / "window.json")}')
        for name in ('effective-common.json', 'ready.json'):
            transfer.append(f'printf %s {q((local_dir / name).read_text())} > {q(remote_out / run / name)}')
        measure = q('python3', '-B', remote_code / 'cand6_collect.py', 'measure', self.root[0] / 'plan.json',
                    remote_out, *window['pair'], run, self.root[0] / 'requests', '--port', self.port,
                    '--measure-deadline', deadline)
        # Stream the retained file even on an SSE failure; it remains on rank 0 if transport dies.
        script = '\n'.join(transfer + [f'rc=0; {measure} || rc=$?',
                           f'cat {q(remote_out / run / "measurement.jsonl")}', 'exit "$rc"'])
        require(deadline > self.clock()[0], f'{run}: measurement budget expired')
        measured, _ = self.remote(0, script, cap=82, check=False, save=directory / 'measurement.jsonl')
        self.health(run + '.post', candidate=True)
        for rank, invocation in enumerate(ids):
            require(self.remote(rank, q(*self.unit(rank), 'show', self.hosts[rank]['unit'],
                                       '-p', 'InvocationID', '--value'), cap=8)[1].decode().strip() == invocation,
                    f'rank{rank}: supervisor restarted during measurement')
        self.stop(run)
        stopped_at = self.clock()[0]
        for rank, invocation in enumerate(ids):
            self.journal(rank, invocation, directory)
        # Enforce the existing journal gate before another boot, not just during finalization.
        head, *_ = collect.journals(local_dir, ids)
        for rank in (0, 1):
            for line in (local_dir / f'rank{rank}.journal.jsonl').read_bytes().splitlines():
                require(not TRIPPED.search(collect.receipt(line)['MESSAGE']), f'rank{rank}: journal tripped or forced stop')
            status = (self.out / f'{run}.rank{rank}.stop.txt').read_text()
            require({'ActiveState=inactive', 'Result=success'} <= set(status.splitlines()),
                    f'rank{rank}: non-success unit stop')
        fast_ranks = {r['rank'] for r in head if r['mode'] == 'argmax'}
        require(fast_ranks == ({0, 1} if boot['arm'] == 'on' else set()), 'unexpected HEAD payload rank coverage')
        self.running_receipt = None
        stop = dict(invocation_ids=ids, clean_stop=True, stopped_monotonic=stopped_at)
        require(stopped_at <= work, 'candidate stop missed work deadline')
        write(local_dir / 'stop.json', stop)
        require(measured == 0, f'{run}: collector measure failed (rc={measured})')
        if previous is None:
            self.remote(0, f'set -C; printf %s {q((local_dir / "stop.json").read_text())} > '
                           f'{q(remote_out / run / "stop.json")}', save=directory / 'sync-stop.txt')
        return ready

    def restore(self, anchor):
        print('restore: cand6 supervised window', flush=True)
        self.limit = anchor + 600 if anchor is not None else time.monotonic() + 60
        errors = []
        def attempt(action, *args):
            try:
                action(*args)
                return True
            except FAILURES as exc:
                errors.append(str(exc))
                return False

        if self.taken:
            stopped = self.pair_stopped or attempt(self.stop, 'rollback')
            if stopped:
                for rank, host in enumerate(self.hosts):
                    attempt(self.restore_launcher, rank, host)
                if not errors:
                    attempt(self.start, 'restore')
                    attempt(self.wait, lambda: self.health('production-restored'), 180)
        if self.peak:
            attempt(self.power, 'auto')
        if self.hold_fd is not None:
            attempt(self.release)
        if self.taken and not errors:
            attempt(self.health, 'production-final')
            for rank in (0, 1):
                attempt(self.retired, rank)
            if not errors:
                now, _ = self.clock()
                write(self.out / 'pair-restored.json', dict(restored_monotonic=now, clock_boot_id=self.clock_id))
        if self.running_receipt is not None:
            directory, ids = self.running_receipt
            for rank, invocation in enumerate(ids):
                if not (self.out / directory / f'rank{rank}.journal.jsonl').exists():
                    try:
                        self.journal(rank, invocation, directory)
                    except FAILURES as exc:
                        print(f'rollback journal rank{rank}: {exc}', file=sys.stderr)
        require(not errors, '; '.join(errors))

    def restore_launcher(self, rank, host):
        backup = Path(host['backup'])
        self.remote(rank, f'''cd {q(host['live'])}
cp -a {q(backup / 'rank.sh')} rank.sh.w61restore
mv -Tf rank.sh.w61restore rank.sh
sha256sum -c {q(backup / 'production.sha')}''', save=f'restore.rank{rank}.files.txt')

    def acquire(self):
        # Defer interrupts through acquisition bookkeeping, then honor any pending signal.
        pending = []
        with signals(lambda sig, _: pending.append(sig)):
            self.hold_fd = os.open(self.hold, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.write(self.hold_fd, f'{os.getpid()}\n'.encode())
        if pending:
            interrupt(pending[0], None)

    def release(self):
        fd = self.hold_fd
        assert fd is not None
        try:
            require(os.path.samestat(self.hold.lstat(), os.fstat(fd)),
                    'watchdog hold ownership changed')
            self.hold.unlink()
        finally:
            os.close(fd)
            self.hold_fd = None

    def run(self, plan, boots, bodies):
        anchor = None
        with signals(interrupt):
            try:
                self.clock()
                self.health('production-before')
                preflight = [self.preflight(rank) for rank in (0, 1)]
                self.remote(0, 'test "$(id -u)" = 0', root=True, save='root-preflight.txt')
                files = {'plan.json': plan, **{f'requests/{case}.json': raw for case, raw in bodies.items()},
                         **{f'code/{name}': (HERE / name).read_bytes() for name in ('cand6_collect.py', 'cand6_ab.py')}}
                for rank in (0, 1):
                    self.prepare(rank, boots, files)
                self.remote(0, q('mkdir', '-m', '700', '-p', *(self.root[0] / 'evidence' / b['run_id'] for b in boots)),
                            save='evidence-prepare.txt')
                self.acquire()
                self.peak = True
                self.power('peak')
                start, anchor = self.clock()
                self.limit = anchor + 380
                window = dict(pair=[b['run_id'] for b in boots], plan_sha256=collect.sha(plan), synthetic=self.synthetic,
                              stage=STAGE, stage_verified=True, keepalive_s=int(preflight[0]['TENSORFOLD_SSE_KEEPALIVE']),
                              keepalive_config_sha256=preflight[0]['TF_DS_CONF'], clock_boot_id=self.clock_id,
                              start_monotonic=start, work_deadline=start + 380, restore_deadline=start + 600)
                write(self.out / 'window.json', window)
                self.taken = True
                self.stop('production')
                previous = None
                for boot in boots:
                    previous = self.boot(boot, window, preflight, previous)
            finally:
                if self.taken or self.peak or self.hold_fd is not None:
                    with signals(signal.SIG_IGN):
                        try:
                            self.restore(anchor)
                        except FAILURES as exc:
                            raise RestoreFailed(f'RESTORE FAILED: {exc}') from exc


class RestoreFailed(OSError):
    pass

def supervise(cmd, env):
    # speedrun owns routing and the UPS watcher. On a signal let it forward TERM,
    # wait for the worker rollback and perform its own EXIT trap.
    pending = []
    with signals(lambda sig, _: pending.append(sig)):
        proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            forwarded = False
            end = time.monotonic() + 3300  # existing gate <=40 min + bounded worker and routing unwind
            while True:
                if not forwarded and (pending or time.monotonic() >= end):
                    proc.terminate()
                    forwarded = True
                    end = time.monotonic() + 660
                if forwarded and time.monotonic() >= end:
                    # Do not SIGKILL a rollback; leave the bounded restore worker to finish.
                    raise RestoreFailed('outer gate did not return after TERM; reconcile routing and pair')
                try:
                    return proc.wait(timeout=1), bool(pending or forwarded)
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if proc.poll() is None:
                proc.terminate()


def main(argv=None, *, synthetic_port=None, entry=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('site', type=Path, help='trusted local site JSON (do not commit)')
    parser.add_argument('plan', type=Path)
    parser.add_argument('requests', type=Path)
    parser.add_argument('out', type=Path, help='new local evidence directory (parent must already exist)')
    parser.add_argument('--pair', default=FIRST_PAIR, metavar='PAIR_ID',
                        help='canonical HEAD pair ID (head-r1, head-r2 or head-r3; default: %(default)s)')
    parser.add_argument('--worker', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    os.umask(0o077)
    out = args.out.resolve()
    try:
        site = collect.receipt(args.site.read_bytes())
        if args.worker is not None:
            require(args.worker == os.environ.get('CAND6_HEAD_WINDOW') and re.fullmatch('[0-9a-f]{32}', args.worker),
                    'worker must run inside the parent ops gate')
            with (out / 'window.log').open('a', buffering=1) as log:
                # upswatch needs this exact restore marker in SPEED_LOG.
                os.dup2(log.fileno(), 1)
                os.dup2(log.fileno(), 2)
                window = Window(site, out, f'cand6-head-{args.worker}', synthetic_port=synthetic_port)
                window.run(*pair_inputs(out / 'plan.json', out / 'requests', args.pair))
            return 0
        plan, boots, requests = pair_inputs(args.plan, args.requests, args.pair)
        token = uuid.uuid4().hex
        window = Window(site, out, f'cand6-head-{token}', synthetic_port=synthetic_port)
        out.mkdir(mode=0o700)
        (out / 'requests').mkdir()
        (out / 'plan.json').write_bytes(plan)
        for case, body in requests.items():
            (out / 'requests' / f'{case}.json').write_bytes(body)
        (out / 'window.log').touch()
        env = dict(os.environ, CAND6_HEAD_WINDOW=token, SPEED_LOG=str(out / 'window.log'),
                   UPSWATCH_LOG=str(out / 'upswatch.log'), OUTAGE_MIN='10', QUIET_MIN=os.environ.get('QUIET_MIN', '3'))
        require(env['QUIET_MIN'] in ('0', '3'), 'QUIET_MIN must be 0 or 3')
        args_for_worker = [str(x) for x in (args.site.resolve(), out / 'plan.json', out / 'requests', out)]
        rc, interrupted = supervise([*site['gate'], sys.executable, '-B', str(entry or __file__), *args_for_worker,
                                     '--pair', args.pair, '--worker', token], env)
        try:
            window.cmd(site['route_restored'], save='routing-restored.txt', cap=15)
            restore = out / 'pair-restored.json'
            if restore.exists():
                marker = collect.receipt(restore.read_bytes())
                receipt = collect.receipt((out / 'window.json').read_bytes())
                window.clock_id = marker['clock_boot_id']
                now, _ = window.clock()
                require(marker['restored_monotonic'] <= now <= receipt['restore_deadline'], 'restoration missed 600 s cap')
                write(out / 'restore.json', dict(production_healthy=True, restored_monotonic=now))
        except FAILURES as exc:
            raise RestoreFailed(f'RESTORE FAILED: could not verify routing/deadline: {exc}') from exc
        if rc == 90:
            raise RestoreFailed(f'worker rollback failed; see {out / "window.log"}')
        require(rc == 0 and not interrupted, f'window failed (rc={rc}); see {out / "window.log"}')
        first, second = (boot['run_id'] for boot in boots)
        gate_args = argparse.Namespace(plan=out / 'plan.json', out=out, first=first, second=second)
        collect.finalize(gate_args, *collect.window_for(gate_args))
        print(out / 'records.jsonl')
        return 0
    except FAILURES as exc:
        print(f'cand6-head: {exc}', file=sys.stderr, flush=True)
        return 90 if isinstance(exc, RestoreFailed) else 1


if __name__ == '__main__':
    sys.exit(main())