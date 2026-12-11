#!/usr/bin/env python3
"""Collect one ordered cand6 pair from an operator-owned launcher window (see README)."""
import argparse
from contextlib import contextmanager
import hashlib
import http.client
import json
import math
from pathlib import Path
import re
import signal
import sys
import time

from cand6_ab import ARENA_GAIN, CASES, STAGE, digest, make_plan, require, validate_boot

BOOT_ID = Path('/proc/sys/kernel/random/boot_id')
HEAD = re.compile(r'dsv41: head rank=(\d+) mode=(\w+) rows=(\d+) pairs_bytes=(\d+) full_bytes=(\d+)\b')
PASS = re.compile(r'lanes: step (\d+) rank (\d+) prompt pass: (\d+) tokens\b')
TRIP = re.compile(r'HeadArgmaxMismatch|offload failed|drafter pass.s request.*failed')
USAGE = ('prompt_tokens', 'completion_tokens', 'total_tokens')
PARITY = ('sha256', 'finish', *USAGE, 'cached_tokens', 'reasoning_tokens')
INPUT_ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, http.client.HTTPException)


class DeadlineExpired(TimeoutError):
    pass


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def row(file, value):
    print(json.dumps(value, sort_keys=True, allow_nan=False), file=file, flush=True)


def timestamp(value):
    require(type(value) in (int, float) and math.isfinite(value) and value > 0, 'invalid monotonic timestamp')
    return value


def receipt(raw):
    value = json.loads(raw)
    require(isinstance(value, dict), 'receipt must be an object')
    return value


def window_for(args):
    plan_raw = args.plan.read_bytes()
    plan = receipt(plan_raw)
    require(plan == make_plan(plan['ttft_margin_pct'], plan['decode_gain_pct']), 'not a canonical cand6 plan')
    pair = [args.first, args.second]
    boots = next((plan['boots'][i:i+2] for i in range(0, len(plan['boots']), 2)
                  if [b['run_id'] for b in plan['boots'][i:i+2]] == pair), None)
    require(boots is not None, 'expected two ordered adjacent run IDs from one planned pair')
    raw = (args.out / 'window.json').read_bytes()
    window = receipt(raw)
    require(window['pair'] == pair and type(window['synthetic']) is bool, 'window pair/mode mismatch')
    require(window['plan_sha256'] == sha(plan_raw), 'window plan digest mismatch')
    require(window['stage'] == STAGE and window['stage_verified'] is True, 'missing both-node staged identity verification')
    require(type(window['keepalive_s']) is int and 0 < window['keepalive_s'] < 55 and
            digest(window['keepalive_config_sha256']), 'exact staged rank0 config keepalive preflight required (<55 s)')
    start, work, restore = (timestamp(window[k]) for k in ('start_monotonic', 'work_deadline', 'restore_deadline'))
    require(start < work <= start + 380 and work < restore <= min(work + 220, start + 600),
            'window exceeds work/restore caps')
    return plan, boots, window, sha(raw)


def ready_for(raw, boot, window):
    ready = receipt(raw)
    require(ready['run_id'] == boot['run_id'] and ready['rank_files'] == boot['rank_files'], 'wrong run or rank feature files')
    ids = ready['invocation_ids']
    require(isinstance(ids, list) and len(ids) == 2 and len(set(ids)) == 2 and
            all(re.fullmatch('[0-9a-f]{32}', i) and int(i, 16) for i in ids), 'need distinct rank invocation IDs')
    require(ready['startup_only_warmup'] is True and ready['diagnostics'] is False,
            'startup-only warmup and diagnostics-off evidence required')
    require(digest(ready['config_sha256']) and ready['rank0_config_sha256'] == window['keepalive_config_sha256'] and
            ready['keepalive_s'] == window['keepalive_s'],
            'effective common config or rank0 keepalive config hash mismatch')
    require(window['start_monotonic'] <= timestamp(ready['ready_monotonic']) < window['work_deadline'],
            'readiness outside work interval')
    return ready


@contextmanager
def wall_deadline(deadline):
    def expired(*_):
        raise DeadlineExpired('measurement deadline expired')

    delay = deadline - time.monotonic()
    require(delay > 0, 'measurement deadline expired')
    old = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, delay)
    try:
        yield
        require(time.monotonic() < deadline, 'measurement deadline expired')
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def stop_for(raw, ready):
    stop = receipt(raw)
    require(stop['invocation_ids'] == ready['invocation_ids'] and stop['clean_stop'] is True,
            'missing clean stop for those invocations')
    return timestamp(stop['stopped_monotonic'])


def sse(reply):
    data = []
    while raw := reply.readline(1 << 20):
        require(raw.endswith(b'\n'), 'truncated or oversized SSE line')
        line = raw.rstrip(b'\r\n')
        if not line:
            if data:
                yield b'\n'.join(data)
                data.clear()
        elif line == b'data' or line.startswith(b'data:'):
            data.append(line[5:].removeprefix(b' '))
            require(len(data) <= 16, 'oversized SSE event')
        # Other fields and keepalive comments never drive the token clock.


def stream(port, raw):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=55)
    first = last = usage = finish = reply_id = None
    fingerprint = hashlib.sha256()
    done = False
    start = time.monotonic()
    try:
        conn.request('POST', '/v1/chat/completions', raw, {'Content-Type': 'application/json'})
        with conn.getresponse() as reply:
            require(reply.status == 200 and reply.headers.get_content_type() == 'text/event-stream',
                    f'expected HTTP 200 SSE, got HTTP {reply.status}')
            for data in sse(reply):
                if data == b'[DONE]':
                    done = True
                    break
                event = receipt(data)
                require('error' not in event and isinstance(event.get('choices'), list), 'invalid SSE event')
                if event_id := event.get('id'):
                    require(isinstance(event_id, str) and (reply_id is None or event_id == reply_id), 'unstable SSE id')
                    reply_id = event_id
                if event.get('usage') is not None:
                    require(usage is None and isinstance(event['usage'], dict), 'invalid or duplicate SSE usage')
                    usage = event['usage']
                choices = event['choices']
                require(len(choices) <= 1, 'unexpected multiple SSE choices')
                for choice in choices:
                    for kind in ('reasoning_content', 'content'):
                        value = choice.get('delta', {}).get(kind)
                        require(value is None or isinstance(value, str), 'invalid SSE text delta')
                        if value:
                            last = time.monotonic()
                            if first is None:
                                first = last
                            fingerprint.update(value.encode())
                    if value := choice.get('finish_reason'):
                        require(finish is None or finish == value, 'conflicting SSE finish reasons')
                        finish = value
    finally:
        conn.close()
    require(done, 'SSE ended before DONE')
    if usage is None:
        raise ValueError('missing usage')
    result = {key: usage.get(key) for key in USAGE}
    for group, key in (('prompt_tokens_details', 'cached_tokens'), ('completion_tokens_details', 'reasoning_tokens')):
        details = usage.get(group)
        require(isinstance(details, dict) and type(details.get(key)) is int, f'missing or invalid usage {key}')
        result[key] = details[key]
    if first is None or last is None or last <= first or finish != 'length':
        raise ValueError('incomplete SSE token timing/finish')
    return dict(result, done=done, finish=finish, sha256=fingerprint.hexdigest(), reply_id=reply_id,
                ttft=first - start, span=last - first)


def measure(args, plan, boots, window, window_sha):
    boot = next((b for b in boots if b['run_id'] == args.run_id), None)
    if boot is None:
        raise ValueError('requested run not in window pair')
    directory = args.out / args.run_id
    case = None
    with (directory / 'measurement.jsonl').open('x') as output:
        try:
            require(window['clock_boot_id'] == BOOT_ID.read_text().strip(), 'deadline not from this host boot clock')
            raw = (directory / 'ready.json').read_bytes()
            ready = ready_for(raw, boot, window)
            deadline = timestamp(args.measure_deadline)
            start = time.monotonic()
            require(ready['ready_monotonic'] <= start < deadline <= min(ready['ready_monotonic'] + 78,
                    window['work_deadline'] - 25), 'invalid or expired measurement deadline (78 s / work minus 25 s)')
            require(1 <= args.port <= 65535 and (window['synthetic'] or args.port == 18870), 'not the candidate loopback port')
            with wall_deadline(deadline):
                require(sha((directory / 'effective-common.json').read_bytes()) == ready['config_sha256'],
                        'effective common config snapshot hash mismatch')
                if boot == boots[1]:
                    previous = args.out / boots[0]['run_id']
                    prior_ready = ready_for((previous / 'ready.json').read_bytes(), boots[0], window)
                    prior_measurement = (previous / 'measurement.jsonl').read_bytes().splitlines()
                    require(prior_measurement and receipt(prior_measurement[-1])['kind'] == 'complete' and
                            stop_for((previous / 'stop.json').read_bytes(), prior_ready) <= ready['ready_monotonic'] and
                            not set(prior_ready['invocation_ids']).intersection(ready['invocation_ids']) and
                            prior_ready['config_sha256'] == ready['config_sha256'],
                            'second boot requires completed/stopped first boot, fresh invocations and same config')
                bodies = {name: (args.requests / f'{name}.json').read_bytes() for name in boot['case_order']}
                for name, body in bodies.items():
                    require(sha(body) == plan['cases'][name]['request_sha256'], f'{name}: request bytes differ from plan')
                row(output, dict(kind='start', ready_sha256=sha(raw), window_sha256=window_sha,
                                 start_monotonic=start, deadline=deadline))
                for case, body in bodies.items():
                    spec = plan['cases'][case]
                    try:
                        sample = stream(args.port, body)
                    except DeadlineExpired:
                        raise
                    except TimeoutError as exc:
                        raise TimeoutError('socket idle timeout (55 s)') from exc
                    row(output, dict(kind='case', case=case, **sample, seed=spec['seed'],
                                     request_sha256=sha(body), prompt_sha256=spec['prompt_sha256']))
                    require(all(type(sample[key]) is int for key in USAGE) and sample['cached_tokens'] == 0 and
                            spec['min_prompt_tokens'] <= sample['prompt_tokens'] <= spec['max_prompt_tokens'] and
                            sample['completion_tokens'] == plan['completion_tokens'] and
                            sample['total_tokens'] == sample['prompt_tokens'] + sample['completion_tokens'] and
                            0 <= sample['reasoning_tokens'] <= sample['completion_tokens'], f'{case}: invalid or cached usage')
            row(output, dict(kind='complete', end_monotonic=time.monotonic()))
        except INPUT_ERRORS as exc:
            row(output, dict(kind='error', case=case, error=str(exc), end_monotonic=time.monotonic()))
            raise


def journals(directory, ids):
    head, arena, passes, hashes = [], [], [], []
    for rank, invocation in enumerate(ids):
        raw = (directory / f'rank{rank}.journal.jsonl').read_bytes()
        hashes.append(sha(raw))
        require(raw.strip(), f'rank{rank}: journal missing')
        for line in raw.splitlines():
            entry = receipt(line)
            unit_id = entry.get('_SYSTEMD_INVOCATION_ID')
            if rank == 1:
                unit_id = entry.get('_SYSTEMD_USER_INVOCATION_ID', unit_id)
            require(unit_id == invocation, f'rank{rank}: journal invocation mismatch')
            message = entry['MESSAGE']
            require(not TRIP.search(message), f'rank{rank}: journal trip or mismatch')
            if match := HEAD.search(message):
                jrank, mode, rows, pairs, full = match.groups()
                require(int(jrank) == rank, 'HEAD journal rank mismatch')
                head.append(dict(rank=rank, mode=mode, rows=int(rows), pairs_bytes=int(pairs), full_bytes=int(full)))
            if match := PASS.search(message):
                step, jrank, tokens = map(int, match.groups())
                require(jrank == rank, 'prompt-pass journal rank mismatch')
                passes.append(dict(rank=rank, step=step, tokens=tokens))
            marker = message.find('{"rank":')
            if rank == 1 and marker >= 0:
                loaded = receipt(message[marker:])
                if loaded.get('rank') == 1 and 'loaded_s' in loaded:
                    arena.append(loaded['arena_used'])
    require(len(arena) <= 1, 'multiple rank1 arena load records')
    return head, arena[0] if arena else None, passes, hashes


def finalize(args, plan, boots, window, window_sha):
    records, seen = [], set()
    previous_stop = window['start_monotonic']
    for boot in boots:
        directory = args.out / boot['run_id']
        raw = (directory / 'ready.json').read_bytes()
        ready = ready_for(raw, boot, window)
        require(sha((directory / 'effective-common.json').read_bytes()) == ready['config_sha256'],
                'effective common config snapshot hash mismatch')
        stop_raw = (directory / 'stop.json').read_bytes()
        stopped = stop_for(stop_raw, ready)
        ids = ready['invocation_ids']
        measurement_raw = (directory / 'measurement.jsonl').read_bytes()
        measured = [receipt(line) for line in measurement_raw.splitlines()]
        require([r['kind'] for r in measured] == ['start', 'case', 'case', 'complete'], 'incomplete measurement')
        begin, end = measured[0], measured[-1]
        require(begin['ready_sha256'] == sha(raw) and begin['window_sha256'] == window_sha, 'measurement receipt changed')
        require(previous_stop <= ready['ready_monotonic'] <= timestamp(begin['start_monotonic']) <=
                timestamp(end['end_monotonic']) <= min(timestamp(begin['deadline']), stopped) and
                begin['deadline'] <= min(ready['ready_monotonic'] + 78, window['work_deadline'] - 25) and
                stopped <= window['work_deadline'], 'boot/measurement/stop outside ordered deadlines')
        previous_stop = stopped
        head, arena, passes, hashes = journals(directory, ids)
        runs = [{k: v for k, v in r.items() if k != 'kind'} for r in measured[1:-1]]
        record = dict(ready, pair_id=boot['pair_id'], stage=window['stage'], stage_verified=window['stage_verified'],
                      synthetic=window['synthetic'], clean_stop=True, runs=runs, head_payload=head,
                      head_fast=[r for r in head if r['mode'] == 'argmax'], prompt_passes=passes,
                      rank1_arena_used_bytes=arena, journal_sha256=hashes, stopped_monotonic=stopped,
                      measurement_start_monotonic=begin['start_monotonic'], measurement_end_monotonic=end['end_monotonic'],
                      measurement_deadline=begin['deadline'], measurement_sha256=sha(measurement_raw),
                      window_sha256=window_sha, stop_sha256=sha(stop_raw))
        if boot['flag'] in ARENA_GAIN:
            # notePass reports a pass, not its selected chunk path. Only admit a
            # separately retained, operator-matched path receipt, not inference from length.
            split_path = directory / 'split.json'
            require(split_path.is_file(), f"{boot['run_id']}: missing observed per-case split path; journals retained")
            split = receipt(split_path.read_bytes())
            steps = [[r['step'] for r in passes if r['rank'] == rank] for rank in (0, 1)]
            counts = [run['prompt_tokens'] for run in runs]
            require(len(set(steps[0])) == len(counts) and steps[0] == steps[1] and all(
                [r['tokens'] for r in passes if r['rank'] == rank] == counts for rank in (0, 1)),
                'split proof requires matching rank prompt-pass steps and measured token counts')
            require(split['invocation_ids'] == ids and split['journal_sha256'] == hashes and
                    split['pass_steps'] == steps[0] and
                    digest(split['evidence_sha256']) and sha((directory / 'split.evidence').read_bytes()) == split['evidence_sha256'],
                    'split path evidence not bound to this boot')
            record.update(split_cases=split['split_cases'], split_evidence_sha256=split['evidence_sha256'])
        validate_boot(boot, record, plan, seen, records[0]['config_sha256'] if records else record['config_sha256'])
        records.append(record)
    restore_raw = (args.out / 'restore.json').read_bytes()
    restore = receipt(restore_raw)
    require(restore['production_healthy'] is True and previous_stop <= timestamp(restore['restored_monotonic']) <=
            window['restore_deadline'], 'missing healthy restore within reserve')
    other = {run['case']: run for run in records[1]['runs']}
    require(all(all(run[k] == other[run['case']][k] for k in PARITY) for run in records[0]['runs']), 'paired usage/output mismatch')
    with (args.out / 'records.jsonl').open('x') as output:
        for record in records:
            row(output, dict(record, restored_monotonic=restore['restored_monotonic'], restore_sha256=sha(restore_raw)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for action in ('measure', 'finalize'):
        cmd = actions.add_parser(action)
        cmd.add_argument('plan', type=Path)
        cmd.add_argument('out', type=Path)
        cmd.add_argument('first')
        cmd.add_argument('second')
        if action == 'measure':
            cmd.add_argument('run_id')
            cmd.add_argument('requests', type=Path, help=f"directory with raw {', '.join(CASES)} .json bodies")
            cmd.add_argument('--port', type=int, default=18870)
            cmd.add_argument('--measure-deadline', type=float, required=True, help='absolute Linux CLOCK_MONOTONIC seconds')
    args = parser.parse_args()
    try:
        (measure if args.action == 'measure' else finalize)(args, *window_for(args))
    except INPUT_ERRORS as exc:
        print(f'cand6-collect: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
