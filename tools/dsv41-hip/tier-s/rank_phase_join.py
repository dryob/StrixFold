#!/usr/bin/env python3
"""Join archived #97 rank-phase logs for one run, one invocation, six rows at L20."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import median
from typing import NamedTuple


LAYER, ROWS = 20, 6
PHASE = re.compile(r'(?<!\S)dsv41_rank_phase_v1(?=\s|$)')
RUN = re.compile(r'[A-Za-z0-9_-]{1,32}')
INVOCATION = re.compile(r'[0-9a-f]{32}')
BDF = re.compile(r'[0-9a-f]{4}:[0-9a-f]{2}:[0-1][0-9a-f]\.[0-7]')
REAL, MONO, MONO_END = 'host_realtime_ns', 'host_monotonic_ns', 'host_monotonic_end_ns'
GPU_INTERVALS = ('gpu_gate_up_ns', 'gpu_down_reduce_ns', 'gpu_gather_stream_ns')
INTERVALS = (*GPU_INTERVALS, 'cpu_forward_enqueue_ns')
METRICS = {'sclk_mhz', 'mclk_mhz', 'temp1_millic', 'power1_average_uw', 'power1_input_uw',
           'power1_cap_uw', 'power1_cap_min_uw', 'power1_cap_max_uw'}


class Key(NamedTuple):
    run: str
    invocation: str
    seq: int
    step: int
    attempt: str
    layer: int
    rows: int


class ReceiptError(ValueError):
    pass


def decimal(value: str, name: str, bits: int = 64) -> int:
    if not re.fullmatch(r'0|[1-9][0-9]{0,28}', value) or int(value) >= 1 << bits:
        raise ReceiptError(f'invalid {name}')
    return int(value)


def parse_phase(text: str, rank: int, run: str) -> tuple[Key, dict]:
    fields = {}
    for token in text.split():
        name, sep, value = token.partition('=')
        if not sep or not name or not value or '=' in value:
            raise ReceiptError('invalid phase field syntax')
        if name in fields:
            raise ReceiptError(f'duplicate phase field {name}')
        fields[name] = value
    if fields.get('run') != run:
        raise ReceiptError(f'unexpected run {fields.get("run")!r}; expected {run!r}')
    if fields.get('rank') != str(rank):
        raise ReceiptError(f'expected rank={rank}')
    if fields.get('layer') != str(LAYER) or fields.get('rows') != str(ROWS):
        raise ReceiptError(f'expected layer={LAYER} rows={ROWS}')
    invocation = fields.get('invocation', '')
    if not INVOCATION.fullmatch(invocation) or invocation == '0' * 32:
        raise ReceiptError('invalid invocation')
    if 'unavailable' in fields:
        raise ReceiptError(f'unavailable phase seq={fields.get("seq")} step={fields.get("step")}: '
                           f'{fields["unavailable"]}')
    expected = {*Key._fields, 'rank', 'path', 'tier_s', REAL, MONO, *INTERVALS}
    if fields.keys() != expected:
        raise ReceiptError(f'invalid phase fields; missing={sorted(expected - fields.keys())}, '
                           f'extra={sorted(fields.keys() - expected)}')
    seq, step = (decimal(fields[k], k) for k in ('seq', 'step'))
    attempt = fields['attempt']
    if attempt not in ('verify', 'redo'):
        raise ReceiptError('invalid attempt')
    if step != seq + (attempt == 'redo'):
        raise ReceiptError(f'invalid {attempt} step: seq={seq} step={step}')
    if fields['path'] not in ('eager', 'capture', 'replay') or fields['tier_s'] not in ('true', 'false'):
        raise ReceiptError('invalid path or tier_s')
    data: dict[str, int | str | bool] = {k: decimal(fields[k], k) for k in (MONO, *INTERVALS)}
    data.update({REAL: decimal(fields[REAL], REAL, 95), 'path': fields['path'],
                 'tier_s': fields['tier_s'] == 'true'})
    if not data[REAL] or not data[MONO]:
        raise ReceiptError('invalid host timestamp')
    return Key(run, invocation, seq, step, attempt, LAYER, ROWS), data


def archive_lines(path: Path):
    if not path.is_file():
        raise ReceiptError(f'{path}: expected an archived regular file')
    with path.open(encoding='utf-8') as source:
        yield from enumerate(source, 1)


def phases(path: Path, rank: int, run: str, invocations: set) -> dict:
    records = {}
    steps = set()
    for number, line in archive_lines(path):
        marker = PHASE.search(line)
        if marker is None:
            continue  # permits an archive of the original stderr or journal message text
        try:
            key, data = parse_phase(line[marker.end():], rank, run)
            invocations.add(key.invocation)
            if len(invocations) != 1:
                raise ReceiptError(f'mixed invocation: {sorted(invocations)}')
            if key in records:
                raise ReceiptError(f'duplicate phase key {key}')
            if key.step in steps:
                raise ReceiptError(f'duplicate phase step {key.step} for rank={rank}')
            if len(records) == 256:  # producer maximum per invocation
                raise ReceiptError('phase attempt budget exceeded (256)')
            records[key] = data
            steps.add(key.step)
        except ReceiptError as error:
            raise ReceiptError(f'{path}:{number}: {error}') from error
    if not records:
        raise ReceiptError(f'{path}: no phase records for rank={rank}')
    return records


def unique_object(items: list) -> dict:
    obj = {}
    for key, value in items:
        if key in obj:
            raise ReceiptError(f'duplicate iGPU JSON field {key}')
        obj[key] = value
    return obj


def telemetry(path: Path, rank: int, bdf: str, run: str) -> list:
    rows = []
    if not BDF.fullmatch(bdf):
        raise ReceiptError(f'invalid rank-{rank} iGPU BDF: {bdf!r}')
    for number, line in archive_lines(path):
        try:
            row = json.loads(line, object_pairs_hook=unique_object)
            if not isinstance(row, dict) or row.keys() != {
                'schema', 'rank', 'bdf', 'run', 'sample', REAL, MONO, MONO_END, 'metrics', 'unavailable'
            } or row['schema'] != 'dsv41_igpu_v1':
                raise ReceiptError('invalid iGPU record fields or schema')
            if type(row['rank']) is not int or (row['rank'], row['bdf'], row['run']) != (rank, bdf, run):
                raise ReceiptError(f'unexpected iGPU identity; expected rank={rank} bdf={bdf} run={run}')
            if type(row['sample']) is not int or row['sample'] != len(rows) or len(rows) == 3600:
                raise ReceiptError(f'unexpected iGPU sample index {row["sample"]!r}')
            if (any(type(row[k]) is not int or row[k] <= 0 for k in (REAL, MONO, MONO_END))
                    or row[MONO] > row[MONO_END] or (rows and row[MONO] <= rows[-1][MONO_END])):
                raise ReceiptError('invalid iGPU sample interval')
            metrics, missing = row['metrics'], row['unavailable']
            if (not isinstance(metrics, dict) or metrics.keys() != METRICS or not isinstance(missing, dict)
                    or missing.keys() != {k for k, value in metrics.items() if value is None}
                    or any(type(v) is not int for v in metrics.values() if v is not None)
                    or any(not isinstance(v, str) or not v for v in missing.values())):
                raise ReceiptError('invalid iGPU metric availability')
            rows.append(row)
        except ValueError as error:
            raise ReceiptError(f'{path}:{number}: {error}') from error
    if not rows:
        raise ReceiptError(f'{path}: no iGPU samples')
    return rows


def sample_scope(rows: list, start: int) -> dict:
    scope = dict(before=None, covering=None, after=None)
    for row in rows:
        if row[MONO_END] < start:
            scope['before'] = row['sample']
        elif row[MONO] <= start:
            scope['covering'] = row['sample']
        else:
            scope['after'] = row['sample']
            break
    return scope


def join(r0: Path, r1: Path, run: str, igpu: dict) -> dict:
    invocations = set()
    left, right = (phases(path, rank, run, invocations) for rank, path in enumerate((r0, r1)))
    if left.keys() != right.keys():
        examples = []
        for rank, a, b in ((0, left, right), (1, right, left)):
            missing_peer = sorted(a.keys() - b.keys())
            if missing_peer:
                examples.append(f'{len(missing_peer)} rank-{rank}-only, first {missing_peer[0]}')
        raise ReceiptError('unmatched phase key(s): ' + '; '.join(examples))
    groups = defaultdict(list)
    for key in sorted(left):
        a, b = left[key], right[key]
        for field in ('path', 'tier_s'):
            if a[field] != b[field]:
                raise ReceiptError(f'{field} mismatch for {key}: {a[field]} vs {b[field]}')
        pair = dict(seq=key.seq, step=key.step,
                    rank1_minus_rank0_ns={k: b[k] - a[k] for k in GPU_INTERVALS})
        for rank, row in (('rank0', a), ('rank1', b)):
            pair[rank] = {k: row[k] for k in (REAL, MONO, *INTERVALS)}
            if rank in igpu:
                pair[rank]['igpu_sample_scope'] = sample_scope(igpu[rank], row[MONO])
        groups[key.attempt, a['path'], a['tier_s']].append(pair)
    return dict(schema='dsv41_rank_phase_join_v1', run=run, invocation=invocations.pop(), layer=LAYER,
                rows=ROWS, pair_count=len(left), igpu=igpu,
                groups=[dict(attempt=attempt, path=path, tier_s=tier_s, pair_count=len(pairs), pairs=pairs,
                             median_paired_rank1_minus_rank0_ns={
                                 k: median(p['rank1_minus_rank0_ns'][k] for p in pairs) for k in GPU_INTERVALS
                             }) for (attempt, path, tier_s), pairs in sorted(groups.items())])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        'Reports local intervals, not RTT. Supply only archives of one isolated request; phase records do not '
        'include a request ID. Optional iGPU samples are same-host context, not phase join keys.'))
    parser.add_argument('--run', required=True, help='exact TF_DS_RANK_PHASE_RUN label')
    parser.add_argument('rank0', type=Path, help='archived rank-0 log')
    parser.add_argument('rank1', type=Path, help='archived rank-1 log')
    for rank in (0, 1):
        parser.add_argument(f'--igpu{rank}', nargs=2, metavar=('BDF', 'JSONL'),
                            help=f'rank-{rank} expected local iGPU BDF and archived sampler JSONL')
    args = parser.parse_args()
    if not RUN.fullmatch(args.run):
        parser.error('expected 1–32 run label characters [A-Za-z0-9_-]')
    try:
        igpu = {}
        for rank, source in enumerate((args.igpu0, args.igpu1)):
            if source:
                bdf, path = source
                igpu[f'rank{rank}'] = telemetry(Path(path), rank, bdf, args.run)
        report = join(args.rank0, args.rank1, args.run, igpu)
    except (OSError, UnicodeError, ReceiptError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
