#!/usr/bin/env python3
"""Offline W61 cand6 A/B plan, request bodies and strict evidence evaluator."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import sys
from typing import Any

STAGE = dict(engine='2212441', kit='bf2d1482', launcher_sha256=
             'c88ee1aa2bbf7d80135a8e3c13310985e2468b18b46247e42f41447e5aa4dff6')
FILES = {'head': {'head-argmax': '1\n'}, 'blas': {'split-blas-ws': ''},
         'index': {'prefill-share-indexer': ''}}
ARENA_GAIN = {'blas': 32 * 2**20, 'index': 339_746_816}
# 20k reproduces the previously counted 20,696-token cand6 OFF request.
# 75k is a calibration target, not a measurement; use a different leading prefix.
CASES = {'20k': (6000, 20_696, 20_696, 20_696), '75k': (21750, 75_000, 73_500, 76_500)}
WORDS = ('alpha bravo charlie delta echo foxtrot gamma hotel india jade kilo lima mango nova '
         'oscar papa quartz romeo salsa tango ultraviolet vega willow xenon yellow zebra').split()
OUTPUT_TOKENS = 64


def prompt(case):
    count = CASES[case][0]
    rng = random.Random(count)
    prefix = 'Summarize in one word: ' if case == '20k' else 'Analyze this long list: '
    return prefix + ' '.join(rng.choice(WORDS) + str(rng.randrange(100000)) for _ in range(count))


def request_body(case):
    return dict(model='dsv41', messages=[{'role': 'user', 'content': prompt(case)}],
                max_tokens=OUTPUT_TOKENS, seed=CASES[case][0], temperature=0,
                stream=True, stream_options={'include_usage': True}, ignore_eos=True, draft=False)


def request_bytes(case):
    return json.dumps(request_body(case), separators=(',', ':')).encode()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def make_plan(ttft_margin_pct, decode_gain_pct):
    for value in (ttft_margin_pct, decode_gain_pct):
        require(positive(value) and value < 100, 'percentage thresholds must be between 0 and 100')
    cases = {name: dict(target_prompt_tokens=target, min_prompt_tokens=lo, max_prompt_tokens=hi,
                        seed=seed, prompt_sha256=hashlib.sha256(prompt(name).encode()).hexdigest(),
                        request_sha256=hashlib.sha256(request_bytes(name)).hexdigest())
             for name, (seed, target, lo, hi) in CASES.items()}
    boots = []
    for flag, files in FILES.items():
        for rep in range(1, 4):
            case_order = list(cases) if rep % 2 else list(reversed(cases))
            for arm in (('off', 'on') if rep % 2 else ('on', 'off')):
                rank_files = files if arm == 'on' else {}
                boots.append(dict(run_id=f'{len(boots)+1:02d}-{flag}-r{rep}-{arm}',
                                  pair_id=f'{flag}-r{rep}', flag=flag, rep=rep, arm=arm,
                                  rank_files={rank: rank_files for rank in ('rank0', 'rank1')},
                                  case_order=case_order))
    # Planning-only extrapolation: old OFF prefill 20,696 / 15.6619 s and
    # drafts-OFF 119 tokens / 3.626 s. Not a deadline or a 75k observation.
    startup, prefill_rate, decode_span = 49.4, 20_696 / 15.6619, 3.626 * (OUTPUT_TOKENS - 1) / 119
    workload = sum(target / prefill_rate + decode_span for _, target, _, _ in CASES.values())
    boot_s = startup + workload
    pair_s, matrix_s = 2 * boot_s, len(boots) * boot_s
    return dict(version=1, stage=STAGE, cases=cases, completion_tokens=OUTPUT_TOKENS,
                warmup='startup_only_no_inference', diagnostics=False, boots=boots,
                ttft_margin_pct=ttft_margin_pct, decode_gain_pct=decode_gain_pct,
                budget=dict(startup_s=startup, prefill_tok_s=round(prefill_rate, 1),
                            decode_span_s_per_case=round(decode_span, 2),
                            workload_s_per_boot=round(workload, 1), per_boot_s=round(boot_s, 1),
                            per_pair_s=round(pair_s, 1), matrix_s=round(matrix_s, 1),
                            existing_gap_limit_s=600, existing_work_s=380, restore_reserve_s=220,
                            existing_bench_cap_s=78, existing_socket_timeout_s=55,
                            estimated_prefill_s={case: round(target / prefill_rate, 1)
                                                 for case, (_, target, _, _) in CASES.items()},
                            pre_window_qwen38fn_if_unsplit=matrix_s > 600))


def digest(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def validate_boot(boot, observed, plan, seen, config_sha256):
    run_id = boot['run_id']

    def check(condition, reason):
        require(condition, f'{run_id}: {reason}')

    check(observed['run_id'] == run_id, f"expected ordered boot, got {observed['run_id']}")
    check(observed['rank_files'] == boot['rank_files'], 'rank feature files differ from plan')
    check(observed['stage'] == STAGE and observed['stage_verified'] is True, 'missing staged identity verification')
    check(digest(config_sha256) and observed['config_sha256'] == config_sha256, 'effective common config differs')
    check(observed['startup_only_warmup'] is True and observed['diagnostics'] is False,
          'warm-up or timing diagnostics differ from plan')
    check(observed['clean_stop'] is True, 'missing clean supervised stop / health evidence')
    ids = observed['invocation_ids']
    check(isinstance(ids, list) and len(ids) == 2 and
          all(isinstance(i, str) and re.fullmatch('[0-9a-f]{32}', i) and int(i, 16) for i in ids),
          'need both systemd invocation IDs')
    check(len(set(ids)) == 2 and not seen.intersection(ids), 'reused rank invocation ID')
    seen.update(ids)
    runs = observed['runs']
    check([run['case'] for run in runs] == boot['case_order'], 'wrong requested case coverage/order')
    for run in runs:
        case = run['case']
        spec = plan['cases'][case]
        check(run['prompt_sha256'] == spec['prompt_sha256'] and run['request_sha256'] == spec['request_sha256']
              and type(run['seed']) is int
              and run['seed'] == spec['seed'], f'{case}: request bytes/seed differ from plan')
        check(run['done'] is True and digest(run['sha256']) and run['finish'] == 'length',
              f'{case}: incomplete SSE or invalid reply hash/finish')
        for field in ('prompt_tokens', 'completion_tokens', 'total_tokens', 'cached_tokens', 'reasoning_tokens'):
            check(type(run[field]) is int, f'{case}: {field} must be an observed integer')
        check(run['cached_tokens'] == 0, f'{case}: cached_tokens must be zero')
        check(spec['min_prompt_tokens'] <= run['prompt_tokens'] <= spec['max_prompt_tokens'],
              f'{case}: actual prompt tokens outside planned range')
        check(run['completion_tokens'] == OUTPUT_TOKENS and
              run['total_tokens'] == run['prompt_tokens'] + OUTPUT_TOKENS and
              0 <= run['reasoning_tokens'] <= OUTPUT_TOKENS, f'{case}: incomplete usage')
        check(positive(run['ttft']) and positive(run['span']), f'{case}: invalid timing')
    if boot['flag'] in ARENA_GAIN:
        arena = observed['rank1_arena_used_bytes']
        check(type(arena) is int and arena > 0, 'missing rank1 startup arena_used')
        check(observed['split_cases'] == boot['case_order'], 'missing matched split-prefill path evidence')
    head = observed.get('head_fast', [])
    if boot['flag'] == 'head' and boot['arm'] == 'on':
        check({row['rank'] for row in head} == {0, 1}, 'missing fast HEAD evidence for both ranks')
        for row in head:
            check(type(row['rank']) is int and row['mode'] == 'argmax' and
                  type(row['rows']) is int and row['rows'] > 0 and
                  type(row['pairs_bytes']) is int and row['pairs_bytes'] == 8 * row['rows'] and
                  type(row['full_bytes']) is int and row['full_bytes'] == 0, 'wrong fast HEAD wire mode')
    else:
        check(head == [], 'unexpected HEAD path outside fast arm')


def stats(values):
    return dict(min=min(values), median=statistics.median(values), max=max(values))


def spread(values):
    return 100 * (max(values) - min(values)) / statistics.median(values)


def delta(on, off):
    return 100 * (on - off) / off


def evaluate(plan, observed):
    require(plan == make_plan(plan['ttft_margin_pct'], plan['decode_gain_pct']), 'plan differs from canonical schedule')
    require(len(observed) == len(plan['boots']), f"expected {len(plan['boots'])} boot records, got {len(observed)}")
    seen = set()
    config_sha256 = observed[0]['config_sha256']
    paired = {}
    for boot, sample in zip(plan['boots'], observed):
        validate_boot(boot, sample, plan, seen, config_sha256)
        paired.setdefault(boot['pair_id'], {})[boot['arm']] = sample

    flags = {}
    for flag in FILES:
        lengths = {}
        reasons = []
        for case in CASES:
            pairs: list[dict[str, Any]] = []
            for rep in range(1, 4):
                pair_id = f'{flag}-r{rep}'
                off_boot, on_boot = (paired[pair_id][arm] for arm in ('off', 'on'))
                off, on = (next(row for row in b['runs'] if row['case'] == case) for b in (off_boot, on_boot))
                parity = ('sha256', 'finish', 'prompt_tokens', 'completion_tokens', 'total_tokens',
                          'cached_tokens', 'reasoning_tokens')
                require(all(off[k] == on[k] for k in parity), f'{pair_id}/{case}: output, finish or usage mismatch')
                off_tps, on_tps = ((OUTPUT_TOKENS - 1) / row['span'] for row in (off, on))
                pairs.append(dict(pair_id=pair_id, off_run=off_boot['run_id'], on_run=on_boot['run_id'],
                                  prompt_tokens=off['prompt_tokens'], off_ttft_s=off['ttft'], on_ttft_s=on['ttft'],
                                  ttft_delta_pct=delta(on['ttft'], off['ttft']),
                                  off_decode_tok_s=off_tps, on_decode_tok_s=on_tps,
                                  decode_gain_pct=delta(on_tps, off_tps)))
            ttft_off = [p['off_ttft_s'] for p in pairs]
            decode_off = [p['off_decode_tok_s'] for p in pairs]
            ttft_delta = [p['ttft_delta_pct'] for p in pairs]
            decode_gain = [p['decode_gain_pct'] for p in pairs]
            margin = plan['ttft_margin_pct']
            neutral = spread(ttft_off) <= margin and max(map(abs, ttft_delta)) <= margin
            if not neutral:
                reasons.append(f'{case}: TTFT neutrality not shown (paired delta or OFF spread exceeds margin)')
            if flag == 'head' and min(decode_gain) <= max(plan['decode_gain_pct'], spread(decode_off)):
                reasons.append(f'{case}: HEAD decode gain does not clear minimum and OFF spread')
            lengths[case] = dict(pairs=pairs, ttft_delta_pct=stats(ttft_delta), decode_gain_pct=stats(decode_gain),
                                 off_ttft_s=stats(ttft_off), off_ttft_spread_pct=spread(ttft_off),
                                 off_decode_tok_s=stats(decode_off), off_decode_spread_pct=spread(decode_off),
                                 ttft_neutral_within_margin=neutral)
        result: dict[str, Any] = dict(lengths=lengths, reasons=reasons)
        if flag in ARENA_GAIN:
            arena = [(pair['off']['rank1_arena_used_bytes'], pair['on']['rank1_arena_used_bytes'])
                     for pair_id, pair in paired.items() if pair_id.startswith(flag + '-')]
            off_arena = [off for off, _ in arena]
            reductions = [off - on for off, on in arena]
            off_range = max(off_arena) - min(off_arena)
            result['rank1_startup_arena'] = dict(paired_saved_bytes=reductions, saved_bytes=stats(reductions),
                                                 off_bytes=stats(off_arena), off_range_bytes=off_range)
            if min(reductions) < ARENA_GAIN[flag] or min(reductions) <= off_range:
                reasons.append('rank1 startup arena saving below expected amount or OFF variation')
        result['status'] = 'hold' if reasons else 'eligible_for_review'
        flags[flag] = result
    return dict(validated_boots=len(observed), output_finish_usage_parity=True, flags=flags)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='action', required=True)
    plan = subs.add_parser('plan')
    plan.add_argument('--ttft-margin-pct', type=float, required=True)
    plan.add_argument('--decode-gain-pct', type=float, required=True)
    for name in ('prompt', 'request'):
        subs.add_parser(name).add_argument('case', choices=CASES)
    report = subs.add_parser('evaluate')
    report.add_argument('plan', type=Path)
    report.add_argument('records', type=Path)
    args = parser.parse_args()
    try:
        if args.action == 'prompt':
            sys.stdout.buffer.write(prompt(args.case).encode())
            return 0
        if args.action == 'request':
            sys.stdout.buffer.write(request_bytes(args.case))
            return 0
        elif args.action == 'plan':
            result = make_plan(args.ttft_margin_pct, args.decode_gain_pct)
        else:
            result = evaluate(json.loads(args.plan.read_text()),
                              [json.loads(line) for line in args.records.read_text().splitlines()])
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (ValueError, OSError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        print(f'cand6-ab: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
