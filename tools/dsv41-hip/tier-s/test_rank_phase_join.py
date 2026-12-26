import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


RUN = 'fixture-97'
EPOCH = '0123456789abcdef0123456789abcdef'
BDF = '0000:aa:00.0'  # synthetic; the same PCI address can exist on both hosts
CLI = Path(__file__).with_name('rank_phase_join.py')


def phase(rank, seq=10, *, step=None, attempt='verify', path='replay', tier_s='true', gate=None):
    """Synthetic Zig log record. Rank clocks deliberately have different origins."""
    mono = (rank + 1) * 10_000
    return (f'info: dsv41_rank_phase_v1 run={RUN} invocation={EPOCH} rank={rank} seq={seq} '
            f'step={seq if step is None else step} attempt={attempt} layer=20 rows=6 path={path} '
            f'tier_s={tier_s} host_realtime_ns={mono * 100} host_monotonic_ns={mono} '
            f'cpu_forward_enqueue_ns={30 - rank} gpu_gate_up_ns={100 + rank * 50 if gate is None else gate} '
            f'gpu_down_reduce_ns={70 + rank} gpu_gather_stream_ns={90 - rank * 40}\n')


def igpu(rank, sample, mono):
    return dict(schema='dsv41_igpu_v1', bdf=BDF, rank=rank, run=RUN, sample=sample,
                host_realtime_ns=mono * 100, host_monotonic_ns=mono, host_monotonic_end_ns=mono + 10,
                metrics=dict(sclk_mhz=500, mclk_mhz=None, temp1_millic=45000,
                             power1_average_uw=None, power1_input_uw=None, power1_cap_uw=None,
                             power1_cap_min_uw=None, power1_cap_max_uw=None),
                unavailable={k: 'missing' for k in ('mclk_mhz', 'power1_average_uw', 'power1_input_uw',
                                                    'power1_cap_uw', 'power1_cap_min_uw', 'power1_cap_max_uw')})


class RankPhaseJoinTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=CLI.parent)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cli(self, r0, r1, samples=None):
        paths = [self.root / f'r{rank}.log' for rank in (0, 1)]
        for path, content in zip(paths, (r0, r1)):
            path.write_text(content, encoding='ascii')
        args = ['--run', RUN, *map(str, paths)]
        if samples is not None:
            for rank, rows in enumerate(samples):
                path = self.root / f'igpu{rank}.jsonl'
                path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='ascii')
                args.extend((f'--igpu{rank}', BDF, str(path)))
        return subprocess.run([sys.executable, '-B', str(CLI), *args], capture_output=True, text=True, timeout=5)

    def accepted(self, r0, r1, samples=None):
        result = self.cli(r0, r1, samples)
        self.assertEqual(0, result.returncode, result.stderr)
        return json.loads(result.stdout)

    def rejected(self, r0, r1, reason, samples=None):
        result = self.cli(r0, r1, samples)
        self.assertEqual(2, result.returncode, result.stderr)
        self.assertEqual('', result.stdout)
        self.assertIn(reason, result.stderr)

    def test_exact_pairs_and_separate_strata(self):
        def rows(rank):
            return [phase(rank), phase(rank, 12, gate=(200, 207)[rank]), phase(rank, 14, path='capture'),
                    phase(rank, 15, path='eager'), phase(rank, 16, tier_s='false'),
                    phase(rank, step=11, attempt='redo', tier_s='false')]

        report = self.accepted('unrelated startup\n' + ''.join(rows(0)), ''.join(reversed(rows(1))))
        self.assertEqual((RUN, EPOCH, 20, 6, 6),
                         tuple(report[k] for k in ('run', 'invocation', 'layer', 'rows', 'pair_count')))
        groups = {(g['attempt'], g['path'], g['tier_s']): g for g in report['groups']}
        self.assertEqual({('verify', 'replay', True): 2, ('verify', 'capture', True): 1,
                          ('verify', 'eager', True): 1, ('verify', 'replay', False): 1,
                          ('redo', 'replay', False): 1}, {k: v['pair_count'] for k, v in groups.items()})
        replay = groups['verify', 'replay', True]
        self.assertEqual([(10, 10), (12, 12)], [(p['seq'], p['step']) for p in replay['pairs']])
        self.assertEqual((10, 11), tuple(groups['redo', 'replay', False]['pairs'][0][k] for k in ('seq', 'step')))
        pair = replay['pairs'][0]
        self.assertEqual(150, pair['rank1']['gpu_gate_up_ns'])
        self.assertEqual((30, 29), tuple(pair[rank]['cpu_forward_enqueue_ns'] for rank in ('rank0', 'rank1')))
        self.assertEqual({'gpu_gate_up_ns': 50, 'gpu_down_reduce_ns': 1, 'gpu_gather_stream_ns': -40},
                         pair['rank1_minus_rank0_ns'])
        self.assertEqual({'gpu_gate_up_ns': 28.5, 'gpu_down_reduce_ns': 1, 'gpu_gather_stream_ns': -40},
                         replay['median_paired_rank1_minus_rank0_ns'])

    def test_reject_invalid_wire_identity_even_when_ranks_match(self):
        cases = [
            (lambda r: phase(r) + phase(r, 9, step=10, attempt='redo'), 'duplicate phase step'),
            (lambda r: phase(r, step=12, attempt='redo'), 'invalid redo step'),
            (lambda r: phase(r).replace(EPOCH, '0' * 32), 'invalid invocation'),
            (lambda r: phase(r, 1 << 64), 'invalid seq'),
            (lambda r: phase(r, gate=1 << 64), 'invalid gpu_gate_up_ns'),
            (lambda r: phase(r).replace(f'host_monotonic_ns={(r + 1) * 10000}', 'host_monotonic_ns=0'),
             'invalid host timestamp'),
        ]
        for records, reason in cases:
            with self.subTest(reason=reason):
                self.rejected(records(0), records(1), reason)

    def test_attempt_budget_includes_redo(self):
        def log(rank):
            return ''.join(phase(rank, seq) for seq in range(255)) + phase(rank, 254, step=255, attempt='redo')

        left, right = log(0), log(1)
        self.assertEqual(256, self.accepted(left, right)['pair_count'])
        self.rejected(left, right + phase(1, 256), 'phase attempt budget exceeded')

    def test_incomplete_or_ambiguous_phases_never_emit_partial_report(self):
        r0, r1 = phase(0), phase(1)
        unavailable = r1.split(' path=')[0].replace('info:', 'warning:') + ' unavailable=BadRankPhaseClock\n'
        cases = [
            (r0, r1 + r1, 'duplicate phase key'),
            (r0, r1.replace(EPOCH, 'a' * 32), 'mixed invocation'),
            (r0, r1 + phase(1, 12).replace(RUN, 'other-run'), 'unexpected run'),
            (r0 + phase(0, 12), r1, 'unmatched phase key'),
            (r0, phase(1, step=11, attempt='redo', tier_s='false'), 'unmatched phase key'),
            (r0 + phase(0, 12), r1 + unavailable.replace('seq=10 step=10', 'seq=12 step=12'), 'unavailable phase'),
            (r0, phase(1, path='capture'), 'path mismatch'),
            (r0, phase(1, tier_s='false'), 'tier_s mismatch'),
            (r0, r1.replace('rows=6', 'rows=4'), 'expected layer=20 rows=6'),
            (r0, r1.replace('layer=20', 'layer=21'), 'expected layer=20 rows=6'),
            (r0, r1.replace('rank=1', 'rank=0'), 'expected rank=1'),
            (r0, r1.replace('step=10', 'step=11'), 'invalid verify step'),
            (r0, r1.replace('gpu_gather_stream_ns=50', 'gpu_gate_up_ns=50'), 'duplicate phase field'),
            (r0, r1.replace('gpu_gather_stream_ns=50', 'gpu_gather_stream_ns=-1'), 'invalid gpu_gather_stream_ns'),
            (r0, r1.split(' gpu_gather_stream_ns=')[0], 'invalid phase fields'),
            ('startup only', 'startup only', 'no phase records'),
        ]
        for left, right, reason in cases:
            with self.subTest(reason=reason):
                self.rejected(left, right, reason)

    def test_telemetry_is_same_host_context_not_a_join_key(self):
        samples = [[igpu(0, 0, 9900), igpu(0, 1, 10100)], [igpu(1, 0, 19995), igpu(1, 1, 20100)]]
        report = self.accepted(phase(0), phase(1), samples)
        pair = report['groups'][0]['pairs'][0]
        self.assertEqual({'before': 0, 'covering': None, 'after': 1}, pair['rank0']['igpu_sample_scope'])
        self.assertEqual({'before': None, 'covering': 0, 'after': 1}, pair['rank1']['igpu_sample_scope'])
        self.assertIsNone(report['igpu']['rank0'][0]['metrics']['mclk_mhz'])
        self.assertEqual('missing', report['igpu']['rank0'][0]['unavailable']['mclk_mhz'])
        later = self.accepted(phase(0), phase(1), [[igpu(0, 0, 11000)], samples[1]])
        self.assertEqual({'before': None, 'covering': None, 'after': 0},
                         later['groups'][0]['pairs'][0]['rank0']['igpu_sample_scope'])

    def test_one_sided_telemetry_includes_interval_boundaries(self):
        for start in (9990, 10000):
            with self.subTest(start=start):
                report = self.accepted(phase(0), phase(1), [[igpu(0, 0, start)]])
                pair = report['groups'][0]['pairs'][0]
                self.assertEqual(0, pair['rank0']['igpu_sample_scope']['covering'])
                self.assertNotIn('igpu_sample_scope', pair['rank1'])

    def test_reject_wrong_or_damaged_telemetry_scope(self):
        r0, r1 = phase(0), phase(1)
        local = [igpu(0, 0, 9900)]
        other = igpu(1, 0, 19995)
        for change, reason in [({'bdf': '0000:bb:00.0'}, 'unexpected iGPU identity'),
                               ({'rank': 0}, 'unexpected iGPU identity'),
                               ({'run': 'other-run'}, 'unexpected iGPU identity'),
                               ({'host_monotonic_end_ns': 42}, 'invalid iGPU sample interval'),
                               ({'sample': 1}, 'unexpected iGPU sample index'),
                               ({'unavailable': {}}, 'invalid iGPU metric availability')]:
            with self.subTest(change=change):
                self.rejected(r0, r1, reason, [local, [dict(other, **change)]])
        self.rejected(r0, r1, 'unexpected iGPU sample index', [local, [other, other]])
        self.rejected(r0, r1, 'no iGPU samples', [local, []])


if __name__ == '__main__':
    unittest.main()
