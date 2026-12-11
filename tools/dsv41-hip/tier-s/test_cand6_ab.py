#!/usr/bin/env python3
"""One end-to-end fixture for the offline planner and evaluator (no model)."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any
import unittest

CLI = Path(__file__).with_name('cand6_ab.py')


def cli(*args):
    return subprocess.run([sys.executable, str(CLI), *map(str, args)],
                          capture_output=True, check=False)


class Cand6AB(unittest.TestCase):
    def test_planned_boots_and_exact_cache_admission(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan_file, rows_file = (Path(tmp) / name for name in ('plan.json', 'runs.jsonl'))
            planned = cli('plan', '--ttft-margin-pct', 3, '--decode-gain-pct', 2)
            self.assertEqual(planned.returncode, 0, planned.stderr)
            plan_file.write_bytes(planned.stdout)
            plan = json.loads(planned.stdout)
            self.assertEqual(len(plan['boots']), 18)
            self.assertEqual(plan['budget']['existing_work_s'], 380)
            self.assertEqual(plan['budget']['restore_reserve_s'], 220)
            self.assertTrue(plan['budget']['pre_window_qwen38fn_if_unsplit'])
            for case, spec in plan['cases'].items():
                prompt = cli('prompt', case)
                self.assertEqual(prompt.returncode, 0, prompt.stderr)
                self.assertEqual(hashlib.sha256(prompt.stdout).hexdigest(), spec['prompt_sha256'])
                request = cli('request', case)
                self.assertEqual(request.returncode, 0, request.stderr)
                self.assertEqual(hashlib.sha256(request.stdout).hexdigest(), spec['request_sha256'])
                body = json.loads(request.stdout)
                self.assertEqual(body['messages'][0]['content'].encode(), prompt.stdout)
                self.assertEqual(body['seed'], spec['seed'])
                self.assertFalse(body['draft'])

            rows: list[dict[str, Any]] = []
            for flag, files in (('head', {'head-argmax': '1\n'}), ('blas', {'split-blas-ws': ''}),
                                ('index', {'prefill-share-indexer': ''})):
                boots = [b for b in plan['boots'] if b['flag'] == flag]
                self.assertEqual([b['arm'] for b in boots], ['off', 'on', 'on', 'off', 'off', 'on'])
                self.assertEqual([b['case_order'] for b in boots],
                                 [['20k', '75k']]*2 + [['75k', '20k']]*2 + [['20k', '75k']]*2)
                for b in boots:
                    expected = files if b['arm'] == 'on' else {}
                    self.assertEqual(b['rank_files'], {'rank0': expected, 'rank1': expected})
            for i, boot in enumerate(plan['boots']):
                on = boot['arm'] == 'on'
                arena = 4_563_983_984
                if on and boot['flag'] == 'blas':
                    arena -= 32 * 2**20
                if on and boot['flag'] == 'index':
                    arena -= 340_000_000
                runs = []
                for case in boot['case_order']:
                    spec = plan['cases'][case]
                    prompt_tokens = spec['target_prompt_tokens']
                    # Indexer's noisy OFF controls must not be called neutral.
                    jitter = (boot['rep'] - 1) * 0.04 if boot['flag'] == 'index' else 0
                    runs.append(dict(case=case, prompt_sha256=spec['prompt_sha256'],
                                     request_sha256=spec['request_sha256'],
                                     seed=spec['seed'], done=True, finish='length', sha256='f' * 64,
                                     prompt_tokens=prompt_tokens, cached_tokens=0,
                                     reasoning_tokens=0, completion_tokens=plan['completion_tokens'],
                                     total_tokens=prompt_tokens+plan['completion_tokens'],
                                     ttft=(15 if case == '20k' else 57)*(1+jitter),
                                     span=3.5 if on and boot['flag'] == 'head' else 4))
                rows.append(dict(run_id=boot['run_id'], rank_files=boot['rank_files'],
                                 invocation_ids=[f'{2*i+1:032x}', f'{2*i+2:032x}'],
                                 stage=plan['stage'], stage_verified=True, config_sha256='a' * 64,
                                 startup_only_warmup=True, diagnostics=False, clean_stop=True,
                                 runs=runs, rank1_arena_used_bytes=arena, split_cases=boot['case_order'],
                                 head_fast=[dict(rank=r, mode='argmax', rows=1,
                                                 pairs_bytes=8, full_bytes=0) for r in (0, 1)]
                                 if on and boot['flag'] == 'head' else []))

            def evaluate():
                rows_file.write_text(''.join(json.dumps(row)+'\n' for row in rows))
                return cli('evaluate', plan_file, rows_file)

            valid = evaluate()
            self.assertEqual(valid.returncode, 0, valid.stderr)
            report = json.loads(valid.stdout)
            self.assertEqual(report['validated_boots'], 18)
            self.assertEqual(report['flags']['head']['status'], 'eligible_for_review')
            self.assertEqual(report['flags']['blas']['status'], 'eligible_for_review')
            self.assertEqual(report['flags']['index']['status'], 'hold')
            self.assertTrue(report['output_finish_usage_parity'])
            head_long = report['flags']['head']['lengths']['75k']
            self.assertAlmostEqual(head_long['decode_gain_pct']['median'], 100 / 7)
            self.assertEqual(head_long['ttft_delta_pct']['median'], 0)
            self.assertGreater(report['flags']['index']['lengths']['75k']['off_ttft_spread_pct'], 3)
            for lengths in (flag['lengths'] for flag in report['flags'].values()):
                self.assertEqual({k: len(v['pairs']) for k, v in lengths.items()}, {'20k': 3, '75k': 3})
            rows[1]['runs'][0]['cached_tokens'] = 1
            invalid = evaluate()
            self.assertNotEqual(invalid.returncode, 0)
            self.assertIn(b'cached_tokens must be zero', invalid.stderr)
            self.assertFalse(invalid.stdout)


if __name__ == '__main__':
    unittest.main()
