#!/usr/bin/env python3
"""One synthetic pair through the collector CLI and the real launcher boundary."""
import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid

from cand6_ab import STAGE
from test_rank_candidate import staged_candidate

HERE = Path(__file__).resolve().parent


class CollectorSmoke(unittest.TestCase):
    def test_ordered_pair(self):
        with tempfile.TemporaryDirectory(prefix='cand6-collect-') as tmp, staged_candidate() as fixture:
            launch, state, *_ = fixture
            root = Path(tmp)
            def cli(script, *args):
                return subprocess.run([sys.executable, str(HERE / script), *map(str, args)],
                                      capture_output=True, timeout=10)

            plan_path = root / 'plan.json'
            plan_path.write_bytes(cli('cand6_ab.py', 'plan', '--ttft-margin-pct', 5,
                                      '--decode-gain-pct', 10).stdout)
            plan = json.loads(plan_path.read_bytes())
            boots = plan['boots'][:2]
            pair = [boot['run_id'] for boot in boots]
            bodies = {case: cli('cand6_ab.py', 'request', case).stdout for case in plan['cases']}
            requests = root / 'requests'
            requests.mkdir()
            for case, body in bodies.items():
                (requests / f'{case}.json').write_bytes(body)

            class SSE(BaseHTTPRequestHandler):
                mode = 'complete'
                received = []

                def log_message(self, *_):
                    pass

                def do_POST(self):
                    raw = self.rfile.read(int(self.headers['Content-Length']))
                    self.received.append((self.path, raw))
                    count = next(spec['target_prompt_tokens'] for case, spec in plan['cases'].items()
                                 if bodies[case] == raw)
                    usage = dict(prompt_tokens=count, completion_tokens=64, total_tokens=count + 64,
                                 prompt_tokens_details={'cached_tokens': 0},
                                 completion_tokens_details={'reasoning_tokens': 1})
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/event-stream')
                    self.end_headers()
                    def send(data):
                        self.wfile.write(b'data: ' + data + b'\n\n')
                        self.wfile.flush()
                    self.wfile.write(b': keepalive\n\n')
                    self.wfile.flush()
                    time.sleep(.35 if self.mode == 'wall' else .04)
                    if self.mode == 'wall':
                        return
                    send(b'{"choices":[{"delta":{"reasoning_content":"think"}}]}')
                    time.sleep(.01)
                    send(b'{"choices":[{"delta":{"content":"reply"},"finish_reason":"length"}]}')
                    if self.mode == 'malformed':
                        usage['prompt_tokens_details'] = {'cached_tokens': False}
                    if self.mode != 'missing':
                        send(json.dumps(dict(choices=[], usage=usage)).encode())
                    send(b'[DONE]')

            with ThreadingHTTPServer(('127.0.0.1', 0), SSE) as server:
                worker = threading.Thread(target=server.serve_forever)
                worker.start()
                try:
                    def measure(out, boot, deadline=None):
                        return cli('cand6_collect.py', 'measure', plan_path, out, *pair, boot['run_id'],
                                   requests, '--port', server.server_port, '--measure-deadline',
                                   deadline if deadline is not None else time.monotonic() + 5)

                    def write(path, value):
                        path.write_text(json.dumps(value))

                    def preflight(out, start):
                        out.mkdir()
                        write(out / 'window.json', dict(pair=pair, synthetic=True, stage=STAGE,
                              stage_verified=True, keepalive_s=30, keepalive_config_sha256=exact_config,
                              plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),
                              clock_boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                              start_monotonic=start, work_deadline=start + 380,
                              restore_deadline=start + 600))

                    exact_config = hashlib.sha256(fixture[5].read_bytes()).hexdigest()
                    out = root / 'ok'
                    start = time.monotonic()
                    preflight(out, start)
                    for boot in boots:
                        dest = out / boot['run_id']
                        dest.mkdir()
                        ids, conf = [], []
                        boot_state = state / boot['run_id']
                        boot_state.mkdir(mode=0o700)
                        for rank in (0, 1):
                            rank_state = boot_state / f'rank{rank}'
                            rank_state.mkdir(exist_ok=True, mode=0o700)
                            for name, value in boot['rank_files'][f'rank{rank}'].items():
                                (rank_state / name).write_text(value)
                            fake = launch(rank, target=boot_state)
                            self.assertEqual(fake.returncode, 0, fake.stderr)
                            _, env, _ = json.loads(fake.stdout)
                            self.assertEqual(env.get('TF_DS_HEAD_ARGMAX'), '1' if boot['arm'] == 'on' else None)
                            if rank == 0:
                                self.assertEqual(env['TENSORFOLD_SSE_KEEPALIVE'], '30')
                            ids.append(uuid.uuid4().hex)
                            conf.append(env['TF_DS_CONF'])
                        common = dest / 'effective-common.json'
                        write(common, {'rank_configs': conf})
                        write(dest / 'ready.json', dict(run_id=boot['run_id'], invocation_ids=ids,
                              rank0_config_sha256=conf[0], keepalive_s=30,
                              config_sha256=hashlib.sha256(common.read_bytes()).hexdigest(),
                              rank_files=boot['rank_files'], startup_only_warmup=True,
                              diagnostics=False, ready_monotonic=time.monotonic()))
                        measured = measure(out, boot)
                        self.assertEqual(measured.returncode, 0, measured.stderr)
                        write(dest / 'stop.json', dict(invocation_ids=ids, clean_stop=True,
                              stopped_monotonic=time.monotonic()))
                        for rank in (0, 1):
                            journal = [dict(_SYSTEMD_INVOCATION_ID=ids[rank], MESSAGE='fake supervisor startup')]
                            if rank == 1:
                                journal.append(dict(_SYSTEMD_INVOCATION_ID=ids[rank],
                                    MESSAGE='fake wrapper {"rank": 1, "loaded_s": 1, "arena_used": 42}'))
                            if boot['arm'] == 'on':
                                journal.append(dict(_SYSTEMD_INVOCATION_ID=ids[rank],
                                    MESSAGE=f'info: dsv41: head rank={rank} mode=argmax rows=1 pairs_bytes=8 full_bytes=0'))
                            if rank == 1:
                                for row in journal:
                                    row['_SYSTEMD_USER_INVOCATION_ID'] = row['_SYSTEMD_INVOCATION_ID']
                                    row['_SYSTEMD_INVOCATION_ID'] = '0' * 32
                            (dest / f'rank{rank}.journal.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in journal))
                    write(out / 'restore.json', dict(production_healthy=True, restored_monotonic=time.monotonic()))
                    result = cli('cand6_collect.py', 'finalize', plan_path, out, *pair)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    records = [json.loads(line) for line in (out / 'records.jsonl').read_text().splitlines()]
                    self.assertEqual([row['run_id'] for row in records], pair)
                    self.assertEqual(len({i for row in records for i in row['invocation_ids']}), 4)
                    self.assertTrue(all(row['synthetic'] for row in records))
                    self.assertEqual([row['rank1_arena_used_bytes'] for row in records], [42, 42])
                    self.assertEqual({row['rank'] for row in records[1]['head_fast']}, {0, 1})
                    self.assertEqual(SSE.received, [('/v1/chat/completions', bodies[case])
                                                    for boot in boots for case in boot['case_order']])
                    for row in records:
                        for run in row['runs']:
                            self.assertGreaterEqual(run['ttft'], .035)
                            self.assertGreater(run['span'], 0)
                            self.assertEqual(run['sha256'], hashlib.sha256(b'thinkreply').hexdigest())
                            self.assertEqual(run['cached_tokens'], 0)
                    for mode, reason in [('malformed', b'cached_tokens'), ('missing', b'missing usage'),
                                         ('expired', b'measurement deadline'), ('wall', b'measurement deadline')]:
                        with self.subTest(mode=mode):
                            SSE.mode = mode
                            invalid = root / mode
                            start = time.monotonic()
                            preflight(invalid, start)
                            dest = invalid / pair[0]
                            dest.mkdir()
                            ready = json.loads((out / pair[0] / 'ready.json').read_bytes())
                            write(dest / 'ready.json', dict(ready, ready_monotonic=time.monotonic()))
                            (dest / 'effective-common.json').write_bytes(
                                (out / pair[0] / 'effective-common.json').read_bytes())
                            deadline = {'expired': start, 'wall': time.monotonic() + .15}.get(mode)
                            result = measure(invalid, boots[0], deadline)
                            self.assertNotEqual(result.returncode, 0)
                            self.assertIn(reason, result.stderr)
                            self.assertTrue((dest / 'measurement.jsonl').is_file())
                            self.assertFalse((invalid / 'records.jsonl').exists())
                finally:
                    server.shutdown()
                    worker.join()


if __name__ == '__main__':
    unittest.main()