"""CPU-only P14 pack contract, using sparse synthetic TFDSRK01 shards."""
import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ENTRY = struct.Struct('<96sQQQQ')
PROJECTIONS = ('w1', 'w3', 'w2')
EXPERTS = 384


def rank_cache(path, tensors):
    rows = []
    offset = 0
    with path.open('wb') as f:
        for key, dtype, shape, size, prefix in tensors:
            rows.append((key, dtype, shape, offset, size))
            f.write(prefix)
            offset += size
            f.seek(offset)
        f.write(json.dumps(rows).encode())
        f.write(struct.pack('<Q8s', offset, b'TFDSRK01'))


def fixture(path, mismatched=False, edit_ranks=None, first=18, extra_layers=()):
    rank_tensors = [[], []]
    names = {'cos', 'sin'}
    edit_header: dict[str, dict] = {'__metadata__': {'format': 'strixfold-edit/1'}}
    edit_data = bytearray()

    def tensor(rank, key, dtype, shape, size, first=b''):
        rank_tensors[rank].append((key, dtype, shape, size, first))

    def plain(dst, src, dtype, shape, count, suffix='None'):
        names.add(dst)
        prefix = b'\x80\x3f' if dtype == 'bfloat16' else b''
        tensor(0, f'{src}|{suffix}', dtype, shape, count * (4 if dtype == 'float32' else 2), prefix)

    dense_tiles = struct.pack('<32h', *range(32))
    # Mark the first int16 word in each tile, so axis swaps are observable.
    dense_raw = b''.join(dense_tiles[i:i+2] + bytes(126) for i in range(0, 64, 2))

    def linear(dst, src, rank, k, n, cols='None', rows='None', expert=None):
        key = f'{src}|{cols}|{rows}|'
        k2 = 8 if expert is None else (12 if src.endswith('.w2') else (4, 6)[expert % 2])
        if mismatched and src == 'layers.18.ffn.experts.1.w3' and rank == 0:
            k2 = 8
        names.add(dst + ('.tr' if expert is None else f'.tr.{expert}'))
        marks = dense_raw if dst == '18.qa' else b''
        if expert is not None:
            # Position beyond the first strip: a dense transpose would move it.
            marks = struct.pack('<h', expert + 1) + bytes(8 * 8 * k2 * 2 - 2) + struct.pack('<h', 0x4300 + rank)
        if '.oa.' in dst:
            marks = struct.pack('<h', int(src.rsplit('.', 1)[1]) + 1)
        tensor(rank, key+'tr', 'int16', [k//16, n//16, 8*k2], k*n*k2//16, marks)
        prefix = struct.pack('<H', 0x3000 + expert) if expert is not None else b'\x00\xbc'
        for part, width in (('suh', k), ('svh', n)):
            names.add(dst+'.'+part)
            tensor(rank, key+part, 'float16', [width], width*2, prefix)

    def hc(dst, p, kind):
        for part, dims, count in (('fn', [24, 512], 24*512), ('scale', [3], 3), ('base', [24], 24)):
            plain(f'{dst}.{part}', f'{p}hc_{kind}_{part}', 'float32', dims, count, 'torch.float32')
        plain(dst+'.norm', p+kind+'_norm.weight', 'bfloat16', [128], 128)

    def edit_projection(layer, proj, rank):
        for part, width in (('r', 128), ('g', 128), ('alpha', 1)):
            key = f'layers.{layer}.{proj}.edit.{part}'
            shape = [rank, width] if part == 'r' and rank is not None else [width]
            value = 0.25 if proj.startswith('attn') else -0.5
            raw = b''.join(struct.pack('<f', value + i) * width for i in range(shape[0] if len(shape) == 2 else 1))
            edit_header[key] = {'dtype': 'F32', 'shape': shape,
                                'data_offsets': [len(edit_data), len(edit_data)+len(raw)]}
            edit_data.extend(raw)

    for layer in (*extra_layers, *range(first, 21)):
        p = f'layers.{layer}.'
        hc(f'{layer}.am', p, 'attn')
        if layer == 20:
            linear('20.comp', p+'attn.compressor.wkv', 0, 128, 128)
            plain('20.norm', p+'attn.compressor.norm.weight', 'bfloat16', [128], 128)
            linear('20.idx', p+'attn.indexer.wk', 0, 128, 128)
            plain('20.inorm', p+'attn.indexer.k_norm.weight', 'bfloat16', [128], 128)
            continue
        hc(f'{layer}.fm', p, 'ffn')
        linear(f'{layer}.qa', p+'attn.wq_a', 0, 128, 256)
        plain(f'{layer}.qn', p+'attn.q_norm.weight', 'bfloat16', [256], 256)
        linear(f'{layer}.kv', p+'attn.wkv', 0, 128, 128)
        plain(f'{layer}.kn', p+'attn.kv_norm.weight', 'bfloat16', [128], 128)
        plain(f'{layer}.gate.weight', p+'ffn.gate.weight', 'float16', [384, 128], 384*128, 'torch.float16')
        plain(f'{layer}.gate.bias', p+'ffn.gate.bias', 'float32', [384], 384, 'torch.float32')
        if edit_ranks is None:
            for proj in ('attn.wo_b', 'ffn.shared_experts.w2'):
                edit_projection(layer, proj, None)
        for rank in (0, 1):
            dst = f'{layer}.ranks.{rank}.'
            half = '(0, 256)' if rank == 0 else '(256, 512)'
            qb = '(0, 512)' if rank == 0 else '(512, 1024)'
            ob = '(0, 512)' if rank == 0 else '(512, 1024)'
            linear(dst+'qb', p+'attn.wq_b', rank, 256, 512, cols=qb)
            names.add(dst+'sink')
            sink = struct.pack('<8f', *(100*rank + j for j in range(8)))
            tensor(rank, p+'attn.attn_sink|torch.float32', 'float32', [8], len(sink), sink)
            for slot in range(4):
                linear(dst+f'oa.{slot}', p+f'attn.wo_a.slice.{4*rank+slot}', rank, 128, 128)
            linear(dst+'ob', p+'attn.wo_b', rank, 512, 128, rows=ob)
            names.update(dst+f'{edit}.{part}' for edit in ('oe', 'se') for part in ('r', 'g', 'alpha'))
            for proj in PROJECTIONS:
                cols, rows = ('None', half) if proj == 'w2' else (half, 'None')
                k, n = (256, 128) if proj == 'w2' else (128, 256)
                linear(dst+'shared.'+proj, p+'ffn.shared_experts.'+proj, rank, k, n, cols, rows)
                for e in range(EXPERTS):
                    linear(dst+'experts.'+proj, p+f'ffn.experts.{e}.{proj}', rank, k, n, cols, rows, e)

    if edit_ranks is not None:
        for (layer, proj), rank in edit_ranks.items():
            edit_projection(layer, proj, rank)
    paths = [path/'rank0.bin', path/'rank1.bin']
    for filename, tensors in zip(paths, rank_tensors):
        rank_cache(filename, tensors)
    header = json.dumps(edit_header).encode()
    header += b' ' * (-len(header) % 8)
    (path/'edit').write_bytes(struct.pack('<Q', len(header)) + header + edit_data)
    for name, f in zip(('cos', 'sin'), (0.125, -0.25)):
        (path/f'rope-compressed-{name}.f32').write_bytes(struct.pack('<f', f) * 96 + bytes(128))
    return (['--rank', *map(str, paths), '--rope', str(path), '--edit', str(path/'edit'),
             '--max-tokens', '3', '--out', str(path/'pack'),
             *(['--first-layer', str(first)] if first != 18 else [])], names)


def run_cli(args):
    import stage_p14

    # Only geometry is reduced. The CLI, schema, both layers/ranks, and all 384 expert paths are real.
    with patch.multiple(stage_p14, HIDDEN=128, HEAD_DIM=128, Q_LORA=256, O_LORA=128,
                        HEADS_PER_RANK=4, HALF_WIDTH=256), patch.object(sys, 'argv', ['stage_p14.py', *args]):
        stage_p14.main()


class PackTest(unittest.TestCase):
    def test_binary_layout(self):
        with tempfile.TemporaryDirectory(dir=HERE) as dd:
            root = Path(dd)
            args, names = fixture(root)
            run_cli(args)
            with (root/'pack').open('rb') as f:
                # Whole-pack witness captured with the unmodified legacy stager.
                self.assertEqual(hashlib.file_digest(f, 'sha256').hexdigest(),
                                 '3dec887e960c80b802988b71f5765d029dc26cee37afbad361f0f9864474d033')
                f.seek(0)
                magic, tokens, count = struct.unpack('<8sQQ', f.read(24))
                self.assertEqual((magic, tokens, count), (b'TFP14W01', 3, len(names)))
                entries = {}
                end = 24 + count * 128
                for _ in range(count):
                    padded, at, size, k2, reserved = ENTRY.unpack(f.read(128))
                    key = padded.rstrip(b'\0').decode('ascii')
                    self.assertNotIn(key, entries)
                    self.assertEqual((at % 256, reserved), (0, 0))
                    self.assertGreaterEqual(at, end)
                    end = at + size
                    entries[key] = at, size, k2
                self.assertEqual(set(entries), names)
                self.assertEqual(end, (root/'pack').stat().st_size)

                def read(key, k2=0):
                    at, size, actual_k2 = entries[key]
                    self.assertEqual(actual_k2, k2)
                    f.seek(at)
                    return f.read(size)

                self.assertEqual(read('cos'), struct.pack('<96f', *([0.125]*96)))
                self.assertEqual(read('sin'), struct.pack('<96f', *([-0.25]*96)))
                self.assertEqual(read('19.ranks.1.sink'), struct.pack('<4f', 104., 105., 106., 107.))
                self.assertEqual(read('18.ranks.1.oa.0.tr', 8)[:2], b'\x05\x00')
                self.assertEqual(read('19.ranks.1.oe.alpha'), struct.pack('<f', 0.25))
                self.assertEqual(read('18.ranks.0.se.g'), struct.pack('<f', -0.5)*128)
                self.assertEqual(read('18.qa.suh'), b'\x00\xbc' + bytes(254))
                tr = read('18.qa.tr', 8)
                tiles = (*range(8), *range(16, 24), *(0,)*48, *range(8, 16), *range(24, 32), *(0,)*48)
                self.assertEqual(tr, b''.join(struct.pack('<h', z) + bytes(126) for z in tiles))
                ep = '19.ranks.1.experts.w1'
                raw = read(ep+'.tr.383', 6)
                self.assertEqual(raw, struct.pack('<h', 384) + bytes(766) + b'\x01\x43' + bytes(11518))
                self.assertEqual(len(read('18.ranks.0.experts.w2.tr.0', 12)), 256*128*12//16)
                self.assertEqual(read(ep+'.suh'), b''.join(struct.pack('<H', 0x3000 + e) + bytes(254)
                                                         for e in range(384)))
                self.assertEqual(read(ep+'.svh'), b''.join(struct.pack('<H', 0x3000 + e) + bytes(510)
                                                         for e in range(384)))
                self.assertEqual(read('20.inorm'), b'\x80\x3f' + bytes(254))

    def test_rank_k_and_sparse_edits(self):
        with tempfile.TemporaryDirectory(dir=HERE) as dd:
            root = Path(dd)
            args, _ = fixture(root, edit_ranks={(18, 'attn.wo_b'): 2, (19, 'ffn.shared_experts.w2'): 1})
            run_cli(args)
            source = (root/'edit').read_bytes()
            edit_id = int(hashlib.sha256(source).hexdigest()[:16], 16)
            with (root/'pack').open('rb') as f:
                magic, tokens, count, digest = struct.unpack('<8sQQQ', f.read(32))
                self.assertEqual((magic, tokens, digest), (b'TFP14W02', 3, edit_id))
                entries = {}
                for _ in range(count):
                    padded, at, size, k2, reserved = ENTRY.unpack(f.read(128))
                    entries[padded.rstrip(b'\0').decode()] = at, size, k2, reserved
                for rank in (0, 1):
                    for li, proj, rows in ((18, 'oe', (0.25, 1.25)), (19, 'se', (-0.5,))):
                        stem = f'{li}.ranks.{rank}.{proj}'
                        for part, raw in (('r', b''.join(struct.pack('<f', v)*128 for v in rows)),
                                          ('g', struct.pack('<f', rows[0])*128),
                                          ('alpha', struct.pack('<f', rows[0]))):
                            at, size, k2, reserved = entries[stem+'.'+part]
                            self.assertEqual((at % 256, size, k2, reserved), (0, len(raw), 0, 0))
                            f.seek(at)
                            self.assertEqual(f.read(size), raw)
                    for li, proj in ((18, 'se'), (19, 'oe')):
                        self.assertFalse(any(s.startswith(f'{li}.ranks.{rank}.{proj}.') for s in entries))

    def test_plain_tail_with_rank_k_elsewhere_and_without_edit(self):
        with tempfile.TemporaryDirectory(dir=HERE) as dd:
            root = Path(dd)
            args, names = fixture(root, edit_ranks={(39, 'attn.wo_b'): 2, (0, 'ffn.shared_experts.w2'): 2})
            expected = {name for name in names if '.oe.' not in name and '.se.' not in name}
            for bound in (True, False):
                if not bound:
                    at = args.index('--edit')
                    del args[at:at+2]
                run_cli(args)
                with (root/'pack').open('rb') as f:
                    magic, _, count = struct.unpack('<8sQQ', f.read(24))
                    self.assertEqual(magic, b'TFP14W02' if bound else b'TFP14W01')
                    if bound:
                        self.assertEqual(f.read(8), struct.pack('<Q', int(hashlib.sha256((root/'edit').read_bytes()).hexdigest()[:16], 16)))
                    self.assertEqual({ENTRY.unpack(f.read(128))[0].rstrip(b'\0').decode() for _ in range(count)}, expected)

    def test_first_layer_15_packs_layers_15_to_19(self):
        def entries_of(root):
            with (root/'pack').open('rb') as f:
                magic, _, count, _ = struct.unpack('<8sQQQ', f.read(32))
                self.assertEqual(magic, b'TFP14W01')
                f.seek(24)
                return {ENTRY.unpack(f.read(128))[0].rstrip(b'\0').decode() for _ in range(count)}

        with tempfile.TemporaryDirectory(dir=HERE) as dd:
            root = Path(dd)
            # L14 in the shards must stay out of the pack.
            args, names = fixture(root, first=15, extra_layers=(14,))
            at = args.index('--edit')
            del args[at:at+2]
            run_cli(args)
            got = entries_of(root)
            expected = {n for n in names if '.oe.' not in n and '.se.' not in n and not n.startswith('14.')}
            self.assertEqual(got, expected)
            layers = {int(n.split('.')[0]) for n in got if n[0].isdigit()}
            self.assertEqual(layers, set(range(15, 21)))
            # Every helper layer brings the same per-layer set as L18 did.
            per_layer = {li: {n.split('.', 1)[1] for n in got if n.startswith(f'{li}.')} for li in range(15, 20)}
            self.assertTrue(all(v == per_layer[18] for v in per_layer.values()))
            self.assertIn('15.ranks.1.experts.w2.tr.383', got)

    def test_rejects_first_layer_outside_15_to_18(self):
        with tempfile.TemporaryDirectory(dir=HERE) as dd:
            root = Path(dd)
            for bad in (14, 19):
                args, _ = fixture(root)
                args += ['--first-layer', str(bad)]
                with self.assertRaises(SystemExit), patch('sys.stderr') as stderr:
                    run_cli(args)
                self.assertIn('first-layer must be in 15..18', ''.join(c.args[0] for c in stderr.write.call_args_list))
            self.assertFalse((root/'pack').exists())

    def test_rejects_malformed_tail_edit(self):
        with tempfile.TemporaryDirectory(dir=HERE) as dd:
            root = Path(dd)
            args, _ = fixture(root, edit_ranks={(18, 'attn.wo_b'): 2})
            path = root/'edit'
            raw = path.read_bytes()
            size, = struct.unpack('<Q', raw[:8])
            header = json.loads(raw[8:8+size])
            del header['layers.18.attn.wo_b.edit.g']
            changed = json.dumps(header).encode()
            path.write_bytes(struct.pack('<Q', len(changed)) + changed + raw[8+size:])
            with self.assertRaises(SystemExit), patch('sys.stderr') as stderr:
                run_cli(args)
            self.assertIn('missing or invalid F32 edit layers.18.attn.wo_b.edit.g',
                          ''.join(c.args[0] for c in stderr.write.call_args_list))
            self.assertFalse((root/'pack').exists())

    def test_rejects_mismatched_expert_widths_without_replacing_output(self):
        with tempfile.TemporaryDirectory(dir=HERE) as dd:
            root = Path(dd)
            args, _ = fixture(root, mismatched=True)
            (root/'pack').write_bytes(b'prior output')
            with self.assertRaises(SystemExit) as exc, patch('sys.stderr') as stderr:
                run_cli(args)
            self.assertEqual(exc.exception.code, 2)
            self.assertIn('gate/up K2', ''.join(c.args[0] for c in stderr.write.call_args_list))
            self.assertEqual((root/'pack').read_bytes(), b'prior output')
            self.assertEqual(list(root.glob('.p14-*')), [])


if __name__ == '__main__':
    unittest.main()
