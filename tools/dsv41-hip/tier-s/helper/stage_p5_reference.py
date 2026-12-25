#!/usr/bin/env python3
"""Stage only the 40 shared experts; no GPU, no external I/O or dependencies."""
import argparse
import hashlib
import json
import math
import os
import struct
import tempfile
from pathlib import Path

D, W, L = 5120, 2304, 40
EDIT_SHA = '13c4849d513863474f2fb5451dc8abc9d49d61206e777883d0b45d6952a003cd'
SOURCE = 'LibertAIDAI__DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw@c178a01284fc'


def require(test, what):
    if not test:
        raise ValueError(what)


class Shard:
    def __init__(self, path):
        self.f = path.open('rb')
        n, = struct.unpack('<Q', self.f.read(8))
        self.base = n + 8
        require(0 < n <= 100_000_000 and self.base <= path.stat().st_size, path)
        self.head = json.loads(self.f.read(n))
        self.size = path.stat().st_size

    def tensor(self, name, dtype, shape):
        info = self.head[name]
        a, b = info['data_offsets']
        size = math.prod(shape) * {'I16': 2, 'F16': 2, 'I32': 4, 'F32': 4}[dtype]
        require(info['dtype'] == dtype and info['shape'] == shape and
                0 <= a <= b <= self.size - self.base and b - a == size, (name, info))
        self.f.seek(self.base + a)
        data = self.f.read(size)
        require(len(data) == size, name)
        return data


def strips(data, kt, nt, tile):
    # weights.zig strips(): 8 adjacent N tiles, then all K tiles, for each N block.
    step = 8 * tile
    return b''.join(data[(k * nt + n) * tile:(k * nt + n) * tile + step]
                    for n in range(0, nt, 8) for k in range(kt))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--source', type=Path, default=Path('/llm/strixfold/nas-src') / SOURCE)
    p.add_argument('--edit', type=Path, default=Path.home() / 'models/tf-port/edit-uncensored-89af9bf1.bin')
    p.add_argument('--config', type=Path, default=Path.home() / 'models/tf-port/inputs-tp2-1m/model/config.json')
    a = p.parse_args()
    edit_sha = hashlib.sha256(a.edit.read_bytes()).hexdigest()
    require(edit_sha == EDIT_SHA, ('wrong edit SHA', edit_sha))
    config = json.loads(a.config.read_bytes())
    config = config.get('text_config', config)
    require((config['hidden_size'], config['moe_intermediate_size'], config['num_hidden_layers'],
             config['swiglu_limit'], config['n_shared_experts']) == (D, W, L, 10.0, 1), 'model geometry')
    index = (a.source / 'model.safetensors.index.json').read_bytes()
    weight_map = json.loads(index)['weight_map']
    shards = {}
    edits = Shard(a.edit)
    edited_layers = []
    manifest = {'source': str(a.source), 'index_sha256': hashlib.sha256(index).hexdigest(),
                'edit_sha256': edit_sha, 'config_sha256': hashlib.sha256(a.config.read_bytes()).hexdigest(),
                'layers': []}
    for suffix in ('r', 'g', 'alpha'):
        names = {name for name in edits.head if name.endswith(f'.ffn.shared_experts.w2.edit.{suffix}')}
        require(names == {f'layers.{j}.ffn.shared_experts.w2.edit.{suffix}' for j in range(10, 37)},
                ('unexpected shared edit targets', suffix))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=a.output.parent, prefix='.p5-weights-', delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(struct.pack('<8s4I', b'TFP5WG01', L, D, W, 0))
            for layer in range(L):
                target = f'layers.{layer}.ffn.shared_experts'
                edit = f'{target}.w2.edit'
                edited = f'{edit}.r' in edits.head
                f.write(struct.pack('<I', edited))
                k2s = []
                for op in (1, 3, 2):
                    pre = f'{target}.w{op}.'
                    k, n = (W, D) if op == 2 else (D, W)

                    def shard(key):
                        sid = weight_map[key]
                        if sid not in shards:
                            shards[sid] = Shard(a.source / sid)
                        return shards[sid]

                    def tensor(suffix, dtype, shape):
                        key = pre + suffix
                        return shard(key).tensor(key, dtype, shape)

                    shape = shard(pre + 'trellis').head[pre + 'trellis']['shape']
                    kt, nt = k // 16, n // 16
                    k2 = shape[-1] // 8
                    require(k2 in (8, 10), (pre, shape))
                    require(tensor('mul1', 'I32', []) == struct.pack('<I', 0x83DCD12D), pre)
                    trellis = tensor('trellis', 'I16', [kt, nt, 8 * k2])
                    if edited:
                        trellis = strips(trellis, kt, nt, 16 * k2)
                    f.write(struct.pack('<I', k2))
                    f.writelines((trellis, tensor('suh', 'F16', [k]), tensor('svh', 'F16', [n])))
                    k2s.append(k2)
                if edited:
                    for name, size in (('r', D), ('g', D), ('alpha', 1)):
                        raw = edits.tensor(f'{edit}.{name}', 'F32', [size])
                        require(all(math.isfinite(v) for v, in struct.iter_unpack('<f', raw)), (edit, name))
                        f.write(raw)
                    edited_layers.append(layer)
                manifest['layers'].append({'layer': layer, 'edited': edited, 'k2_w1_w3_w2': k2s})
            f.flush()
            os.fsync(f.fileno())
            with tmp.open('rb') as staged:
                manifest.update(bytes=tmp.stat().st_size, sha256=hashlib.file_digest(staged, 'sha256').hexdigest(),
                                edited_layers=edited_layers)
            os.replace(tmp, a.output)
            receipt = a.output.with_suffix('.json')
            pending = receipt.with_suffix('.json.tmp')
            pending.write_text(json.dumps(manifest, indent=2) + '\n')
            os.replace(pending, receipt)
            print(f"{manifest['bytes']} bytes, {L} layers ({len(edited_layers)} edited), SHA256 {manifest['sha256']}")
        finally:
            tmp.unlink(missing_ok=True)
            edits.f.close()
            for shard in shards.values():
                shard.f.close()


if __name__ == '__main__':
    main()
