#!/usr/bin/env python3
"""Stage the DSpark drafter stages' whole MoE for the R9700 helper (layers 40 + j); no GPU, no external dependencies.

For each drafter stage j (checkpoint prefix mtp.j) the pack holds what Drafter.moe (draft.zig) reads of that block:
the router gate (ffn.gate.weight fp16 [128, D], ffn.gate.bias fp32 [128]) and the 129 experts (the 128 routed ones,
then the shared one last: weights.zig Loader.experts' table order) WHOLE, not split into the ranks' halves: w1 / w3
over all I output columns, w2 over all I input rows. The trellises stay in the checkpoint's layout ([K/16, N/16,
8 K2] int16: what exl3_experts' grouped_cp kernels read through the pointer tables; no strips()).

File layout (little endian; the helper's loader in helper.hip checks every field):
  header   char[8] 'TFP5DX01'; u32 stages, D, I, E (routed + shared), top_k, reserved 0; f32 routed_scaling, swiglu_limit
  stage j  (stages times, j = 0, 1, 2):
           u32 j
           i32 k2[3][E]          K2 (half-bits a value) of w1 (gate), w3 (up), w2 (down) for experts 0 .. E-1
           u64 trellis_bytes     the sum of the 3 E trellises' sizes (K N K2 / 16 bytes each)
           f16 gate_w [E-1, D]
           f32 gate_b [E-1]
           f16 suh_g [E, D], suh_u [E, D], svh_g [E, I], svh_u [E, I], suh_d [E, I], svh_d [E, D]
           trellises: w1 of experts 0 .. E-1, then w3 of each, then w2 of each (weights.zig's pack_trellises order)
  then end of file.
A JSON receipt (sources, SHA256 of the pack, each stage's K2 ranges) is written next to it as OUTPUT.json.
"""
import argparse
import hashlib
import json
import math
import os
import struct
import tempfile
from pathlib import Path

TAG = b'TFP5DX01'
SOURCE = 'LibertAIDAI__DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw@c178a01284fc'
MUL1 = 0x83DCD12D
CHUNK = 64 << 20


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

    def info(self, name, dtypes, shape):
        info = self.head[name]
        a, b = info['data_offsets']
        require(info['dtype'] in dtypes and info['shape'] == shape and 0 <= a <= b <= self.size - self.base and
                b - a == math.prod(shape) * {'I16': 2, 'F16': 2, 'I32': 4, 'F32': 4}[info['dtype']], (name, info))
        return info['dtype'], self.base + a, b - a

    def tensor(self, name, dtype, shape):
        _, at, size = self.info(name, (dtype,), shape)
        self.f.seek(at)
        data = self.f.read(size)
        require(len(data) == size, name)
        return data

    def copy(self, name, dtype, shape, out, digest):
        # a large tensor straight into the pack in chunks (a stage's trellises are ~2.3 GB)
        _, at, size = self.info(name, (dtype,), shape)
        self.f.seek(at)
        left = size
        while left:
            data = self.f.read(min(CHUNK, left))
            require(data, name)
            out.write(data)
            digest.update(data)
            left -= len(data)
        return size


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('output', type=Path)
    p.add_argument('--source', type=Path, required=True, help='the EXL3 checkpoint directory (' + SOURCE + ')')
    p.add_argument('--config', type=Path, required=True, help="the served model's config.json")
    a = p.parse_args()
    config_raw = a.config.read_bytes()
    config = json.loads(config_raw)
    config = config.get('text_config', config)
    D, I = config['hidden_size'], config['moe_intermediate_size']
    stages, routed, top_k = (config['num_nextn_predict_layers'], config['dspark_n_routed_experts'],
                             config['dspark_num_experts_per_tok'])
    scaling, limit = float(config['routed_scaling_factor']), float(config['swiglu_limit'])
    # the geometry helper.hip is written for (config.zig's DeepSeek-V4.1 check, draft.zig slots_moe = top_k + 1 = 4)
    require((D, I, stages, routed, top_k, config['n_shared_experts']) == (5120, 2304, 3, 128, 3, 1), 'drafter geometry')
    require(math.isfinite(scaling) and scaling > 0 and limit == 10.0, ('routing constants', scaling, limit))
    E = routed + 1
    index = (a.source / 'model.safetensors.index.json').read_bytes()
    weight_map = json.loads(index)['weight_map']
    shards = {}

    def shard(key):
        sid = weight_map[key]
        if sid not in shards:
            shards[sid] = Shard(a.source / sid)
        return shards[sid]

    manifest = {'source': str(a.source), 'index_sha256': hashlib.sha256(index).hexdigest(),
                'config_sha256': hashlib.sha256(config_raw).hexdigest(), 'tag': TAG.decode(), 'D': D, 'I': I,
                'experts': E, 'top_k': top_k, 'routed_scaling': scaling, 'swiglu_limit': limit, 'stages': []}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=a.output.parent, prefix='.drx-pack-', delete=False) as f:
        tmp = Path(f.name)
        digest = hashlib.sha256()

        def put(data):
            f.write(data)
            digest.update(data)

        try:
            put(TAG + struct.pack('<6I2f', stages, D, I, E, top_k, 0, scaling, limit))
            for j in range(stages):
                block = f'mtp.{j}'
                prefixes = [f'{block}.ffn.experts.{e}' if e < routed else f'{block}.ffn.shared_experts' for e in range(E)]
                # pass 1: every expert's K2 and the trellis shapes (the header of the stage needs them first)
                k2 = [[0] * E for _ in range(3)]
                for m, op in enumerate(('w1', 'w3', 'w2')):
                    k, n = (I, D) if op == 'w2' else (D, I)
                    for e, ep in enumerate(prefixes):
                        pre = f'{ep}.{op}.'
                        require(pre + 'trellis' in weight_map, ('missing EXL3 trellis (a dense projection?)', pre))
                        shape = shard(pre + 'trellis').head[pre + 'trellis']['shape']
                        require(len(shape) == 3 and shape[:2] == [k // 16, n // 16] and shape[2] % 8 == 0, (pre, shape))
                        v = shape[2] // 8
                        # exl3.hip's grouped kernels take K2 2 .. 16 (TF_DS_EXL3_GROUPED(2, 16): the MTP blocks' set)
                        require(2 <= v <= 16, (pre, shape))
                        require(shard(pre + 'mul1').tensor(pre + 'mul1', 'I32', []) == struct.pack('<I', MUL1), pre)
                        k2[m][e] = v
                sizes = [[(D * I * k2[m][e]) // 16 for e in range(E)] for m in range(3)]
                total = sum(map(sum, sizes))
                put(struct.pack('<I', j))
                for m in range(3):
                    put(struct.pack(f'<{E}i', *k2[m]))
                put(struct.pack('<Q', total))
                gate = f'{block}.ffn.gate.weight'
                put(shard(gate).tensor(gate, 'F16', [routed, D]))
                bias = f'{block}.ffn.gate.bias'
                dtype, _, _ = shard(bias).info(bias, ('F32', 'F16'), [routed])
                raw = shard(bias).tensor(bias, dtype, [routed])
                if dtype == 'F16':  # inventory_checkpoint: F16 -> F32 is the loader's one widening
                    raw = struct.pack(f'<{routed}f', *struct.unpack(f'<{routed}e', raw))
                require(all(math.isfinite(v) for v, in struct.iter_unpack('<f', raw)), bias)
                put(raw)
                # stack(mats, j, n): every expert's scale row in table order (whole experts: suh_d is w2's whole suh)
                for op, part, n in (('w1', 'suh', D), ('w3', 'suh', D), ('w1', 'svh', I), ('w3', 'svh', I),
                                    ('w2', 'suh', I), ('w2', 'svh', D)):
                    for ep in prefixes:
                        key = f'{ep}.{op}.{part}'
                        put(shard(key).tensor(key, 'F16', [n]))
                # the trellises last: gate of every expert, then up, then down
                for m, op in enumerate(('w1', 'w3', 'w2')):
                    k, n = (I, D) if op == 'w2' else (D, I)
                    for e, ep in enumerate(prefixes):
                        key = f'{ep}.{op}.trellis'
                        got = shard(key).copy(key, 'I16', [k // 16, n // 16, 8 * k2[m][e]], f, digest)
                        require(got == sizes[m][e], key)
                manifest['stages'].append({'stage': j, 'layer': 40 + j, 'trellis_bytes': total,
                                           'k2_gate_up': [min(k2[0] + k2[1]), max(k2[0] + k2[1])],
                                           'k2_down': [min(k2[2]), max(k2[2])],
                                           'k2_shared_w1_w3_w2': [k2[0][-1], k2[1][-1], k2[2][-1]]})
                print(f'stage {j}: {total} trellis bytes, K2 gate/up {manifest["stages"][-1]["k2_gate_up"]}, '
                      f'down {manifest["stages"][-1]["k2_down"]}', flush=True)
            f.flush()
            os.fsync(f.fileno())
            manifest.update(bytes=tmp.stat().st_size, sha256=digest.hexdigest())
            os.replace(tmp, a.output)
            receipt = a.output.with_name(a.output.name + '.json')
            pending = receipt.with_name(receipt.name + '.tmp')
            pending.write_text(json.dumps(manifest, indent=2) + '\n')
            os.replace(pending, receipt)
            print(f"{manifest['bytes']} bytes, {stages} drafter stages, SHA256 {manifest['sha256']}")
        finally:
            tmp.unlink(missing_ok=True)
            for s in shards.values():
                s.f.close()


if __name__ == '__main__':
    main()
