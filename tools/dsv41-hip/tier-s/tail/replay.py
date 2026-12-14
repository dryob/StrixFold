"""Isolated L18/19 + L20-KV differential replay; never installs or publishes KV.
Uses read-only TFDSRK01 input and private synthetic-request captures, not the live slab.
"""
import argparse
import pathlib
import time
import json
import struct
import numpy as np
import torch as t
from gfx import Modules
from tail import BF, Tail, Pipeline


class Rank:
    def __init__(self, file, device):
        self.f = file.open('rb')
        self.device = device
        self.f.seek(-16, 2)
        end = self.f.tell()
        at, magic = struct.unpack('<Q8s', self.f.read(16))
        if magic != b'TFDSRK01' or at > end:
            raise ValueError('expected a TFDSRK01 rank cache')
        self.f.seek(at)
        self.items = {}
        for key, dtype, shape, off, size in json.loads(self.f.read(end-at)):
            if key.startswith(('layers.18.', 'layers.19.', 'layers.20.')):
                if off < 0 or size < 0 or off + size > at:
                    raise ValueError(key)
                self.items[key] = dtype, shape, off, size

    def read(self, key, device=None):
        dtype, shape, off, size = self.items[key]
        self.f.seek(off)
        data = bytearray(size)
        if self.f.readinto(data) != size:
            raise EOFError(key)
        return t.frombuffer(data, dtype=getattr(t, dtype)).reshape(shape).to(device or self.device)

    def plain(self, name, dtype=None):
        return self.read(f'{name}|{dtype}')

    def linear(self, name, cols=None, rows=None):
        key = f'{name}|{cols}|{rows}|'
        tr = self.read(key+'tr','cpu')
        kt, nt, nw = tr.shape
        if nt%8 or nw//8 not in (8,10,12,16) or nw%8:
            raise ValueError((key, tr.shape))
        words = tr.reshape(kt, nt//8, 8, nw).transpose(0,1).contiguous().to(self.device)
        return words, self.read(key+'suh'), self.read(key+'svh'), nw//8

    def experts(self, layer, half, resident):
        ptrs, bits, su, sv, sizes = [], [], [], [], []
        for proj in ('w1', 'w3', 'w2'):
            cols, rows = (None,half) if proj == 'w2' else (half,None)
            prefix = [f'layers.{layer}.ffn.experts.{j}.{proj}|{cols}|{rows}|' for j in range(384)]
            dims = [self.items[k+'tr'][1] for k in prefix]
            want = [72,320] if proj == 'w2' else [320,72]
            if any(d[:2] != want or d[2] not in (32,48,64,80,96) for d in dims):
                raise ValueError('unexpected routed expert shape')
            k2 = [d[2]//8 for d in dims]
            tr = [self.read(k+'tr') for k in prefix]
            resident.extend(tr)  # raw address tables do not retain the tensors!
            ptrs.append(t.tensor([v.data_ptr() for v in tr], device=self.device, dtype=t.int64))
            bits.append(t.tensor(k2, device=self.device, dtype=t.int32))
            sizes.append(k2)
            for suffix, target in [('suh',su), ('svh',sv)]:
                target.append(t.stack([self.read(k+suffix,'cpu') for k in prefix]).to(self.device))
        if sizes[0] != sizes[1]:
            raise ValueError('different gate/up K2 need separate kernels')
        args = ptrs + bits + [su[0],su[1],sv[0],sv[1],su[2],sv[2]]
        return args, sorted(set(sizes[0])), sorted(set(sizes[2]))


def read_edits(path, device):
    edits = {}
    with path.open('rb') as f:
        size, = struct.unpack('<Q', f.read(8))
        header = json.loads(f.read(size))
        for key, entry in header.items():
            if not key.startswith(('layers.18.', 'layers.19.')):
                continue
            shape = entry['shape']
            lo, hi = entry['data_offsets']
            if entry['dtype'] != 'F32' or lo < 0 or hi <= lo:
                raise ValueError(f'{key}: invalid edit tensor')
            f.seek(8+size+lo)
            raw = bytearray(hi-lo)
            if f.readinto(raw) != len(raw):
                raise EOFError(key)
            edits[key] = t.frombuffer(raw, dtype=t.float32).reshape(shape).to(device)
    return edits


def weights(args, rows, device):
    ranks = [Rank(f, device) for f in args.rank]
    a = ranks[0]
    out: dict = {'resident': []}
    for name in ('cos','sin'):
        table = np.fromfile(args.rope/f'rope-compressed-{name}.f32', dtype='<f4', count=rows*32)
        out[name] = t.from_numpy(table.reshape(rows,32)).to(device)
    edits = read_edits(args.edit, device) if args.edit else {}
    for li in (18,19,20):
        p = f'layers.{li}.'
        def hc(name):
            return (*[a.plain(p+'hc_'+name+'_'+k,'torch.float32') for k in ('fn','scale','base')],
                    a.plain(p+name+'_norm.weight'))
        def edit(name):
            parts = tuple(edits.get(p+name+'.edit.'+k) for k in ('r','g','alpha'))
            if all(part is None for part in parts):
                return None
            basis, gain, alpha = parts
            if (basis is None or gain is None or alpha is None or gain.shape != (5120,) or alpha.shape != (1,) or
                    not (basis.shape == (5120,) or basis.ndim == 2 and 1 <= basis.shape[0] <= 5120 and basis.shape[1] == 5120)):
                raise ValueError(f'{p}{name}: incomplete or malformed edit')
            return basis, gain, alpha
        l = out[li] = dict(am=hc('attn'))
        if li == 20:
            l.update(comp=a.linear(p+'attn.compressor.wkv'), norm=a.plain(p+'attn.compressor.norm.weight'),
                     idx=a.linear(p+'attn.indexer.wk'), inorm=a.plain(p+'attn.indexer.k_norm.weight'))
            continue
        l.update(fm=hc('ffn'), qa=a.linear(p+'attn.wq_a'), qn=a.plain(p+'attn.q_norm.weight'),
                 kv=a.linear(p+'attn.wkv'), kn=a.plain(p+'attn.kv_norm.weight'), ranks=[],
                 gate=(a.plain(p+'ffn.gate.weight','torch.float16'),a.plain(p+'ffn.gate.bias','torch.float32')))
        for rank, b in enumerate(ranks):
            half = (rank*1152, (rank+1)*1152)
            sh = p+'ffn.shared_experts.'
            l['ranks'].append(dict(
                qb=b.linear(p+'attn.wq_b',(rank*16384,(rank+1)*16384)),
                sink=b.plain(p+'attn.attn_sink','torch.float32')[rank*32:(rank+1)*32],
                oa=[b.linear(p+f'attn.wo_a.slice.{j}') for j in range(rank*4,rank*4+4)],
                ob=b.linear(p+'attn.wo_b',None,(rank*4096,(rank+1)*4096)),oe=edit('attn.wo_b'),
                experts=b.experts(li, half, out['resident']), se=edit('ffn.shared_experts.w2'),
                shared=(b.linear(sh+'w1',half), b.linear(sh+'w3',half), b.linear(sh+'w2',None,half))))
    for b in ranks:
        b.f.close()
    return out


def inputs(path):
    with path.open('rb') as f:
        def get(dtype, *shape):
            raw = bytearray(t.empty((), dtype=dtype).element_size()*int(np.prod(shape)))
            if f.readinto(raw) != len(raw):
                raise EOFError(path)
            return t.frombuffer(raw, dtype=dtype).view(shape)
        h, pre, idx = get(BF,2048,4,5120), get(t.float32,2048,4), get(t.int64,2048,512)
        start = int(path.stem)
        if ((idx < -1) | (idx >= (start+t.arange(1,2049)[:,None])//2)).any():
            raise ValueError('invalid L14 key address')
        return h, pre, idx.int(), get(t.uint8,1024,256), get(t.uint8,1024,32)


def compare(path, result):
    ref = np.fromfile(path,dtype=np.uint8)
    offset = 0
    diff = {}
    for name, tensor in zip(('codes','scales','index','iscale','rings'),result,strict=True):
        data = tensor.contiguous().view(t.uint8).numpy().ravel()
        diff[name] = int(np.count_nonzero(ref[offset:offset+len(data)] != data))
        offset += len(data)
    return diff


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ('modules','capture','rope'):
        ap.add_argument('--'+k,type=pathlib.Path,required=True)
    ap.add_argument('--edit', type=pathlib.Path)
    ap.add_argument('--rank',type=pathlib.Path,nargs=2,required=True)
    args = ap.parse_args()
    if not t.version.hip or t.cuda.device_count()!=1 or t.cuda.get_device_properties(0).gcnArchName.split(':')[0]!='gfx1201':
        raise RuntimeError('only inside an isolated single-R9700 helper environment')
    starts = sorted(int(x.stem) for x in args.capture.glob('*.in'))
    if not starts or starts != list(range(0,len(starts)*2048,2048)) or len(starts)%2:
        raise ValueError('expected complete contiguous A/B pairs from zero')
    length = 2048*len(starts)
    model = Tail(weights(args,length,'cuda'),length,kernels=Modules(args.modules))
    t.cuda.synchronize()  # weights resident before the worker uses them
    pipe = Pipeline(model)
    then = time.monotonic()
    def collect():
        start = pipe.committed
        values = pipe.retire()
        for i, y in enumerate(values):
            at = start+2048*i
            print(json.dumps(dict(start=at,differing_bytes=compare(args.capture/f'{at}.out',y))),flush=True)
    try:
        for start in starts[::2]:
            pipe.submit(start,[inputs(args.capture/f'{p}.in') for p in (start,start+2048)])
            if len(pipe.pending)==2:
                collect()
        while pipe.pending:
            collect()
    finally:
        pipe.close()
    print(json.dumps(dict(replay_rows=length,host_inclusive_s=time.monotonic()-then,
                          peak_torch_bytes=t.cuda.max_memory_allocated())))


if __name__ == '__main__':
    main()
