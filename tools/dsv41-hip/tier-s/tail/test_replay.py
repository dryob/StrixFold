"""Deterministic CPU-only differential test, reduced widths, real cache encodings."""
from pathlib import Path
import sys
import ctypes
import tempfile
import struct
import json
import torch as t
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tri'))
import refs
from tail import Tail, Pipeline, BF, quant, edit as apply_edit
from gfx import PF, Hot, Finish, Attn, Gate
from replay import Rank, read_edits


def main():
    t.set_num_threads(1)
    t.manual_seed(97)
    n, d, hd, r = 48, 32, 32, 12
    def rand(*s):
        return t.randn(*s)*.12
    def hc():
        return rand(24,4*d), rand(3), rand(24), t.ones(d)
    def edit(k):
        return None if not k else (rand(d) if k == 1 else rand(k,d), 1+rand(d), .5)
    def rank(k, sk):
        return dict(qb=rand(2*hd,r),sink=rand(2),oa=[rand(r,hd) for _ in range(2)],
                    ob=rand(d,2*r),oe=edit(k),experts=(rand(8,r,d),rand(8,r,d),rand(8,d,r)),
                    shared=(rand(r,d),rand(r,d),rand(d,r)),se=edit(sk))
    ang = rand(n*4,8)
    w: dict = dict(cos=ang.cos(),sin=ang.sin())
    for i in (18,19):
        w[i] = dict(am=hc(),fm=hc(),qa=rand(r,d),qn=t.ones(r),kv=rand(hd,d),kn=t.ones(hd),
                    gate=(rand(8,d).half(),rand(8)),ranks=[rank(2, 0 if i == 18 else 1) for _ in range(2)])
    w[20] = dict(am=hc(),comp=rand(hd,d),norm=t.ones(hd),idx=rand(32,hd),inorm=t.ones(32))
    halves = []
    diffs = 0
    for i in range(4):
        src = rand(n//2,hd)
        for block,e4 in ((16,True),(32,False)):
            _,codes,scales = refs.fp4_quant_rows(src.numpy(),block,e4)
            actual, raw = quant(src,block,e4)
            diffs += np.count_nonzero(refs.fp4_pack(codes)!=actual.numpy())+np.count_nonzero(scales!=raw.numpy())
        sel = t.arange(n*2).repeat(n,1)
        sel[sel >= ((t.arange(n)+i*n+1)//2)[:,None]] = -1
        halves.append((rand(n,4,d).to(BF),rand(n,4),sel.int(),*quant(src,16,True)))
    # Single-pass math vs the asynchronous halves: history, window wrap,
    # cuts, reuse of input memory and callback order all affect this comparison.
    full = Tail(w,4*n,hd).half(tuple(t.cat(parts) for parts in zip(*halves)),0)
    pipe = Pipeline(Tail(w,4*n,hd))
    try:
        for i in (0,2):
            pipe.submit(i*n,halves[i:i+2])
            for h in halves[i:i+2]:
                for x in h: x.zero_()
        results = [*pipe.retire(),*pipe.retire()]
        out = [t.cat(p) for p in list(zip(*results))[:4]] + [results[-1][-1]]
        diff = [int((a!=b).sum()) for a,b in zip(full,out,strict=True)]
        print('full vs 2x(A+B):',diff,'FP4 refs:',diffs,'end:',pipe.committed)
        assert sum(diff)+diffs == 0 and pipe.committed==4*n
    finally:
        pipe.close()
    with tempfile.TemporaryDirectory() as dd:
        f = Path(dd)/'small.bin'
        tr = t.arange(8*64,dtype=t.int16).view(1,8,64)
        data = bytearray()
        items = []
        for k,v in [('tr',tr),('suh',t.ones(16).half()),('svh',t.ones(128).half())]:
            raw = v.numpy().tobytes()
            items.append(['layers.18.x|None|None|'+k,str(v.dtype).split('.')[-1],list(v.shape),len(data),len(raw)])
            data.extend(raw)
        f.write_bytes(data+json.dumps(items).encode()+struct.pack('<Q8s',len(data),b'TFDSRK01'))
        rr = Rank(f,'cpu')
        ww,su,sv,k2=rr.linear('layers.18.x')
        rr.f.close()
        assert t.equal(ww.flatten(),tr.flatten()) and (su.numel(),sv.numel(),k2)==(16,128,8)
        d = 5120
        basis = t.zeros(2, d)
        basis[0, :2] = t.tensor([1., 2.])
        basis[1, :2] = t.tensor([3., 4.])
        gain, alpha = t.full((d,), 2.), t.tensor([0.25])
        stem = 'layers.18.attn.wo_b.edit.'
        data, entries = bytearray(), {}
        for key, value in zip(('r', 'g', 'alpha'), (basis, gain, alpha), strict=True):
            raw = value.numpy().tobytes()
            entries[stem+key] = dict(dtype='F32', shape=list(value.shape), data_offsets=[len(data), len(data)+len(raw)])
            data.extend(raw)
        header = json.dumps(entries).encode()
        f.write_bytes(struct.pack('<Q', len(header)) + header + data)
        parts = read_edits(f, 'cpu')
        y = t.zeros(2, d)
        y[:, :2] = t.tensor([[1., 2.], [-1., 1.]])
        want = gain * (y - alpha * ((y @ basis.T) @ basis))
        assert t.equal(apply_edit(y, tuple(parts[stem+k] for k in ('r', 'g', 'alpha'))), want)
        assert apply_edit(y, None) is y
        assert t.equal(apply_edit(y, (basis[:1], gain, alpha)), apply_edit(y, (basis[0], gain, alpha)))
    print('rank-k replay edit: original-row formula, rank-1 compatibility and absent edit passed')
    sizes=[ctypes.sizeof(c) for c in [PF,Hot,Finish,Attn,Gate]]
    print('ABI:',sizes)
    assert sizes==[232,96,104,152,40]


if __name__=='__main__':
    main()
