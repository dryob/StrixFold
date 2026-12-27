"""Private, non-serving L18/19 + L20-KV shadow worker. CPU runs a reduced math model;
ROCm runs the two rank shards on one isolated gfx1201 without mapping either rank file.
Input is post-L17 h/pre, L14 signed picks and incremental FP4 key planes.
"""
import torch as t
import math
from concurrent.futures import ThreadPoolExecutor
from collections import deque

BF = t.bfloat16


def rms(x, w):
    x = x.float()
    return ((x * t.rsqrt((x*x).mean(-1, keepdim=True)+1e-20))*w.float()).to(BF)


def rope(x, co, si, inv=False):
    d = co.shape[-1] * 2
    co, si = (u.view(len(x), -1, d//2) for u in (co, si))
    if inv:
        si = -si
    z = x.reshape(len(x), -1, x.shape[-1])
    a, b = z[..., -d::2].float(), z[..., 1-d::2].float()
    out = t.stack((a*co-b*si, a*si+b*co), -1).flatten(-2).to(BF)
    return t.cat((z[..., :-d], out), -1).view_as(x)


def quant(x, block, e4):
    b = x.float().view(len(x), -1, block)
    a = b.abs().amax(-1)
    if e4:
        sc = (a.clamp_min(6*2**-9)/6).to(t.float8_e4m3fn)
        s, raw = sc.float(), sc.view(t.uint8)
    else:
        exponent = t.ceil(t.log2(a.clamp_min(6*2**-126)/6))
        s, raw = t.exp2(exponent), (exponent+127).byte()
    y = (b/s[..., None]).flatten(1)
    m = y.abs()
    # E2M1, ties toward even nibble, canonical +0.
    u = sum(((m > v) if i%2 == 0 else (m >= v)).byte()
            for i, v in enumerate((.25,.75,1.25,1.75,2.5,3.5,5.)))
    z = u | (((u != 0) & (y < 0)).byte() << 3)
    lo, hi = z.chunk(2, dim=1)
    return lo | (hi << 4), raw


def unpack(codes, scales):
    q = t.cat((codes & 15, codes >> 4), 1).long()
    lut = q.new_tensor([0,.5,1,1.5,2,3,4,6], dtype=t.float32)
    return lut[q & 7] * (1-2*(q >> 3)) * scales.view(t.float8_e4m3fn).float().repeat_interleave(16, 1)


def mix_ref(h, pre, params, posted):
    fn, scale, base, norm = params
    if posted is not None:
        g, post, comb = posted
        y = (g[0]+g[1]).to(BF).float()
        h = (t.bmm(comb.transpose(1, 2), h.float()) + post[..., None]*y[:, None]).to(BF)
    flat = h.float().flatten(1)
    mixes = (flat @ fn.T) * t.rsqrt(flat.square().mean(1, keepdim=True)+1e-20)
    a, b, z = (mixes * scale.repeat_interleave(scale.new_tensor([4,4,16], dtype=t.long))+base).split((4,4,16), 1)
    comb = t.softmax(z.view(-1,4,4), 2)+1e-6
    for i in range(20):
        if i:
            comb /= comb.sum(2, keepdim=True)+1e-6
        comb /= comb.sum(1, keepdim=True)+1e-6
    x = rms((h.float()*pre[...,None]).sum(1).to(BF), norm)
    return h, x, t.sigmoid(a)+1e-6, 2*t.sigmoid(b), comb


def attn_ref(q, window, lo, codes, scales, idx, pos, sink):
    kv = unpack(codes, scales)
    result = []
    for i, p in enumerate(pos):
        start = max(0, int(p)-127)-int(lo[0])
        k = t.cat((window[start:int(p)+1-int(lo[0])].float(), kv[idx[i][idx[i]>=0]]))
        score = q[i].float() @ k.T / math.sqrt(q.shape[-1])
        probs = t.softmax(t.cat((score, sink[:,None]), 1), 1)[:,:-1]
        result.append(probs @ k)
    return t.stack(result).to(BF)


def swiglu(a, b):
    return t.nn.functional.silu(a.clamp_max(10))*b.clamp(-10,10)


def edit(y, params):
    if params is None:
        return y
    r, g, alpha = params
    if r.ndim == 1 or r.shape[0] == 1:
        r = r.reshape(-1)
        return g*(y-alpha*(y*r).sum(1,keepdim=True)*r)
    dots = (y @ r.T) * alpha
    v = y
    for k in range(r.shape[0]):
        v = t.addcmul(v, -dots[:, k:k+1], r[k])
    return g*v


class Tail:
    def __init__(self, weights, max_tokens, hd=512, kernels=None):
        self.w, self.k = weights, kernels
        self.device = weights['cos'].device
        self.pos = t.arange(max_tokens, device=self.device)
        self.keys = t.empty((max_tokens//2, hd//2), dtype=t.uint8, device=self.device)
        self.scales = t.empty((max_tokens//2, hd//16), dtype=t.uint8, device=self.device)
        self.rings = t.zeros(2, 144, hd, device=self.device, dtype=BF)
        self.end = 0

    def linear(self, x, w, fp32=False):
        if self.k:
            return self.k.dense(x, w, fp32)
        y = x.float() @ w.T
        return y if fp32 else y.to(BF)

    def moe(self, x, layer):
        gate, bias = layer['gate']
        logits = self.k.gate(x, gate) if self.k else x.float() @ gate.float().T
        scores = t.nn.functional.softplus(logits).sqrt()
        ids = (scores+bias).argsort(dim=1, descending=True, stable=True)[:, :6].contiguous()
        w = scores.gather(1, ids)
        tot = sum(w.unbind(1))
        w = w/(tot[:,None]+1e-20)*1.5
        ids = ids.int()
        partial = []
        for r in layer['ranks']:
            if self.k:
                z = self.k.routed(x, ids, w, r['experts'])
            else:
                z = t.zeros_like(x, dtype=t.float32)
                for i, col in enumerate(ids.long().unbind(1)):
                    a, b, c = (v[col] for v in r['experts'])
                    mm = lambda mat, val: t.bmm(mat, val.float().unsqueeze(-1)).squeeze(-1)
                    z += w[:,i,None]*mm(c, swiglu(mm(a,x), mm(b,x)))
            a,b,c = r['shared']
            act = swiglu(self.linear(x,a,True), self.linear(x,b,True)).to(BF)
            partial.append(z + edit(self.linear(act,c,True), r['se']))
        return t.stack(partial)

    def half(self, data, start):
        h, pre, idx, codes, scales = (x.to(self.device, non_blocking=True) for x in data)
        n = len(h)
        if start != self.end or n%2 or start+n > len(self.pos):
            raise ValueError('noncontiguous or oversized cold input')
        stop = start+n
        self.keys[start//2:stop//2].copy_(codes)
        self.scales[start//2:stop//2].copy_(scales)
        pos = self.pos[start:stop]
        co, si = self.w['cos'][start:stop], self.w['sin'][start:stop]
        idx = idx.long().contiguous()
        hc = self.k.hc if self.k else mix_ref
        attention = self.k.attn if self.k else attn_ref
        posted = None
        for li in (18,19):
            l = self.w[li]
            h,x,pre,post,comb = hc(h,pre,l['am'],posted)
            qr = rms(self.linear(x,l['qa']),l['qn'])
            kv = rope(rms(self.linear(x,l['kv']),l['kn']), co,si)
            b = kv.float().view(n,-1,32)
            scale = t.exp2(t.ceil(t.log2(b.abs().amax(2,keepdim=True).clamp_min(1e-4)/448)))
            kv = ((b/scale).clamp(-448,448).to(t.float8_e4m3fn).float()*scale).view(n,-1).to(BF)
            lo = max(0,start-127)
            ring = self.rings[li-18]
            window = t.cat((ring[self.pos[lo:start]%144], kv))
            keep = min(144,n)
            ring[pos[-keep:]%144] = kv[-keep:]
            halves = []
            for r in l['ranks']:
                q = rope(self.linear(qr,r['qb']).view(n,-1,kv.shape[1]),co,si)
                out = attention(q,window,self.pos[lo:lo+1],self.keys[:stop//2],self.scales[:stop//2],idx,pos,r['sink'])
                groups = rope(out, co,si,True).flatten(1).chunk(len(r['oa']),1)
                u = t.cat([self.linear(v,m) for v,m in zip(groups,r['oa'],strict=True)],1)
                halves.append(edit(self.linear(u,r['ob'],True), r['oe']))
            h,x,pre,post,comb = hc(h,pre,l['fm'],(t.stack(halves),post,comb))
            posted = (self.moe(x,l),post,comb)
        l = self.w[20]
        _,x,_,_,_ = hc(h,pre,l['am'],posted)
        lat = rms(self.linear(x,l['comp']),l['norm'])
        ik = rms(self.linear(lat,l['idx']),l['inorm'])
        result = (*quant(rope(lat,co,si),16,True), *quant(rope(ik,co,si),32,False), self.rings.clone())
        self.end = stop
        return tuple(x.cpu() for x in result)

    def batch(self, start, halves):
        # Independent A/B ring images; A is the inner disk-grid cut.
        return tuple(self.half(data,start+i*len(data[0])) for i,data in enumerate(halves))


class Pipeline:
    """Private two-entry FIFO; worker errors discard the entire uncommitted suffix."""
    def __init__(self, tail):
        self.tail = tail
        self.pool = ThreadPoolExecutor(1)
        self.pending = deque()
        self.committed = self.submitted = 0

    def submit(self, start, halves):
        if start != self.submitted or len(self.pending) == 2 or len(halves) != 2 or len(halves[0][0]) != len(halves[1][0]):
            raise ValueError('invalid batch or no free slot')
        owned = tuple(tuple(u.clone() for u in h) for h in halves)
        self.submitted += sum(len(h[0]) for h in owned)
        self.pending.append((self.submitted, self.pool.submit(self.tail.batch,start,owned)))

    def retire(self):
        end,future = self.pending[0]
        try:
            result = future.result()
        except BaseException:
            self.close()
            raise
        self.pending.popleft()
        self.committed = end
        return result

    def close(self):
        self.pool.shutdown(wait=True,cancel_futures=True)
        self.pending.clear()
