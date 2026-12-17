"""Launch isolated gfx1201 modules on the owning PyTorch stream. No rank context or IPC."""
import ctypes as C
import pathlib
import torch

P, I, L, F = C.c_void_p, C.c_int, C.c_longlong, C.c_float


def abi(name, fields):
    return type(name, (C.Structure,), {'_fields_': [(n, t) for t, names in fields for n in names.split()]})


PF = abi('PF', [(P, 'gp up dp gk uk dk sg su vg vu sd vd x pick wts xg xu xd z order jobs meta out'),
                (I, 'rows slots experts d width ldx ldo nj nm add'), (F, 'limit'), (I, 'fmt')])
Attn = abi('Attn', [(P, 'q wsrc wlo comp csc idx pos pm pl po sink out rbase cbase'),
                    (I, 'ring nidx rows heads win splits flags pad'), (F, 'scale'), (I, 'pad1')])
Gate = abi('Gate', [(P, 'x w out'), (I, 'rows ne flags pad')])
Hot = abi('Hot', [(P, 'x xo g post comb fn part'), (L, 'rs'), (I, 'rows world flags pad'), (P, 'pre out')])
Finish = abi('Finish', [(P, 'x part base scale pre nw out preout post comb'), (F, 'eps hceps'), (I, 'rows iters flags pad')])


def ptrs(*ts):
    return [t.data_ptr() for t in ts]


def buf(*shape, dtype=torch.float32):
    return torch.empty(shape, dtype=dtype, device='cuda')


def module_for(name):
    # Diagnostic replay only. Never probe an unrelated module: HIP NotFound
    # otherwise escapes this call into the next runtime operation.
    for prefix, family in (("tf_ds_exl3_pf_experts_", "exl3_pf"), ("tf_ds_exl3_", "exl3"),
                           ("tf_ds_aux_hc_", "aux_hc"), ("tf_ds_aux_gate_", "aux_gate"),
                           ("tf_ds_aux_sparse_attn_", "aux_attn")):
        if name.startswith(prefix):
            return family
    raise LookupError(name)


class Modules:
    def __init__(self, path):
        self.rt = C.CDLL('libamdhip64.so')
        self.functions = {}
        self.modules = {}
        for file in sorted(pathlib.Path(path).glob('*.hsaco')):
            mod = P()
            self.check(self.rt.hipModuleLoad(C.byref(mod), bytes(file)), str(file))
            self.modules[file.stem] = mod

    @staticmethod
    def check(rc, name):
        if rc:
            raise RuntimeError(f'{name}: HIP status {rc}')

    def launch(self, name, grid, block, *args):
        if name not in self.functions:
            f = P()
            family = module_for(name)
            self.check(self.rt.hipModuleGetFunction(C.byref(f), self.modules[family], name.encode()), name)
            self.functions[name] = f
        pp = (P * len(args))(*(C.addressof(v) for v in args))
        stream = P(torch.cuda.current_stream().cuda_stream)
        self.check(self.rt.hipModuleLaunchKernel(self.functions[name], *grid, block, 1, 1, 0, stream, pp, None), name)

    def dense(self, x, linear, fp32=False):
        words, suh, svh, k2 = linear
        rows, k = x.shape
        n = svh.numel()
        x = x.contiguous()
        xh = buf(rows, k, dtype=torch.float16)
        y = buf(rows, n, dtype=torch.float32 if fp32 else torch.bfloat16)
        self.launch('tf_ds_exl3_rot_in_jm', ((k+511)//512, rows, 1), 128,
                    P(x.data_ptr()), I(1), L(k), P(suh.data_ptr()), P(xh.data_ptr()), I(k))
        self.launch(f'tf_ds_exl3_gemm_jm_k{k2}_m256', (n//128*((rows+255)//256), 1, 1), 256,
                    P(xh.data_ptr()), P(words.data_ptr()), L(32*k2), L(k//16*32*k2),
                    P(svh.data_ptr()), P(y.data_ptr()), L(n), I(rows), I(k), I(n), I(fp32))
        return y

    def attn(self, q, wsrc, lo, codes, scales, idx, pos, sink):
        n, heads, hd = q.shape
        out = torch.empty_like(q)
        a = Attn(*ptrs(q, wsrc, lo, codes, scales, idx, pos), 0, 0, 0, *ptrs(sink, out), 0, 0,
                 0, idx.shape[1], n, heads, 128, 1, 14, 0, hd**-0.5, 0)
        self.launch('tf_ds_aux_sparse_attn_h32_d512', (n, 1, 1), 256, a)
        return out

    def gate(self, x, w):
        n, ne = x.shape[0], w.shape[0]
        out = buf(n, ne)
        self.launch('tf_ds_aux_gate_logits_d5120', ((n+127)//128, ne//64, 1), 256, Gate(*ptrs(x, w, out), n, ne, 0, 0))
        return out

    def hc(self, h, pre, params, posted):
        fn, scale, base, norm = params
        n, _, d = h.shape
        part = buf(n, 40, 32)
        out, next_pre = buf(n, d, dtype=torch.bfloat16), buf(n, 4)
        next_post, next_comb = buf(n, 4), buf(n, 4, 4)
        if posted is None:
            dst, g, post, comb = h, h, part, part
        else:
            dst = torch.empty_like(h)
            g, post, comb = posted
        a = Hot(*ptrs(h, dst, g, post, comb, fn, part), n*d, n, 2 if posted else 1, 3 if posted else 2, 0, *ptrs(pre, out))
        self.launch('tf_ds_aux_hc_hot_d5120', (10*((n+31)//32), 1, 1), 256, a)
        b = Finish(*ptrs(dst, part, base, scale, pre, norm, out, next_pre, next_post, next_comb), 1e-20, 1e-6, n, 20, 1, 0)
        self.launch('tf_ds_aux_hc_finish_d5120', (n, 1, 1), 256, b)
        return dst, out, next_pre, next_post, next_comb

    def routed(self, x, ids, weights, tables):
        n, d = x.shape
        slots, e, width = 6, 384, 1152
        p = n*slots
        nj = p//64+e
        # Device-address tables point to resident, unswizzled per-expert trellises.
        args, gu, down = tables
        scratch = [buf(p, k, dtype=torch.float16) for k in (d, d, width)]
        scratch += [buf(p, d), buf(p, dtype=torch.int32), buf(nj, 3, dtype=torch.int32), buf(2050, dtype=torch.int32)]
        out = buf(n, d)
        a = PF(*ptrs(*args, x, ids, weights, *scratch, out), n, slots, e, d, width, d, d, nj, 64, 0, 10., 1)
        def run(name, grid, block=256):
            self.launch('tf_ds_exl3_pf_experts_'+name, (grid, 1, 1), block, a)
        run('count', 1, 1024)
        run('place', (e+7)//8)
        run('rot_jobs', nj*((d//128+7)//8))
        # JM specializes K2=4..10; as on TP2, K2=12 uses the base 64-row kernel.
        for op, variants, tiles in (('gu', gu, width//128), ('down', down, d//256)):
            for k in variants:
                family = '' if k == 12 else 'jm_'
                run(f'{family}{op}64_k{k}', nj*tiles)
        run('jm_combine', min((n*(d//4)+255)//256, 8192))
        return out
