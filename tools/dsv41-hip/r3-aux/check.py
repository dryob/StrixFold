"""Focused CPU comparison of stock and generated Round 3 operands and issue order."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
STOCK = HERE.parents[2] / 'zig/kernels/hip/dsv41/p14_aux_attn.hip'


def section(source, start, end):
    return source[source.index(start):source.index(end, source.index(start))]


def body(source, start):
    return section(source, start, '\n}') + '\n}\n'


def normalized(s):
    return re.sub(r'\s+', '', re.sub(r'//[^\n]*', '', s))


a = STOCK.read_text()
b = subprocess.check_output([sys.executable, str(HERE / 'make.py')], text=True)
# Keep the actual unchanged arithmetic, not a second approximation of softmax/epilogue.
softmax_start = 'const int h = tid >> 3, g = tid & 7'
softmax_end = 'al_s[h] = alpha;'
assert normalized(section(a, softmax_start, softmax_end)) == normalized(section(b, softmax_start, softmax_end))
tail = '    if (final_) {\n'
assert a.split(tail)[1] == b.split(tail)[1]
for name in ('wmma', 'lds_sync'):
    assert 'using tf_ds_wmma::' + ('bf16_mma' if name == 'wmma' else name) in b
assert body(a, '__device__ inline void fp4x4_bf16') == body(b, '__device__ inline void fp4x4_bf16')
score_start = 's0 = bf16_mma(qf[ks]'
score_end = 's1, lane);'
assert normalized(section(a, score_start, score_end)) == normalized(section(b, score_start, score_end))
assert 'for(intks=0;ks<8;ks+=2)' in normalized(a)
assert all(x in normalized(b) for x in ('for(inthalf=0;half<2;++half)', 'for(intblk=0;blk<2;++blk)',
                                         'constintks=half*4+blk*2;'))
assert [half * 4 + blk * 2 for half in range(2) for blk in range(2)] == list(range(0, 8, 2))
assert 'acc[j]=bf16_mma(fa,frag_swz(&kt[(pv_n0+j)*16+l16][0],(l16>>2)&1),acc[j],lane);' in normalized(a)
assert 'acc[j]=bf16_mma(fa,fb0,acc[j],lane);' in normalized(b)
assert 'fb0=frag_swz(&kt[(pv_n0+0)*16+l16][0],sw);' in normalized(b)
assert 'fb_next=frag_swz(&kt[(pv_n0+j+1)*16+l16][0],sw);' in normalized(b)
assert 'if(j+1<8)fb0=fb_next;' in normalized(b)
assert 'acc[j][i]*=al[i];' in normalized(a) and 'acc[j][i]*=al[i];' in normalized(b)

# Execute the actual pipelined split loops, replacing GPU-only loads, barriers and
# compute with staging/consumption traces. The row is the original raw idx (including holes).
phases = section(b, '    int c = split, it = 0;', tail)
for name, params, contents in (
    ('load_bf16', 'int cc, Bf16Load& kl', 'kl = {cc < 8 ? cc + 1 : pk_bf};'),
    ('load_fp4', 'Fp4Load& kl', 'kl = {pk};'),
    ('stage_bf16', 'int i, const Bf16Load& kl', 'staged[i & 1] = kl;'),
    ('stage_fp4', 'int i, const Fp4Load& kl', 'staged[i & 1] = kl;'),
):
    start = f'auto {name} = [&]({params}) {{'
    phases = phases.replace(section(phases, start, '\n        };'), f'{start} {contents}')

# Execute both production transpose bodies. The CPU runs each lane twice; first
# collect its two outgoing DPP words, then use those of the adjacent lane.
stock_transpose = section(a, '                uint32_t col[8];', '\n            }\n            tf_f32x8 s0')
new_load = section(b, '                const int kb = blk * 8 + odd * 4;', '                s0 = bf16_mma')
new_shuffle = section(b, '                const uint32_t a0 = __builtin_amdgcn_perm', '\n            }\n        }')
source = r'''
#include <array>
#include <cassert>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#define __device__
#define __uint_as_float(x) std::bit_cast<float>(uint32_t(x))
uint32_t __builtin_amdgcn_perm(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t out = 0;
    const uint64_t concat = (uint64_t(a) << 32) | b;
    for (int i = 0; i < 4; ++i) {
        const unsigned n = (sel >> (8*i)) & 255;
        out |= uint32_t(n < 8 ? (concat >> (8*n)) & 255 : 0) << (8*i);
    }
    return out;
}
''' + body(a, '__device__ inline float e4m3(') + body(b, '__device__ inline _Float16 e4m3_f16(') + r'''
int main() {
    unsigned decodes = 0;
    for (uint32_t c = 0; c < 256; ++c) {
        const _Float16 old = (_Float16)e4m3(c), next = e4m3_f16(c);
        assert(std::bit_cast<uint16_t>(old) == std::bit_cast<uint16_t>(next));
        // Include signed zeros and finite products for all FP4 E2M1 codes.
        constexpr float vals[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
        for (unsigned code = 0; code < 16; ++code) {
            const _Float16 e2 = (_Float16)((code & 8) ? -vals[code & 7] : vals[code & 7]);
            const _Float16 x = old * e2, y = next * e2;
            assert(std::bit_cast<uint16_t>(x) == std::bit_cast<uint16_t>(y));
            ++decodes;
        }
    }
    using bf = uint16_t;
    using tf_u32x4 = std::array<uint32_t, 4>;
    alignas(32) bf kc[16][520] = {}, baseline[512][16] = {}, kt[512][16] = {};
    for (unsigned k = 0; k < 16; ++k)
        for (unsigned d = 0; d < 512; ++d) kc[k][d] = bf((k * 512 + d) * 7919u + 0x8000u);
    for (int d = 0; d < 512; ++d) {
        auto* kr = reinterpret_cast<tf_u32x4*>(&baseline[d][0]);
        const int sw = (d >> 2) & 1;
''' + stock_transpose.replace('__bf16', 'bf').replace('tf_u32x4* kr = reinterpret_cast<tf_u32x4*>(&kt[d][0]);', '').replace('const int sw = (d >> 2) & 1;', '') + r'''
    }
    uint32_t sends[512][2][2] = {};
    for (int pass = 0; pass < 2; ++pass)
        for (int d = 0; d < 512; ++d) {
            const int odd = d & 1, dpair = d & ~1, sw = (d >> 2) & 1;
            auto* kr = reinterpret_cast<tf_u32x4*>(&kt[d][0]);
            for (int blk = 0; blk < 2; ++blk) {
                int i = 0;
                auto exchange = [&](uint32_t v) {
                    sends[d][blk][i] = v;
                    return sends[d ^ 1][blk][i++];
                };
''' + new_load + new_shuffle.replace('xor16_u32<1>', 'exchange') + r'''
            }
        }
    assert(std::memcmp(baseline, kt, sizeof(kt)) == 0);
    unsigned schedules = 0;
    for (int picks = 0; picks <= 512; ++picks)
        for (int packed = 0; packed <= 1; ++packed)
            for (int splits : {1, 2, 3, 4, 7, 8, 9, 16, 64})
                for (int split = 0; split < splits; ++split)
                    for (int sn : {0, 5, 15}) {
        const int nchunks = 8 + (picks + 15) / 16;
        const int fp4_start = packed && picks ? 8 : nchunks;
        auto idx_of = [&](int cc) -> int {
            const int i = (cc - 8) * 16 + sn;
            return cc < 8 || i >= picks || i % 3 == 0 ? -1 : i + 321;
        };
        using Bf16Load = std::array<int64_t, 1>;
        using Fp4Load = Bf16Load;
        std::array<Bf16Load, 2> staged = {};
        std::vector<std::array<int64_t, 2>> stock, r3;
        for (int c = split, i = 0; c < nchunks; c += splits, ++i)
            stock.push_back({i, c < 8 ? c + 1 : idx_of(c)});
        auto lds_sync = [] {};
        auto compute_s_and_transpose = [] {};
        auto compute_softmax = [&](int i) { r3.push_back({i, staged[i & 1][0]}); };
        auto compute_pv = [] {};
''' + phases + r'''
        assert(stock == r3);
        ++schedules;
    }
    std::printf("PASS: %u FP4 scale/code products, %zu transpose words, %u split/pick traces; S/PV operand order and softmax/writeback preserved\n",
                decodes, sizeof(kt)/sizeof(bf), schedules);
}
'''
with tempfile.TemporaryDirectory(prefix='r3-aux-') as tmp:
    exe = Path(tmp) / 'compare'
    subprocess.run([os.environ.get('CXX', 'g++'), '-std=c++20', '-O2', '-Werror=narrowing', '-ffp-contract=off',
                    '-fno-fast-math', '-fno-strict-aliasing', '-x', 'c++', '-', '-o', str(exe)],
                   input=source, text=True, check=True)
    subprocess.run([str(exe)], check=True)
