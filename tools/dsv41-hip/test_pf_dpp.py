"""Run the prompt FWHT on CPU with a wave32 exchange model, not a GPU numerical test."""
from pathlib import Path
import subprocess
import tempfile

source = (Path(__file__).resolve().parents[2] / 'zig/kernels/hip/dsv41/exl3_pf.hip').read_text()
body = source[source.index('#if TF_DS_PF_DPP'):source.index('__device__ __forceinline__ half sat_half')]
# Replay the wave stage by stage. Every lane sees its partner before any lane writes back.
shim = r'''
#include <array>
#include <bit>
#include <cstdio>
#include <random>
#include <cstring>
#define __device__
#define __forceinline__ inline
#define __gfx1151__ 1
#define TF_DS_PF_DPP 1
#define __float_as_uint std::bit_cast<unsigned>
#define __uint_as_float std::bit_cast<float>
using Wave = std::array<float,128>;
Wave prev[5];
int lane_id, call;
unsigned peer(int lane) {
    const int i = call++;
    return __float_as_uint(prev[i / 4][4 * lane + i % 4]);
}
unsigned __builtin_amdgcn_update_dpp(unsigned, unsigned, int ctrl, int, int, bool) {
    return peer(lane_id ^ (ctrl - 0x160));
}
unsigned __builtin_amdgcn_permlanex16(unsigned, unsigned, unsigned lo, unsigned hi, bool, bool) {
    unsigned sel = lane_id & 8 ? hi : lo;
    return peer(((lane_id ^ 16) & 16) | ((sel >> (4 * (lane_id & 7))) & 15));
}
'''
compare = r'''
int main() {
    std::mt19937 gen(1151);
    unsigned diff = 0;
    for (int row = 0; row < 256; ++row) {
        Wave x;
        for (int j = 0; j < 128; ++j)
            x[j] = row < 128 ? float(row == j) : std::bit_cast<float>(unsigned(gen() & 0x83ffffffu) | (row % 2 ? 0x3a000000u : 0u));
        Wave y = x;
        for (int d = 1, step = 0; d < 128; d *= 2) {
            if (d >= 4) prev[step++] = y;
            for (int j = 0; j < 128; ++j) if (!(j & d)) {
                const float a = y[j], b = y[j+d];
                y[j] = a + b;
                y[j+d] = a - b;
            }
        }
        for (lane_id = 0; lane_id < 32; ++lane_id) {
            call = 0;
            fwht128(x.data() + 4 * lane_id, lane_id);
        }
        for (int j = 0; j < 128; ++j) diff += std::memcmp(&x[j], &y[j], 4) != 0;
    }
    std::printf("FWHT scalar vs wave32: %u different / %d floats\n", diff, 256*128);
    return diff != 0;
}
'''
with tempfile.TemporaryDirectory() as folder:
    exe = Path(folder) / 'fwht'
    subprocess.run(['g++', '-std=c++20', '-O2', '-ffp-contract=off', '-x', 'c++', '-', '-o', exe],
                   input=shim + body + compare, text=True, check=True)
    subprocess.run([exe], check=True)
