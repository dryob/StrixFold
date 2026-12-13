"""Compare both EXL3 prompt combine bodies on host with simulated thread coordinates."""
from pathlib import Path
import subprocess
import tempfile

src = (Path(__file__).resolve().parents[2] / 'zig/kernels/hip/dsv41/exl3_pf.hip').read_text()
body = src[src.index('struct MoeView'):src.index('__device__ __forceinline__ MoeView')]
body += src[src.index('__device__ void combine_body'):src.index('} // namespace pfmoe')]
shim = r'''
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <random>
#include <vector>
#define __device__
#define __forceinline__ inline
#define AS1
struct { unsigned x; } threadIdx, blockIdx, gridDim;
template <class T> T* gp(uint64_t p) { return reinterpret_cast<T*>(p); }
'''
test = r'''
int main() {
    std::mt19937 rng(97);
    int different = 0, compared = 0;
    for (int slots : {6, 7}) {
        const int rows = 65, n = 5120, count = slots * rows;
        std::vector<float> y(count * n), w(count), ref(rows * n), got(rows * n, NAN);
        std::vector<int> sel(count);
        for (int i = 0; i < count; ++i) {
            sel[i] = i % 13 == 0 ? -1 : (i % 17 == 0 ? 385 : i % 385);
            w[i] = float(int(rng() % 997) - 498) / 997.f;
            for (int j = 0; j < n; ++j)
                y[i*n+j] = (unsigned)sel[i] >= 385 ? NAN : float(int(rng() % 65536) - 32768) / 171.f;
        }
        MoeView a{};
        a.H = a.ldy = n; a.topk = slots; a.E = 385; a.rows = rows; a.engine = 1;
        a.sel = (uintptr_t)sel.data(); a.wts = (uintptr_t)w.data(); a.ypart = (uintptr_t)y.data();
        gridDim.x = rows * 5;
        for (blockIdx.x = 0; blockIdx.x < gridDim.x; ++blockIdx.x)
            for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x) {
                a.y = (uintptr_t)ref.data(); combine_body(a);
                a.y = (uintptr_t)got.data();
                if (slots == 6) combine_5120<6>(a); else combine_5120<7>(a);
            }
        for (int i = 0; i < rows*n; ++i) different += std::memcmp(&ref[i], &got[i], sizeof(float)) != 0;
        compared += rows*n;
    }
    std::printf("combine slots 6/7: %d differences / %d floats\n", different, compared);
    return different != 0;
}
'''
with tempfile.TemporaryDirectory() as d:
    exe = Path(d) / 'combine'
    subprocess.run(['clang++', '-std=c++20', '-ffp-contract=off', '-O2', '-x', 'c++', '-', '-o', exe],
                   input=shim + body + test, text=True, check=True)
    subprocess.run([exe], check=True)
