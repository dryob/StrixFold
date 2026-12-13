"""CPU replay of the HIP place loop. Only the wave ballot reads a simulated peer."""
from pathlib import Path
import subprocess
import tempfile

src = (Path(__file__).resolve().parents[2] / 'zig/kernels/hip/dsv41/exl3_pf.hip').read_text()
body = src[src.index('template <int Stripes'):src.index('// Input rotation (same arithmetic')]
shim = r'''
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>
using std::min;
#define AS1
#define __device__
#define __popcll __builtin_popcountll
struct { int x; } threadIdx, blockIdx;
struct MoeView { int rows, topk, E; int *sel, *order, *jobs, *meta; };
template<class T> T* gp(int* p) { return p; }
int stripe;
unsigned ballot(bool hit, const int* sel, int e, int nas, int lane) {
    unsigned mask = 0;
    for (int i = 0; i < 32 && stripe + i < nas; ++i)
        if (i == lane ? hit : sel[stripe + i] == e) mask |= 1u << i;
    stripe += 32;
    return mask;
}
#define __ballot(x) ballot(x, sel, e, nas, lane)
'''
test = r'''
int main() {
    std::mt19937 rng(41);
    int diff = 0, picks = 0;
    for (int rows : {65, 1024, 2047}) for (int slots : {6, 7}) {
        const int n = slots * rows, E = 378 + slots;
        std::vector<int> sel(n), idx(n), meta(2050), jobs(3*(n/64+E)), ref(jobs.size()), order(n, -1);
        for (int i = 0; i < n; ++i) sel[i] = i % slots == 0 ? E-1 : rng() % (E-2);
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return sel[a] < sel[b]; });
        int pos = 0, j = 0;
        for (int e = 0; e < E; ++e) {
            meta[e] = pos; meta[1025+e] = j;
            while (pos < n && sel[idx[pos]] == e) ++pos;
            int left = pos - meta[e];
            for (int nj = (left+63)/64; nj; --nj) {
                const int take = (left+nj-1)/nj;
                ref[3*j] = e; ref[3*j+1] = pos-left; ref[3*j+2] = take;
                left -= take; ++j;
            }
        }
        meta[E] = n;
        MoeView a{rows, slots, E, sel.data(), order.data(), jobs.data(), meta.data()};
        for (blockIdx.x = 0; blockIdx.x < (E+7)/8; ++blockIdx.x)
            for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x) {
                stripe = 0;
                place_body<4>(a, 64);
            }
        diff += idx != order || ref != jobs;
        picks += n;
    }
    std::printf("place4 vs stable sort + jobs: %d mismatched cases over %d picks\n", diff, picks);
    return diff != 0;
}
'''
with tempfile.TemporaryDirectory() as folder:
    exe = Path(folder) / 'place'
    subprocess.run(['g++', '-std=c++20', '-O2', '-x', 'c++', '-', '-o', exe],
                   input=shim + body + test, text=True, check=True)
    subprocess.run([exe], check=True)
