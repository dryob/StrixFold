// Linux CPU oracle. Run from this directory:
//   c++ -std=c++20 -O3 -ffp-contract=off -Wall -Wextra -Werror test_p14_math.cpp -o test_p14_math.bin && ./test_p14_math.bin
// Only HIP indexing, barriers, shuffles, and scalar builtins are stubbed.
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <ucontext.h>
#include <vector>

#define __global__
#define __device__
#define __shared__ static
#define HIP_DYNAMIC_SHARED(type, name) extern type name[]
#define __launch_bounds__(n)
static struct { int x; } blockIdx, threadIdx, gridDim;
static float __uint_as_float(uint32_t x) { return std::bit_cast<float>(x); }
static uint32_t __float_as_uint(float x) { return std::bit_cast<uint32_t>(x); }
static float __fdiv_rn(float x, float y) { return x/y; }
static float host_rsqrt(float x) { return 1.f/std::sqrt(x); }
#define rsqrtf host_rsqrt

namespace host {
constexpr int lanes = 256, wave = 32;
enum State { ready, shuffle, barrier, done };
struct Lane { ucontext_t ctx; State state; int offset; float value, peer; };
static ucontext_t scheduler;
static std::array<Lane, lanes> work;
static std::array<std::array<char, 16384>, lanes> stacks;
static void (*invoke)();

static void yield(State state) {
    Lane& w = work[threadIdx.x];
    w.state = state;
    swapcontext(&w.ctx, &scheduler);
}
static void entry() {
    invoke();
    work[threadIdx.x].state = done;
}

template <class F> void run(int blocks, const F& kernel) {
    static const F* f;
    f = &kernel;
    invoke = [] { (*f)(); };
    gridDim.x = blocks;
    for (blockIdx.x = 0; blockIdx.x < blocks; ++blockIdx.x) {
        for (int t = 0; t < lanes; ++t) {
            Lane& w = work[t];
            w.state = ready;
            getcontext(&w.ctx);
            w.ctx.uc_link = &scheduler;
            w.ctx.uc_stack.ss_sp = stacks[t].data();
            w.ctx.uc_stack.ss_size = stacks[t].size();
            makecontext(&w.ctx, entry, 0);
        }
        for (;;) {
            for (int t = 0; t < lanes; ++t) if (work[t].state == ready) {
                threadIdx.x = t;
                swapcontext(&scheduler, &work[t].ctx);
            }
            if (std::all_of(work.begin(), work.end(), [](const Lane& w) { return w.state == done; })) break;
            if (std::all_of(work.begin(), work.end(), [](const Lane& w) { return w.state == barrier; })) {
                for (Lane& w : work) w.state = ready;
                continue;
            }
            bool advanced = false;
            for (int first = 0; first < lanes; first += wave) {
                const auto begin = work.begin() + first;
                if (!std::all_of(begin, begin + wave, [](const Lane& w) { return w.state == shuffle; })) continue;
                for (int t = first; t < first + wave; ++t) {
                    Lane& w = work[t];
                    w.peer = work[t ^ w.offset].value;
                    w.state = ready;
                }
                advanced = true;
            }
            if (!advanced) std::abort();  // Invalid divergent collective.
        }
    }
}
}  // namespace host

static void __syncthreads() { host::yield(host::barrier); }
static float __shfl_xor(float x, int offset, int width) {
    assert(width == host::wave);
    auto& w = host::work[threadIdx.x];
    w.value = x;
    w.offset = offset;
    host::yield(host::shuffle);
    return w.peer;
}
// Device builds supply this via the launch's dynamic LDS argument.
float edit_scale[5120];
#include "p14_math.hip"

static uint16_t bf(float x) {
    const auto raw = std::bit_cast<uint32_t>(x);
    const auto lo = raw & 65535;
    return (raw >> 16) + (lo > 32768 || (lo == 32768 && (raw & 65536)));
}
static float fp(uint16_t x) { return std::bit_cast<float>(uint32_t(x) * 65536); }

static void test_norm_rope() {
    for (int d : {128, 512, 1280}) {
        std::vector<uint16_t> x(2*d), w(d), want(2*d);
        for (int i = 0; i < 2*d; ++i) x[i] = bf((i / d ? -1.f : 1.f) * (i % 4 + 1));
        for (int i = 0; i < d; ++i) w[i] = bf(1 - (i % 5) * .25f);
        for (int i = 0; i < 2*d; ++i) want[i] = bf(fp(w[i % d]) * (fp(x[i]) / std::sqrt(7.5f)));
        host::run(2, [&]{ p14_rms(x.data(), w.data(), x.data(), d, d==128); });
        assert(x == want);
    }
    constexpr int d = 128;
    std::array<uint16_t, 4*d> x;
    std::array<float, 64> cos{}, sin{};
    cos.fill(1.f);
    for (int k = 32; k < 64; ++k) { cos[k] = 0.f; sin[k] = 1.f; }
    const auto check = [&](int h, int inv, int compressor, uint16_t exact) {
        x.fill(bf(3));
        for (int i = 0; i < 2*h; ++i)
            for (int p = 64; p < d; p += 2) { x[i*d+p] = bf(2); x[i*d+p+1] = bf(1); }
        cos[0] = -0x1.bb42ap-2f; sin[0] = 0x1.cd8b9ap-1f;
        for (int i = 0; i < h; ++i) { x[i*d+64] = 0x3f9e; x[i*d+65] = 0x4022; }
        host::run(2*h, [&]{ p14_rope(x.data(), cos.data(), sin.data(), h, d, inv, compressor); });
        for (int i = 0; i < 2*h; ++i) {
            assert(x[i*d+63] == bf(3));
            if (i < h && !inv) assert(x[i*d+65] == exact);
            assert(x[i*d+126] == bf(i < h ? 2 : (inv ? 1 : -1)));
            assert(x[i*d+127] == bf(i < h ? 1 : (inv ? -2 : 2)));
        }
    };
    check(1, 0, 1, 0x3c8c);  // Exact (one head) and aux (heads) fuse different imaginary terms.
    check(1, 0, 0, 0x3c8b);  // Single-head window KV uses the forward query tree.
    check(2, 0, 0, 0x3c8b);
    check(2, 1, 0, 0);
}

static void test_route_edit_activation() {
    std::array<float, 384*2> logits{};
    std::array<float, 384> bias{};
    std::array<int32_t, 12> ids{};
    std::array<float, 12> weights{};
    constexpr std::array<int, 6> chosen{383, 5, 7, 31, 66, 120};
    for (int i : chosen) { logits[i] = 25.f; bias[i] = 1.f; }
    bias[383] = 20.f;
    logits[383] = 36.f;
    std::fill(logits.begin() + 384, logits.end(), -20.f);
    host::run(2, [&]{ p14_route(logits.data(), bias.data(), ids.data(), weights.data()); });
    for (int i = 0; i < 6; ++i) {
        assert(ids[i] == chosen[i]);
        assert(std::abs(weights[i] - (i ? 5.f : 6.f) * (1.5f/31.f)) < 1e-7f);
        assert(ids[i+6] == (i ? chosen[i] : 383));
        assert(std::abs(weights[i+6] - .25f) < 1e-7f);
    }

    constexpr int d = 5120;
    std::vector<float> r(d), g(d, 2.f), y(2*d), shared(2*d, -0.25f);
    const float alpha = 1.f;
    r[0] = 0x1.000002p0f; r[1] = r[d-1] = 1.f;
    y[0] = 1.f; y[1] = -0x1p-22f;
    y[2*d-1] = 3.f;
    host::run(2, [&]{ p14_edit(y.data(), r.data(), g.data(), &alpha); });
    assert(y[0] == 0x1p-45f);  // Unfused subtraction would produce zero.
    assert(y[2*d-1] == 0.f && y[d+1] == -6.f);
    host::run(int(y.size()/256), [&]{ p14_add(y.data(), shared.data()); });
    assert(y[0] == -.25f && y[d+1] == -6.25f && y.back() == -.25f);

    std::vector<float> ga(2304), up(2304);
    std::vector<uint16_t> act(2304);
    constexpr std::array<float,4> gim{17.f, -50.f, 0.f, 2.f}, uim{-14.f, 5.f, 2.f, 42.f};
    for (size_t i = 0; i < ga.size(); ++i) { ga[i] = gim[i%4]; up[i] = uim[i%4]; }
    host::run(int(ga.size()/256), [&]{ p14_swiglu(ga.data(), up.data(), act.data()); });
    for (size_t i = 0; i < ga.size(); ++i) {
        const double a = std::min(ga[i], 10.f), b = std::clamp(up[i], -10.f, 10.f);
        assert(act[i] == bf(float(a*b/(1+std::exp(-a)))));
    }
}

static void test_rank_k_edit() {
    constexpr int d = 5120, rows = 2;
    std::vector<float> r(3*d), g(d), y(rows*d), got;
    const float alpha = 0.25f;
    for (int j = 0; j < d; ++j) {
        y[j] = (j % 13 - 6) * 0.125f;
        y[d+j] = (j % 7 - 2) * 0.25f;
        g[j] = (j % 5 + 1) * 0.5f;
    }
    // Overlapping, non-orthogonal directions, spread across lanes, waves and strides.
    r[1] = r[287] = r[d-1] = 0.5f;
    r[d+1] = r[d+287] = 0.75f;
    r[d+64] = -0.5f;
    r[2*d+287] = -1.f;
    r[3*d-1] = 0.5f;
    for (int rank : {1, 2, 3}) {
        got = y;
        host::run(rows, [&]{ p14_edit_k(got.data(), r.data(), g.data(), &alpha, rank); });
        if (rank == 1) {
            auto legacy = y;
            host::run(rows, [&]{ p14_edit(legacy.data(), r.data(), g.data(), &alpha); });
            assert(legacy == got);
        }
        for (int row = 0; row < rows; ++row) {
            double dot[3] = {};
            for (int k = 0; k < rank; ++k)
                for (int j = 0; j < d; ++j) dot[k] += double(r[k*d+j]) * y[row*d+j];
            for (int j = 0; j < d; ++j) {
                double correction = 0;
                for (int k = 0; k < rank; ++k) correction += r[k*d+j] * dot[k];
                assert(got[row*d+j] == float(g[j] * (y[row*d+j] - alpha * correction)));
            }
        }
    }
}

static float fp8_value(unsigned u) {
    if (u < 8) return u * 0x1p-9f;
    return std::ldexp(1.f + (u % 8) / 8.f, int(u / 8) - 7);
}
static unsigned fp8_nearest(double x) {
    unsigned best = 0;
    for (unsigned u = 1; u <= 126; ++u) {
        const auto diff = std::abs(x - fp8_value(u)), prev = std::abs(x - fp8_value(best));
        if (diff < prev || (diff == prev && !(u % 2))) best = u;
    }
    return best;
}
static unsigned fp4_nearest(double x) {
    constexpr float lut[] = {0,.5,1,1.5,2,3,4,6};
    unsigned best = 0;
    for (unsigned u = 1; u < 8; ++u) {
        const auto diff = std::abs(std::abs(x) - lut[u]), prev = std::abs(std::abs(x) - lut[best]);
        if (diff < prev || (diff == prev && !(u % 2))) best = u;
    }
    return best | ((x < 0 && best) ? 8 : 0);
}
static void test_quant_window() {
    constexpr std::array<float, 16> vals{.25,.75,-1.25,1.75,-2.5,3.5,-5,6,0,-0.f,-.25,.125,-.03125,4,-2,1};
    for (int d : {128, 512}) {
        const int width = d == 128 ? 32 : 16, nb = d / width;
        std::vector<uint16_t> x(2*d);
        std::vector<uint8_t> scales(2*nb), want_scales(2*nb), packed(d), want(d), nibble(2*d);
        for (int b = 0; b < 2*nb; ++b) {
            constexpr double factors[] = {1., 1.5, 0x1p-9, 0x1p-6, 0x1p9};
            const double mul = b == 1 ? 0. : factors[b % 5];
            for (int j = 0; j < width; ++j) x[b*width+j] = bf(float(mul * vals[j % vals.size()]));
            double a = 0.;
            for (int j = 0; j < width; ++j) a = std::max(a, std::abs(double(fp(x[b*width+j]))));
            double scale;
            if (d == 512) {
                want_scales[b] = fp8_nearest(std::max(a/6., 0x1p-9));
                scale = fp8_value(want_scales[b]);
            } else {
                const int e = int(std::ceil(std::log2(std::max(a/6., 0x1p-126))));
                want_scales[b] = e+127;
                scale = std::ldexp(1., e);
            }
            for (int j = 0; j < width; ++j) nibble[b*width+j] = fp4_nearest(fp(x[b*width+j])/scale);
        }
        for (int i = 0; i < d; ++i) {
            const int off = (i/(d/2))*d + i % (d/2);
            want[i] = nibble[off] | (nibble[off + d/2] << 4);
        }
        host::run(2, [&]{ p14_quant(x.data(), packed.data(), scales.data(), d); });
        assert(packed == want && scales == want_scales);
    }

    constexpr int d = 512, n = 2048, start = 2200, prev = 127, ring_size = 144;
    std::vector<uint16_t> ring(ring_size*d), window((prev+n)*d), x(n*d), first(2*d), expected(2*d);
    for (int i = 0; i < ring_size*d; ++i) ring[i] = uint16_t(i);
    const auto initial = ring;
    for (int i = 0; i < 2*d; ++i) {
        const float mag = i % 7 == 1 ? 0x1p-22f : vals[i % vals.size()];
        first[i] = bf(std::ldexp(mag, (i/32 % 5) - 2));
    }
    // Also exercise the amax floor and the signed FP8 subnormal/zero path.
    for (int j = 0; j < 32; ++j) first[j] = bf(std::ldexp(vals[j % vals.size()], -25));
    for (int b = 0; b < 2*d; b += 32) {
        double a = 1e-4f;
        for (int j = b; j < b+32; ++j) a = std::max(a, std::abs(double(fp(first[j]))));
        const double scale = std::exp2(std::ceil(std::log2(a / 448.)));
        for (int j = b; j < b+32; ++j) {
            const float v = fp(first[j]);
            expected[j] = bf(std::copysign(float(fp8_value(fp8_nearest(std::abs(v) / scale)) * scale), v));
        }
    }
    // Encode absolute row identity in signs without changing scales or magnitudes.
    const auto row_sign = [](int r, int j) { return j < 11 && (r & (1 << j)) ? 0x8000 : 0; };
    const auto new_row = [&](int r, int j) { return expected[(r%2)*d+j] ^ row_sign(r, j); };
    for (int i = 0; i < n*d; ++i) x[i] = first[i % (2*d)] ^ row_sign(i/d, i%d);
    host::run(n, [&]{ p14_window(x.data(), ring.data(), window.data(), start, n); });
    assert(ring == initial);
    for (int i = 0; i < (prev+n)*d; ++i) {
        const auto want = i < prev*d ? initial[((start-prev+i/d) % ring_size)*d + i%d] : new_row(i/d-prev, i%d);
        assert(window[i] == want);
    }
    host::run(ring_size, [&]{ p14_ring(window.data(), ring.data(), start, n); });
    for (int p = start+n-ring_size; p < start+n; ++p)
        for (int j = 0; j < d; ++j) assert(ring[(p%ring_size)*d+j] == new_row(p-start, j));
    // A short first batch updates only the slots it owns and does not prepend stale history.
    const auto prior = ring;
    host::run(2, [&]{ p14_window(first.data(), ring.data(), window.data(), 0, 2); });
    host::run(ring_size, [&]{ p14_ring(window.data(), ring.data(), 0, 2); });
    assert(std::equal(expected.begin(), expected.end(), ring.begin()));
    assert(std::equal(prior.begin() + 2*d, prior.end(), ring.begin() + 2*d));
}

static void test_layouts() {
    std::vector<int32_t> idx(1024);
    std::vector<int64_t> out(idx.size());
    for (int i = 0; i < 1024; ++i) idx[i] = i%4 ? i : -1;
    host::run(2, [&]{ p14_widen(idx.data(), out.data()); });
    assert(std::equal(idx.begin(), idx.end(), out.begin()));

    std::vector<uint16_t> attention(2*16384), tile(2*4096), projection(2*1024), cat(2*4096);
    for (int i = 0; i < 2*16384; ++i) attention[i] = uint16_t(i+1);
    for (int g = 0; g < 4; ++g) {
        host::run(2, [&]{ p14_slice(attention.data(), tile.data(), g); });
        for (int r = 0; r < 2; ++r) {
            const auto start = attention.begin() + r*16384 + g*4096;
            assert(std::equal(start, start+4096, tile.begin() + r*4096));
            std::copy_n(tile.begin() + r*4096, 1024, projection.begin() + r*1024);
        }
        host::run(2, [&]{ p14_join(projection.data(), cat.data(), g); });
    }
    for (int r = 0; r < 2; ++r)
        for (int j = 0; j < 4096; ++j)
            assert(cat[r*4096+j] == attention[r*16384+(j/1024)*4096 + j%1024]);
}

// Fixed CPU counterexamples computed independently from the gfx1151 reduction
// trees: Triton query, Triton window KV, and Exact.rmsNorm (compressor).
static int check_rms_rounding() {
    struct Case { int d; unsigned seed; int at; uint16_t expected; bool exact; };
    int differences=0;
    for (auto c : {Case{1280,5461,178,0x3dba,false}, Case{512,3623,16,0x3e64,false}, Case{512,4034,352,0x3b88,true}}) {
        std::vector<uint16_t> x(c.d), weight(c.d,bf(1.f));
        unsigned state=c.seed;
        for (auto& v : x) {
            state=1664525u*state+1013904223u;
            v=0x3b00+((state>>16)&2047);
        }
        host::run(1,[&]{p14_rms(x.data(),weight.data(),x.data(),c.d,c.exact);});
        std::printf("RMS d=%d exact=%d seed=%u at=%d got=%04x ref=%04x\n",c.d,c.exact,c.seed,c.at,x[c.at],c.expected);
        differences += x[c.at]!=c.expected;
    }
    return differences;
}

int main() {
    const int differences=check_rms_rounding();
    test_norm_rope();
    test_route_edit_activation();
    test_rank_k_edit();
    test_quant_window();
    test_layouts();
    std::printf("P14 CPU oracle: 13 entry points (rank-k checked at k=1,2,3), RMS differences=%d\n",differences);
    return differences != 0;
}