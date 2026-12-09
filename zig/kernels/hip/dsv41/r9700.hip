/* Tier S (TF_DS_R9700=shared): rank 0's half of the shared-expert offload to a helper process on another GPU, through
 * a host slab both processes map (ABI v1: tools/../p5 helper's slab.h; r9700.zig mirrors it). Per decode layer, on the
 * model stream, capturable in the round's graphs:
 *   send   copies the layer's input rows (bf16 [rows, 5120]) into the slab and publishes req_seq = the state's seq + 1
 *          (the sequence lives on the device, so a replayed graph issues fresh requests);
 *   await  waits for done_seq == seq (one guard load a block), at most `deadline` ticks from its own start (the wait
 *          the round is exposed to: the routed experts ran between send and await), then adds the helper's rows
 *          (fp32 [rows, 5120]: the full-width shared expert, edited) into the MoE sum.
 * Any refusal (bad header, another epoch, a request still outstanding, the deadline, a helper error) sets the state's
 * sticky `failed` with its reason and neither kernel touches the slab or the sum again: the host reads `failed` after
 * the round, before a token of it is used. No RMW atomics on the slab (the helper's GPU may sit behind USB4): acquire
 * loads, release stores, __threadfence_system. The state is rank 0's own mapped coherent buffer. */
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

constexpr uint64_t R9_MAGIC = 0x5446523937303031ull;  // "TFR97001"
constexpr uint32_t R9_ABI = 1;
constexpr int R9_D = 5120, R9_R = 16;

struct alignas(4096) R9Slab {
    alignas(64) uint64_t magic;
    alignas(64) uint32_t abi;
    alignas(64) uint32_t epoch;
    alignas(64) uint64_t req_seq;
    alignas(64) uint64_t done_seq;
    alignas(64) uint32_t layer;
    alignas(64) uint32_t rows;
    alignas(64) uint32_t status;
    alignas(64) uint64_t heartbeat_ns;
    alignas(4096) uint16_t x[R9_R * R9_D];
    alignas(4096) float y[R9_R * R9_D];
};
static_assert(offsetof(R9Slab, req_seq) == 192 && offsetof(R9Slab, done_seq) == 256 && offsetof(R9Slab, status) == 448, "slab header");
static_assert(offsetof(R9Slab, x) == 4096 && offsetof(R9Slab, y) == 167936 && sizeof(R9Slab) == 495616, "slab data");

// r9700.zig State
struct R9State {
    uint32_t failed, reason, epoch, pad;
    uint64_t seq, publish, sent, ok, wait_sum, wait_max, late, soft_ticks, total_sum, total_max;
    // per row count (index rows - 1): replies, exposed-wait sum / max, publish-to-seen sum / max, replies that were not
    // yet there at the await's first look
    uint64_t n_r[R9_R], wait_r[R9_R], waitmax_r[R9_R], total_r[R9_R], totalmax_r[R9_R], waited_r[R9_R];
};
static_assert(sizeof(R9State) == 96 + 6 * 8 * R9_R, "state");

template <class T> __device__ __forceinline__ T r9_ld(T* p) { return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM); }
template <class T> __device__ __forceinline__ void r9_st(T* p, T v) { __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM); }

// reasons: 1 header, 2 a request still outstanding, 3 deadline, 4 another epoch, 5 done past seq, 6 helper status, 7 rows,
// 8 a row of the reply is not finite
__device__ __forceinline__ void r9_fail(R9State* s, uint32_t why) {
    uint32_t idle = 0u;
    if (__hip_atomic_compare_exchange_strong(&s->failed, &idle, 1u, __ATOMIC_RELEASE, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)) {
        s->reason = why;
        __threadfence_system();
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(256) tf_ds_r9700_send(R9Slab* slab, const uint16_t* x, R9State* s,
                                                                   uint32_t rows, uint32_t layer) {
    __shared__ int go;
    if (threadIdx.x == 0) {
        go = 0;
        if (r9_ld(&s->failed) == 0u) {
            if (rows == 0u || rows > (uint32_t)R9_R) r9_fail(s, 7u);
            else if (r9_ld(&slab->magic) != R9_MAGIC || r9_ld(&slab->abi) != R9_ABI) r9_fail(s, 1u);
            else if (r9_ld(&slab->epoch) != s->epoch) r9_fail(s, 4u);
            else if (r9_ld(&slab->done_seq) != s->seq) r9_fail(s, 2u);
            else go = 1;
        }
    }
    __syncthreads();
    if (!go) return;
    const uint4* src = reinterpret_cast<const uint4*>(x);
    uint4* dst = reinterpret_cast<uint4*>(slab->x);
    const uint32_t n = rows * (uint32_t)(R9_D / 8);
    for (uint32_t i = threadIdx.x; i < n; i += 256u) dst[i] = src[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint64_t q = s->seq + 1;
        slab->layer = layer;
        slab->rows = rows;
        s->seq = q;
        s->sent += 1;
        s->publish = wall_clock64();
        __threadfence_system();
        r9_st(&slab->req_seq, q);
    }
}

/* Tier H's probe (TF_DS_R9700_HOTSKIP): the routed picks of a hot expert become -1 (the experts' decode adds nothing
 * for a pick outside the table). pick int32 [n], hot u8 [experts] for this layer. One block. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_r9700_hot_mask(int32_t* pick, const uint8_t* hot, uint32_t n,
                                                                       uint32_t experts) {
    for (uint32_t i = threadIdx.x; i < n; i += 256u) {
        const int32_t e = pick[i];
        if (e >= 0 && (uint32_t)e < experts && hot[e] != 0) pick[i] = -1;
    }
}

/* grid: rows blocks, a block a row. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_r9700_await(R9Slab* slab, float* out, R9State* s, uint32_t rows,
                                                                    uint64_t deadline_ticks) {
    __shared__ int go;
    if (blockIdx.x >= rows) return;
    if (threadIdx.x == 0) {
        go = 0;
        if (r9_ld(&s->failed) == 0u) {
            const uint64_t q = s->seq, t0 = s->publish, start = wall_clock64();
            bool first = true, waited = false;
            for (;;) {
                const uint64_t d = r9_ld(&slab->done_seq);
                if (first) { first = false; waited = d != q; }
                const uint64_t now = wall_clock64();
                if (d == q) {
                    if (r9_ld(&slab->status) != 0u) r9_fail(s, 6u);
                    else if (r9_ld(&slab->epoch) != s->epoch) r9_fail(s, 4u);
                    else go = 1;
                    if (go && blockIdx.x == 0) {
                        const uint64_t w = now - start, tot = now - t0;
                        s->ok += 1;
                        s->wait_sum += w;
                        if (w > s->wait_max) s->wait_max = w;
                        s->total_sum += tot;
                        if (tot > s->total_max) s->total_max = tot;
                        if (w > s->soft_ticks) s->late += 1;
                        const uint32_t k = rows - 1u;
                        s->n_r[k] += 1;
                        s->wait_r[k] += w;
                        if (w > s->waitmax_r[k]) s->waitmax_r[k] = w;
                        s->total_r[k] += tot;
                        if (tot > s->totalmax_r[k]) s->totalmax_r[k] = tot;
                        if (waited) s->waited_r[k] += 1;
                    }
                    break;
                }
                if (d > q) { r9_fail(s, 5u); break; }
                if (now - start >= deadline_ticks) { r9_fail(s, 3u); break; }
                if (r9_ld(&s->failed) != 0u) break;
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    __syncthreads();
    if (!go) return;
    const float4* y = reinterpret_cast<const float4*>(slab->y) + (size_t)blockIdx.x * (R9_D / 4);
    float4* o = reinterpret_cast<float4*>(out) + (size_t)blockIdx.x * (R9_D / 4);
    // the reply's row must be finite: a NaN or an Inf refuses the round (reason 8) and this row adds nothing. (Another
    // row's block may have added its own: the round is refused whole and runs again, as after any failure.)
    __shared__ int bad;
    if (threadIdx.x == 0) bad = 0;
    __syncthreads();
    int mine = 0;
    for (int i = threadIdx.x; i < R9_D / 4; i += 256) {
        const float4 b = y[i];
        // (x - x is 0 for a finite x and NaN for a NaN or an Inf; this kit is built without fast-math)
        const float t = (b.x - b.x) + (b.y - b.y) + (b.z - b.z) + (b.w - b.w);
        if (!(t == 0.0f)) mine = 1;
    }
    if (mine) bad = 1;  // (a benign race: every writer stores 1)
    __syncthreads();
    if (bad) {
        if (threadIdx.x == 0) r9_fail(s, 8u);
        return;
    }
    for (int i = threadIdx.x; i < R9_D / 4; i += 256) {
        float4 a = o[i];
        const float4 b = y[i];
        a.x += b.x;
        a.y += b.y;
        a.z += b.z;
        a.w += b.w;
        o[i] = a;
    }
}
