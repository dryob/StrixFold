// Standalone, fixed-shape graph-fork mechanism benchmark. See mallg_smoke.md.
#include <array>
#include <cstddef>
#include <cstdio>
#include <cstring>

#ifndef MALLG_HOST_ONLY
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#endif

namespace {

enum Mode { None, Fork, Serial, ModeCount };
using Order = std::array<Mode, ModeCount>;
constexpr std::array<int, 2> spin_kernel_counts{1, 10};
constexpr int warmup_rounds = 2;
constexpr std::array<Order, 6> scored_orders{{
    {None, Fork, Serial}, {Fork, Serial, None}, {Serial, None, Fork},
    {None, Serial, Fork}, {Serial, Fork, None}, {Fork, None, Serial},
}};
constexpr int scored_rounds = 2 * static_cast<int>(scored_orders.size());

struct Sample {
    int spin_kernels;
    int round;
    int position;
    Mode mode;
    bool warmup;
    float elapsed_us;
};

struct Pair {
    int spin_kernels;
    int round;
    bool warmup;
    float serial_minus_fork_us;
    float none_minus_fork_us;
};

template <class Replay, class EmitSample, class EmitPair>
void run_shape(int spin_kernels, Replay replay, EmitSample emit_sample, EmitPair emit_pair) {
    for (int r = 0; r < warmup_rounds + scored_rounds; ++r) {
        const bool warmup = r < warmup_rounds;
        const Order& order = scored_orders[warmup ? r : (r - warmup_rounds) % scored_orders.size()];
        std::array<float, ModeCount> us{};
        for (int pos = 0; pos < ModeCount; ++pos) {
            const Mode mode = order[pos];
            us[mode] = replay(mode);
            emit_sample(Sample{spin_kernels, r + 1, pos + 1, mode, warmup, us[mode]});
        }
        emit_pair(Pair{spin_kernels, r + 1, warmup, us[Serial] - us[Fork], us[None] - us[Fork]});
    }
}

#ifdef MALLG_HOST_ONLY

int check_schedule() {
    constexpr std::array<int, 2> expected_shapes{1, 10};
    int replays = 0, warmups = 0, scored = 0, pairs = 0;
    if (spin_kernel_counts != expected_shapes) return 1;
    for (int spin_kernels : spin_kernel_counts) {
        // Base-3 keys distinguish ordered triples, not just membership.
        std::array<int, 27> permutations{};
        std::array<std::array<int, 3>, 3> positions{};
        Order round_order{};
        std::array<int, 3> round_position{};
        int seen = 0, seen_pairs = 0, calls = 0;
        bool ok = true;
        constexpr std::array<float, 3> stub_us{7, 10, 21};
        run_shape(spin_kernels, [&](Mode mode) {
            ++calls;
            return stub_us[mode] + calls;
        }, [&](const Sample& s) {
            const int pos = seen % 3, round = seen / 3 + 1;
            ++seen;
            ok &= s.spin_kernels == spin_kernels && s.round == round && s.position == pos + 1
                && s.warmup == (round <= 2) && s.elapsed_us == stub_us[s.mode] + seen && calls == seen;
            round_order[pos] = s.mode;
            round_position[s.mode] = pos;
            if (s.warmup) {
                ++warmups;
            } else {
                ++scored;
                ++positions[s.mode][pos];
            }
            if (pos == 2) {
                const auto [a, b, c] = round_order;
                ok &= a != b && a != c && b != c;
                if (!s.warmup) ++permutations[9 * a + 3 * b + c];
            }
        }, [&](const Pair& p) {
            ++seen_pairs;
            ok &= p.spin_kernels == spin_kernels && p.round == seen_pairs && p.warmup == (p.round <= 2)
                && seen == 3 * p.round
                && p.serial_minus_fork_us == 11 + round_position[Serial] - round_position[Fork]
                && p.none_minus_fork_us == -3 + round_position[None] - round_position[Fork];
        });
        int distinct = 0;
        for (int count : permutations) {
            if (count != 0) ++distinct;
            ok &= count == 0 || count == 2;
        }
        for (const auto& by_position : positions) for (int count : by_position) ok &= count == 4;
        if (!ok || distinct != 6 || seen != 42 || calls != 42 || seen_pairs != 14) {
            std::fprintf(stderr, "schedule check failed: spin_kernels=%d samples=%d replays=%d permutations=%d pairs=%d\n",
                         spin_kernels, seen, calls, distinct, seen_pairs);
            return 1;
        }
        replays += calls;
        pairs += seen_pairs;
        std::printf("spin_kernels=%d: 6 permutations x 2; 12 scored/mode; 4/mode/position\n", spin_kernels);
    }
    if (replays != 84 || warmups != 12 || scored != 72 || pairs != 28) {
        std::fprintf(stderr, "schedule totals mismatch: replays=%d warmup=%d scored=%d pairs=%d\n",
                     replays, warmups, scored, pairs);
        return 1;
    }
    std::printf("host schedule OK: %d replay slots (%d warmup, %d scored), %d round pairs\n", replays, warmups, scored, pairs);
    return 0;
}

#else

#define HC(call) do { \
    const hipError_t status = (call); \
    if (status != hipSuccess) { \
        std::fprintf(stderr, "%s (line %d): %s\n", #call, __LINE__, hipGetErrorString(status)); \
        std::exit(2); \
    } \
} while (0)

constexpr size_t mib = size_t{1} << 20;
constexpr size_t weights_bytes = 16 * mib;
constexpr size_t eviction_bytes = 256 * mib;
constexpr int spin_us = 100;
constexpr int read_blocks = 640;
constexpr int touch_blocks = 80;
constexpr int read_threads = 256;
constexpr int spin_threads = 32;
constexpr std::array<const char*, ModeCount> mode_names{"none", "fork", "serial"};

typedef uint32_t v4u __attribute__((ext_vector_type(4)));

template <bool NT>
__global__ void __launch_bounds__(256) rd(const v4u* __restrict__ p, size_t n16, uint32_t* out) {
    uint32_t acc = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + 3 * stride < n16; i += 4 * stride) {
        v4u v0, v1, v2, v3;
        if (NT) {
            v0 = __builtin_nontemporal_load(p + i); v1 = __builtin_nontemporal_load(p + i + stride);
            v2 = __builtin_nontemporal_load(p + i + 2 * stride); v3 = __builtin_nontemporal_load(p + i + 3 * stride);
        } else {
            v0 = p[i]; v1 = p[i + stride]; v2 = p[i + 2 * stride]; v3 = p[i + 3 * stride];
        }
        acc += (v0.x ^ v1.y) + (v2.z ^ v3.w);
    }
    for (; i < n16; i += stride) acc += p[i].x;
    if (acc == 0x12345678u) out[0] = acc;
}

__global__ void spin(long long ticks, uint32_t* out) {
    const long long t0 = wall_clock64();
    while (wall_clock64() - t0 < ticks) {}
    if (threadIdx.x == 0) out[1] = 1;
}

struct Graph {
    hipGraph_t captured;
    hipGraphExec_t executable;
};

Graph capture(Mode mode, int spin_kernels, long long ticks, const v4u* weights, uint32_t* out,
              hipStream_t main_stream, hipStream_t branch, hipEvent_t fork_event, hipEvent_t join_event) {
    constexpr size_t n16 = weights_bytes / sizeof(v4u);
    HC(hipStreamBeginCapture(main_stream, hipStreamCaptureModeRelaxed));
    if (mode == Fork) {
        HC(hipEventRecord(fork_event, main_stream));
        HC(hipStreamWaitEvent(branch, fork_event, 0));
    }
    for (int k = 0; k < spin_kernels; ++k) {
        spin<<<1, spin_threads, 0, main_stream>>>(ticks, out);
        HC(hipGetLastError());
    }
    if (mode != None) {
        const hipStream_t touch_stream = mode == Fork ? branch : main_stream;
        rd<false><<<touch_blocks, read_threads, 0, touch_stream>>>(weights, n16, out);
        HC(hipGetLastError());
    }
    if (mode == Fork) {
        HC(hipEventRecord(join_event, branch));
        HC(hipStreamWaitEvent(main_stream, join_event, 0));
    }
    rd<true><<<read_blocks, read_threads, 0, main_stream>>>(weights, n16, out);
    HC(hipGetLastError());
    Graph graph{};
    HC(hipStreamEndCapture(main_stream, &graph.captured));
    HC(hipGraphInstantiate(&graph.executable, graph.captured, nullptr, nullptr, 0));
    return graph;
}

float replay(hipGraphExec_t graph, const v4u* eviction, uint32_t* out, hipStream_t main_stream,
             hipEvent_t start, hipEvent_t stop) {
    rd<false><<<read_blocks, read_threads, 0, main_stream>>>(eviction, eviction_bytes / sizeof(v4u), out);
    HC(hipGetLastError());
    HC(hipEventRecord(start, main_stream));
    HC(hipGraphLaunch(graph, main_stream));
    HC(hipEventRecord(stop, main_stream));
    HC(hipEventSynchronize(stop));
    float ms;
    HC(hipEventElapsedTime(&ms, start, stop));
    const float us = ms * 1000.0f;
    if (!std::isfinite(us) || us < 0) {
        std::fprintf(stderr, "invalid HIP event elapsed time\n");
        std::exit(2);
    }
    return us;
}

void emit_sample(const Sample& s) {
    std::printf("{\"record\":\"sample\",\"shape\":%d,\"round\":%d,\"position\":%d,\"mode\":\"%s\","
                "\"warmup\":%s,\"elapsed_us\":%.9g}\n",
                s.spin_kernels, s.round, s.position, mode_names[s.mode], s.warmup ? "true" : "false", s.elapsed_us);
}

void emit_pair(const Pair& p) {
    std::printf("{\"record\":\"pair\",\"shape\":%d,\"round\":%d,\"warmup\":%s,"
                "\"serial_minus_fork_us\":%.9g,\"none_minus_fork_us\":%.9g}\n",
                p.spin_kernels, p.round, p.warmup ? "true" : "false", p.serial_minus_fork_us, p.none_minus_fork_us);
}

int run_benchmark(const char* segment_scheduling) {
    int device, runtime_version, rate;
    HC(hipGetDevice(&device));
    HC(hipRuntimeGetVersion(&runtime_version));
    HC(hipDeviceGetAttribute(&rate, hipDeviceAttributeWallClockRate, device));  // kHz
    if (rate <= 0) {
        std::fprintf(stderr, "invalid HIP wall clock rate: %d\n", rate);
        return 2;
    }

    v4u *weights, *eviction;
    uint32_t* out;
    HC(hipMalloc(&weights, weights_bytes));
    HC(hipMalloc(&eviction, eviction_bytes));
    constexpr size_t sink_bytes = 2 * sizeof(uint32_t);
    HC(hipMalloc(&out, sink_bytes));

    hipStream_t main_stream, branch;
    HC(hipStreamCreateWithFlags(&main_stream, hipStreamNonBlocking));
    HC(hipStreamCreateWithFlags(&branch, hipStreamNonBlocking));
    HC(hipMemsetAsync(weights, 1, weights_bytes, main_stream));
    HC(hipMemsetAsync(eviction, 2, eviction_bytes, main_stream));
    HC(hipMemsetAsync(out, 0, sink_bytes, main_stream));
    HC(hipStreamSynchronize(main_stream));

    hipEvent_t fork_event, join_event, start, stop;
    HC(hipEventCreateWithFlags(&fork_event, hipEventDisableTiming));
    HC(hipEventCreateWithFlags(&join_event, hipEventDisableTiming));
    HC(hipEventCreate(&start));
    HC(hipEventCreate(&stop));

    std::printf("{\"record\":\"run\",\"weights_bytes\":%zu,\"eviction_bytes\":%zu,\"target_spin_us\":%d,"
                "\"touch_blocks\":%d,\"wall_clock_khz\":%d,\"device\":%d,\"hip_runtime_version\":%d,"
                "\"DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING\":\"%s\",\"DEBUG_HIP_GRAPH_CLASSIC_PATH\":null,"
                "\"DEBUG_HIP_FORCE_GRAPH_QUEUES\":null}\n",
                weights_bytes, eviction_bytes, spin_us, touch_blocks, rate, device, runtime_version, segment_scheduling);

    for (int spin_kernels : spin_kernel_counts) {
        const long long ticks = static_cast<long long>(rate) * spin_us / 1000 / spin_kernels;
        std::array<Graph, ModeCount> graphs{};
        for (Mode mode : {None, Fork, Serial}) {
            graphs[mode] = capture(mode, spin_kernels, ticks, weights, out, main_stream, branch, fork_event, join_event);
        }
        run_shape(spin_kernels, [&](Mode mode) {
            return replay(graphs[mode].executable, eviction, out, main_stream, start, stop);
        }, emit_sample, emit_pair);
        for (const Graph& graph : graphs) {
            HC(hipGraphExecDestroy(graph.executable));
            HC(hipGraphDestroy(graph.captured));
        }
    }

    HC(hipEventDestroy(stop));
    HC(hipEventDestroy(start));
    HC(hipEventDestroy(join_event));
    HC(hipEventDestroy(fork_event));
    HC(hipStreamDestroy(branch));
    HC(hipStreamDestroy(main_stream));
    HC(hipFree(out));
    HC(hipFree(eviction));
    HC(hipFree(weights));
    if (std::fflush(stdout) == EOF || std::ferror(stdout)) {
        std::fprintf(stderr, "failed to write benchmark JSONL\n");
        return 2;
    }
    return 0;
}

#endif  // MALLG_HOST_ONLY

}  // namespace

#ifdef MALLG_HOST_ONLY
int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--check-schedule") == 0) return check_schedule();
    std::fprintf(stderr, "usage: %s --check-schedule\n", argv[0]);
    return 1;
}
#else
int main(int argc, char** argv) {
    if (argc != 2 || std::strcmp(argv[1], "--run") != 0) {
        std::fprintf(stderr, "usage: DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=0 (or 1) %s --run\n", argv[0]);
        return 1;
    }
    const char* segment = std::getenv("DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING");
    if (!segment || (std::strcmp(segment, "0") != 0 && std::strcmp(segment, "1") != 0) ||
        std::getenv("DEBUG_HIP_GRAPH_CLASSIC_PATH") || std::getenv("DEBUG_HIP_FORCE_GRAPH_QUEUES")) {
        std::fprintf(stderr, "set DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING to 0 or 1 and unset "
                     "DEBUG_HIP_GRAPH_CLASSIC_PATH and DEBUG_HIP_FORCE_GRAPH_QUEUES\n");
        return 1;
    }
    return run_benchmark(segment);
}
#endif
