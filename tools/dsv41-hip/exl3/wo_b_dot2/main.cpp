#include <hip/hip_runtime_api.h>

#include "abi.h"
#include "inputs.hpp"
#include "metrics.hpp"

#include <charconv>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <optional>
#include <string>
#include <string_view>

class HipFailure : public std::runtime_error {
public:
    HipFailure(hipError_t status, const char* where)
        : std::runtime_error(std::string(where) + ": " + hipGetErrorName(status)) {}
};

#define HIP_CHECK(call) do { const auto status = (call); if (status != hipSuccess) throw HipFailure(status, #call); } while (0)

static void cleanup(hipError_t status, const char* where) noexcept {
    if (status != hipSuccess) std::cerr << "HIP cleanup: " << where << ": " << hipGetErrorName(status) << '\n';
}

class Stream {
    hipStream_t handle = nullptr;
public:
    Stream() = default;
    Stream(const Stream&) = delete;
    ~Stream() { if (handle) cleanup(hipStreamDestroy(handle), "stream"); }
    void open() { HIP_CHECK(hipStreamCreateWithFlags(&handle, hipStreamNonBlocking)); }
    operator hipStream_t() const { return handle; }
};

class Module {
    hipModule_t handle = nullptr;
public:
    hipFunction_t function = nullptr;
    Module() = default;
    Module(const Module&) = delete;
    ~Module() { if (handle) cleanup(hipModuleUnload(handle), "module"); }
    void load(const char* file, std::uint32_t k2) {
        HIP_CHECK(hipModuleLoad(&handle, file));
        const auto symbol = "tf_ds_exl3_glinear_k" + std::to_string(k2) + "_w4";
        HIP_CHECK(hipModuleGetFunction(&function, handle, symbol.c_str()));
    }
};

template <typename T>
class DeviceBuffer {
    T* ptr = nullptr;
public:
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { if (ptr) cleanup(hipFree(ptr), "device buffer"); }
    void allocate(std::size_t count) { HIP_CHECK(hipMalloc(&ptr, count * sizeof(T))); }
    T* get() const { return ptr; }
    void upload(std::span<const T> data) {
        allocate(data.size());
        HIP_CHECK(hipMemcpy(ptr, data.data(), data.size_bytes(), hipMemcpyHostToDevice));
    }
};

class Device {
public:
    const int ordinal;
    Stream stream;
    Module module;
    DeviceBuffer<std::uint16_t> xh, svh;
    DeviceBuffer<std::uint32_t> tiles;
    DeviceBuffer<float> y, partials;
    DeviceBuffer<int> counters;

    explicit Device(int id) : ordinal(id) {}
    Device(const Device&) = delete;
    ~Device() { cleanup(hipSetDevice(ordinal), "select device for destroy"); }
    void select() const { HIP_CHECK(hipSetDevice(ordinal)); }
    void init(const Input& input, const char* image) {
        select();
        stream.open();
        module.load(image, input.k2);
        xh.upload(input.xh);
        svh.upload(input.svh);
        tiles.upload(input.tiles);
        y.allocate(max_rows * N);
        partials.allocate(splits * max_rows * N);
        counters.allocate(column_blocks);  // Only one 16-row pass is possible.
        HIP_CHECK(hipMemsetAsync(counters.get(), 0, column_blocks * sizeof(int), stream));
        sync();
    }
    void sync() const { HIP_CHECK(hipStreamSynchronize(stream)); }
    void poison(int rows) const {
        HIP_CHECK(hipMemsetAsync(y.get(), 0xff, rows * N * sizeof(float), stream));
        HIP_CHECK(hipMemsetAsync(partials.get(), 0xff, splits * rows * N * sizeof(float), stream));
        sync();
    }
    void check_counters() const {
        std::array<int, column_blocks> values{};
        HIP_CHECK(hipMemcpy(values.data(), counters.get(), sizeof(values), hipMemcpyDeviceToHost));
        if (std::any_of(values.begin(), values.end(), [](int value) { return value != 0; })) {
            throw std::runtime_error("glinear did not clear its split-K counters");
        }
    }
    tf_ds_exl3_gargs args(std::uint32_t k2, int start, int rows) const {
        tf_ds_exl3_gargs result{};
        result.n = 1;
        result.M = rows;
        auto& a = result.l[0];
        a.xh = reinterpret_cast<std::uintptr_t>(xh.get() + start * K);
        a.T = reinterpret_cast<std::uintptr_t>(tiles.get());
        a.svh = reinterpret_cast<std::uintptr_t>(svh.get());
        a.y = reinterpret_cast<std::uintptr_t>(y.get());
        a.Z = reinterpret_cast<std::uintptr_t>(partials.get());
        a.counters = reinterpret_cast<std::uintptr_t>(counters.get());
        a.ldx = a.K = K;
        a.ldy = a.N = N;
        a.stride_k = 8 * 4 * k2;
        a.stride_nb = (K / 16) * a.stride_k;
        a.y_dtype = 2;  // exl3_linear.DType.f32
        a.SK = splits;
        return result;
    }
    void launch(tf_ds_exl3_gargs arg) const {
        void* params[] = {&arg};
        HIP_CHECK(hipModuleLaunchKernel(module.function, column_blocks * splits, 1, 1, waves * 32, 1, 1,
                                        waves * arg.M * 128 * sizeof(float), stream, params, nullptr));
    }
    std::vector<float> read_output(int rows) const {
        std::vector<float> output(rows * N);
        HIP_CHECK(hipMemcpy(output.data(), y.get(), output.size() * sizeof(float), hipMemcpyDeviceToHost));
        return output;
    }
};

static bool unsupported(hipError_t s) {
    return s == hipErrorPeerAccessUnsupported || s == hipErrorNotSupported;
}

class TransportUnavailable : public HipFailure {
public:
    using HipFailure::HipFailure;
};

static void check_copy(hipError_t status, const char* where) {
    if (unsupported(status)) throw TransportUnavailable(status, where);
    if (status != hipSuccess) throw HipFailure(status, where);
}

class PeerLink {
    struct Direction {
        int from, to;
        bool owned = false;
        ~Direction() {
            if (!owned) return;
            const auto status = hipSetDevice(from);
            cleanup(status, "select device for peer disable");
            if (status == hipSuccess) cleanup(hipDeviceDisablePeerAccess(to), "disable peer access");
        }
        bool capable() const {
            int can_access = 0;
            const auto status = hipDeviceCanAccessPeer(&can_access, from, to);
            if (unsupported(status)) return false;
            if (status != hipSuccess) throw HipFailure(status, "hipDeviceCanAccessPeer");
            return can_access != 0;
        }
        bool enable() {
            HIP_CHECK(hipSetDevice(from));
            const auto status = hipDeviceEnablePeerAccess(to, 0);
            if (unsupported(status)) return false;
            if (status == hipErrorPeerAccessAlreadyEnabled) return true;
            if (status != hipSuccess) throw HipFailure(status, "hipDeviceEnablePeerAccess");
            owned = true;
            return true;
        }
    };
    Direction forward, reverse;
public:
    PeerLink(int local, int remote) : forward{local, remote}, reverse{remote, local} {}
    PeerLink(const PeerLink&) = delete;
    bool enable() { return forward.capable() && reverse.capable() && forward.enable() && reverse.enable(); }
};

class Pinned {
    void* ptr = nullptr;
public:
    Pinned() = default;
    Pinned(const Pinned&) = delete;
    ~Pinned() { if (ptr) cleanup(hipHostFree(ptr), "pinned buffer"); }
    bool allocate() {
        // The same buffer is reused only after each leg has finished; the FP32 result is the larger leg.
        const auto status = hipHostMalloc(&ptr, max_rows * N * sizeof(float), hipHostMallocPortable);
        if (unsupported(status)) return false;
        if (status != hipSuccess) throw HipFailure(status, "hipHostMalloc");
        return true;
    }
    void* get() const { return ptr; }
};

enum class Mode { local, p2p, pinned };
constexpr std::array modes{Mode::local, Mode::p2p, Mode::pinned};
constexpr std::array names{"8060S-local", "HIP-P2P", "pinned-host"};

struct Run {
    Device& local;
    Device& remote;
    Pinned& pinned;
    std::uint32_t k2;

    void transfer(Mode mode, const Device& from, const void* src, const Device& to, void* dst, std::size_t size) const {
        if (mode == Mode::p2p) {
            check_copy(hipMemcpyPeerAsync(dst, to.ordinal, src, from.ordinal, size, from.stream), "hipMemcpyPeerAsync");
            from.sync();
            to.select();
        } else {
            check_copy(hipMemcpyAsync(pinned.get(), src, size, hipMemcpyDeviceToHost, from.stream), "pinned D2H");
            from.sync();
            to.select();
            check_copy(hipMemcpyAsync(dst, pinned.get(), size, hipMemcpyHostToDevice, to.stream), "pinned H2D");
            // The consumer is enqueued on this same stream; only the return leg needs a host wait here.
        }
    }

    void execute(Mode mode, int start, const tf_ds_exl3_gargs& args) const {
        if (mode != Mode::local) {
            transfer(mode, local, local.xh.get() + start * K, remote, remote.xh.get(), args.M * K * sizeof(std::uint16_t));
            remote.launch(args);
            transfer(mode, remote, remote.y.get(), local, local.y.get(), args.M * N * sizeof(float));
            if (mode == Mode::p2p) return;  // The return copy already completed on the source stream.
        } else {
            local.launch(args);
        }
        local.sync();  // y on the 8060S can now be handed to gather.
    }

    std::vector<float> snapshot_offload(Mode mode, int start, int rows) const {
        remote.select();
        remote.poison(rows);
        HIP_CHECK(hipMemsetAsync(remote.xh.get(), 0xff, rows * K * sizeof(std::uint16_t), remote.stream));
        remote.sync();
        local.select();
        local.poison(rows);
        execute(mode, start, remote.args(k2, 0, rows));
        auto output = local.read_output(rows);
        remote.select();
        remote.check_counters();
        return output;
    }
};

using Solo = std::array<std::vector<float>, max_rows>;
using Rows = std::array<std::vector<float>, max_rows - 1>;
struct Snapshots { Solo solo; Rows batch; };

template <typename Snapshot>
static Snapshots snapshots(Snapshot snapshot) {
    Snapshots result;
    for (int row = 0; row < max_rows; ++row) result.solo[row] = snapshot(row, 1);
    for (int m = 2; m <= max_rows; ++m) result.batch[m - 2] = snapshot(0, m);
    return result;
}

static Snapshots device_snapshots(const Device& device, std::uint32_t k2) {
    device.select();
    return snapshots([&](int start, int rows) {
        device.poison(rows);
        device.launch(device.args(k2, start, rows));
        device.sync();
        device.check_counters();
        return device.read_output(rows);
    });
}

static bool report(std::string_view mode, std::string_view test, int m, int row,
                   std::span<const float> ref, std::span<const float> got) {
    const auto e = compare(ref, got);
    std::cout << "check " << mode << ' ' << test << " rows=" << m << " row=" << row << " elements=" << ref.size()
              << " bit_diffs=" << e.bit_diffs << " nonfinite=" << e.nonfinite << " max_abs=" << e.max_abs
              << " max_rel=" << e.max_rel << " rmse=" << e.rmse << " pass=" << e.pass() << '\n';
    return e.pass();
}

static bool verify_batch(std::string_view mode, int m, const Solo& solo, const std::vector<float>& base,
                         const std::vector<float>& candidate) {
    bool pass = true;
    for (int row = 0; row < m; ++row) {
        const auto got = std::span(candidate).subspan(row * N, N);
        pass &= report(mode, "solo-vs-batch", m, row, solo[row], got);
        if (&base != &candidate) {
            pass &= report(mode, "vs-8060S-batch", m, row, std::span(base).subspan(row * N, N), got);
        }
    }
    return pass;
}

static bool verify(std::string_view mode, const Snapshots& base, const Snapshots& candidate) {
    bool pass = true;
    for (int row = 0; row < max_rows; ++row) {
        pass &= report(mode, "vs-8060S-solo", 1, row, base.solo[row], candidate.solo[row]);
    }
    for (int m = 2; m <= max_rows; ++m) {
        pass &= verify_batch(mode, m, candidate.solo, base.batch[m - 2], candidate.batch[m - 2]);
    }
    return pass;
}

static void verify_offload(const Run& run, Mode mode, std::string_view name, const Snapshots& base, bool& pass) {
    // Record each completed readback before a later transfer can mark the path unavailable.
    Solo solo;
    for (int row = 0; row < max_rows; ++row) {
        solo[row] = run.snapshot_offload(mode, row, 1);
        pass &= report(name, "vs-8060S-solo", 1, row, base.solo[row], solo[row]);
    }
    for (int m = 2; m <= max_rows; ++m) {
        const auto batch = run.snapshot_offload(mode, 0, m);
        pass &= verify_batch(name, m, solo, base.batch[m - 2], batch);
    }
}

static void benchmark(const Run& run, const std::array<bool, modes.size()>& available, int warmups, int samples) {
    using Clock = std::chrono::steady_clock;
    for (int m = 1; m <= max_rows; ++m) {
        const auto local_args = run.local.args(run.k2, 0, m);
        const auto remote_args = run.remote.args(run.k2, 0, m);
        std::array<std::vector<double>, modes.size()> results;
        for (auto& series : results) series.reserve(samples);
        run.local.select();
        for (int i = 0; i < warmups + samples; ++i) {
            // Rotate mode order so no path always follows the same predecessor.
            for (std::size_t j = 0; j < modes.size(); ++j) {
                const auto k = (i + j) % modes.size();
                if (!available[k]) continue;
                const auto& args = modes[k] == Mode::local ? local_args : remote_args;
                const auto start = Clock::now();
                run.execute(modes[k], 0, args);
                const auto stop = Clock::now();
                if (i >= warmups) results[k].push_back(std::chrono::duration<double, std::micro>(stop - start).count());
            }
        }
        for (std::size_t i = 0; i < modes.size(); ++i) {
            auto& series = results[i];
            if (series.empty()) continue;
            std::sort(series.begin(), series.end());
            std::cout << "latency " << names[i] << " rows=" << m << " samples=" << samples << " warmups=" << warmups
                      << " p50_us=" << nearest_rank(series, 50) << " p95_us=" << nearest_rank(series, 95) << '\n';
        }
    }
}

static void check_device(int ordinal, std::string_view expected) {
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, ordinal));
    const std::string_view arch(prop.gcnArchName);
    if (arch.substr(0, arch.find(':')) != expected || prop.warpSize != 32) {
        throw std::runtime_error("device ordinal does not match the expected gfx target and wave32");
    }
    std::cout << "device ordinal=" << ordinal << " arch=" << arch << " name=" << prop.name << '\n';
}

static int bounded_int(std::string_view arg, int min, int max) {
    int result;
    const auto [end, error] = std::from_chars(arg.data(), arg.data() + arg.size(), result);
    if (error != std::errc{} || end != arg.data() + arg.size() || result < min || result > max) {
        throw std::runtime_error("invalid harness argument");
    }
    return result;
}

static int run_gpu(char** argv) {
    if (std::getenv("HSA_OVERRIDE_GFX_VERSION")) throw std::runtime_error("unset HSA_OVERRIDE_GFX_VERSION");
    const int local_id = bounded_int(argv[2], 0, 1023), remote_id = bounded_int(argv[3], 0, 1023);
    const int warmups = bounded_int(argv[6], 0, 1000), samples = bounded_int(argv[7], 1, 5000);
    const bool correctness_only = bounded_int(argv[8], 0, 1);
    if (local_id == remote_id) throw std::runtime_error("devices must be distinct");
    const auto input = read_input();
    check_device(local_id, "gfx1151");
    check_device(remote_id, "gfx1201");
    int runtime = 0;
    HIP_CHECK(hipRuntimeGetVersion(&runtime));
    std::cout << std::setprecision(9) << "runtime=" << runtime << " k=" << K << " n=" << N << " k2=" << input.k2
              << " wk=" << waves << " sk=" << splits << " tolerance=finite-fp32-bitwise\n";
    Device local(local_id), remote(remote_id);
    local.init(input, argv[4]);
    remote.init(input, argv[5]);
    const auto base = device_snapshots(local, input.k2);
    const auto remote_base = device_snapshots(remote, input.k2);
    bool pass = verify(names[0], base, base);
    pass &= verify("R9700-device", base, remote_base);
    Pinned pinned;
    std::optional<PeerLink> link(std::in_place, local_id, remote_id);
    const Run run{local, remote, pinned, input.k2};
    std::array<bool, modes.size()> available{true, link->enable(), pinned.allocate()};
    if (!available[1]) link.reset();
    if (!available[1]) std::cout << "unavailable HIP-P2P: bidirectional peer access not supported\n";
    if (!available[2]) std::cout << "unavailable pinned-host: pinned allocation not supported\n";
    for (std::size_t i = 1; i < modes.size(); ++i) {
        if (!available[i]) continue;
        try {
            verify_offload(run, modes[i], names[i], base, pass);
        } catch (const TransportUnavailable& err) {
            // Drain enqueued work before releasing mappings or continuing on a different transport.
            remote.select();
            remote.sync();
            local.select();
            local.sync();
            available[i] = false;
            if (modes[i] == Mode::p2p) link.reset();
            std::cout << "unavailable " << names[i] << ": " << err.what() << '\n';
        }
    }
    if (!pass) {
        std::cerr << "correctness failed; no timing\n";
        return 1;
    }
    std::cout << "correctness passed (both devices and all available paths)\n";
    if (correctness_only) return 0;
    if (!available[1] && !available[2]) {
        std::cerr << "no working return transport; no timing\n";
        return 2;
    }
    benchmark(run, available, warmups, samples);
    return 0;
}

int main(int argc, char** argv) {
    if (argc != 9 || std::string_view(argv[1]) != "--run-gpu") {
        std::cerr << "Use run.py to invoke this executable (explicit --run-gpu opt-in required).\n";
        return 2;
    }
    std::ios::sync_with_stdio(false);
    try {
        return run_gpu(argv);
    } catch (const std::exception& err) {
        std::cerr << err.what() << '\n';
        return 1;
    }
}
