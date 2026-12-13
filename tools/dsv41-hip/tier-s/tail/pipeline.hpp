#pragma once

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

// Tier-S host orchestration for the cold, text-only encoder prefix. In
// Model.fillSplit, leave ZIP's gather begin/end for L0–17 intact. After the
// L17 MoE gather and BF16 post, copy the posted h and four pre values, not
// the pending gather or L18 mixes.
// Wait for both halves' copies and L14 data before submitting; no span may
// alias ZIP scratch, a rank mapping, or a mutable staging buffer. Keep running
// L0–17 for the next batch while the helper works; do not drain after every
// submit. Decode/final replay, a partial batch, resume and VL use original TP2.
//
// The rank coordinator owns submit/drain/recover. On busy, retry; on full,
// drain the oldest batch before retrying. Install merges both ranks' cache
// results into their correct extent/slots and combines their local cut state
// with the returned rings. It must wait for both installs (including stream
// fences/peer ACK) and preserve the previous committed checkpoint on error.
// In Lanes.fillChunks, issue keepBoundary for that batch's cuts and end only
// after drain_one returns successfully. Do not key it to producer progress.
// Drain all accepted work before pause, cut-in/slot switch, or final replay.
// Keep the original tokens and both ranks' last committed state for fallback;
// speculative rank L0–17 state is not a recovery checkpoint. The adapter owns
// rank transport and failures/timeouts on external operations; no wire or HIP
// implementation is assumed here.
namespace dsv41::tail {

using Byte = std::uint8_t;
using Bytes = std::vector<Byte>;
using Position = std::uint64_t;

// DSV4.1-Flash config (config.zig, prompt.zig); a P12 batch is 2 x 2048 rows.
inline constexpr std::size_t half_batch_rows = 2048;
inline constexpr std::size_t h_values = 4 * 5120; // BF16 bits per token
inline constexpr std::size_t pre_values = 4;      // FP32 values per token
inline constexpr std::size_t index_topk = 512;
inline constexpr std::size_t l14_ratio = 2;
inline constexpr std::size_t kv_codes = 512 / 2;
inline constexpr std::size_t kv_scales = 512 / 16;
inline constexpr std::size_t index_codes = 128 / 2;
inline constexpr std::size_t index_scales = 128 / 32;
inline constexpr std::size_t ring_rows = 128 + 16;
inline constexpr std::size_t ring_row_bytes = 512 * 2;
inline constexpr std::size_t ring_bytes = ring_rows * ring_row_bytes;
inline constexpr std::size_t max_cuts = 2;

struct Rows {
    Position begin = 0, end = 0; // absolute positions, [begin, end)
    bool operator==(const Rows&) const = default;
};

struct PackedRows {
    Bytes codes, scales;
    bool operator==(const PackedRows&) const = default;
};

struct HalfInput {
    Rows rows;
    std::vector<std::uint16_t> h;
    std::vector<float> pre;
    // Absolute L14 group IDs, [tokens, 512], preserving order and -1 pads.
    // Check i64 source values before narrowing to i32. If the selection is
    // narrower, append -1, never reorder or renumber.
    std::vector<std::int32_t> cidx;
    PackedRows l14; // L14 latent increment [begin/2, end/2), not index keys
    // Absolute exclusive interior batch cuts in (rows.begin, rows.end],
    // sorted. A cut exactly on the A/B boundary belongs to A.
    std::vector<Position> cuts;
};
using BatchInput = std::array<HalfInput, 2>; // A, B

struct RingState {
    Bytes l18, l19; // full BF16 window rings, in native ring-slot order
    bool operator==(const RingState&) const = default;
};

struct CutState {
    Position at; // L20 (ratio 1) uses its delta up to at, no L20 raw rows
    RingState rings;
    bool operator==(const CutState&) const = default;
};

struct HalfCache {
    Rows rows;
    PackedRows l20_kv, l20_index; // only new rows, indexed by absolute rows
    RingState rings;              // at rows.end
    std::vector<CutState> cuts;    // own copies, before later rows overwrite
    bool operator==(const HalfCache&) const = default;
};
using BatchCache = std::array<HalfCache, 2>;

enum class Layer { l18, l19, l20_kv };

// All calls are on the same worker thread: load A, run 18, 19, 20-KV,
// export A, then B, then the next batch. The backend starts with empty L14
// history and cold L18/19 rings and keeps them across calls. Load appends L14
// before running, but each row may see only floor((pos + 1) / 2) groups.
// B needs A's history/rings; A has no dependency on B in this encoder tail.
// Run preserves both logical TP shards, the rank edits/reduction/rounding,
// and captures cuts before overwriting ring rows. L20 runs attnMixes and
// kvSourceUpdate, not attention/MoE. Export waits for cache return, owns every
// byte, and ends all uses of the input. On throw, the backend must cease all
// input/DMA access before unwinding. Worker callbacks cannot reenter the
// pipeline; install/replay may read committed_end but may not drive it.
struct Worker {
    virtual ~Worker() = default;
    virtual void load_input(const HalfInput&) = 0;
    virtual void run_layer(Layer, Rows) = 0;
    virtual HalfCache export_cache(Rows) = 0;
};

enum class Submit { accepted, busy, full, invalid, failed };

class Pipeline {
public:
    // Worker outlives the pipeline. Reduced even half sizes are for host tests;
    // the live adapter admits only the production full encoder-only shape.
    explicit Pipeline(Worker& worker, std::size_t half_rows = half_batch_rows)
        : worker_(worker), half_rows_(half_rows) {
        if (!half_rows || half_rows > half_batch_rows || half_rows % l14_ratio)
            throw std::invalid_argument("invalid tail half size");
        thread_ = std::thread([this] { work(); });
    }

    ~Pipeline() { stop(); } // joins in-flight work; never publishes on teardown

    // Nonblocking, including on lock contention. Only accepted moves from in;
    // the caller must relinquish all mutable aliases on acceptance. Bulk cidx
    // validation and all load/run/export work stay off the submit path.
    Submit try_submit(BatchInput&& in) {
        std::unique_lock lock(mutex_, std::try_to_lock);
        if (!lock) return Submit::busy;
        if (failure_) return Submit::failed;
        auto& slot = slots_[submit_slot_];
        if (slot.phase != Phase::empty) return Submit::full;
        if (!valid_batch(in)) return Submit::invalid;
        submitted_ = in.back().rows.end;
        slot.input = std::move(in);
        slot.phase = Phase::queued;
        submit_slot_ = next(submit_slot_);
        changed_.notify_all();
        return Submit::accepted;
    }

    Position committed_end() const {
        std::lock_guard lock(mutex_);
        return committed_;
    }

    // Blocks only at the consumer boundary. install(const BatchCache&) sees a
    // complete batch after both exports, on the calling thread. It must not
    // retain references or publish; a throw leaves committed_end unchanged.
    // A completed older batch can still drain before a later worker failure.
    template<class Install>
    bool drain_one(Install&& install) {
        std::unique_lock lock(mutex_);
        if (committed_ == submitted_) return false;
        auto& slot = slots_[drain_slot_];
        changed_.wait(lock, [&] { return slot.phase == Phase::ready || failure_; });
        if (slot.phase != Phase::ready || install_failed_) std::rethrow_exception(failure_);
        const auto end = slot.output.back().rows.end;
        lock.unlock();
        try {
            std::forward<Install>(install)(std::as_const(slot.output));
        } catch (...) {
            lock.lock();
            failure_ = std::current_exception();
            install_failed_ = true;
            changed_.notify_all();
            throw;
        }
        lock.lock();
        committed_ = end;
        // Ready slots stay private until installed; release large buffers
        // outside the metadata lock so submit never waits on their teardown.
        Slot retired = std::move(slot);
        slot = {};
        drain_slot_ = next(drain_slot_);
        lock.unlock();
        return true;
    }

    template<class Install>
    void drain(Install&& install) {
        while (drain_one(install)) {}
    }

    // Terminal handoff on error, not a helper retry. Join the worker and discard
    // every uncommitted slot. replay(Rows) restores both ranks to begin and
    // reinstalls [begin, end) using original TP2; include any not-yet-submitted
    // producer work separately. The boundary advances only on callback success.
    template<class Replay>
    void recover(Replay&& replay) {
        {
            std::lock_guard lock(mutex_);
            if (!failure_ || recovered_) throw std::logic_error("no tail failure to recover");
        }
        stop();
        slots_ = {};
        const Rows missing{committed_end(), submitted_};
        std::forward<Replay>(replay)(missing);
        std::lock_guard lock(mutex_);
        committed_ = missing.end;
        recovered_ = true;
    }

private:
    enum class Phase { empty, queued, running, ready };
    struct Slot {
        Phase phase = Phase::empty;
        BatchInput input;
        BatchCache output;
    };
    static constexpr std::size_t slot_count = 2;
    static std::size_t next(std::size_t i) { return (i + 1) % slot_count; }

    static bool sized(const PackedRows& data, std::size_t n, std::size_t codes, std::size_t scales) {
        return data.codes.size() == n * codes && data.scales.size() == n * scales;
    }

    bool valid_batch(const BatchInput& in) const {
        const auto end = in.back().rows.end;
        // All visible absolute group IDs must fit in signed cidx.
        if (end / l14_ratio > Position{std::numeric_limits<std::int32_t>::max()} + 1) return false;
        auto pos = submitted_;
        std::size_t cuts = 0;
        for (const auto& half : in) {
            if (half.rows.begin != pos || half.rows.end < pos || half.rows.end - pos != half_rows_ ||
                half.h.size() != half_rows_ * h_values || half.pre.size() != half_rows_ * pre_values ||
                half.cidx.size() != half_rows_ * index_topk ||
                !sized(half.l14, half_rows_ / l14_ratio, kv_codes, kv_scales) ||
                half.cuts.size() > max_cuts - cuts) return false;
            auto previous = pos;
            for (auto cut : half.cuts) {
                if (cut <= previous || cut >= end || cut > half.rows.end) return false;
                previous = cut;
            }
            cuts += half.cuts.size();
            pos = half.rows.end;
        }
        return true;
    }

    static void validate_selection(const HalfInput& in) {
        for (std::size_t i = 0; i < in.cidx.size(); ++i) {
            const auto group = in.cidx[i];
            const auto visible = (in.rows.begin + i / index_topk + 1) / l14_ratio;
            if (group < -1 || (group >= 0 && static_cast<Position>(group) >= visible))
                throw std::invalid_argument("tail cidx outside row visibility");
        }
    }

    bool valid_cache(const HalfInput& in, const HalfCache& out) const {
        const auto has_rings = [](const RingState& r) {
            return r.l18.size() == ring_bytes && r.l19.size() == ring_bytes;
        };
        if (out.rows != in.rows || !sized(out.l20_kv, half_rows_, kv_codes, kv_scales) ||
            !sized(out.l20_index, half_rows_, index_codes, index_scales) ||
            !has_rings(out.rings) || out.cuts.size() != in.cuts.size()) return false;
        for (std::size_t i = 0; i < in.cuts.size(); ++i)
            if (out.cuts[i].at != in.cuts[i] || !has_rings(out.cuts[i].rings)) return false;
        return true;
    }

    void work() {
        std::unique_lock lock(mutex_);
        for (std::size_t i = 0;; i = next(i)) {
            auto& slot = slots_[i];
            changed_.wait(lock, [&] { return stopping_ || failure_ || slot.phase == Phase::queued; });
            if (stopping_ || failure_) return;
            slot.phase = Phase::running;
            lock.unlock();
            try {
                BatchCache output;
                for (const auto& half : slot.input) validate_selection(half);
                for (std::size_t h = 0; h < output.size(); ++h) {
                    const auto& in = slot.input[h];
                    worker_.load_input(in);
                    worker_.run_layer(Layer::l18, in.rows);
                    worker_.run_layer(Layer::l19, in.rows);
                    worker_.run_layer(Layer::l20_kv, in.rows);
                    output[h] = worker_.export_cache(in.rows);
                    if (!valid_cache(in, output[h])) throw std::runtime_error("invalid tail cache return");
                }
                lock.lock();
                if (stopping_ || failure_) return;
                slot.output = std::move(output);
                slot.phase = Phase::ready;
                changed_.notify_all();
            } catch (...) {
                lock.lock();
                if (!failure_) failure_ = std::current_exception();
                changed_.notify_all();
                return;
            }
        }
    }

    void stop() {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
            changed_.notify_all();
        }
        if (thread_.joinable()) thread_.join();
    }

    Worker& worker_;
    const std::size_t half_rows_;
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::array<Slot, slot_count> slots_;
    std::size_t submit_slot_ = 0, drain_slot_ = 0;
    Position committed_ = 0, submitted_ = 0;
    std::exception_ptr failure_;
    bool install_failed_ = false, stopping_ = false, recovered_ = false;
    std::thread thread_;
};
} // namespace dsv41::tail
