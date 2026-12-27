// CPU-only host test: c++ -std=c++20 -O2 -pthread test_pipeline.cpp -o test_pipeline
#include "pipeline.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <iostream>
#include <semaphore>
#include <span>
#include <string_view>

namespace {
using namespace dsv41::tail;

#define CHECK(expr) do { if (!(expr)) { \
    std::cerr << __LINE__ << ": " << #expr << '\n'; std::abort(); \
} } while (false)

Byte byte(Position value) { return static_cast<Byte>(value & 255); }
Position h_first(Position p) { return (p * 3 + 5) % 8192; }
Position h_last(Position p) { return (p * 7 + 1) % 8192; }
Position pre_first(Position p) { return p % 17; }
Position pre_last(Position p) { return p % 23; }
Byte l14_code(Position group) { return byte(group * 3 + 1); }
Byte l14_scale(Position group) { return byte(group * 5 + 7); }

HalfInput input(Rows rows) {
    HalfInput in;
    in.rows = rows;
    const auto n = rows.end - rows.begin;
    in.h.resize(n * h_values);
    in.pre.resize(n * pre_values);
    in.cidx.resize(n * index_topk, -1);
    for (Position i = 0; i < n; ++i) {
        const auto p = rows.begin + i;
        in.h[i * h_values] = static_cast<std::uint16_t>(h_first(p));
        in.h[(i + 1) * h_values - 1] = static_cast<std::uint16_t>(h_last(p));
        in.pre[i * pre_values] = static_cast<float>(pre_first(p));
        in.pre[(i + 1) * pre_values - 1] = static_cast<float>(pre_last(p));
        const auto visible = (p + 1) / 2;
        if (visible) in.cidx[i * index_topk] = static_cast<std::int32_t>(visible - 1);
        if (visible > 2) {
            in.cidx[i * index_topk + 2] = 0;
            in.cidx[(i + 1) * index_topk - 1] = 1;
        }
    }
    for (Position p = rows.begin; p < rows.end; p += 2) {
        in.l14.codes.insert(in.l14.codes.end(), kv_codes, l14_code(p / 2));
        in.l14.scales.insert(in.l14.scales.end(), kv_scales, l14_scale(p / 2));
    }
    return in;
}

BatchInput batch(Position start, Position half) {
    BatchInput in{input({start, start + half}), input({start + half, start + 2 * half})};
    in[0].cuts.push_back(start + half);
    in[1].cuts.push_back(start + half + 1);
    return in;
}

struct Hold {
    Position end;
    std::binary_semaphore entered{0}, release{0};
};

// A stateful callback backend. Tiny arithmetic stands in for kernels, but real
// typed input, persistent history/rings, per-cut snapshots, and cache return
// all travel through the production queue API.
struct CpuWorker final : Worker {
    const HalfInput* in = nullptr;
    Bytes history_codes, history_scales, a, b;
    HalfCache out;
    RingState live{Bytes(ring_bytes), Bytes(ring_bytes)};
    Position next = 0;
    unsigned step = 0;
    Hold* first = nullptr;
    Hold* second = nullptr;
    Position fail_export = 0;
    Position truncate_export = 0;
    std::atomic<Position> returned{0};

    void load_input(const HalfInput& half) override {
        CHECK(!in && half.rows.begin == next);
        in = &half;
        const auto n = half.rows.end - half.rows.begin;
        CHECK(history_codes.size() == next / 2 && history_scales.size() == next / 2);
        for (Position i = 0; i < n / 2; ++i) {
            history_codes.push_back(half.l14.codes[(i + 1) * kv_codes - 1]);
            history_scales.push_back(half.l14.scales[i * kv_scales]);
        }
        a.resize(n);
        b.resize(n);
        out = {};
        out.rows = half.rows;
        for (auto cut : half.cuts) out.cuts.push_back({cut, {}});
        step = 0;
    }

    void run_layer(Layer layer, Rows rows) override {
        CHECK(in && rows == in->rows);
        CHECK((layer == std::array{Layer::l18, Layer::l19, Layer::l20_kv}.at(step++)));
        for (Position i = 0; i < a.size(); ++i) {
            const auto p = rows.begin + i;
            const auto slot = (p % ring_rows) * ring_row_bytes;
            const auto previous = ((p + ring_rows - 1) % ring_rows) * ring_row_bytes;
            if (layer == Layer::l18) {
                Position x = p + in->h[i * h_values] + in->h[(i + 1) * h_values - 1];
                x += static_cast<Position>(in->pre[i * pre_values] + in->pre[(i + 1) * pre_values - 1]);
                for (std::size_t j = 0; j < index_topk; ++j) {
                    const auto group = in->cidx[i * index_topk + j];
                    if (group >= 0) x += (2 * j + 1) * (history_codes.at(group) + history_scales.at(group));
                }
                a[i] = live.l18[slot] = byte(x + live.l18[previous]);
                live.l18[slot + ring_row_bytes - 1] = byte(a[i] + p);
                for (auto& cut : out.cuts) if (cut.at == p + 1) cut.rings.l18 = live.l18;
            } else if (layer == Layer::l19) {
                b[i] = live.l19[slot] = byte(3 * live.l19[previous] + a[i] + p);
                live.l19[slot + ring_row_bytes - 1] = byte(b[i] + p);
                for (auto& cut : out.cuts) if (cut.at == p + 1) cut.rings.l19 = live.l19;
            } else {
                out.l20_kv.codes.insert(out.l20_kv.codes.end(), kv_codes, b[i]);
                out.l20_kv.scales.insert(out.l20_kv.scales.end(), kv_scales, byte(a[i] + b[i]));
                out.l20_index.codes.insert(out.l20_index.codes.end(), index_codes, byte(b[i] + p));
                out.l20_index.scales.insert(out.l20_index.scales.end(), index_scales, byte(a[i] + p));
            }
        }
    }

    HalfCache export_cache(Rows rows) override {
        CHECK(in && rows == in->rows && step == 3);
        out.rings = live;
        for (auto* hold : {first, second}) if (hold && hold->end == rows.end) {
            hold->entered.release();
            hold->release.acquire();
        }
        if (rows.end == fail_export) throw std::runtime_error("cache return failed");
        if (rows.end == truncate_export) out.l20_index.scales.pop_back();
        in = nullptr;
        next = rows.end;
        returned.store(next);
        return std::move(out);
    }
};

// Independent scalar reference in position order, with no slots, half-local
// input buffers, callback sequence, or history staging.
struct Reference {
    Position next = 0;
    Bytes a, b;

    RingState snapshot() const {
        RingState rings{Bytes(ring_bytes), Bytes(ring_bytes)};
        for (auto p = next > ring_rows ? next - ring_rows : 0; p < next; ++p) {
            const auto slot = (p % ring_rows) * ring_row_bytes;
            rings.l18[slot] = a[p];
            rings.l19[slot] = b[p];
            rings.l18[slot + ring_row_bytes - 1] = byte(a[p] + p);
            rings.l19[slot + ring_row_bytes - 1] = byte(b[p] + p);
        }
        return rings;
    }

    HalfCache half(Rows rows, std::span<const Position> cuts) {
        CHECK(next == rows.begin);
        HalfCache result;
        result.rows = rows;
        const auto latent = [](Position g) { return l14_code(g) + l14_scale(g); };
        while (next < rows.end) {
            const auto p = next++;
            const auto visible = next / 2;
            const auto x = byte((p ? a.back() : 0) + p + h_first(p) + h_last(p) + pre_first(p) + pre_last(p)
                                + (visible ? latent(visible - 1) : 0)
                                + (visible > 2 ? 5 * latent(0) + 1023 * latent(1) : 0));
            const auto y = byte((p ? 3 * b.back() : 0) + x + p);
            a.push_back(x);
            b.push_back(y);
            auto append = [](Bytes& dst, std::size_t n, Byte value) { dst.resize(dst.size() + n, value); };
            append(result.l20_kv.codes, kv_codes, y);
            append(result.l20_kv.scales, kv_scales, byte(x + y));
            append(result.l20_index.codes, index_codes, byte(y + p));
            append(result.l20_index.scales, index_scales, byte(x + p));
            if (std::find(cuts.begin(), cuts.end(), next) != cuts.end()) result.cuts.push_back({next, snapshot()});
        }
        result.rings = snapshot();
        return result;
    }

    BatchCache batch_at(Position half_rows) {
        const auto start = next;
        const std::array cuts_a{start + half_rows}, cuts_b{start + half_rows + 1};
        return {half({start, start + half_rows}, cuts_a),
                half({start + half_rows, start + 2 * half_rows}, cuts_b)};
    }
};

Submit submit(Pipeline& pipeline, BatchInput&& in) {
    Submit status;
    do {
        status = pipeline.try_submit(std::move(in));
        if (status == Submit::busy) std::this_thread::yield();
    } while (status == Submit::busy);
    return status;
}

void overlap_and_order() {
    Hold a{8}, b{16};
    CpuWorker worker;
    worker.first = &a;
    worker.second = &b;
    Pipeline pipeline(worker, 4);
    // Copied from reusable rank staging into owned batches; overwrite staging
    // while the first worker batch is held, not while submit might read it.
    auto rank_scratch = batch(0, 4);
    auto owned = rank_scratch;
    CHECK(submit(pipeline, std::move(owned)) == Submit::accepted);
    a.entered.acquire();
    rank_scratch[0].h[0] = 0xffff;
    CHECK(submit(pipeline, batch(8, 4)) == Submit::accepted);
    auto third = batch(16, 4);
    CHECK(submit(pipeline, std::move(third)) == Submit::full);
    CHECK(pipeline.committed_end() == 0 && worker.returned.load() == 4);
    a.release.release();
    b.entered.acquire();  // Second batch runs before the caller consumes the first.
    Reference ref;
    auto install = [&](const BatchCache& out) {
        CHECK(worker.returned.load() >= out[1].rows.end);
        CHECK(pipeline.committed_end() == out[0].rows.begin);
        CHECK(out == ref.batch_at(4));
    };
    CHECK(pipeline.drain_one(install));
    CHECK(pipeline.committed_end() == 8);
    CHECK(submit(pipeline, std::move(third)) == Submit::accepted);
    b.release.release();
    pipeline.drain(install);
    CHECK(pipeline.committed_end() == 24 && ref.next == 24 && !pipeline.drain_one(install));
}

void full_shape() {
    CpuWorker worker;
    Pipeline pipeline(worker);
    CHECK(submit(pipeline, batch(0, 2048)) == Submit::accepted);
    Reference ref;
    pipeline.drain([&](const BatchCache& out) { CHECK(out == ref.batch_at(2048)); });
    CHECK(pipeline.committed_end() == 4096 && ref.next == 4096);
}

void recover_after_return_failure() {
    Hold fail{16};
    CpuWorker worker;
    worker.first = &fail;
    worker.fail_export = 16;  // B fails after both halves mutated the helper rings.
    Pipeline pipeline(worker, 4);
    Reference rank, golden;
    std::vector<BatchCache> published;
    auto install = [&](const BatchCache& out) {
        CHECK(out == rank.batch_at(4));
        published.push_back(out);
    };
    CHECK(submit(pipeline, batch(0, 4)) == Submit::accepted);
    CHECK(submit(pipeline, batch(8, 4)) == Submit::accepted);
    fail.entered.acquire();
    CHECK(pipeline.drain_one(install));
    CHECK(submit(pipeline, batch(16, 4)) == Submit::accepted);
    fail.release.release();
    try {
        pipeline.drain(install);
        CHECK(false);
    } catch (const std::runtime_error& error) {
        CHECK(std::string_view(error.what()) == "cache return failed");
    }
    CHECK(published.size() == 1 && pipeline.committed_end() == 8);
    CHECK(worker.returned.load() == 12);  // A's provisional result wasn't published.
    CHECK(submit(pipeline, batch(24, 4)) == Submit::failed);
    pipeline.recover([&](Rows replay) {
        CHECK((replay == Rows{8, 24}));
        CHECK(rank.next == replay.begin);
        while (rank.next < replay.end) published.push_back(rank.batch_at(4));
    });
    CHECK(published.size() == 3);
    for (const auto& out : published) CHECK(out == golden.batch_at(4));
    CHECK(pipeline.committed_end() == 24);
    CHECK(submit(pipeline, batch(24, 4)) == Submit::failed); // helper stays retired
}

void reject_bad_handoff_and_fail_merge() {
    CpuWorker worker;
    Pipeline pipeline(worker, 4);
    auto bad = batch(8, 4);
    CHECK(submit(pipeline, std::move(bad)) == Submit::invalid); // gap from cold start
    bad = batch(0, 4);
    bad[0].pre.pop_back();
    CHECK(submit(pipeline, std::move(bad)) == Submit::invalid);
    CHECK(submit(pipeline, batch(0, 4)) == Submit::accepted);
    CHECK(submit(pipeline, batch(8, 4)) == Submit::accepted);
    try {
        pipeline.drain([](const BatchCache&) { throw std::runtime_error("rank merge failed"); });
        CHECK(false);
    } catch (const std::runtime_error& error) {
        CHECK(std::string_view(error.what()) == "rank merge failed");
    }
    CHECK(pipeline.committed_end() == 0);
    Reference fallback;
    pipeline.recover([&](Rows replay) {
        CHECK((replay == Rows{0, 16}));
        while (fallback.next < replay.end) fallback.batch_at(4);
    });
    CHECK(pipeline.committed_end() == fallback.next && fallback.next == 16);
}

void reject_future_l14_selection() {
    CpuWorker worker;
    Pipeline pipeline(worker, 4);
    auto bad = batch(0, 4);
    bad[0].cidx[0] = 0; // row 0 cannot see the first pair, even though A carries it.
    CHECK(submit(pipeline, std::move(bad)) == Submit::accepted);
    try {
        pipeline.drain([](const BatchCache&) { CHECK(false); });
        CHECK(false);
    } catch (const std::invalid_argument& error) {
        CHECK(std::string_view(error.what()) == "tail cidx outside row visibility");
    }
    CHECK(worker.returned.load() == 0 && pipeline.committed_end() == 0);
}

void reject_partial_cache_return() {
    CpuWorker worker;
    worker.truncate_export = 8;
    Pipeline pipeline(worker, 4);
    CHECK(submit(pipeline, batch(0, 4)) == Submit::accepted);
    try {
        pipeline.drain([](const BatchCache&) { CHECK(false); });
        CHECK(false);
    } catch (const std::runtime_error& error) {
        CHECK(std::string_view(error.what()) == "invalid tail cache return");
    }
    CHECK(worker.returned.load() == 8 && pipeline.committed_end() == 0);
}
} // namespace

int main() {
    overlap_and_order();
    full_shape();
    recover_after_return_failure();
    reject_bad_handoff_and_fail_merge();
    reject_future_l14_selection();
    reject_partial_cache_return();
    std::cout << "tail pipeline: CPU reference (4096 rows), order, cache return and recovery PASS\n";
}
