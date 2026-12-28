// Standalone capacity test. Use only on an idle device 0 with nvidia-smi on PATH.
// Bound the search to one nominal card, since WDDM can spill into system RAM.
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

constexpr size_t MiB = 1u << 20;

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(rc));
        std::exit(1);
    }
}

static size_t sample(const char* label, size_t requested = 0) {
    FILE* f = popen("nvidia-smi -i 0 --query-gpu=memory.used,memory.free "
                    "--format=csv,noheader,nounits", "r");
    size_t used, free;
    if (!f || std::fscanf(f, "%zu, %zu", &used, &free) != 2 || pclose(f) != 0)
        std::exit(1);
    std::printf("%s requested=%zu used=%zu free=%zu MiB\n", label, requested, used, free);
    std::fflush(stdout);
    return used;
}

static void* allocate(size_t size) {
    void* p = nullptr;
    auto rc = cudaMalloc(&p, size * MiB);
    if (rc == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        return nullptr;
    }
    check(rc);
    check(cudaMemset(p, 0x55, size * MiB));
    check(cudaDeviceSynchronize());
    return p;
}

int main(int argc, char** argv) {
    bool fallback = argc == 2 && !std::strcmp(argv[1], "--include-fallback");
    if (argc > 1 && !fallback) return 2;
    sample("idle");
    check(cudaSetDevice(0));
    size_t free, total;
    check(cudaMemGetInfo(&free, &total));
    sample("context");
    std::printf("cudaMemGetInfo free=%.2f total=%.2f MiB\n", double(free)/MiB, double(total)/MiB);
    const size_t limit = fallback ? 24 * 1024 : total / MiB;
    // A proxy for local residency, not a guarantee. Allow 2 MiB for rounding.
    size_t low = 0, high = limit + 1;
    while (low + 1 < high) {
        size_t mid = (low + high) / 2;
        const auto base = sample("before single");
        if (void* p = allocate(mid)) {
            if (sample("single", mid) + 2 >= base + mid) low = mid;
            else high = mid;
            check(cudaFree(p));
        } else high = mid;
    }
    std::printf("single tracking FB growth: %zu MiB\n", low);
    if (fallback) {
        if (void* p = allocate(limit)) {
            sample("single bound", limit);
            check(cudaFree(p));
        }
    }

    const auto before = sample("before greedy");
    std::vector<void*> blocks;
    size_t sum = 0;
    for (size_t step = 1024; step; step /= 2) {
        while (sum + step <= limit) {
            void* block = allocate(step);
            if (!block) break;
            if (sample("greedy", sum + step) + 2 < before + sum + step) {
                check(cudaFree(block));
                break;
            }
            blocks.push_back(block);
            sum += step;
        }
    }
    std::printf("greedy tracking FB growth: %zu MiB in %zu blocks\n", sum, blocks.size());
    for (size_t step = 1024; fallback && step; step /= 2) {
        while (sum + step <= limit) {
            void* block = allocate(step);
            if (!block) break;
            blocks.push_back(block);
            sum += step;
        }
    }
    if (fallback) sample("greedy including fallback", sum);
    for (auto block : blocks) check(cudaFree(block));
    check(cudaDeviceReset());
    sample("reset");
}
