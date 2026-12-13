// CPU-only: emulate the ISA's operand reads and accumulator registers, then
// scatter via the production mapping and compare with a scalar tile product.
#include "wmma_layout.h"
#include <array>
#include <cstdio>

using Frag = std::array<int, 8>;
using Row = std::array<int, 16>;
using Tile = std::array<Row, 16>;

static bool check_tile(bool rdna4, bool own_first) {
    // RDNA4 wave32 FP16/BF16 layout from AMD's Matrix Instruction Calculator.
    constexpr int k_of[2][8] = {{0, 1, 2, 3, 8, 9, 10, 11}, {4, 5, 6, 7, 12, 13, 14, 15}};
    Tile a{}, bt{}, av{}, bv{}, result{}, writes{};
    for (int i = 0; i < 16; ++i)
        for (int k = 0; k < 16; ++k) {
            a[i][k] = 3 * i - k * k;
            bt[i][k] = 7 * k - i * i;
        }
    if (rdna4) {
        for (int lane = 0; lane < 32; ++lane) {
            const int idx = lane % 16, group = lane / 16;
            Row af = a[idx], bf = bt[idx];
            if (own_first && group) {
                // EXL3's own-first producer swaps the two 8-element halves for group 1.
                for (int k = 0; k < 16; ++k) {
                    af[k] = a[idx][(k + 8) % 16];
                    bf[k] = bt[idx][(k + 8) % 16];
                }
            }
            const auto as = tf_ds_wmma::rdna4_slice<Frag>(af, lane, own_first);
            const auto bs = tf_ds_wmma::rdna4_slice<Frag>(bf, lane, own_first);
            for (int e = 0; e < 8; ++e) {
                av[idx][k_of[group][e]] = as[e];
                bv[idx][k_of[group][e]] = bs[e];
            }
        }
        if (av != a || bv != bt) return false;
    } else {
        av = a;
        bv = bt;
    }
    for (int lane = 0; lane < 32; ++lane) {
        const int col = lane % 16, group = lane / 16;
        for (int reg = 0; reg < 8; ++reg) {
            const int src = rdna4 ? 8 * group + reg : 2 * reg + group;
            const int dst = rdna4 ? tf_ds_wmma::out_row<true>(lane, reg) : tf_ds_wmma::out_row<false>(lane, reg);
            for (int k = 0; k < 16; ++k) result[dst][col] += av[src][k] * bv[col][k];
            ++writes[dst][col];
        }
    }
    for (int row = 0; row < 16; ++row)
        for (int col = 0; col < 16; ++col) {
            int want = 0;
            for (int k = 0; k < 16; ++k) want += a[row][k] * bt[col][k];
            if (writes[row][col] != 1 || result[row][col] != want) return false;
        }
    return true;
}

int main() {
    const bool gfx1151 = check_tile(false, false);
    const bool gfx1201 = check_tile(true, false);
    const bool own_first = check_tile(true, true);
    std::printf("gfx1151 scatter: %s; gfx1201 tile: %s; gfx1201 EXL3 own-first tile: %s\n",
                gfx1151 ? "pass" : "FAIL", gfx1201 ? "pass" : "FAIL", own_first ? "pass" : "FAIL");
    return !(gfx1151 && gfx1201 && own_first);
}
