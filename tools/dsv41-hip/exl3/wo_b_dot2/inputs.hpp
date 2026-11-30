#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

inline constexpr int K = 4096, N = 5120, max_rows = 6;
inline constexpr int waves = 4, splits = 8, column_blocks = N / 128;
static_assert(K / 16 / (waves * splits) == 8);  // exl3_linear.zig plan for the rank-0 shape.

struct Input {
    std::uint32_t k2;
    std::vector<std::uint32_t> tiles;
    std::array<std::uint16_t, N> svh;
    std::array<std::uint16_t, max_rows * K> xh;
};

inline void read_exact(void* data, std::size_t bytes) {
    if (!std::cin.read(static_cast<char*>(data), static_cast<std::streamsize>(bytes))) {
        throw std::runtime_error("incomplete harness input");
    }
}

inline Input read_input() {
    static_assert(std::endian::native == std::endian::little);
    std::array<char, 8> magic{};
    read_exact(magic.data(), magic.size());
    if (magic != std::array<char, 8>{'W', 'O', 'B', 'D', 'O', 'T', '0', '1'}) {
        throw std::runtime_error("invalid harness input header");
    }
    Input input{};
    read_exact(&input.k2, sizeof(input.k2));
    switch (input.k2) {
        case 4: case 6: case 8: case 10: case 12: case 16: break;
        default: throw std::runtime_error("unsupported EXL3 K2");
    }
    input.tiles.resize((K / 16) * (N / 16) * 4 * input.k2);
    read_exact(input.tiles.data(), input.tiles.size() * sizeof(std::uint32_t));
    read_exact(input.svh.data(), sizeof(input.svh));
    read_exact(input.xh.data(), sizeof(input.xh));
    if (std::cin.peek() != std::char_traits<char>::eof()) throw std::runtime_error("extra harness input bytes");
    return input;
}
