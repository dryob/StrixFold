/* AMD's user-mode MONITORX/MWAITX, for host_wait.zig.
 *
 * Zig 0.17's inline-asm parser names no mnemonic for either instruction (both are rejected as "invalid mnemonic"), so
 * their encodings come from this file, through the C compiler's own assembler: monitorx = 0F 01 FA with RAX = the
 * address to watch, ECX = 0 extensions, EDX = 0 hints; mwaitx = 0F 01 FB with EAX = 0 hints, EBX = the timer budget in
 * TSC/P0 cycles, ECX = 2 (bit 1 makes the timer a break event). They are AMD extensions, usable at CPL3 when
 * CPUID 0x80000001 ECX bit 29 is set (host_wait.zig checks it once); the byte template also assembles where the
 * assembler does not know the mnemonics. On a non-x86 build both are no-ops: host_wait.zig's CPUID check returns false
 * there and never calls them.
 *
 * Host scheduling only: no arithmetic, no order, no data. */
#include <stdint.h>

#if defined(__x86_64__) || defined(__i386__)

void tf_host_wait_monitorx(const void* addr) {
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xfa" : : "a"(addr), "c"(0u), "d"(0u) : "memory");
}

void tf_host_wait_mwaitx(uint32_t cycles) {
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xfb" : : "a"(0u), "b"(cycles), "c"(2u) : "memory");
}

#else

void tf_host_wait_monitorx(const void* addr) { (void)addr; }

void tf_host_wait_mwaitx(uint32_t cycles) { (void)cycles; }

#endif
