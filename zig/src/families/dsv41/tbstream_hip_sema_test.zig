//! Compile-only roots for tools/zig/check_tbstream_hip_sema.sh.
test {
    _ = &@import("tcp_coll.zig").open;
    _ = &@import("tbstream_proxy.zig").open;
}
