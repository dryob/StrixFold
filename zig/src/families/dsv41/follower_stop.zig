//! Process-lifetime shutdown for the follower executable; no model or socket is visible to the handlers.
const std = @import("std");
const posix = std.posix;
const grace_s = 5;

var requested: std.atomic.Value(bool) = .init(false);

pub fn stopping() bool {
    return requested.load(.acquire);
}

fn request(_: posix.SIG) callconv(.c) void {
    // alarm and _exit are async-signal-safe. Do not re-arm on a repeated signal.
    if (!requested.swap(true, .acq_rel)) _ = std.c.alarm(grace_s);
}

fn expired(_: posix.SIG) callconv(.c) void {
    std.c._exit(1);
}

pub fn install() void {
    const deadline: posix.Sigaction = .{ .handler = .{ .handler = expired }, .mask = posix.sigemptyset(), .flags = 0 };
    posix.sigaction(.ALRM, &deadline, null);
    const stop: posix.Sigaction = .{ .handler = .{ .handler = request }, .mask = posix.sigemptyset(), .flags = 0 };
    posix.sigaction(.TERM, &stop, null);
    posix.sigaction(.INT, &stop, null);
}
