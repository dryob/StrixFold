//! Linux blocking I/O with thread-targeted timer interrupts; no device polling or nonblocking mode.
const std = @import("std");
const wire = @import("tbstream_wire.zig");
const c = std.c;

// Linux libc's 64-byte sigevent ABI; only SIGEV_THREAD_ID's target TID is used.
const Sigevent = extern struct {
    value: usize = 0,
    signo: c_int,
    notify: c_int = 4,
    data: extern union { tid: c_int, pad: [48]u8 },
};
const Timer = ?*anyopaque;
extern "c" fn timer_create(c.clockid_t, *const Sigevent, *Timer) c_int;
extern "c" fn timer_delete(Timer) c_int;
extern "c" fn timer_settime(Timer, c_int, *const std.os.linux.itimerspec, ?*std.os.linux.itimerspec) c_int;

const interrupt_signal: c.SIG = .USR2;
const tick_ns = 10 * std.time.ns_per_ms;
var signal_lock: c.pthread_mutex_t = .{};
var installed = false;

fn onInterrupt(_: c.SIG) callconv(.c) void {}

pub fn prepare() wire.Error!void {
    _ = c.pthread_mutex_lock(&signal_lock);
    defer _ = c.pthread_mutex_unlock(&signal_lock);
    if (installed) return;
    var old: c.Sigaction = undefined;
    if (c.sigaction(interrupt_signal, null, &old) != 0) return error.CollectiveFailed;
    if (old.handler.handler != c.SIG.DFL) return error.CollectiveFailed;
    var action = std.mem.zeroes(c.Sigaction);
    action.handler.handler = onInterrupt;
    if (c.sigaction(interrupt_signal, &action, null) != 0) return error.CollectiveFailed;
    installed = true;
}

const Wake = struct {
    timer: Timer,
    old_mask: c.sigset_t,

    fn start(f: *wire.Failure, until: u64) wire.Error!Wake {
        try prepare();
        try f.check(until);
        var set: c.sigset_t = undefined;
        _ = c.sigemptyset(&set);
        _ = c.sigaddset(&set, interrupt_signal);
        var wake: Wake = undefined;
        if (c.pthread_sigmask(c.SIG.UNBLOCK, &set, &wake.old_mask) != 0) return error.CollectiveFailed;
        errdefer _ = c.pthread_sigmask(c.SIG.SETMASK, &wake.old_mask, &set);
        const event: Sigevent = .{ .signo = @intCast(@backingInt(interrupt_signal)), .data = .{ .tid = @intCast(std.os.linux.gettid()) } };
        if (timer_create(.MONOTONIC, &event, &wake.timer) != 0) return error.CollectiveFailed;
        errdefer _ = timer_delete(wake.timer);
        const ns = @min(tick_ns, until -| wire.monotonicNs());
        if (ns == 0) return f.poison(error.Timeout);
        var spec = std.mem.zeroes(std.os.linux.itimerspec);
        spec.it_value.nsec = @intCast(ns);
        spec.it_interval.nsec = tick_ns;
        if (timer_settime(wake.timer, 0, &spec, null) != 0) return error.CollectiveFailed;
        return wake;
    }

    fn stop(wake: Wake) void {
        _ = timer_delete(wake.timer);
        var unused: c.sigset_t = undefined;
        _ = c.pthread_sigmask(c.SIG.SETMASK, &wake.old_mask, &unused);
    }
};

fn ioError(e: c.E) wire.IoError {
    return switch (e) {
        .INTR => error.Interrupted,
        .PIPE, .CONNRESET, .NODEV, .NXIO, .NODATA => error.PeerLost,
        .TIMEDOUT => error.Timeout,
        else => error.CollectiveFailed,
    };
}

extern "c" fn sigpending(*c.sigset_t) c_int;
extern "c" fn sigtimedwait(*const c.sigset_t, ?*anyopaque, *const c.timespec) c_int;

const PipeMask = struct {
    set: c.sigset_t,
    old: c.sigset_t,
    pending: bool,

    fn start() wire.Error!PipeMask {
        var mask: PipeMask = undefined;
        _ = c.sigemptyset(&mask.set);
        _ = c.sigaddset(&mask.set, .PIPE);
        if (c.pthread_sigmask(c.SIG.BLOCK, &mask.set, &mask.old) != 0) return error.CollectiveFailed;
        var pending: c.sigset_t = undefined;
        if (sigpending(&pending) != 0) {
            var unused: c.sigset_t = undefined;
            _ = c.pthread_sigmask(c.SIG.SETMASK, &mask.old, &unused);
            return error.CollectiveFailed;
        }
        mask.pending = c.sigismember(&pending, .PIPE) == 1;
        return mask;
    }

    fn stop(mask: *const PipeMask) void {
        if (!mask.pending) {
            const zero: c.timespec = .{ .sec = 0, .nsec = 0 };
            _ = sigtimedwait(&mask.set, null, &zero);
        }
        var unused: c.sigset_t = undefined;
        _ = c.pthread_sigmask(c.SIG.SETMASK, &mask.old, &unused);
    }
};

pub const Posix = struct {
    fd: c.fd_t,
    closed: bool = false,

    pub fn open(path: [:0]const u8, failure: *wire.Failure, until: u64) wire.Error!Posix {
        while (true) {
            try failure.check(until);
            const wake = Wake.start(failure, until) catch |e| return failure.poison(e);
            const fd = c.open(path, .{ .ACCMODE = .RDWR, .CLOEXEC = true });
            const e = std.posix.errno(fd);
            wake.stop();
            if (fd >= 0) {
                failure.check(until) catch |err| {
                    var late: Posix = .{ .fd = fd };
                    close(&late, wire.monotonicNs() + std.time.ns_per_s) catch {};
                    return err;
                };
                return .{ .fd = fd };
            }
            switch (ioError(e)) {
                error.Interrupted => continue,
                else => |err| return failure.poison(err),
            }
        }
    }

    pub fn device(p: *Posix) wire.Device {
        return .{ .ptr = p, .vtable = &vtable };
    }

    const vtable: wire.Device.VTable = .{ .read = read, .write = write, .close = close };

    fn read(ptr: *anyopaque, bytes: []u8, f: *wire.Failure, until: u64) wire.IoError!usize {
        const p: *Posix = @ptrCast(@alignCast(ptr));
        const wake = try Wake.start(f, until);
        defer wake.stop();
        const n = c.read(p.fd, bytes.ptr, bytes.len);
        const e = std.posix.errno(n);
        try f.check(until);
        if (n < 0) return ioError(e);
        return @intCast(n);
    }

    fn write(ptr: *anyopaque, bytes: []const u8, f: *wire.Failure, until: u64) wire.IoError!usize {
        const p: *Posix = @ptrCast(@alignCast(ptr));
        const wake = try Wake.start(f, until);
        defer wake.stop();
        const mask = try PipeMask.start();
        defer mask.stop();
        const n = c.write(p.fd, bytes.ptr, bytes.len);
        const e = std.posix.errno(n);
        try f.check(until);
        if (n < 0) return ioError(e);
        return @intCast(n);
    }

    pub fn close(ptr: *anyopaque, until: u64) wire.Error!void {
        const p: *Posix = @ptrCast(@alignCast(ptr));
        if (p.closed) return;
        var failure: wire.Failure = .{};
        const wake = try Wake.start(&failure, until);
        defer wake.stop();
        const rc = c.close(p.fd);
        const e = std.posix.errno(rc);
        p.closed = true;
        try failure.check(until);
        if (rc != 0 and e != .INTR) return error.CollectiveFailed;
    }
};
