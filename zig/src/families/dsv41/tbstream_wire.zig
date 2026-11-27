//! Ordered, framed USB4STREAM bytes over an injectable blocking device interface.
const std = @import("std");

pub const Error = error{ PeerLost, Timeout, Mismatch, Aborted, CollectiveFailed };
pub const IoError = Error || error{Interrupted};
pub const max_rails = 4;
/// 2: the header travels with each rail's first chunk (no separate header round trip).
pub const version = 2;
pub const header_bytes = 64;

pub fn monotonicNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

pub const Failure = struct {
    code: std.atomic.Value(u8) = .init(0),

    pub fn status(f: *const Failure) Error!void {
        return switch (f.code.load(.acquire)) {
            0 => {},
            1 => error.PeerLost,
            2 => error.Timeout,
            3 => error.Mismatch,
            4 => error.Aborted,
            else => error.CollectiveFailed,
        };
    }

    pub fn poison(f: *Failure, e: Error) Error {
        const code: u8 = switch (e) {
            error.PeerLost => 1,
            error.Timeout => 2,
            error.Mismatch => 3,
            error.Aborted => 4,
            error.CollectiveFailed => 5,
        };
        _ = f.code.cmpxchgStrong(0, code, .acq_rel, .acquire);
        f.status() catch |first| return first;
        unreachable;
    }

    pub fn check(f: *Failure, until: u64) Error!void {
        try f.status();
        if (monotonicNs() >= until) return f.poison(error.Timeout);
    }
};

pub const Device = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        read: *const fn (*anyopaque, []u8, *Failure, u64) IoError!usize,
        write: *const fn (*anyopaque, []const u8, *Failure, u64) IoError!usize,
        close: *const fn (*anyopaque, u64) Error!void,
        /// Optional gather write of `head` then `body` in one call (writev); returns total bytes taken from both.
        write2: ?*const fn (*anyopaque, []const u8, []const u8, *Failure, u64) IoError!usize = null,
    };

    /// Writes `head` then `body` exactly, in one device call when the device supports gather writes.
    pub fn writeAll2(d: Device, head: []const u8, body: []const u8, f: *Failure, until: u64) Error!void {
        const both = d.vtable.write2 orelse {
            try d.writeAll(head, f, until);
            return d.writeAll(body, f, until);
        };
        var off: usize = 0;
        const total = head.len + body.len;
        while (off < head.len) {
            try f.check(until);
            const n = both(d.ptr, head[off..], body, f, until) catch |e| {
                switch (e) {
                    error.Interrupted => continue,
                    else => |err| return f.poison(err),
                }
            };
            if (n == 0) return f.poison(error.PeerLost);
            if (n > total - off) return f.poison(error.CollectiveFailed);
            off += n;
        }
        return d.writeAll(body[off - head.len ..], f, until);
    }

    pub fn readAll(d: Device, bytes: []u8, f: *Failure, until: u64) Error!void {
        var off: usize = 0;
        while (off < bytes.len) {
            try f.check(until);
            const n = d.vtable.read(d.ptr, bytes[off..], f, until) catch |e| {
                switch (e) {
                    error.Interrupted => continue,
                    else => |err| return f.poison(err),
                }
            };
            if (n == 0) return f.poison(error.PeerLost);
            if (n > bytes.len - off) return f.poison(error.CollectiveFailed);
            off += n;
        }
        try f.check(until);
    }

    pub fn writeAll(d: Device, bytes: []const u8, f: *Failure, until: u64) Error!void {
        var off: usize = 0;
        while (off < bytes.len) {
            try f.check(until);
            const n = d.vtable.write(d.ptr, bytes[off..], f, until) catch |e| {
                switch (e) {
                    error.Interrupted => continue,
                    else => |err| return f.poison(err),
                }
            };
            if (n == 0) return f.poison(error.PeerLost);
            if (n > bytes.len - off) return f.poison(error.CollectiveFailed);
            off += n;
        }
        try f.check(until);
    }
};

pub const Settings = struct {
    devices: []const u8,
    rails: usize,
    chunk_bytes: usize,
    slot_bytes: usize,
    slots: usize = 8,
    deadline_ms: u64,
    /// Bytes a rank may write on one rail ahead of what it has read there; 0 alternates chunk by chunk (rank 0
    /// writes, rank 1 answers). Must not exceed one direction's in-flight capacity (own TX ring plus peer RX ring):
    /// both ranks can only block in write together when each has more than that capacity unread.
    window_bytes: usize = 0,

    pub fn validate(s: Settings) error{BadSetting}!void {
        if (s.rails == 0 or s.rails > max_rails or s.chunk_bytes == 0 or s.chunk_bytes > 1024 * 1024 or
            s.slot_bytes == 0 or s.slots < 2 or s.slots > 16 or s.deadline_ms == 0 or s.deadline_ms > 600000 or
            (s.window_bytes != 0 and (s.window_bytes < s.chunk_bytes or s.window_bytes > 64 * 1024 * 1024)))
            return error.BadSetting;
        var it = std.mem.splitScalar(u8, s.devices, ',');
        var count: usize = 0;
        var names: [max_rails][]const u8 = undefined;
        while (it.next()) |name| {
            if (count == s.rails or !std.mem.startsWith(u8, name, "/dev/tbstream")) return error.BadSetting;
            const suffix = name["/dev/tbstream".len..];
            if (suffix.len == 0 or suffix.len > 3) return error.BadSetting;
            for (suffix) |ch| if (!std.ascii.isDigit(ch)) return error.BadSetting;
            if (suffix.len > 1 and suffix[0] == '0') return error.BadSetting;
            for (names[0..count]) |prior| if (std.mem.eql(u8, prior, name)) return error.BadSetting;
            names[count] = name;
            count += 1;
        }
        if (count != s.rails) return error.BadSetting;
    }

    pub fn fromEnv() !Settings {
        const devices = std.c.getenv("TF_TBS_DEVICES") orelse return error.BadSetting;
        const chunk_bytes = (try envU("TF_TBS_CHUNK_KIB")) * 1024;
        const s: Settings = .{
            .devices = std.mem.span(devices),
            .rails = try envU("TF_TBS_RAILS"),
            .chunk_bytes = chunk_bytes,
            // Unset: two chunks in flight per direction; TF_TBS_WINDOW_KIB=0 restores strict alternation.
            .window_bytes = if (std.c.getenv("TF_TBS_WINDOW_KIB") != null) (try envU("TF_TBS_WINDOW_KIB")) * 1024 else 2 * chunk_bytes,
            .slot_bytes = std.mem.alignForward(usize, (if (std.c.getenv("TF_COLL_SLOT_KIB") != null) try envU("TF_COLL_SLOT_KIB") else 4352) * 1024, 4096),
            .slots = if (std.c.getenv("TF_COLL_SLOTS") != null) try envU("TF_COLL_SLOTS") else 8,
            .deadline_ms = try envU("TF_TBS_DEADLINE_MS"),
        };
        try s.validate();
        return s;
    }

    fn envU(name: [:0]const u8) !usize {
        const value = std.c.getenv(name) orelse return error.BadSetting;
        const text = std.mem.span(value);
        if (text.len == 0 or text.len > 7) return error.BadSetting;
        for (text) |ch| if (!std.ascii.isDigit(ch)) return error.BadSetting;
        return std.fmt.parseInt(usize, text, 10) catch error.BadSetting;
    }

    pub fn identity(s: Settings, buf: []u8) ![]const u8 {
        try s.validate();
        return std.fmt.bufPrint(buf, "kind=tbstream tbs_wire={d} tbs_devices={s} tbs_rails={d} tbs_chunk={d} tbs_window={d} slots={d} slot_bytes={d} tbs_ms={d}", .{ version, s.devices, s.rails, s.chunk_bytes, s.window_bytes, s.slots, s.slot_bytes, s.deadline_ms });
    }

    pub fn match(s: Settings, peer: Settings) Error!void {
        var a: [512]u8 = undefined;
        var b: [512]u8 = undefined;
        const mine = s.identity(&a) catch return error.Mismatch;
        const theirs = peer.identity(&b) catch return error.Mismatch;
        if (!std.mem.eql(u8, mine, theirs)) return error.Mismatch;
    }
};

pub const Wire = struct {
    devices: []Device,
    settings: Settings,
    rank: u1,
    epoch: [16]u8,
    seq: u64 = 0,
    failure: Failure = .{},
    state: std.atomic.Value(u8) = .init(0),
    closed: bool = false,

    pub fn init(devices: []Device, settings: Settings, rank: u1, epoch: [16]u8) !Wire {
        try settings.validate();
        if (devices.len != settings.rails) return error.BadSetting;
        return .{ .devices = devices, .settings = settings, .rank = rank, .epoch = epoch };
    }

    pub fn abort(w: *Wire) void {
        _ = @intFromError(w.failure.poison(error.Aborted));
    }

    pub fn check(w: *Wire) Error!void {
        return w.failure.status();
    }

    pub fn agree(w: *Wire, peer: Settings) Error!void {
        try w.check();
        w.settings.match(peer) catch |e| return w.failure.poison(e);
    }

    fn header(w: *Wire, site: u32, bytes: usize, rail: usize) [header_bytes]u8 {
        var h: [header_bytes]u8 = @splat(0);
        @memcpy(h[0..4], "TBS1");
        std.mem.writeInt(u32, h[4..8], version, .little);
        @memcpy(h[8..24], &w.epoch);
        std.mem.writeInt(u64, h[24..32], w.seq, .little);
        std.mem.writeInt(u64, h[32..40], bytes, .little);
        std.mem.writeInt(u32, h[40..44], site, .little);
        std.mem.writeInt(u32, h[44..48], @intCast(rail), .little);
        std.mem.writeInt(u64, h[48..56], w.settings.chunk_bytes, .little);
        std.mem.writeInt(u64, h[56..64], w.devices.len, .little);
        return h;
    }

    fn transfer(w: *Wire, d: Device, tx: []const u8, rx: []u8, until: u64) Error!void {
        if (w.rank == 0) {
            try d.writeAll(tx, &w.failure, until);
            try d.readAll(rx, &w.failure, until);
        } else {
            try d.readAll(rx, &w.failure, until);
            try d.writeAll(tx, &w.failure, until);
        }
    }

    pub fn begin(w: *Wire, tx_len: usize, rx_len: usize) Error!void {
        try w.check();
        if (w.state.cmpxchgStrong(0, 1, .acq_rel, .acquire) != null)
            return w.failure.poison(error.CollectiveFailed);
        if (tx_len != rx_len or tx_len > w.settings.slot_bytes or w.seq == std.math.maxInt(u64)) {
            w.end();
            return w.failure.poison(error.CollectiveFailed);
        }
        // Host diagnostics may read the transport count while the slot owner advances it.
        _ = @atomicRmw(u64, &w.seq, .Add, 1, .monotonic);
    }

    pub fn end(w: *Wire) void {
        _ = w.state.fetchAnd(2, .release);
    }

    /// Called by the sequence owner, or its single persistent worker for this rail.
    pub fn exchangeRail(w: *Wire, site: u32, tx: []const u8, rx: []u8, rail: usize, active: usize, until: u64) Error!void {
        const d = w.devices[rail];
        const h = w.header(site, tx.len, rail);
        var peer: [header_bytes]u8 = undefined;
        // The header travels with this rail's first chunk: one round trip, not a header round trip first. Rank 1
        // reads the header before anything else and on a difference still answers with its own header (never its
        // payload), so both ranks compare the same two headers and both report Mismatch before payload is accepted.
        var offset: usize = rail * w.settings.chunk_bytes;
        const lead = @min(offset, tx.len);
        const first = @min(w.settings.chunk_bytes, tx.len - lead);
        if (w.rank == 0) {
            try d.writeAll2(&h, tx[lead..][0..first], &w.failure, until);
            try d.readAll(&peer, &w.failure, until);
            if (!std.mem.eql(u8, &h, &peer)) return w.failure.poison(error.Mismatch);
            try d.readAll(rx[lead..][0..first], &w.failure, until);
        } else {
            try d.readAll(&peer, &w.failure, until);
            if (!std.mem.eql(u8, &h, &peer)) {
                try d.writeAll(&h, &w.failure, until);
                return w.failure.poison(error.Mismatch);
            }
            try d.readAll(rx[lead..][0..first], &w.failure, until);
            try d.writeAll2(&h, tx[lead..][0..first], &w.failure, until);
        }
        offset += active * w.settings.chunk_bytes;
        if (w.settings.window_bytes == 0) {
            while (offset < tx.len) : (offset += active * w.settings.chunk_bytes) {
                const n = @min(w.settings.chunk_bytes, tx.len - offset);
                try w.transfer(d, tx[offset..][0..n], rx[offset..][0..n], until);
            }
            return;
        }
        // Pipelined: write ahead up to the window, otherwise read the oldest outstanding chunk. Both directions
        // stay on the link while this thread waits in read, and the byte layout is the same as alternation.
        const stride = active * w.settings.chunk_bytes;
        var write_at = offset;
        var read_at = offset;
        while (read_at < tx.len) {
            if (write_at < tx.len and write_at - read_at < w.settings.window_bytes / w.settings.chunk_bytes * stride) {
                const n = @min(w.settings.chunk_bytes, tx.len - write_at);
                try d.writeAll(tx[write_at..][0..n], &w.failure, until);
                write_at += stride;
            } else {
                const n = @min(w.settings.chunk_bytes, tx.len - read_at);
                try d.readAll(rx[read_at..][0..n], &w.failure, until);
                read_at += stride;
            }
        }
    }

    pub fn exchange(w: *Wire, site: u32, tx: []const u8, rx: []u8) Error!void {
        try w.begin(tx.len, rx.len);
        defer w.end();
        const until = monotonicNs() + w.settings.deadline_ms * std.time.ns_per_ms;
        for (0..w.devices.len) |rail| try w.exchangeRail(site, tx, rx, rail, w.devices.len, until);
        try w.failure.check(until);
    }

    /// The owner closes once; concurrent abort and an in-flight exchange are supported, not concurrent close calls.
    pub fn close(w: *Wire) Error!void {
        if (w.closed) return;
        w.abort();
        _ = w.state.fetchOr(2, .acq_rel);
        const until = monotonicNs() + std.time.ns_per_s;
        while (w.state.load(.acquire) & 1 != 0) {
            if (monotonicNs() >= until) return error.Timeout;
            var ts: std.c.timespec = .{ .sec = 0, .nsec = std.time.ns_per_ms };
            _ = std.c.nanosleep(&ts, null);
        }
        for (w.devices) |d| try d.vtable.close(d.ptr, until);
        w.closed = true;
    }
};
