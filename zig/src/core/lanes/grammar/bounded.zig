//! An allocator with a ceiling: what one compile may hold at any time, scratch and result together.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Alignment = std.mem.Alignment;

pub const Bounded = struct {
    child: Allocator,
    max: usize,
    held: usize = 0,
    most: usize = 0,
    hit: bool = false, // an allocation was refused for the ceiling, not by the child

    pub fn allocator(b: *Bounded) Allocator {
        return .{ .ptr = b, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }

    fn room(b: *Bounded, more: usize) bool {
        if (more <= b.max - b.held) return true;
        b.hit = true;
        return false;
    }

    fn count(b: *Bounded, old: usize, new: usize) void {
        b.held = b.held - old + new;
        b.most = @max(b.most, b.held);
    }

    fn alloc(ctx: *anyopaque, len: usize, al: Alignment, ra: usize) ?[*]u8 {
        const b: *Bounded = @ptrCast(@alignCast(ctx));
        if (!b.room(len)) return null;
        const p = b.child.rawAlloc(len, al, ra) orelse return null;
        b.count(0, len);
        return p;
    }

    fn resize(ctx: *anyopaque, m: []u8, al: Alignment, len: usize, ra: usize) bool {
        const b: *Bounded = @ptrCast(@alignCast(ctx));
        if (!b.room(len -| m.len) or !b.child.rawResize(m, al, len, ra)) return false;
        b.count(m.len, len);
        return true;
    }

    fn remap(ctx: *anyopaque, m: []u8, al: Alignment, len: usize, ra: usize) ?[*]u8 {
        const b: *Bounded = @ptrCast(@alignCast(ctx));
        if (!b.room(len -| m.len)) return null;
        const p = b.child.rawRemap(m, al, len, ra) orelse return null;
        b.count(m.len, len);
        return p;
    }

    fn free(ctx: *anyopaque, m: []u8, al: Alignment, ra: usize) void {
        const b: *Bounded = @ptrCast(@alignCast(ctx));
        b.child.rawFree(m, al, ra);
        b.count(m.len, 0);
    }
};
