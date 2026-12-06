//! Host-side stretch and ring addressing for the DSV41 verify round.
const std = @import("std");
const coll = @import("coll_site.zig");

pub const core_start = 24;
pub const core_end = 36;
pub const core_layers = core_end - core_start;
pub const layers = 40;

pub const Pass = struct {
    id: usize = 0,
    ring: usize = 0, // 0 = model's base rings; 1.. = core-only tables

    lora_end: ?usize = null,

    /// Control and stock both use pass 0 and the base rings.
    pub fn singlePass(lora_end: ?usize) Pass {
        return .{ .lora_end = lora_end };
    }

    pub fn loraIndex(pass: Pass, layer: usize) ?usize {
        const end = pass.lora_end orelse return null;
        return if (layer >= core_start and layer < end) layer - core_start else null;
    }

    pub fn site(pass: Pass, phase: coll.Phase, layer: usize) coll.Site {
        // Keep the original wire values for pass 0. High byte is the pass on repeats.
        return .at(phase, layer + (pass.id << 8));
    }

    pub fn ringLayer(pass: Pass, layer: usize) usize {
        return if (pass.ring == 0) layer else layer - core_start;
    }
};

pub const Span = struct {
    lo: usize,
    hi: usize,
    pass: Pass = .{},

    pub fn prefillTap(span: Span, taps: []const u16, layer: usize) ?usize {
        // The prefix (including stock) and the coda visit each layer once. The core repeats.
        if (span.lo == core_start) return null;
        return tapIndex(taps, layer);
    }
};

pub fn tapIndex(taps: []const u16, layer: usize) ?usize {
    return std.mem.indexOfScalar(u16, taps, @intCast(layer));
}

pub const SharedRoute = struct {
    id: u32,
    slots: usize,
    lora_index: ?usize,

    pub fn forDecode(pass: Pass, layer: usize, count: u32, slots: usize, stock_alone: bool) SharedRoute {
        const lora = pass.loraIndex(layer);
        // Keep the router's original shared ID; drop its last slot only from the standalone launch's inputs.
        return .{
            .id = count - @intFromBool(!stock_alone),
            .slots = slots - @intFromBool(stock_alone or lora != null),
            .lora_index = lora,
        };
    }
};

/// The stock Engram cut; loop mode calls it only up to the core boundary.
pub fn prefix(all: anytype, lo: usize, limit: usize) Span {
    var hi = lo + 1;
    while (hi < limit and all[hi].engram_wkv == null) hi += 1;
    return .{ .lo = lo, .hi = hi };
}

pub const Tail = struct {
    depth: usize,
    lora_end: ?usize = null,
    next_pass: usize = 0,

    /// Core passes, then one coda carrying the last pass's result but using base rings.
    pub fn next(t: *Tail) ?Span {
        const p = t.next_pass;
        if (p > t.depth) return null;
        t.next_pass += 1;
        // Frozen coda layers share its pass ID, base rings and single LoopCD boundary.
        if (p == t.depth) return .{ .lo = core_end, .hi = layers, .pass = .{ .id = p - 1, .lora_end = if (t.depth > 1) t.lora_end else null } };
        // In the repeated schedule only the replayed core passes use LoRA.
        const repeat_lora = p > 0 and t.depth > 1 and t.lora_end != null;
        return .{ .lo = core_start, .hi = core_end, .pass = .{ .id = p, .ring = p, .lora_end = if (repeat_lora) core_end else null } };
    }
};

/// Stock walks the full model once; loop prefill then uses the same Tail as verify.
pub const Prefill = struct {
    prefix_end: ?usize,
    tail: ?Tail,
    prefix_pass: Pass = .{},

    pub fn init(layer_count: usize, depth: usize, lora_end: ?usize) Prefill {
        if (depth == 1) return .{ .prefix_end = layer_count, .tail = null, .prefix_pass = .singlePass(lora_end) };
        std.debug.assert(layer_count == layers);
        return .{ .prefix_end = core_start, .tail = .{ .depth = depth, .lora_end = lora_end } };
    }

    pub fn next(pf: *Prefill) ?Span {
        if (pf.prefix_end) |hi| {
            pf.prefix_end = null;
            return .{ .lo = 0, .hi = hi, .pass = pf.prefix_pass };
        }
        if (pf.tail) |*tail| return tail.next();
        return null;
    }
};

test "loop: prefill every layer, pass, ring, LoRA and gather site at depths 1 through 3" {
    const t = std.testing;
    for (1..4) |depth| for ([_]bool{ false, true }) |adapted| {
        var pf = Prefill.init(layers, depth, if (adapted) layers else null);
        var count: usize = 0;
        var last: Pass = .{};
        while (pf.next()) |span| {
            for (span.lo..span.hi) |li| {
                // Literal model boundaries and ID stride keep this independent of Tail's indexing.
                const repeat_end = 24 + depth * 12;
                const core = depth > 1 and count >= 24 and count < repeat_end;
                const coda = depth > 1 and count >= repeat_end;
                const pass = if (core) (count - 24) / 12 else if (coda) depth - 1 else 0;
                const layer = if (core) 24 + (count - 24) % 12 else if (coda) 36 + count - repeat_end else count;
                try t.expectEqual(layer, li);
                try t.expectEqual(pass, span.pass.id);
                try t.expectEqual(if (core) pass else 0, span.pass.ring);
                try t.expectEqual(if (core and pass > 0) layer - 24 else layer, span.pass.ringLayer(li));
                try t.expectEqual(adapted and (pass > 0 or (depth == 1 and li >= 24)), span.pass.loraIndex(li) != null);
                for ([_]coll.Phase{ .prompt_attn, .prompt_moe }) |phase| {
                    try t.expectEqual(coll.Site.at(phase, layer + 256 * pass), span.pass.site(phase, li));
                }
                count += 1;
            }
            last = span.pass;
        }
        try t.expectEqual(40 + 12 * (depth - 1), count);
        try t.expectEqual(coll.Site.at(.prompt_head, 40 + 256 * (depth - 1)), last.site(.prompt_head, layers));
    };
}

const Row = struct {
    layer: usize,
    pass: usize,
    ring: usize,
    ring_layer: ?usize,
    lora: bool,
    site: coll.Site,
};

const Trace = struct {
    rows: [131]Row = undefined, // 2 gathers per layer (64 visits at depth 3), 2 Engram, 1 head
    len: usize = 0,

    fn gather(t: *Trace, span: Span, phase: coll.Phase, layer: usize, has_ring: bool) void {
        t.rows[t.len] = .{
            .layer = layer,
            .pass = span.pass.id,
            .ring = span.pass.ring,
            .ring_layer = if (has_ring) span.pass.ringLayer(layer) else null,
            .lora = has_ring and span.pass.loraIndex(layer) != null,
            .site = span.pass.site(phase, layer),
        };
        t.len += 1;
    }

    fn stretch(t: *Trace, all: anytype, span: Span) void {
        for (span.lo..span.hi) |l| {
            if (all[l].engram_wkv != null) t.gather(span, .round_engram, l, true);
            t.gather(span, .round_attn, l, true);
            t.gather(span, .round_moe, l, true);
        }
        if (span.hi == all.len) t.gather(span, .round_head, all.len, false);
    }
};

fn checkTrace(depth: usize, want_spans: []const struct { usize, usize, usize, usize }) !void {
    const tt = std.testing;
    const Layer = struct { engram_wkv: ?u64 = null };
    var all: [40]Layer = @splat(.{});
    all[1].engram_wkv = 1;
    all[14].engram_wkv = 1;
    var actual: Trace = .{};
    var lo: usize = 0;
    const limit = if (depth == 1) all.len else core_start;
    var spans: usize = 0;
    while (lo < limit) {
        const span = prefix(&all, lo, limit);
        const want = want_spans[spans];
        try tt.expectEqual(want[0], span.lo);
        try tt.expectEqual(want[1], span.hi);
        actual.stretch(&all, span);
        lo = span.hi;
        spans += 1;
    }
    if (depth > 1) {
        var tail: Tail = .{ .depth = depth };
        while (tail.next()) |span| {
            const want = want_spans[spans];
            try tt.expectEqual(want[0], span.lo);
            try tt.expectEqual(want[1], span.hi);
            actual.stretch(&all, span);
            spans += 1;
        }
    }
    try tt.expectEqual(want_spans.len, spans);

    var i: usize = 0;
    for (want_spans) |want| {
        const first, const end, const pass, const ring = want;
        for (first..end) |l| {
            const phases: []const coll.Phase = if (l == 1 or l == 14) &.{ .round_engram, .round_attn, .round_moe } else &.{ .round_attn, .round_moe };
            for (phases) |phase| {
                try tt.expect(i < actual.len);
                try tt.expectEqualDeep(Row{
                    .layer = l,
                    .pass = pass,
                    .ring = ring,
                    .ring_layer = if (ring == 0) l else l - 24,
                    .lora = false,
                    .site = .{ .phase = phase, .layer = @intCast(pass * 256 + l) },
                }, actual.rows[i]);
                i += 1;
            }
        }
    }
    try tt.expectEqual(i + 1, actual.len);
    try tt.expectEqualDeep(Row{
        .layer = 40,
        .pass = depth - 1,
        .ring = 0,
        .ring_layer = null,
        .lora = false,
        .site = .{ .phase = .round_head, .layer = @intCast((depth - 1) * 256 + 40) },
    }, actual.rows[i]);
}

test "loop: depth one preserves the stock 83 gather sites and Engram cuts" {
    try checkTrace(1, &.{ .{ 0, 1, 0, 0 }, .{ 1, 14, 0, 0 }, .{ 14, 40, 0, 0 } });
}

test "loop: depth two repeats only core on ring one, then returns to base rings" {
    try checkTrace(2, &.{ .{ 0, 1, 0, 0 }, .{ 1, 14, 0, 0 }, .{ 14, 24, 0, 0 }, .{ 24, 36, 0, 0 }, .{ 24, 36, 1, 1 }, .{ 36, 40, 1, 0 } });
}

test "loop: depth three keeps all three core rings and sites distinct" {
    try checkTrace(3, &.{ .{ 0, 1, 0, 0 }, .{ 1, 14, 0, 0 }, .{ 14, 24, 0, 0 }, .{ 24, 36, 0, 0 }, .{ 24, 36, 1, 1 }, .{ 24, 36, 2, 2 }, .{ 36, 40, 2, 0 } });
}

test "loop: prefill and decode take each DSpark tap once, in coda order" {
    const t = std.testing;
    const taps = [_]u16{ 37, 38, 39 };
    for (2..4) |depth| {
        var pf = Prefill.init(layers, depth, 38);
        var tail: Tail = .{ .depth = depth, .lora_end = 38 };
        var prefill_count: usize = 0;
        var decode_count: usize = 0;
        while (pf.next()) |span| for (span.lo..span.hi) |li| {
            if (span.prefillTap(&taps, li)) |tap| {
                try t.expectEqual(@as(usize, 36), span.lo);
                try t.expect(prefill_count < taps.len);
                try t.expectEqual(@as(usize, taps[prefill_count]), li);
                try t.expectEqual(prefill_count, tap);
                prefill_count += 1;
            }
        };
        // Decode's prefix uses Engram stretches, then Tail; no tap is in the prefix.
        for (0..core_start) |li| try t.expectEqual(null, tapIndex(&taps, li));
        while (tail.next()) |span| for (span.lo..span.hi) |li| {
            if (tapIndex(&taps, li) != null) {
                try t.expectEqual(@as(usize, 36), span.lo);
                try t.expect(decode_count < taps.len);
                try t.expectEqual(@as(usize, taps[decode_count]), li);
                decode_count += 1;
            }
        };
        try t.expectEqual(taps.len, decode_count);
        try t.expectEqual(decode_count, prefill_count);
    }
}

test "loop: R5-A decode LoRA mask by layer and pass at depths one through three" {
    // Each bit is one layer in 24..39; the high nibble is the coda.
    const expected = [3][3]u16{
        .{ 0, 0, 0 },
        .{ 0, 0xffff, 0 },
        .{ 0, 0x0fff, 0xffff },
    };
    for (expected, 1..) |want, depth| {
        var tail: Tail = .{ .depth = depth, .lora_end = layers };
        var got: [3]u16 = @splat(0);
        while (tail.next()) |span| {
            for (span.lo..span.hi) |layer| if (span.pass.loraIndex(layer)) |i| {
                got[span.pass.id] |= @as(u16, 1) << @intCast(i);
            };
        }
        try std.testing.expectEqual(want, got);
    }
}

test "loop: only adapted shared visits compact a normally fused table" {
    const t = std.testing;
    const masks = [3][3]u16{ .{ 0, 0, 0 }, .{ 0, 0xffff, 0 }, .{ 0, 0x0fff, 0xffff } };
    for (masks, 1..) |mask, depth| for ([_]bool{ false, true }) |adapted| {
        const stock: SharedRoute = .{ .id = 384, .slots = 7, .lora_index = null };
        for (0..core_start) |l| try t.expectEqualDeep(stock, SharedRoute.forDecode(.{}, l, 385, 7, false));
        var tail: Tail = .{ .depth = depth, .lora_end = if (adapted) layers else null };
        while (tail.next()) |span| for (span.lo..span.hi) |l| {
            const active = adapted and (mask[span.pass.id] >> @intCast(l - core_start)) & 1 == 1;
            const want = if (active) SharedRoute{ .id = 384, .slots = 6, .lora_index = l - core_start } else stock;
            try t.expectEqualDeep(want, SharedRoute.forDecode(span.pass, l, 385, 7, false));
            try t.expectEqualDeep(SharedRoute{ .id = 384, .slots = 6, .lora_index = want.lora_index }, SharedRoute.forDecode(span.pass, l, 384, 7, true));
        };
    };
}

test "loop: v4.1 keeps a single four-layer coda but hooks only layers 36 and 37" {
    const t = std.testing;
    for (2..4) |depth| {
        var pf = Prefill.init(layers, depth, 38);
        _ = pf.next().?;
        var tail: Tail = .{ .depth = depth, .lora_end = 38 };
        for (0..depth + 1) |i| {
            const decode = tail.next().?;
            const prefill = pf.next().?;
            try t.expectEqualDeep(decode, prefill);
            const coda = i == depth;
            const pass = if (coda) depth - 1 else i;
            try t.expectEqual(if (coda) @as(usize, 36) else 24, decode.lo);
            try t.expectEqual(if (coda) @as(usize, 40) else 36, decode.hi);
            try t.expectEqual(if (coda) 0 else pass, decode.pass.ring);
            for (decode.lo..decode.hi) |li| {
                const want: ?usize = if (i > 0 and li <= 37) li - 24 else null;
                try t.expectEqual(want, prefill.pass.loraIndex(li));
                const route = SharedRoute.forDecode(decode.pass, li, 385, 7, false);
                try t.expectEqual(want, route.lora_index);
                try t.expectEqual(if (want == null) @as(usize, 7) else 6, route.slots);
                try t.expectEqual(coll.Site.at(.round_attn, li + 256 * pass), decode.pass.site(.round_attn, li));
                try t.expectEqual(if (decode.pass.ring == 0) li else li - 24, decode.pass.ringLayer(li));
            }
        }
        try t.expect(tail.next() == null and pf.next() == null);
    }
}

test "loop: control hooks only declared layers on base rings without a tail" {
    const t = std.testing;
    const taps = [_]u16{ 37, 38, 39 };
    for ([_]usize{ 38, 40 }) |end| {
        var pf = Prefill.init(40, 1, end);
        const prefill = pf.next().?;
        const decode: Pass = .singlePass(end);
        try t.expectEqual(@as(usize, 0), prefill.lo);
        try t.expectEqual(@as(usize, 40), prefill.hi);
        try t.expect(pf.next() == null); // No tail to drive entry or LoopCD.
        for (prefill.lo..prefill.hi) |li| {
            const want: ?usize = if (li >= 24 and li < end) li - 24 else null;
            try t.expectEqual(want, prefill.pass.loraIndex(li));
            const route = SharedRoute.forDecode(decode, li, 385, 7, false);
            try t.expectEqual(want, route.lora_index);
            try t.expectEqual(if (want == null) @as(usize, 7) else 6, route.slots);
            for ([_]Pass{ prefill.pass, decode }) |visit| {
                try t.expectEqual(@as(usize, 0), visit.id);
                try t.expectEqual(@as(usize, 0), visit.ring);
                try t.expectEqual(li, visit.ringLayer(li));
                try t.expectEqual(coll.Site.at(.round_attn, li), visit.site(.round_attn, li));
            }
            const tap: ?usize = if (li >= 37) li - 37 else null;
            try t.expectEqual(tap, prefill.prefillTap(&taps, li));
            try t.expectEqual(tap, tapIndex(&taps, li));
        }
    }
}
