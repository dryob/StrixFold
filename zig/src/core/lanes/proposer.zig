//! Copy proposals from a stream's own context (Python SuffixLookupProposer) behind a small proposer interface.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// What the round loop asks of a proposer: a copied continuation, its evidence, and how it fared.
pub const Proposer = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        propose: *const fn (ptr: *anyopaque, context: []const u32, max_draft: i64) anyerror![]const u32,
        last_match: *const fn (ptr: *anyopaque) i64,
        observe: ?*const fn (ptr: *anyopaque, proposed: i64, accepted: i64) void = null,
        planned: ?*const fn (ptr: *anyopaque, copied: usize) void = null,
    };

    /// Tokens valid until the next `propose`.
    pub fn propose(p: Proposer, context: []const u32, max_draft: i64) ![]const u32 {
        return p.vtable.propose(p.ptr, context, max_draft);
    }

    pub fn lastMatch(p: Proposer) i64 {
        return p.vtable.last_match(p.ptr);
    }

    /// One dispatched decode window, before its outcome can arm a new silence period.
    pub fn planned(p: Proposer, copied: usize) void {
        if (p.vtable.planned) |f| f(p.ptr, copied);
    }

    pub fn observe(p: Proposer, proposed: i64, accepted: i64) void {
        if (p.vtable.observe) |f| f(p.ptr, proposed, accepted);
    }
};

pub const max_ngram = 8;
const Key = [max_ngram]u32;

pub const Params = struct {
    ngram: usize = 3,
    min_match: i64 = 6,
    max_extension: i64 = 64,
    silence_rounds: i64 = 16,
    window: usize = 4,
    confident_match: i64 = 24,
    /// Earlier requests' outputs to copy from when the context's own best match is shorter than `corpus_below` (the
    /// engine's enter_match: a shorter copy is not taken anyway); null: the context alone.
    corpus: ?*const Corpus = null,
    corpus_below: i64 = 8,
    copy_proposer_fixes: bool = false, // usable matches and per-window accounting, rather than per-query
};

/// Recent requests' generated tokens, a second place a copy may come from (LaneHost.corpus; the native host sizes it
/// from TENSORFOLD_COPY_CORPUS). Outputs only: agent clients resend each turn's history, which a request's own index
/// already holds, and an offline replay of 33 agentic coding sessions (DeepSeek-V4.1's tokenizer, the served copy
/// rule, ROUND_MS costs) found the outputs alone give the whole gain of indexing everything: +7.5% / +5.2% / +2.5%
/// tok/s with drafter rounds of 2.0 / 3.0 / 4.5 tokens. Only proposes drafts: the target still decides every token.
/// The engine thread alone touches it (adds at a request's end, lookups in its rounds).
pub const Corpus = struct {
    gpa: Allocator,
    cap: usize, // tokens kept; past it the older half goes and the index is rebuilt
    ngram: usize = 3,
    scan: usize = 4000, // the most recent occurrences of an n-gram a lookup compares
    toks: std.ArrayList(u32) = .empty,
    index: std.AutoHashMapUnmanaged(Key, std.ArrayList(u32)) = .empty,
    reply_ends: ?std.ArrayList(usize) = null, // separator offsets, only indexed for the ranked lookup

    /// Between two outputs (no token id: the vocabularies are far below it), so no n-gram or copy spans two.
    pub const separator: u32 = 0xFFFF_FFFF;

    pub fn init(gpa: Allocator, cap: usize) Corpus {
        return .{ .gpa = gpa, .cap = @max(cap, 1024) };
    }

    pub fn initRanked(gpa: Allocator, cap: usize) Corpus {
        var c = init(gpa, cap);
        c.reply_ends = .empty;
        return c;
    }

    pub fn deinit(c: *Corpus) void {
        c.clearIndex();
        if (c.reply_ends) |*ends| ends.deinit(c.gpa);
        c.index.deinit(c.gpa);
        c.toks.deinit(c.gpa);
    }

    fn clearIndex(c: *Corpus) void {
        if (c.reply_ends) |*ends| ends.clearRetainingCapacity();
        var it = c.index.valueIterator();
        while (it.next()) |list| list.deinit(c.gpa);
        c.index.clearRetainingCapacity();
    }

    fn keyEnding(c: *const Corpus, toks: []const u32, end: usize) ?Key {
        var key: Key = @splat(0xFFFF_FFFF);
        const n = c.ngram;
        for (toks[end - n .. end]) |t| if (t == separator) return null;
        @memcpy(key[0..n], toks[end - n .. end]);
        return key;
    }

    fn indexFrom(c: *Corpus, from: usize) !void {
        var end = @max(from, c.ngram);
        while (end <= c.toks.items.len) : (end += 1) {
            if (c.reply_ends) |*ends| {
                if (c.toks.items[end - 1] == separator) try ends.append(c.gpa, end - 1);
            }
            const key = c.keyEnding(c.toks.items, end) orelse continue;
            const got = try c.index.getOrPut(c.gpa, key);
            if (!got.found_existing) got.value_ptr.* = .empty;
            try got.value_ptr.append(c.gpa, @intCast(end));
        }
    }

    /// One request's generated tokens, after a separator.
    pub fn add(c: *Corpus, tokens: []const u32) !void {
        if (tokens.len < c.ngram + 1) return;
        const take = tokens[tokens.len - @min(tokens.len, c.cap / 2) ..];
        if (c.toks.items.len + take.len + 1 > c.cap) {
            // keep the newer half: drop the rest, renumber by rebuilding the index
            const keep = @min(c.toks.items.len, @min(c.cap / 2, c.cap -| (take.len + 1)));
            const drop = c.toks.items.len - keep;
            std.mem.copyForwards(u32, c.toks.items, c.toks.items[drop..]);
            c.toks.shrinkRetainingCapacity(keep);
            c.clearIndex();
            try c.indexFrom(0);
        }
        const from = c.toks.items.len;
        try c.toks.append(c.gpa, separator);
        try c.toks.appendSlice(c.gpa, take);
        try c.indexFrom(from + 1);
    }

    /// The longest backward match of `context`'s tail (at most `max_extension`) among the `scan` most recent occurrences
    /// of its last n-gram, and its continuation (to `max_draft` tokens, never past a separator) into `out`.
    /// Ranked corpora skip unusable tails; match ties favor the full in-reply continuation, then recency.
    pub fn lookup(c: *const Corpus, context: []const u32, max_draft: usize, max_extension: i64, out: *std.ArrayList(u32), gpa: Allocator) !i64 {
        const n = c.ngram;
        const reply_ends = if (c.reply_ends) |ends| ends.items else null;
        if (context.len < n or max_draft < @as(usize, if (reply_ends != null) 2 else 1)) return 0;
        var key: Key = @splat(0xFFFF_FFFF);
        @memcpy(key[0..n], context[context.len - n ..]);
        const positions = (c.index.get(key) orelse return 0).items;
        const t = c.toks.items;
        var best_end: usize = 0;
        var best_remaining: usize = 0;
        var best_len: i64 = 0;
        var i = positions.len;
        var seen: usize = 0;
        while (i > 0 and seen < c.scan) : (seen += 1) {
            i -= 1;
            const end: usize = positions[i];
            var k: i64 = 0;
            const lim = @min(max_extension, @as(i64, @intCast(@min(end, context.len))));
            while (k < lim) : (k += 1) {
                const a = t[end - 1 - @as(usize, @intCast(k))];
                if (a == separator or a != context[context.len - 1 - @as(usize, @intCast(k))]) break;
            }
            if (k < best_len or k == 0) continue;
            if (reply_ends) |ends| {
                const j = std.sort.lowerBound(usize, ends, end, struct {
                    fn order(a: usize, b: usize) std.math.Order {
                        return std.math.order(a, b);
                    }
                }.order);
                const remaining = (if (j < ends.len) ends[j] else t.len) - end;
                if (remaining < 2 or (k == best_len and remaining <= best_remaining)) continue;
                best_remaining = remaining;
            } else if (k == best_len) continue;
            best_len = k;
            best_end = end;
            if (reply_ends == null and k >= max_extension) break;
        }
        if (best_len == 0) return 0;
        var j = best_end;
        while (j < t.len and j - best_end < max_draft and t[j] != separator) : (j += 1) try out.append(gpa, t[j]);
        return best_len;
    }
};

/// Continuations backed by enough matching context; silent for a while after a run of rejected proposals.
pub const SuffixLookup = struct {
    gpa: Allocator,
    params: Params,
    index: std.AutoHashMapUnmanaged(Key, std.ArrayList(u32)) = .empty,
    indexed: usize = 0,
    last_key: Key = undefined,
    recent: std.ArrayList(i64) = .empty,
    silent_for: i64 = 0,
    out: std.ArrayList(u32) = .empty,
    proposals: i64 = 0,
    corpus_proposals: i64 = 0, // of them, continuations from Params.corpus
    proposed_tokens: i64 = 0,
    judged_tokens: i64 = 0,
    accepted_tokens: i64 = 0,
    silenced_rounds: i64 = 0,
    last_match: i64 = 0,
    last_confident: bool = false,
    last_corpus: bool = false,

    pub fn init(gpa: Allocator, params: Params) !SuffixLookup {
        if (params.ngram < 1 or params.ngram > max_ngram) return error.BadNgram;
        if (params.min_match < @as(i64, @intCast(params.ngram))) return error.MinMatchBelowNgram;
        var p = params;
        p.window = @max(1, p.window);
        return .{ .gpa = gpa, .params = p };
    }

    pub fn deinit(s: *SuffixLookup) void {
        s.clearIndex();
        s.index.deinit(s.gpa);
        s.recent.deinit(s.gpa);
        s.out.deinit(s.gpa);
    }

    pub fn proposer(s: *SuffixLookup) Proposer {
        return .{ .ptr = s, .vtable = &vtable };
    }

    pub const vtable: Proposer.VTable = .{ .propose = proposeFn, .last_match = lastMatchFn, .observe = observeFn, .planned = plannedFn };

    fn proposeFn(ptr: *anyopaque, context: []const u32, max_draft: i64) anyerror![]const u32 {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        return s.propose(context, max_draft);
    }

    fn lastMatchFn(ptr: *anyopaque) i64 {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        return s.last_match;
    }

    fn observeFn(ptr: *anyopaque, proposed: i64, accepted: i64) void {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        s.observe(proposed, accepted) catch {};
    }

    fn plannedFn(ptr: *anyopaque, copied: usize) void {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        if (!s.params.copy_proposer_fixes) return;
        if (s.silent_for > 0) {
            s.silent_for -= 1;
            s.silenced_rounds += 1;
        }
        if (copied > 0) s.countProposal(copied);
    }

    fn countProposal(s: *SuffixLookup, copied: usize) void {
        s.proposals += 1;
        if (s.last_corpus) s.corpus_proposals += 1;
        s.proposed_tokens += @intCast(copied);
    }

    fn clearIndex(s: *SuffixLookup) void {
        var it = s.index.valueIterator();
        while (it.next()) |list| list.deinit(s.gpa);
        s.index.clearRetainingCapacity();
    }

    fn keyAt(s: *const SuffixLookup, context: []const u32, end: usize) Key {
        var key: Key = @splat(0xFFFF_FFFF);
        const n = s.params.ngram;
        @memcpy(key[0..n], context[end - n .. end]);
        return key;
    }

    fn extend(s: *SuffixLookup, context: []const u32) !void {
        const n = s.params.ngram;
        var position = @max(s.indexed, n - 1);
        while (position < context.len) : (position += 1) {
            const got = try s.index.getOrPut(s.gpa, s.keyAt(context, position + 1));
            if (!got.found_existing) got.value_ptr.* = .empty;
            try got.value_ptr.append(s.gpa, @intCast(position));
        }
        s.indexed = context.len;
    }

    fn matchLength(s: *const SuffixLookup, context: []const u32, end: usize) i64 {
        const len: i64 = @intCast(context.len);
        const e: i64 = @intCast(end);
        var length: i64 = 0;
        const limit = @min(s.params.max_extension, e);
        while (length < limit and context[@intCast(e - 1 - length)] == context[@intCast(len - 1 - length)]) {
            length += 1;
            if (len - 1 - length < 0) break;
        }
        return length;
    }

    /// Python `propose`: the copied continuation (owned by the proposer until the next call), or empty.
    pub fn propose(s: *SuffixLookup, context: []const u32, max_draft: i64) ![]const u32 {
        const n = s.params.ngram;
        s.out.clearRetainingCapacity();
        s.last_corpus = false;
        const fixed = s.params.copy_proposer_fixes;
        const min_draft: i64 = if (fixed) 2 else 1;
        if (max_draft < min_draft or context.len < n + 1) return s.out.items;
        if (s.silent_for > 0) {
            if (!fixed) {
                s.silent_for -= 1;
                s.silenced_rounds += 1;
            }
            return s.out.items;
        }
        // the context changed underneath the index (a new request): rebuild it
        const changed = s.indexed > context.len or (s.indexed != 0 and !std.mem.eql(u32, &s.keyAt(context, s.indexed), &s.last_key));
        if (changed) {
            s.clearIndex();
            s.indexed = 0;
        }
        try s.extend(context);
        s.last_key = s.keyAt(context, s.indexed);
        const own = s.index.get(s.keyAt(context, context.len));
        // without a corpus, as before it: no occurrence leaves last_match and last_confident as they were
        if (s.params.corpus == null and (own == null or own.?.items.len == 0)) return s.out.items;
        const positions: []const u32 = if (own) |l| l.items else &.{};
        var best_end: i64 = -1;
        var best_len: i64 = 0;
        var i = positions.len;
        while (i > 0) {
            i -= 1;
            const end = positions[i] + 1;
            if (end >= context.len or context.len - end < min_draft) continue;
            const length = s.matchLength(context, end);
            if (length > best_len) {
                best_len = length;
                best_end = end;
                if (length >= s.params.max_extension) break;
            }
        }
        s.last_confident = false;
        s.last_match = best_len;
        // too short a match here: an earlier request's output may continue this tail further (Corpus)
        if (s.params.corpus) |cp| if (best_len < s.params.corpus_below) {
            const got = try cp.lookup(context, @intCast(max_draft), s.params.max_extension, &s.out, s.gpa);
            if (got > best_len and got >= s.params.min_match and s.out.items.len > 0) {
                s.last_match = got;
                s.last_confident = got >= s.params.confident_match;
                s.last_corpus = true;
                if (!fixed) s.countProposal(s.out.items.len);
                return s.out.items;
            }
            s.out.clearRetainingCapacity();
        };
        if (best_end < 0 or best_len < s.params.min_match) return s.out.items;
        s.last_confident = best_len >= s.params.confident_match;
        const from: usize = @intCast(best_end);
        const to = @min(context.len, from + @as(usize, @intCast(max_draft)));
        try s.out.appendSlice(s.gpa, context[from..to]);
        if (!fixed and s.out.items.len > 0) s.countProposal(s.out.items.len);
        return s.out.items;
    }

    pub fn observe(s: *SuffixLookup, proposed: i64, accepted: i64) !void {
        s.judged_tokens += proposed;
        s.accepted_tokens += accepted;
        if (proposed <= 0) return;
        try s.recent.append(s.gpa, accepted);
        if (s.recent.items.len > s.params.window) {
            const drop = s.recent.items.len - s.params.window;
            std.mem.copyForwards(i64, s.recent.items, s.recent.items[drop..]);
            s.recent.shrinkRetainingCapacity(s.params.window);
        }
        if (s.recent.items.len >= s.params.window and std.mem.max(i64, s.recent.items) == 0) {
            s.silent_for = s.params.silence_rounds;
            s.recent.clearRetainingCapacity();
        }
    }
};

test "suffix lookup copies the continuation after a repeated n-gram" {
    const gpa = std.testing.allocator;
    var s = try SuffixLookup.init(gpa, .{ .ngram = 2, .min_match = 2 });
    defer s.deinit();
    const ctx = [_]u32{ 1, 2, 3, 4, 5, 9, 1, 2, 3 };
    const got = try s.propose(&ctx, 3);
    try std.testing.expectEqualSlices(u32, &.{ 4, 5, 9 }, got);
    try std.testing.expectEqual(@as(i64, 3), s.last_match);
}

test "a context without a long enough match copies an earlier request's output from the corpus" {
    const gpa = std.testing.allocator;
    var c = Corpus.init(gpa, 1 << 16);
    defer c.deinit();
    const earlier = [_]u32{ 50, 51, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22 };
    try c.add(&earlier);
    var s = try SuffixLookup.init(gpa, .{ .min_match = 4, .corpus = &c });
    defer s.deinit();
    // the tail 10..17 (8 tokens) is nowhere earlier in this context, but is in the corpus
    const ctx = [_]u32{ 90, 91, 92, 10, 11, 12, 13, 14, 15, 16, 17 };
    const got = try s.propose(&ctx, 4);
    try std.testing.expectEqualSlices(u32, &.{ 18, 19, 20, 21 }, got);
    try std.testing.expectEqual(@as(i64, 8), s.last_match);
    try std.testing.expectEqual(@as(i64, 1), s.corpus_proposals);
}

test "the context's own match of corpus_below or more is taken without the corpus" {
    const gpa = std.testing.allocator;
    var c = Corpus.init(gpa, 1 << 16);
    defer c.deinit();
    try c.add(&[_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 77, 78 });
    var s = try SuffixLookup.init(gpa, .{ .min_match = 4, .corpus = &c, .corpus_below = 8 });
    defer s.deinit();
    const ctx = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 40, 41, 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const got = try s.propose(&ctx, 2);
    try std.testing.expectEqualSlices(u32, &.{ 40, 41 }, got);
    try std.testing.expectEqual(@as(i64, 0), s.corpus_proposals);
}

test "corpus copies stop at an output's end, and a full corpus keeps its newer half" {
    const gpa = std.testing.allocator;
    var c = Corpus.init(gpa, 1024);
    defer c.deinit();
    try c.add(&[_]u32{ 1, 2, 3, 4, 5 });
    try c.add(&[_]u32{ 6, 7, 8, 9 });
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(gpa);
    // 3, 4, 5 ends the first output: nothing past it (the separator), and no n-gram spans the two
    try std.testing.expectEqual(@as(i64, 3), try c.lookup(&[_]u32{ 3, 4, 5 }, 4, 64, &out, gpa));
    try std.testing.expectEqual(@as(usize, 0), out.items.len);
    try std.testing.expectEqual(@as(i64, 0), try c.lookup(&[_]u32{ 4, 5, 6 }, 4, 64, &out, gpa));
    // past the cap: the oldest tokens go, the newest output stays findable
    var big: [600]u32 = undefined;
    for (&big, 0..) |*t, k| t.* = @intCast(1000 + k);
    try c.add(&big); // (its newest cap / 2 tokens)
    try c.add(&big); // past the cap: the older outputs go, the newer half stays
    try c.add(&[_]u32{ 30, 31, 32, 33, 34, 35 });
    try std.testing.expect(c.toks.items.len <= c.cap);
    out.clearRetainingCapacity();
    try std.testing.expectEqual(@as(i64, 3), try c.lookup(&[_]u32{ 30, 31, 32 }, 2, 64, &out, gpa));
    try std.testing.expectEqualSlices(u32, &.{ 33, 34 }, out.items);
    out.clearRetainingCapacity();
    try std.testing.expectEqual(@as(i64, 0), try c.lookup(&[_]u32{ 1, 2, 3 }, 2, 64, &out, gpa));
}

test "a long output past the cap keeps the newer half of the older outputs" {
    const gpa = std.testing.allocator;
    var c = Corpus.init(gpa, 1024);
    defer c.deinit();
    var a: [400]u32 = undefined;
    for (&a, 0..) |*t, k| t.* = @intCast(1000 + k);
    var b: [700]u32 = undefined;
    for (&b, 0..) |*t, k| t.* = @intCast(10000 + k);
    var d: [700]u32 = undefined;
    for (&d, 0..) |*t, k| t.* = @intCast(20000 + k);
    try c.add(&a);
    try c.add(&b); // its newest cap / 2 tokens still fit beside a
    try c.add(&d); // past the cap with a cap / 2 output: b's newest tokens must stay
    try std.testing.expect(c.toks.items.len <= c.cap);
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(gpa);
    try std.testing.expectEqual(@as(i64, 3), try c.lookup(&[_]u32{ 10690, 10691, 10692 }, 2, 64, &out, gpa));
    try std.testing.expectEqualSlices(u32, &.{ 10693, 10694 }, out.items);
    out.clearRetainingCapacity();
    try std.testing.expectEqual(@as(i64, 3), try c.lookup(&[_]u32{ 20690, 20691, 20692 }, 2, 64, &out, gpa));
}
