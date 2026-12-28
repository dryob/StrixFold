//! The lane core served to the HTTP threads: one thread owns ``core`` and steps rounds while any stream lives.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const pc = @import("prompt_cache.zig");
const Allocator = std.mem.Allocator;
const Id = api.Id;
const Request = api.Request;
const Sink = api.Sink;
const Event = api.Event;
const Engine = api.Engine;
const Info = api.Info;
const Status = api.Status;
const Memory = api.Memory;
const Reason = api.Reason;
const Stats = api.Stats;
const SubmitError = api.SubmitError;

pub const LaneHost = struct {
    gpa: Allocator,
    io: std.Io,
    core: *lanes.Engine,
    info_: Info,
    min_match: i64 = 4,
    /// Earlier requests' outputs the copy drafter may continue from (lanes.Corpus; engine thread only); null: none.
    corpus: ?*lanes.Corpus = null,
    copy_proposer_fixes: bool = false,
    loop_novelty: ?lanes.stream.LoopNovelty = null,
    mutex: std.Io.Mutex = .init,
    wake: std.Io.Condition = .init,
    queued: std.ArrayList(*Job) = .empty,
    admitted: std.ArrayList(*Job) = .empty,
    cancels: std.ArrayList(Id) = .empty,
    closing: bool = false,
    thread: ?std.Thread = null,
    decoded: std.ArrayList(Mark) = .empty, // tokens a round landed, for the 2 s decode rate
    prefill_rate: f64 = 0,
    prefill_at: i96 = 0,
    cache_counts: ?pc.Counts = null, // the store's counts after the last prompt pass, for status (under mutex)
    disk: ?*const fn (out: *api.DiskCounts) bool = null, // the family's disk tier counts (any thread); null: none
    disk_resume: ?DiskResume = null, // the family's disk tier resume point (any thread); null: none
    live_tokens: std.ArrayList(u32) = .empty,
    /// A Metal engine's keepalive target, set by the family that owns the queue; null keeps the ticker off.
    keepalive_target: ?api.keepalive.Target = null,
    live_generated: u64 = 0,
    lone: ?api.Lone = null, // the backend's driver for a lone greedy stream; null: every stream in the lane core
    lone_job: ?*Job = null, // the job that driver holds now
    cache: ?*pc.Store = null, // kept prompt states (engine thread only); the backend restores and saves them
    cache_lock: std.Io.Mutex = .init, // held by the engine thread's store changes and by a submit's look (resumeHint)
    reply_rows: u32 = 0, // > 0: states are kept inside replies too, at multiples of it (0: prompts only)
    reply_grid: u32 = 0, // > 0: of those a conversation holds the newest two and the multiples of this (0: all)
    cache_images: bool = false, // the backend keeps prompts with images, keyed by each picture (false: they skip the cache)
    memory: ?api.MemorySource = null, // the backend's memory counts; null: Engine.memory reports none
    explain: ?api.Explain = null, // the backend's words for a request it refuses; null: the error's name
    failed: ?*const fn () bool = null, // whether the family failed for good (its process leaving); null: never
    // the request at the queue's front waits for room in the backend's pool (its prompt pass refused ContextFull while
    // other streams ran): admitted again once fewer than this many streams are active, or at full_retry (a backend
    // may refuse for a while to keep its kept states, waiting for one stream, and then place it)
    full_wait: ?usize = null,
    full_retry: i96 = 0,
    // after a long prompt pass (the whole pass runs inside its admission, no round meanwhile), the streams within
    // finish_left tokens of their max_tokens decode before the next admission, finish_ns at most: such a stream ends
    // and frees its extent (its kept state then resumes in place) instead of waiting out every queued pass, as the
    // Python lane's fills leave decoding its share
    finish_until: ?i96 = null,
    filling: ?*Job = null, // the one request whose prompt pass paused for the other streams' rounds (and a cut-in)
    passes: u64 = 0, // prompt passes that paused so far: a cut-in refused behind one waits until another (filling) began
    arrivals: u64 = 0, // requests submitted so far (the lock held): a job's place among its queue class

    pub const DiskResume = struct {
        ctx: *anyopaque,
        /// Longest complete state on disk (in tokens) for `key` with image `spans`; 0 if none.
        peek: *const fn (ctx: *anyopaque, key: []const u32, spans: []const pc.KeySpan) u32,
    };

    const Mark = struct { at: i96, tokens: u64 };
    const full_retry_ns: i96 = std.time.ns_per_s;
    const long_pass_ns: i96 = std.time.ns_per_s;
    const finish_ns: i96 = 5 * std.time.ns_per_s;
    const finish_left: i64 = 256;
    const window_ns: i96 = 2 * std.time.ns_per_s;

    const Job = struct {
        host: *LaneHost,
        id: Id,
        request: *const Request,
        sink: Sink,
        arrival: u64 = 0,
        stream: lanes.Stream = undefined,
        proposer: lanes.SuffixLookup = undefined,
        delivered: usize = 0,
        started: bool = false,
        prefill_sent: bool = false, // a lone driver's prefilled event went out
        began: i96 = 0,
        prefilled: ?i96 = null,
        entry: ?*pc.Entry = null, // the kept state the backend restores, until its prompt pass reports
        marks: []const u32 = &.{}, // where the pass keeps states (gpa-owned)
        kept0: u64 = 0, // the store's kept count when the job looked it up
        key: ?[]u32 = null, // a prompt with images: the ids the cache keys it by (pc.keyIds; gpa-owned)
        spans: []pc.KeySpan = &.{}, // with its key: each picture's span and whole digest (gpa-owned)
        waits_pass: ?u64 = null, // refused as a cut-in behind that paused pass (LaneHost.passes): not one again during it

        /// The ids the cache finds and keeps this request's states by: the prompt's, or with images its key.
        fn ids(job: *const Job) []const u32 {
            return job.key orelse job.request.prompt;
        }

        /// Whether the cache may serve this request: text, or images with their key made (makeKey).
        fn cacheable(job: *const Job) bool {
            return (!job.request.edited and job.request.images.len == 0) or job.key != null;
        }

        /// At submit (the request's thread): a prompt with images, when the backend keeps them, gets its key.
        fn makeKey(job: *Job) !void {
            const h = job.host;
            const r = job.request;
            if (r.images.len == 0 and !r.edited) return;
            if (r.images.len > 0 and (!h.cache_images or (!r.edited and h.cache == null and h.disk_resume == null))) return;
            const spans = try pc.image_key.spansOf(h.gpa, r.images);
            errdefer h.gpa.free(spans);
            job.key = try pc.keyIds(h.gpa, r.prompt, spans);
            job.spans = spans;
            if (r.edited) pc.image_key.tagEdit(job.key.?);
        }

        fn freeKey(job: *Job) void {
            if (job.key) |k| job.host.gpa.free(k);
            job.host.gpa.free(job.spans);
            job.key = null;
            job.spans = &.{};
        }

        /// The backend's prompt pass stands at a mark: the cache keeps the stream's state there.
        fn kept(ptr: *anyopaque, s: *lanes.Stream, at: u32) void {
            const job: *Job = @ptrCast(@alignCast(ptr));
            job.reported(); // before a keep can evict the entry the pass restored
            if (!job.cacheable()) return;
            const store = job.host.cache orelse return;
            job.host.cache_lock.lockUncancelable(job.host.io);
            defer job.host.cache_lock.unlock(job.host.io);
            _ = store.keepSealed(job.ids(), job.spans, at, s, job.request.chunks);
        }

        /// A round reached `at` inside the reply: the state there, under the prompt's ids and the reply's.
        fn keptReply(ptr: *anyopaque, s: *lanes.Stream, at: u32) void {
            const job: *Job = @ptrCast(@alignCast(ptr));
            const h = job.host;
            const store = h.cache orelse return;
            if (!job.cacheable() or at <= s.prompt_len or at > s.context.items.len) return;
            job.reported();
            if (h.filling) |f| f.reported(); // the paused pass restored at its start: this keep may evict that entry
            const key = h.gpa.alloc(u32, at) catch return;
            defer h.gpa.free(key);
            @memcpy(key[0..s.prompt_len], job.ids());
            @memcpy(key[s.prompt_len..], s.context.items[s.prompt_len..at]);
            h.cache_lock.lockUncancelable(h.io);
            defer h.cache_lock.unlock(h.io);
            _ = store.keepReply(key, job.spans, s, job.request.chunks, h.reply_rows, h.reply_grid);
        }

        /// Report a restored prefix or its failed copy; an untouched prefix remains kept.
        fn reported(job: *Job) void {
            const e = job.entry orelse return;
            job.entry = null;
            const store = job.host.cache orelse return;
            if (!job.started) return;
            job.stream.reuse.saved = null; // the backend restores before its first chunk; a later keep may free it
            job.host.cache_lock.lockUncancelable(job.host.io);
            defer job.host.cache_lock.unlock(job.host.io);
            if (job.stream.reuse_failed) store.resumed(e, job.ids(), false) else if (job.stream.cached == e.at) store.resumed(e, job.ids(), true);
        }
    };

    pub fn init(gpa: Allocator, io: std.Io, core: *lanes.Engine, info_: Info) LaneHost {
        var enforced = info_;
        enforced.loop_guard = true;
        enforced.recurrent_loop = core.cfg.recurrent_loop;
        return .{ .gpa = gpa, .io = io, .core = core, .info_ = enforced, .loop_novelty = loopNoveltyFromEnv() };
    }

    fn loopNoveltyFromEnv() ?lanes.stream.LoopNovelty {
        const env = struct {
            fn get(name: [*:0]const u8) ?[]const u8 {
                return if (std.c.getenv(name)) |v| std.mem.span(v) else null;
            }
        };
        return loopNovelty(env.get("TF_LANES_LOOP_NOVELTY"), env.get("TF_LANES_LOOP_NOVELTY_WINDOWS"), env.get("TF_LANES_LOOP_NOVELTY_PCT"));
    }

    /// The novelty check is on unless TF_LANES_LOOP_NOVELTY is "0"; bad thresholds keep their defaults.
    fn loopNovelty(enabled: ?[]const u8, windows: ?[]const u8, pct: ?[]const u8) ?lanes.stream.LoopNovelty {
        if (enabled) |v| if (std.mem.eql(u8, v, "0")) return null;
        var settings: lanes.stream.LoopNovelty = .{};
        if (windows) |v| {
            const n = std.fmt.parseInt(u32, v, 10) catch 0;
            if (n > 0) settings.windows = n;
        }
        if (pct) |v| {
            const n = std.fmt.parseInt(u8, v, 10) catch 101;
            if (n <= 100) settings.pct = n;
        }
        return settings;
    }

    pub fn start(h: *LaneHost) !void {
        h.thread = try std.Thread.spawn(.{ .stack_size = 16 << 20 }, run, .{h});
    }

    /// Stops admitting, cancels what is left and joins the engine thread.
    pub fn stop(h: *LaneHost) void {
        h.mutex.lockUncancelable(h.io);
        h.closing = true;
        h.wake.broadcast(h.io);
        h.mutex.unlock(h.io);
        if (h.thread) |t| t.join();
        h.thread = null;
        h.queued.deinit(h.gpa);
        h.admitted.deinit(h.gpa);
        h.cancels.deinit(h.gpa);
        h.decoded.deinit(h.gpa);
        h.live_tokens.deinit(h.gpa);
    }

    pub fn engine(h: *LaneHost) Engine {
        return .{ .ctx = h, .vtable = &.{ .info = infoFn, .submit = submitFn, .cancel = cancelFn, .status = statusFn, .memory = memoryFn, .keepalive = keepaliveFn } };
    }

    /// The family's queue as a keepalive target, when it set one.
    fn keepaliveFn(ctx: *anyopaque) ?api.keepalive.Target {
        return self(ctx).keepalive_target;
    }

    fn self(ctx: *anyopaque) *LaneHost {
        return @ptrCast(@alignCast(ctx));
    }

    fn infoFn(ctx: *anyopaque) Info {
        return self(ctx).info_;
    }

    fn submitFn(ctx: *anyopaque, id: Id, request: *const Request, sink: Sink) SubmitError!void {
        const h = self(ctx);
        const job = h.gpa.create(Job) catch return error.Busy;
        job.* = .{ .host = h, .id = id, .request = request, .sink = sink };
        job.makeKey() catch if (request.edited) {
            h.gpa.destroy(job);
            return error.Busy;
        };
        if (h.encoder(request)) |x| x.start(x.ctx, request.images, h.resumeHint(job), .{ .ctx = h, .call = woken });
        h.mutex.lockUncancelable(h.io);
        defer h.mutex.unlock(h.io);
        errdefer if (h.encoder(request)) |x| x.forget(x.ctx, request.images);
        if (h.closing) {
            job.freeKey();
            h.gpa.destroy(job);
            return error.Closed;
        }
        // foreground before background, each in arrival order (the Python job queue's priority)
        h.arrivals += 1;
        job.arrival = h.arrivals;
        var at = h.queued.items.len;
        if (!request.background) {
            while (at > 0 and h.queued.items[at - 1].request.background) at -= 1;
        }
        h.queued.insert(h.gpa, at, job) catch {
            job.freeKey();
            h.gpa.destroy(job);
            return error.Busy;
        };
        h.wake.signal(h.io);
    }

    /// The store's lookup for `job` (its marks and the entry its pass restores), under cache_lock.
    fn lookup(h: *LaneHost, store: *pc.Store, job: *const Job) !pc.Lookup {
        const r = job.request;
        h.cache_lock.lockUncancelable(h.io);
        defer h.cache_lock.unlock(h.io);
        return store.lookup(h.gpa, job.ids(), job.spans, r.history_len, r.shared_prefixes, r.chunks);
    }

    /// Where the cache would resume `job` now: its encode skips the spans before it (a pass resuming earlier waits).
    fn resumeHint(h: *LaneHost, job: *const Job) u32 {
        const key = job.key orelse return 0;
        var at: u32 = 0;
        if (h.cache) |store| {
            h.cache_lock.lockUncancelable(h.io);
            defer h.cache_lock.unlock(h.io);
            at = store.peekSealed(key, job.spans, job.request.chunks); // (this thread asks the family nothing: its calls send frames)
        }
        if (h.disk_resume) |dr| at = @max(at, dr.peek(dr.ctx, key, job.spans));
        return at;
    }

    /// The family's tower gate (Info.tower_slice_ns; 0: free), held only while a stream decodes (never idle, held).
    fn gate(h: *const LaneHost) ?lanes.stream.Encode {
        if (h.info_.tower_slice_ns == 0) return null;
        const v = h.info_.vision orelse return null;
        return v.encode;
    }

    fn holdTower(h: *LaneHost) void {
        const x = h.gate() orelse return;
        if (x.hold) |f| f(x.ctx);
    }

    /// After a round's deliveries: a slice of the tower while streams still decode, else it runs free.
    fn sliceTower(h: *LaneHost) void {
        const x = h.gate() orelse return;
        if (h.core.activeCount() == 0) return h.releaseTower();
        if (x.slice) |f| f(x.ctx, h.info_.tower_slice_ns);
    }

    fn releaseTower(h: *LaneHost) void {
        const x = h.gate() orelse return;
        if (x.release) |f| f(x.ctx);
    }

    /// The family's off-thread tower for a request with images; null: its prompt pass runs any tower itself.
    fn encoder(h: *const LaneHost, r: *const Request) ?lanes.stream.Encode {
        if (r.images.len == 0) return null;
        const v = h.info_.vision orelse return null;
        return v.encode;
    }

    fn woken(ctx: *anyopaque) void {
        const h = self(ctx);
        h.lock();
        defer h.unlock();
        h.wake.signal(h.io);
    }

    /// The first queued job its backend can take now (the lock held): an image job waits for its encode, others pass.
    fn firstReady(h: *LaneHost) ?usize {
        for (h.queued.items, 0..) |job, i| {
            const x = h.encoder(job.request) orelse return i;
            if (x.ready(x.ctx, job.request.images)) return i;
        }
        return null;
    }

    fn cancelFn(ctx: *anyopaque, id: Id) void {
        const h = self(ctx);
        h.mutex.lockUncancelable(h.io);
        defer h.mutex.unlock(h.io);
        h.cancels.append(h.gpa, id) catch {};
        h.wake.signal(h.io);
    }

    fn statusFn(ctx: *anyopaque, out: *Status, stream_tokens: []u32) void {
        const h = self(ctx);
        h.mutex.lockUncancelable(h.io);
        defer h.mutex.unlock(h.io);
        const now = std.Io.Clock.awake.now(h.io).toNanoseconds();
        var tokens: u64 = 0;
        for (h.decoded.items) |m| {
            if (m.at >= now - window_ns) tokens += m.tokens;
        }
        const n = @min(stream_tokens.len, h.live_tokens.items.len);
        @memcpy(stream_tokens[0..n], h.live_tokens.items[0..n]);
        out.* = .{
            .running = @intCast(h.admitted.items.len),
            .waiting = @intCast(h.queued.items.len),
            .decode_tokens_per_second = @as(f64, @floatFromInt(tokens)) / 2.0,
            .prefill_tokens_per_second = if (now - h.prefill_at <= window_ns) h.prefill_rate else 0,
            .preemptions = 0,
            .streams = n,
            .generation_tokens = h.live_generated,
            .cache = h.cache_counts,
            .disk = if (h.disk) |f| diskCounts(f) else null,
            .failed = if (h.failed) |f| f() else false,
        };
    }

    fn diskCounts(f: *const fn (out: *api.DiskCounts) bool) ?api.DiskCounts {
        var c: api.DiskCounts = .{};
        return if (f(&c)) c else null;
    }

    fn memoryFn(ctx: *anyopaque, reset_peak: bool) ?Memory {
        const source = self(ctx).memory orelse return null;
        return source.read(source.ctx, reset_peak);
    }

    fn emit(job: *Job, event: Event) void {
        job.sink.event(job.sink.ctx, job.id, &event);
    }

    /// A job's cancel hook for its prompt pass: its id is in `cancels`, or the host is closing (read under the lock).
    fn cancelled(ctx: *anyopaque) bool {
        const job: *Job = @ptrCast(@alignCast(ctx));
        job.host.lock();
        defer job.host.unlock();
        return job.host.closing or std.mem.indexOfScalar(Id, job.host.cancels.items, job.id) != null;
    }

    // Only an idle host can extend a pipelined fill into the next batch.
    // Check again every chunk so a queued cut-in still gets the next turn.
    fn fillIdle(ctx: *anyopaque) bool {
        const job: *Job = @ptrCast(@alignCast(ctx));
        const h = job.host;
        h.lock();
        defer h.unlock();
        return !h.closing and h.cancels.items.len == 0 and h.queued.items.len == 0 and h.core.activeCount() == 0;
    }

    /// Hands a stream the tokens its rounds committed since the last delivery.
    fn send(h: *LaneHost, job: *Job) void {
        const emitted = job.stream.emitted();
        if (emitted.len > job.delivered) {
            emit(job, .{ .tokens = emitted[job.delivered..] });
            h.noteDecoded(emitted.len - job.delivered);
            job.delivered = emitted.len;
        }
    }

    /// Sends a stream's new tokens; true once it has finished (its job freed).
    fn deliver(h: *LaneHost, job: *Job) bool {
        h.send(job);
        if (!job.stream.finished) return false;
        const reason: Reason = switch (job.stream.reason) {
            .length => .length,
            .cancelled => .cancelled,
            .@"error" => .failed,
            else => .stop,
        };
        h.finish(job, reason, "", false);
        return true;
    }

    fn finish(h: *LaneHost, job: *Job, reason: Reason, message: []const u8, refused: bool) void {
        job.reported();
        if (h.encoder(job.request)) |x| x.forget(x.ctx, job.request.images);
        h.gpa.free(job.marks);
        job.freeKey();
        const s = &job.stream;
        const stats: Stats = if (job.started) .{ .rounds = s.rounds, .drafted = s.drafted, .accepted = s.accepted, .min_rows = s.min_rows, .loop_period = s.loop_period, .prefill_seconds = if (job.prefilled) |done| @as(f64, @floatFromInt(@as(i64, @intCast(@max(0, done - job.began))))) / 1e9 else null, .telemetry_json = s.telemetry_buf[0..s.telemetry_len] } else .{};
        emit(job, .{ .finished = .{ .reason = reason, .stats = stats, .message = message, .refused = refused } });
        if (job.started) {
            // its output for later requests' copies (a failed add costs them a fallback, nothing else)
            if (h.corpus) |cp| if (reason != .failed) cp.add(s.emitted()) catch {};
            s.deinit(h.gpa);
            job.proposer.deinit();
        }
        h.gpa.destroy(job);
    }

    fn noteDecoded(h: *LaneHost, n: usize) void {
        const now = std.Io.Clock.awake.now(h.io).toNanoseconds();
        h.mutex.lockUncancelable(h.io);
        defer h.mutex.unlock(h.io);
        var keep: usize = 0;
        for (h.decoded.items) |m| {
            if (m.at < now - window_ns) continue;
            h.decoded.items[keep] = m;
            keep += 1;
        }
        h.decoded.shrinkRetainingCapacity(keep);
        h.decoded.append(h.gpa, .{ .at = now, .tokens = n }) catch {};
    }

    /// Cancels queued and admitted jobs named since the last round, taking the names whole so none is lost to memory.
    pub fn takeCancels(h: *LaneHost) void {
        h.lock();
        var ids = h.cancels;
        h.cancels = .empty;
        h.unlock();
        defer ids.deinit(h.gpa);
        for (ids.items) |id| {
            var found: ?*Job = null;
            var admitted = false;
            // only this thread changes `admitted`; the status reader walks it under this lock
            h.lock();
            for (h.queued.items, 0..) |job, i| if (job.id == id) {
                found = h.queued.orderedRemove(i);
                break;
            };
            if (found == null) for (h.admitted.items, 0..) |job, i| if (job.id == id) {
                if (h.filling == job) h.filling = null; // its paused pass: the backend frees what it placed
                found = h.admitted.orderedRemove(i);
                admitted = true;
                break;
            };
            h.unlock();
            const job = found orelse continue;
            if (admitted and job.started and !job.stream.finished) h.core.discard(&job.stream);
            h.finish(job, .cancelled, "", false);
        }
    }

    fn lock(h: *LaneHost) void {
        h.mutex.lockUncancelable(h.io);
    }

    fn unlock(h: *LaneHost) void {
        h.mutex.unlock(h.io);
    }

    /// Prefills the next queued request into a free lane; false when none waits or no lane is free.
    fn admitOne(h: *LaneHost) bool {
        var pair = true;
        while (true) switch (h.admitReady(pair)) {
            .none => return false,
            .handled => return true,
            .declined => pair = false,
        };
    }

    const Admission = enum { none, handled, declined };

    fn admitReady(h: *LaneHost, pair: bool) Admission {
        h.lock();
        if (h.cancels.items.len != 0 or h.queued.items.len == 0 or h.admitted.items.len >= h.info_.lanes) {
            h.unlock();
            return .none;
        }
        if (h.waitsForRoom()) {
            h.unlock();
            return .none;
        }
        if (h.finish_until) |t| {
            if (std.Io.Clock.awake.now(h.io).toNanoseconds() < t and h.nearEnd()) {
                h.unlock();
                return .none;
            }
            h.finish_until = null;
        }
        const at = h.firstReady() orelse {
            h.unlock();
            return .none;
        };
        if (pair and h.info_.prompt_batch and h.core.activeCount() == 0) if (h.pairWith(at, 8)) |other| return h.admitPair(at, other);
        const job = h.queued.orderedRemove(at);
        h.admitted.append(h.gpa, job) catch {
            h.unlock();
            h.finish(job, .failed, "out of memory", false);
            return .handled;
        };
        h.unlock();
        return if (h.admit(job, h.sliceNs())) .handled else .none;
    }

    /// The lock held. Don't skip the serial choice, pair across priorities, or bypass a resumable prefix.
    fn pairWith(h: *LaneHost, at: usize, most: usize) ?usize {
        if (!h.info_.prompt_batch or h.core.backend.vtable.prefill_pair == null or
            h.info_.lanes - h.admitted.items.len < 2 or h.closing or h.cancels.items.len != 0) return null;
        const a = h.queued.items[at];
        if (a.request.prompt.len == 0 or a.request.prompt.len > @min(most, 8) or !h.freshText(a)) return null;
        for (h.queued.items[at + 1 ..], at + 1..) |j, i| {
            const b = j.request;
            if (b.background != a.request.background) break;
            if (b.edited == a.request.edited and j.waits_pass != h.passes and b.prompt.len == a.request.prompt.len and h.freshText(j)) return i;
        }
        return null;
    }

    fn freshText(h: *LaneHost, job: *const Job) bool {
        const r = job.request;
        if (r.images.len != 0 or !job.cacheable()) return false;
        const store = h.cache orelse return true;
        h.cache_lock.lockUncancelable(h.io);
        defer h.cache_lock.unlock(h.io);
        if (store.peekSealed(job.ids(), job.spans, r.chunks) != 0) return false;
        if (store.imprint) |im| if (store.family.vtable.read != null and im.best(job.ids(), r.chunks, store.rules.planned, 0) != null) return false;
        return true;
    }

    /// With the lock held, take both jobs or neither. A pre-frame refusal puts them back in arrival order.
    fn admitPair(h: *LaneHost, at: usize, other: usize) Admission {
        h.admitted.ensureUnusedCapacity(h.gpa, 2) catch {
            h.unlock();
            return .declined;
        };
        const b = h.queued.orderedRemove(other);
        const a = h.queued.orderedRemove(at);
        h.admitted.appendAssumeCapacity(a);
        h.admitted.appendAssumeCapacity(b);
        h.unlock();
        if (h.filling) |j| j.reported();
        const jobs = [_]*Job{ a, b };
        for (jobs) |job| {
            if (h.startStream(job, .{})) |message| {
                _ = h.drop(job, message);
                h.returnPairJob(if (job == a) b else a);
                return .declined;
            }
        }
        const results = h.core.fillPair(&a.stream, &b.stream) catch |err| {
            for (jobs) |j| _ = h.failedPass(j, err);
            return .handled;
        } orelse {
            for (jobs) |j| h.returnPairJob(j);
            return .declined;
        };
        for (jobs, results) |j, result| {
            if (result) |err| {
                _ = h.failedPass(j, err);
            } else _ = h.entered(j, h.filling == null);
        }
        return .handled;
    }

    fn returnPairJob(h: *LaneHost, job: *Job) void {
        h.remove(job);
        if (job.started) {
            job.stream.deinit(h.gpa);
            job.proposer.deinit();
            job.started = false;
            job.began = 0;
        }
        h.lock();
        h.queued.insert(h.gpa, h.placeOf(job), job) catch {
            h.unlock();
            h.finish(job, .failed, "out of memory", false);
            return;
        };
        h.unlock();
    }

    /// Whether the request refused for room still waits (the lock held): until a stream ends, or full_retry.
    fn waitsForRoom(h: *LaneHost) bool {
        const n = h.full_wait orelse return false;
        const active = h.core.activeCount();
        if (active > 0 and active >= n and std.Io.Clock.awake.now(h.io).toNanoseconds() < h.full_retry) return true;
        h.full_wait = null;
        return false;
    }

    /// Between two slices of the paused pass, admit eligible queued prompts one whole pass at a time.
    fn cutIn(h: *LaneHost) void {
        const most = h.info_.fill_cut_in;
        if (most == 0) return;
        const limit = @max(1, h.info_.cutin_group_max);
        var admitted: u32 = 0;
        var pair = true;
        while (true) {
            h.lock();
            if (h.closing or h.cancels.items.len != 0) return h.unlock();
            const at = for (h.queued.items, 0..) |job, i| {
                if (job.waits_pass == h.passes) continue;
                if (job.request.images.len == 0 and h.cutInSize(job.request, job.key) <= most) break i;
            } else h.queued.items.len;
            if (at == h.queued.items.len or h.admitted.items.len >= h.info_.lanes or h.waitsForRoom()) return h.unlock();
            if (pair and limit - admitted >= 2) if (h.pairWith(at, most)) |other| {
                switch (h.admitPair(at, other)) {
                    .handled => admitted += 2,
                    .declined => pair = false,
                    .none => unreachable,
                }
                if (admitted >= limit) return;
                continue;
            };
            const job = h.queued.items[at];
            h.unlock();
            h.filling.?.reported(); // the paused pass restored at its start: this lookup or its keeps may evict that entry
            // the peek picked it; the state the family resumes decides (stale or refused: it reads more, so it waits)
            const read = h.cutInRead(job); // (the family asked without the host lock, as admit's lookup asks it)
            h.lock();
            const i = std.mem.indexOfScalar(*Job, h.queued.items, job) orelse {
                h.unlock();
                continue;
            };
            if (read > most) {
                job.waits_pass = h.passes;
                h.unlock();
                continue;
            }
            _ = h.queued.orderedRemove(i);
            h.admitted.append(h.gpa, job) catch {
                h.unlock();
                return h.finish(job, .failed, "out of memory", false);
            };
            h.unlock();
            if (!h.admit(job, std.math.maxInt(u64))) return;
            admitted += 1;
            if (admitted >= limit) return;
        }
    }

    /// A text cut-in's read: the prompt past the longest state it would resume (peeked: no family call).
    fn cutInSize(h: *LaneHost, r: *const Request, key: ?[]const u32) usize {
        const store = h.cache orelse return r.prompt.len;
        h.cache_lock.lockUncancelable(h.io);
        defer h.cache_lock.unlock(h.io);
        if (key) |ids| return r.prompt.len - store.peekSealed(ids, &.{}, r.chunks);
        return readSize(store, r);
    }

    /// The same past the state the family resumes (findSealed: a stale one leaves the store), on the engine thread.
    fn cutInRead(h: *LaneHost, job: *const Job) usize {
        const r = job.request;
        const store = h.cache orelse return r.prompt.len;
        h.cache_lock.lockUncancelable(h.io);
        defer h.cache_lock.unlock(h.io);
        if (!job.cacheable()) return r.prompt.len;
        const e = store.findSealed(job.ids(), job.spans, r.chunks) orelse return r.prompt.len;
        return r.prompt.len - e.at;
    }

    /// The prompt past the longest state `store` keeps that the request would resume.
    pub fn readSize(store: *const pc.Store, r: *const Request) usize {
        if (r.edited) return r.prompt.len; // no variant key available to this hint
        return r.prompt.len - store.peekSealed(r.prompt, &.{}, r.chunks);
    }

    /// An admitted job's stream and its prompt pass for budget_ns (a whole pass for a cut-in).
    fn admit(h: *LaneHost, job: *Job, budget_ns: u64) bool {
        const r = job.request;
        var reuse: lanes.stream.Reuse = .{};
        // the entry stays alive until the backend restores it: nothing keeps between here and this stream's own pass
        if (h.cache) |store| if (job.cacheable()) if (h.lookup(store, job)) |l| {
            job.entry = l.entry;
            job.kept0 = store.counts.kept;
            job.marks = l.marks;
            reuse = .{ .saved = if (l.entry) |e| e.saved else null, .at = if (l.entry) |e| e.at else 0, .marks = l.marks, .hook = .{ .ptr = job, .at = Job.kept } };
            if (h.reply_rows > 0) {
                reuse.reply_rows = h.reply_rows;
                reuse.reply_hook = .{ .ptr = job, .at = Job.keptReply };
            }
        } else |_| {};
        if (h.startStream(job, reuse)) |message| return h.drop(job, message);
        const cut = h.filling != null;
        if (!cut and h.loneFits(job)) return h.runLone(job, job.began);
        const done = h.core.fillStream(&job.stream, budget_ns, true) catch |e| return h.failedPass(job, e);
        if (!done) {
            if (cut) return h.drop(job, "a cut-in's prompt pass paused");
            h.filling = job;
            h.passes += 1;
            if (h.encoder(r)) |x| x.forget(x.ctx, r.images); // its first slice took the rows (FILL_IMAGES)
            return false;
        }
        return h.entered(job, !cut); // in at its first call: no round ran during it
    }

    fn startStream(h: *LaneHost, job: *Job, reuse: lanes.stream.Reuse) ?[]const u8 {
        const r = job.request;
        job.proposer = lanes.SuffixLookup.init(h.gpa, .{ .min_match = h.min_match, .corpus = h.corpus, .copy_proposer_fixes = h.copy_proposer_fixes }) catch return "the drafter could not start";
        job.stream = lanes.Stream.init(h.gpa, .{
            .edited = r.edited,
            .id = "request",
            .prompt = r.prompt,
            .max_new = r.max_tokens,
            .eos = r.eos,
            .sampling = r.sampling,
            .drafts = r.drafts and (h.info_.base_model == null or (h.info_.ou_accel and r.edited)),
            .proposer = job.proposer.proposer(),
            .stop_check = if (r.stop) |s| .{ .ptr = s.ctx, .check = s.check } else null,
            .cancel_check = .{ .ptr = job, .check = cancelled, .idle = fillIdle },
            .think_budget = r.think_budget,
            .think_close = r.think_close,
            .think_end = if (r.think_end) |t| t else -1,
            .loop_guard = r.loop_guard,
            .loop_novelty = h.loop_novelty,
            .loop_policy = if (h.info_.base_model != null and !r.edited) .off else if (h.core.cfg.recurrent_loop) r.loop_policy else .always,
            .chunks = r.chunks,
            .reuse = reuse,
            .images = r.images,
            .cache_key = job.key orelse &.{},
            .cache_spans = job.spans,
            .structure = r.structure,
        }) catch {
            job.proposer.deinit();
            return "out of memory";
        };
        job.started = true;
        job.began = std.Io.Clock.awake.now(h.io).toNanoseconds();
        return null;
    }

    /// How long a prompt pass reads before the next round: a whole pass when no stream decodes and none may cut in.
    fn sliceNs(h: *LaneHost) u64 {
        const alone = h.core.activeCount() == 0 and h.info_.fill_cut_in == 0;
        if (h.info_.fill_slice_ns == 0 or alone) return std.math.maxInt(u64);
        return h.info_.fill_slice_ns;
    }

    /// The paused pass's next slice (the rest at once when no other stream decodes now).
    fn fillMore(h: *LaneHost, job: *Job) void {
        const done = h.core.fillStream(&job.stream, h.sliceNs(), false) catch |e| {
            h.filling = null;
            _ = h.failedPass(job, e);
            return;
        };
        if (!done) return;
        h.filling = null;
        _ = h.entered(job, false);
    }

    fn failedPass(h: *LaneHost, job: *Job, e: anyerror) bool {
        if (e == error.Cancelled) return h.cancel(job);
        if (e == error.ContextFull and (h.core.activeCount() > 0 or h.filling != null)) return h.requeue(job);
        // a cut-in whose kept state went at its placement (the family refused before any frame): it waits for the pass
        if (e == error.KeptStateLost and h.filling != null and h.filling != job) {
            job.waits_pass = h.passes;
            return h.putBack(job);
        }
        return h.dropWith(job, h.words(e), isRefused(e));
    }

    /// A stream whose prompt is in: its first token out; after a long whole pass, streams near their end go first.
    fn entered(h: *LaneHost, job: *Job, whole: bool) bool {
        h.prefilled(job, job.began);
        const now = std.Io.Clock.awake.now(h.io).toNanoseconds();
        if (whole and now - job.began >= long_pass_ns) {
            h.lock();
            h.finish_until = now + finish_ns;
            h.unlock();
        }
        if (h.deliver(job)) h.remove(job);
        return true;
    }

    /// Whether an admitted stream decodes within finish_left tokens of its max_tokens (the lock held).
    fn nearEnd(h: *LaneHost) bool {
        for (h.admitted.items) |job| if (job.started and !job.stream.finished and job.stream.budgetLeft() <= finish_left) return true;
        return false;
    }

    fn prefilled(h: *LaneHost, job: *Job, began: i96) void {
        const done = std.Io.Clock.awake.now(h.io).toNanoseconds();
        h.lock();
        if (done > began) h.prefill_rate = @as(f64, @floatFromInt(job.request.prompt.len - job.stream.cached)) / (@as(f64, @floatFromInt(done - began)) / 1e9);
        h.prefill_at = done;
        if (h.cache) |store| h.cache_counts = store.counts;
        job.prefilled = done;
        h.unlock();
        job.reported();
        if (h.encoder(job.request)) |x| x.forget(x.ctx, job.request.images); // its prompt pass took the rows
        if (h.cache) |store| store.report(job.request.prompt.len, job.stream.cached, store.counts.kept - job.kept0);
        emit(job, .{ .prefilled = job.stream.cached });
    }

    /// An idle backend driver takes a lone drafted request, including sampling when supported.
    fn loneFits(h: *LaneHost, job: *Job) bool {
        const r = job.request;
        const lone = h.lone orelse return false;
        if ((r.sampling != null and !lone.sampled) or !r.drafts or r.think_budget > 0 or r.loop_guard or r.call != null or r.structure != null) return false;
        h.lock();
        defer h.unlock();
        return h.admitted.items.len == 1 and h.queued.items.len == 0 and h.cancels.items.len == 0 and h.core.activeCount() == 0;
    }

    /// Send lone-driver tokens as they land; arrivals and cancellation return its stream to the lane core.
    fn runLone(h: *LaneHost, job: *Job, began: i96) bool {
        h.lone_job = job;
        job.delivered = 0;
        const lone = h.lone.?;
        const Hooks = struct {
            fn committed(ctx: *anyopaque) void {
                const host: *LaneHost = @ptrCast(@alignCast(ctx));
                const j = host.lone_job.?;
                if (!j.prefill_sent) {
                    j.prefill_sent = true;
                    host.prefilled(j, j.began);
                }
                host.send(j);
                host.noteLive();
            }
            fn yield(ctx: *anyopaque) bool {
                const host: *LaneHost = @ptrCast(@alignCast(ctx));
                host.lock();
                defer host.unlock();
                return host.queued.items.len > 0 or host.cancels.items.len > 0 or host.closing;
            }
        };
        job.began = began;
        const paused = lone.run(lone.ctx, &job.stream, .{ .ctx = h, .committed = Hooks.committed, .yield = Hooks.yield });
        h.lone_job = null;
        const handed = paused catch |e| {
            if (!job.prefill_sent) emit(job, .{ .prefilled = 0 });
            h.remove(job);
            h.finish(job, if (e == error.Cancelled) .cancelled else .failed, if (e == error.Cancelled) "" else h.words(e), e != error.Cancelled and isRefused(e));
            return true;
        };
        if (!job.prefill_sent) h.prefilled(job, began);
        if (handed) {
            h.core.adopt(&job.stream) catch |e| return h.drop(job, @errorName(e));
            h.send(job);
            return true;
        }
        if (h.deliver(job)) h.remove(job);
        return true;
    }

    fn words(h: *const LaneHost, e: anyerror) []const u8 {
        const x = h.explain orelse return @errorName(e);
        return x.text(x.ctx, e) orelse @errorName(e);
    }

    fn isRefused(e: anyerror) bool {
        return switch (e) {
            error.TooManyImageRows,
            error.PromptTooLong,
            error.EmptyPrompt,
            error.BadStructure,
            error.NoStructures,
            error.NeedsTopK,
            error.TooManyCandidates,
            error.BadTopK,
            => true,
            else => false,
        };
    }

    fn drop(h: *LaneHost, job: *Job, message: []const u8) bool {
        return h.dropWith(job, message, false);
    }

    fn dropWith(h: *LaneHost, job: *Job, message: []const u8, refused: bool) bool {
        h.remove(job);
        // A failed admission still owns its lane even if the first token finished the stream.
        if (job.started) h.core.discard(&job.stream);
        h.finish(job, .failed, message, refused);
        return true;
    }

    /// A request whose prompt pass the backend's pool cannot hold while other streams run (error.ContextFull, before
    /// anything of it was placed) goes back to the queue's front and waits until one of them ends, as the Python
    /// lane's window waits, instead of failing, or a second at most (the backend may place it by then). Returns
    /// false: nothing more is admitted now. A cut-in goes back to its place by class and arrival, not to the front.
    fn requeue(h: *LaneHost, job: *Job) bool {
        if (h.putBack(job)) return true;
        h.lock();
        h.full_wait = h.core.activeCount();
        h.full_retry = std.Io.Clock.awake.now(h.io).toNanoseconds() + full_retry_ns;
        h.unlock();
        return false;
    }

    /// An admitted job not begun back to the queue (front, or its place beside a paused pass); true: it ended (memory).
    fn putBack(h: *LaneHost, job: *Job) bool {
        h.remove(job);
        h.core.discard(&job.stream);
        job.entry = null; // nothing was restored: the store keeps the entry for the next lookup
        h.gpa.free(job.marks);
        job.marks = &.{};
        job.stream.deinit(h.gpa);
        job.proposer.deinit();
        job.started = false;
        job.began = 0;
        job.prefilled = null;
        job.delivered = 0;
        job.prefill_sent = false;
        h.lock();
        h.queued.insert(h.gpa, if (h.filling != null) h.placeOf(job) else 0, job) catch {
            h.unlock();
            h.finish(job, .failed, "out of memory", false);
            return true;
        };
        h.unlock();
        return false;
    }

    /// Where a job waits among the queued (the lock held): foreground before background, each in arrival order.
    fn placeOf(h: *const LaneHost, job: *const Job) usize {
        for (h.queued.items, 0..) |q, i| {
            if (q.request.background != job.request.background) {
                if (q.request.background) return i;
            } else if (q.arrival > job.arrival) return i;
        }
        return h.queued.items.len;
    }

    /// A job cancelled in its prompt pass, its lane already released.
    fn cancel(h: *LaneHost, job: *Job) bool {
        h.remove(job);
        h.finish(job, .cancelled, "", false);
        return true;
    }

    fn remove(h: *LaneHost, job: *Job) void {
        h.lock();
        defer h.unlock();
        for (h.admitted.items, 0..) |j, i| if (j == job) {
            _ = h.admitted.orderedRemove(i);
            return;
        };
    }

    fn noteLive(h: *LaneHost) void {
        h.lock();
        defer h.unlock();
        h.live_tokens.clearRetainingCapacity();
        h.live_generated = 0;
        for (h.admitted.items) |job| if (job.started) {
            h.live_tokens.append(h.gpa, @intCast(job.stream.context.items.len)) catch {};
            h.live_generated += @intCast(job.stream.emitted().len);
        };
    }

    fn run(h: *LaneHost) void {
        // decode rounds run since the paused pass's last slice: it reads its next one once fill_rounds decoded
        var rounds: u32 = 0;
        while (true) {
            if (h.core.activeCount() == 0) h.releaseTower(); // before admission and any idle wait (after failAll too)
            h.takeCancels();
            if (h.filling == null) {
                rounds = 0;
                while (h.admitOne()) {}
            } else if (rounds == 0) h.cutIn(); // at most one group per pause, even with extra decode rounds
            h.noteLive();
            if (h.core.activeCount() == 0) h.releaseTower(); // cancels may have ended the last stream: idle free
            h.lock();
            if (h.closing) {
                const left = h.queued.items.len + h.admitted.items.len;
                h.unlock();
                if (left == 0) return h.releaseTower();
                h.closeAll();
                continue;
            }
            // A cancel may have arrived during admission. Take it before starting another GPU round.
            if (h.cancels.items.len != 0) {
                h.unlock();
                continue;
            }
            if (h.core.activeCount() == 0 and h.filling == null) {
                if (h.firstReady() == null or h.admitted.items.len >= h.info_.lanes)
                    h.wake.waitTimeout(h.io, &h.mutex, .{ .duration = .{ .raw = .fromMilliseconds(100), .clock = .awake } }) catch {};
                h.unlock();
                continue;
            }
            h.unlock();
            var stepped = false;
            if (h.core.activeCount() > 0) {
                h.holdTower();
                h.core.step() catch |e| {
                    h.failAll(@errorName(e));
                    continue;
                };
                stepped = true;
                var i: usize = 0;
                while (i < h.admitted.items.len) {
                    const job = h.admitted.items[i];
                    if (job != h.filling and h.deliver(job)) {
                        h.lock();
                        _ = h.admitted.orderedRemove(i);
                        h.unlock();
                    } else i += 1;
                }
                h.sliceTower();
            }
            // the paused pass's next slice: after fill_rounds rounds that decoded, or at once when none does
            if (stepped and h.filling != null) h.takeCancels();
            const job = h.filling orelse {
                rounds = 0;
                continue;
            };
            if (stepped) rounds += 1;
            // fill_rounds_auto: fill_rounds_stream rounds a decoding stream between slices (capped at 8)
            const target: u32 = if (h.info_.fill_rounds_auto)
                @max(h.info_.fill_rounds, @min(8, h.info_.fill_rounds_stream * @as(u32, @intCast(h.core.activeCount()))))
            else
                h.info_.fill_rounds;
            if (stepped and rounds < target) continue;
            rounds = 0;
            h.fillMore(job);
        }
    }

    /// A failed round ends every job it admitted, with the backend's error; the list is taken whole, not copied.
    pub fn failAll(h: *LaneHost, message: []const u8) void {
        h.lock();
        var jobs = h.admitted;
        h.admitted = .empty;
        h.unlock();
        defer jobs.deinit(h.gpa);
        h.core.discardLive();
        // A paused prompt pass owns a lane but has not joined the decode rounds yet.
        if (h.filling) |job| h.core.discard(&job.stream);
        h.filling = null;
        for (jobs.items) |job| h.finish(job, .failed, message, false);
    }

    /// Ends every queued and admitted job cancelled (the cancellations named before it first), copying nothing.
    pub fn closeAll(h: *LaneHost) void {
        h.takeCancels();
        h.filling = null; // (its stream is released with the others)
        h.lock();
        var queued = h.queued;
        h.queued = .empty;
        var admitted = h.admitted;
        h.admitted = .empty;
        h.unlock();
        defer queued.deinit(h.gpa);
        defer admitted.deinit(h.gpa);
        for (admitted.items) |job| {
            if (job.started and !job.stream.finished) h.core.discard(&job.stream);
            h.finish(job, .cancelled, "", false);
        }
        for (queued.items) |job| h.finish(job, .cancelled, "", false);
    }
};

test "a lane host serves the core's own tokens, in order, and cancels between rounds" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2 });
    try host.start();
    defer host.stop();
    const Box = struct {
        mutex: std.Io.Mutex = .init,
        tokens: std.ArrayList(u32) = .empty,
        done: ?Reason = null,
        fn event(ctx: *anyopaque, _: Id, e: *const Event) void {
            const b: *@This() = @ptrCast(@alignCast(ctx));
            b.mutex.lockUncancelable(std.testing.io);
            defer b.mutex.unlock(std.testing.io);
            switch (e.*) {
                .tokens => |t| b.tokens.appendSlice(gpa, t) catch {},
                .finished => |f| b.done = f.reason,
                else => {},
            }
        }
        fn wait(b: *@This()) Reason {
            while (true) {
                b.mutex.lockUncancelable(std.testing.io);
                const d = b.done;
                b.mutex.unlock(std.testing.io);
                if (d) |r| return r;
                std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
            }
        }
    };
    const prompt = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6 };
    var box: Box = .{};
    defer box.tokens.deinit(gpa);
    const request: Request = .{ .prompt = &prompt, .max_tokens = 24 };
    const e = host.engine();
    try e.submit(1, &request, .{ .ctx = &box, .event = Box.event });
    try std.testing.expectEqual(Reason.length, box.wait());
    var history: std.ArrayList(u32) = .empty;
    defer history.deinit(gpa);
    try history.appendSlice(gpa, &prompt);
    for (box.tokens.items) |t| {
        try std.testing.expectEqual(lanes.fake.next(history.items, null, history.items.len), t);
        try history.append(gpa, t);
    }
    try std.testing.expectEqual(@as(usize, 24), box.tokens.items.len);
    var gone: Box = .{};
    defer gone.tokens.deinit(gpa);
    const long: Request = .{ .prompt = &prompt, .max_tokens = 100000 };
    try e.submit(2, &long, .{ .ctx = &gone, .event = Box.event });
    e.cancel(2);
    try std.testing.expectEqual(Reason.cancelled, gone.wait());

    const CancelPrefill = struct {
        engine: Engine,
        id: Id,
        at: usize,

        fn call(ctx: *anyopaque, _: *lanes.Stream, chunk: usize) void {
            const c: *@This() = @ptrCast(@alignCast(ctx));
            if (chunk == c.at) c.engine.cancel(c.id);
        }
    };
    const chunked_prompt = [_]u32{ 8, 6, 7, 5, 3, 0, 9, 2, 1, 4 };
    var chunked: Box = .{};
    defer chunked.tokens.deinit(gpa);
    var prefill_cancel = CancelPrefill{ .engine = e, .id = 3, .at = 2 };
    target.prefill_chunks = 10;
    target.prefill_count = 0;
    target.prefill_hook = CancelPrefill.call;
    target.prefill_hook_ctx = &prefill_cancel;
    const chunked_request: Request = .{ .prompt = &chunked_prompt, .max_tokens = 1 };
    try e.submit(3, &chunked_request, .{ .ctx = &chunked, .event = Box.event });
    try std.testing.expectEqual(Reason.cancelled, chunked.wait());
    try std.testing.expect(target.prefill_count <= 3);
    try std.testing.expectEqual(@as(usize, 0), target.lanes.count()); // its lane released

    // the lone driver's prompt pass (gpu_round.run starts with Backend.opening), cancelled the same way
    const Lone = struct {
        be: lanes.backend.Backend,

        fn run(ctx: *anyopaque, s: *lanes.Stream, _: api.LoneHooks) anyerror!bool {
            const l: *@This() = @ptrCast(@alignCast(ctx));
            _ = try l.be.opening(gpa, s);
            return error.NotCancelled;
        }
    };
    var lone: Box = .{};
    defer lone.tokens.deinit(gpa);
    var lone_driver = Lone{ .be = target.backend() };
    host.lone = .{ .ctx = &lone_driver, .run = Lone.run };
    prefill_cancel.id = 4;
    target.prefill_count = 0;
    try e.submit(4, &chunked_request, .{ .ctx = &lone, .event = Box.event });
    try std.testing.expectEqual(Reason.cancelled, lone.wait());
    try std.testing.expect(target.prefill_count <= 3);
    try std.testing.expectEqual(@as(usize, 0), target.lanes.count());
}

test "a failed admission releases a stream when logging its first-token finish fails" {
    try checkStreamRelease(.admission);
}

test "a failed round releases a stream that finished before its peer failed" {
    try checkStreamRelease(.verify);
}

test "a failed round releases each stream once when logging a later finish fails" {
    try checkStreamRelease(.finish);
}

test "a failed round leaves already released streams alone when logging state fails" {
    try checkStreamRelease(.state);
}

fn checkStreamRelease(failure: enum { admission, verify, finish, state }) !void {
    const Probe = struct {
        done: [4]usize = @splat(0),
        reasons: [4]?Reason = @splat(null),
        releases: usize = 0,
        core: *lanes.Engine,
        fail_log: ?*lanes.events.Log = null,

        fn event(ctx: *anyopaque, id: Id, e: *const Event) void {
            const p: *@This() = @ptrCast(@alignCast(ctx));
            if (e.* == .finished) {
                p.done[id] += 1;
                p.reasons[id] = e.finished.reason;
            }
        }

        fn stop(ctx: *anyopaque, _: []const u32) bool {
            const p: *@This() = @ptrCast(@alignCast(ctx));
            p.core.log = p.fail_log;
            return true;
        }

        fn release(ctx: *anyopaque, s: *lanes.Stream) void {
            const target: *lanes.fake.Fake = @ptrCast(@alignCast(ctx));
            const p: *@This() = @ptrCast(@alignCast(target.prefill_hook_ctx.?));
            p.releases += 1;
            target.backend().release(s);
            if (p.fail_log) |log| p.core.log = log;
        }
    };
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .mtp = true, .speculate = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var vtable = target.backend().vtable.*;
    vtable.release = Probe.release;
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, .{ .ptr = &target, .vtable = &vtable }, clock.clock());
    defer core.deinit();
    var log = lanes.events.Log.init(gpa);
    defer log.deinit();
    var fail_log = lanes.events.Log.init(std.testing.failing_allocator);
    defer fail_log.deinit();
    core.log = &log;
    var probe: Probe = .{ .core = &core };
    target.prefill_hook_ctx = &probe;
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 3 });
    defer host.stop();
    const sink: Sink = .{ .ctx = &probe, .event = Probe.event };
    const short: Request = .{ .prompt = &.{1}, .max_tokens = 2, .drafts = false };
    const long: Request = .{ .prompt = &.{2}, .max_tokens = 8 };
    const jobs: usize = switch (failure) {
        .admission => 1,
        .verify, .state => 2,
        .finish => 3,
    };
    if (failure == .admission) {
        // Switch logs at the first commit, before the stream can join live.
        probe.fail_log = &fail_log;
        const first: Request = .{ .prompt = &.{1}, .max_tokens = 1, .stop = .{ .ctx = &probe, .check = Probe.stop } };
        try host.engine().submit(0, &first, sink);
        try std.testing.expect(host.admitOne());
    } else {
        for (0..jobs) |id| {
            try host.engine().submit(id, if (id == 1) &long else &short, sink);
            try std.testing.expect(host.admitOne());
        }
        if (failure == .verify) {
            // The first stream lands its last pipelined token before the second calls verify.
            target.fail_round.store(true, .release);
            try std.testing.expectError(error.RoundFailed, core.step());
        } else {
            // After the first release the survivor moves up. The next log entry is finish or state.
            probe.fail_log = &fail_log;
            try std.testing.expectError(error.OutOfMemory, core.step());
        }
        try std.testing.expect(host.admitted.items[0].stream.finished);
        try std.testing.expect(!host.admitted.items[1].stream.finished);
        if (failure == .finish) try std.testing.expect(host.admitted.items[2].stream.finished);
        host.failAll("failed round");
    }
    try std.testing.expectEqual(0, core.live.items.len);
    try std.testing.expectEqual(0, core.unread.items.len);
    try std.testing.expectEqual(0, host.admitted.items.len + host.queued.items.len);
    try std.testing.expect(host.filling == null);
    try std.testing.expectEqual(0, target.lanes.count());
    try std.testing.expectEqual(jobs, probe.releases);

    probe.fail_log = null;
    core.log = &log;
    try host.engine().submit(jobs, &short, sink);
    try std.testing.expect(host.admitOne());
    try core.step();
    try std.testing.expect(host.deliver(host.admitted.orderedRemove(0)));
    for (0..jobs + 1) |id| {
        try std.testing.expectEqual(1, probe.done[id]);
        try std.testing.expectEqual(if (id == jobs) Reason.length else Reason.failed, probe.reasons[id].?);
    }
    try std.testing.expectEqual(jobs + 1, probe.releases);
    try std.testing.expectEqual(0, target.lanes.count());
    try std.testing.expectEqual(0, core.live.items.len);
    try std.testing.expectEqual(0, core.unread.items.len);
}

test { _ = @import("lane_host_test.zig"); }
test { _ = @import("lane_host_end_test.zig"); }
test { _ = @import("lane_host_hint_test.zig"); }
test { _ = @import("lane_host_cut_test.zig"); }
test { _ = @import("lane_host_rounds_test.zig"); }
test { _ = @import("lane_host_gate_test.zig"); }
test { _ = @import("lane_host_failed_test.zig"); }

test "the thinking novelty check is on by default and off only with TF_LANES_LOOP_NOVELTY=0" {
    const d = LaneHost.loopNovelty(null, null, null).?;
    try std.testing.expectEqual(@as(u32, 10), d.windows);
    try std.testing.expectEqual(@as(u8, 2), d.pct);
    try std.testing.expect(LaneHost.loopNovelty("1", null, null) != null);
    try std.testing.expect(LaneHost.loopNovelty("0", "4", "5") == null);
    const t = LaneHost.loopNovelty(null, "4", "5").?;
    try std.testing.expect(t.windows == 4 and t.pct == 5);
    const bad = LaneHost.loopNovelty("1", "0", "200").?;
    try std.testing.expect(bad.windows == 10 and bad.pct == 2);
}
