//! A scored prompt (TF_DSV41_PROMPT_LOGPROBS, `prompt_logprobs`): the logits of every prompt row, by the prompt's own path.
//!
//! An ordinary prompt never computes them: its segments run the encoder (the layers below CED's decoder, and the
//! decoder's first attention site and compressor) and the decoder replays only the last `ced.keep` rows. A scored
//! prompt runs those same segments, with the same kernels at the same row counts; each segment's stash also keeps the
//! entering rows of all its rows aside, and the decoder's replay program then runs over them `ced.keep` rows at a time,
//! with the head behind it. One difference to `finish`: a row's window is its true 128 positions, not cut at the
//! replay's first row, since the rows before it went through the decoder too.
//! The last piece's rows are what `finish` needs again, so the slot ends as after an ordinary prompt.

const std = @import("std");
const cuda = @import("cuda");
const calls = @import("block_calls.zig");
const run = @import("run.zig");
const block = @import("block.zig");
const block_prefill = @import("block_prefill.zig");
const longpf = @import("longpf.zig");
const ced = @import("ced.zig");
const Config = @import("config.zig").Config;
const Forward = @import("forward.zig").Forward;
const pf = @import("forward_prefill.zig");
const pf_glue = @import("forward_prefill_glue.zig");
const lp = @import("logprob_gpu.zig");
const pipe = @import("logprob_pipe.zig");
const Row = @import("lanes").logprob.Row;

/// [op, total, offset, ids...]: op_prefill's frames for a scored prompt piece; every rank runs the same slices.
pub const op: i64 = 69;

/// Rows of logits brought to the host at a time (rank 0: 32 x 129,280 fp32, 17 MB), scored by `threads` of them.
const gather_rows: u32 = 32;
const threads = 8;

/// Tokens a writing window scores (TF_DSV41_PROMPT_LOGPROBS_WRITE): a reply's round, its last token and two guesses.
pub const written_rows: u32 = 3;

/// The first row that is scored as a reply is written, of a prompt whose rows [0, last) are read: its last `rows`, when
/// the prompt has at least four times as many; else `last` (none), so a short text is scored as read.
pub fn writtenFrom(last: u64, rows: u32) u64 {
    return if (rows == 0 or last < 4 * @as(u64, rows)) last else last - rows;
}

/// A decoder pass over prompt rows [r0, r0 + m); `aside`: its entering rows come from the segment's, else the stash.
pub const Slice = struct { r0: u64, m: u32, aside: bool };

/// The next pass of a segment that ends at `end`, the rows before `done` scored: `keep` new rows from the segment, or,
/// when fewer are left, the last `keep` rows before `end` from the stash as `finish` replays them (the rows before
/// `done` run again, unscored). So every pass has the replay's row count, or starts at row 0.
pub fn sliceOf(done: u64, end: u64) Slice {
    if (end - done >= ced.keep) return .{ .r0 = done, .m = ced.keep, .aside = true };
    const t = ced.tailOf(end);
    return .{ .r0 = t.r0, .m = t.m, .aside = false };
}

/// CED's decoder replay of rows [start, start + n) with the head over every row, each row's window its own 128 positions.
pub fn emit(a: std.mem.Allocator, cfg: *const Config, w: *const block.Widths, o: block.Options, layers: []const u32, n: i64, start: i64) ![]calls.Call {
    const cs = try block_prefill.emitDecoderHead(a, cfg, w, o, layers, n, start);
    // the replay's fourth argument cuts every window at the pass's first row
    if (!std.mem.eql(u8, cs[0].name, "glue.positions") or cs[0].args.len != 4) return error.BadGlue;
    cs[0].args = cs[0].args[0..3];
    return cs;
}

/// The options of a scored prompt's segments: whole mixing. Under TF_DSV41_MHC_PF_SPLIT a rank holds its own half of the
/// entering rows and the other's last `ced.ring` alone (mhc_sync_tail), while the decoder's passes here read every row.
/// Split and whole mixing leave the same bytes, so a score is the split server's too.
pub fn segmentOptions(o: block.Options) block.Options {
    var x = o;
    x.mhc_pf_split = false;
    return x;
}

/// The bytes of one row in each of `ced.roles`: streams, normed input, pre, post, comb.
pub fn rowBytes(hidden: u32) [ced.roles.len]u64 {
    const D: u64 = hidden;
    return .{ 4 * D * 2, D * 2, 4 * 4, 4 * 4, 16 * 4 };
}

/// One scored call on this rank: the segment's entering rows kept aside, and rank 0's sink.
pub const Pass = struct {
    sink: ?*const lp.Sink,
    aside: cuda.DeviceBuffer,
    /// rows the buffer holds, and the first position of the segment in it
    cap: u64,
    base: u64 = 0,
    rows: u64 = 0,
    /// the running decoder pass loads its rows from here, not from the stash
    loading: bool = false,
    /// rank 0's first refused row (a logit that is not finite): kept until the pass ends, since the other ranks run on
    failed: ?anyerror = null,

    fn address(p: *const Pass, bytes: *const [ced.roles.len]u64, role: usize, row: u64) u64 {
        var at: u64 = 0;
        for (bytes[0..role]) |b| at += b * p.cap;
        return p.aside.ptr + at + row * bytes[role];
    }

    /// glue ced_stash: all the segment's entering rows (`x`: the program's tensors, in `ced.roles` order), or, for a
    /// pass that loads from here, the rows of [start, start + n) back.
    pub fn copy(p: *Pass, r: *run.Runner, hidden: u32, x: []const calls.Named, start: u64, n: u64, store: bool) !void {
        const bytes = rowBytes(hidden);
        if (store) {
            if (n > p.cap) return error.BadGlue;
            p.base = start;
            p.rows = n;
        } else if (start < p.base or start + n > p.base + p.rows) return error.StashGap;
        for (x[0..ced.roles.len], bytes, 0..) |y, b, j| {
            const t = y.arg.t;
            if (pf_glue.dim(t, 1) * @import("buffers.zig").dtSize(t.dt) != b or pf_glue.ld(t) != pf_glue.dim(t, 1) or pf_glue.dim(t, 0) != n) return error.BadGlue;
            const here = p.address(&bytes, j, start - p.base);
            const there = try r.tensorAddr(t);
            if (store) try pf_glue.copy(r, here, there, n * b) else try pf_glue.copy(r, there, here, n * b);
        }
    }
};

/// The prompt piece `ids` from the slot's position with every row scored; rank 0 names a `sink`, a follower none.
pub fn prefill(f: *Forward, ids: []const u32, sink: ?*const lp.Sink) !void {
    const st = pf.state(f);
    if (!st.scores or st.mode != .replay) return error.LogprobsUnsupported;
    if (ids.len == 0) return;
    if (sink) |s| {
        if (f.slot.pos + ids.len + 1 > s.ids.len) return error.LogprobRow; // each row is scored against the token after it
        try s.rows.ensureUnusedCapacity(s.gpa, ids.len);
    }
    var bytes: u64 = 0;
    for (rowBytes(f.cfg.hidden)) |b| bytes += b;
    const cap = @min(ids.len, pf.segmentRows(f));
    var pass: Pass = .{ .sink = sink, .aside = try cuda.DeviceBuffer.alloc(f.runner.d, cap * bytes), .cap = cap };
    defer pass.aside.free();
    st.score = &pass;
    defer st.score = null;
    try f.promptAs(op, ids);
    try f.runner.stream.synchronize(); // the aside goes back: nothing in flight reads it
    if (pass.failed) |e| return e;
}

/// After a segment's encoder pass over rows [start, start + ids.len): the decoder and the head over all of them.
pub fn segment(f: *Forward, pass: *Pass, start: u64, ids: []const u32) !void {
    const end = start + ids.len;
    if (f.slot.pending != null or f.slot.pos != end) return error.BadWindow;
    var done = start;
    while (done < end) {
        const s = sliceOf(done, end);
        try decode(f, pass, s, if (s.aside) ids[@intCast(s.r0 - start)..][0..s.m] else null);
        while (done < s.r0 + s.m) {
            const n: u32 = @intCast(@min(gather_rows, s.r0 + s.m - done));
            f.last_rows = s.m;
            try lp.capture(f, @intCast(done - s.r0), n);
            if (pass.sink) |k| if (pass.failed == null) {
                scoreRows(&f.logprobs.captured, k.ids[@intCast(done + 1)..][0..n], k.k, k.rows.addManyAsSliceAssumeCapacity(n)) catch |e| {
                    pass.failed = e;
                };
            };
            done += n;
        }
    }
    f.last_rows = 0;
}

/// The captured rows 0.. scored for `next`, a share of them a thread (a row is 129,280 exponentials).
fn scoreRows(c: *const pipe.Capture, next: []const u32, k: u8, out: []Row) !void {
    const Share = struct {
        fn run(cap: *const pipe.Capture, ids: []const u32, k_: u8, to: []Row, first: usize, err: *?anyerror) void {
            var i = first;
            while (i < ids.len) : (i += threads) to[i] = cap.row(i, ids[i], k_) catch |e| {
                err.* = e;
                return;
            };
        }
    };
    var errs: [threads]?anyerror = @splat(null);
    {
        var ts: [threads - 1]std.Thread = undefined;
        var n: usize = 0;
        defer for (ts[0..n]) |t| t.join();
        while (n < ts.len and n + 1 < next.len) : (n += 1) ts[n] = try std.Thread.spawn(.{}, Share.run, .{ c, next, k, out, n + 1, &errs[n + 1] });
        Share.run(c, next, k, out, 0, &errs[0]);
    }
    for (errs) |e| if (e) |x| return x;
}

/// One decoder pass with the head (forward_prefill_finish.finish's run); the slot's position does not move.
fn decode(f: *Forward, pass: *Pass, s: Slice, own: ?[]const u32) !void {
    const st = pf.state(f);
    var sa = std.heap.ArenaAllocator.init(f.gpa);
    defer sa.deinit();
    const a = sa.allocator();
    const ids = own orelse blk: {
        if (!f.slot.ced.covers(s.r0, s.r0 + s.m)) return error.StashGap;
        f.slot.ced.tail(s.r0, s.r0 + s.m, st.tail_ids[0..s.m]);
        break :blk st.tail_ids[0..s.m];
    };
    const layers = try pf.decoderLayers(f, try f.backbone(a));
    const cs = try emit(a, f.cfg, f.widths, @import("image_opts.zig").segmentOptions(f, ids), layers, s.m, @intCast(s.r0));
    f.ids = ids;
    f.slot.pending = .{ .start = s.r0, .n = s.m };
    defer f.slot.pending = null;
    pass.loading = s.aside;
    defer pass.loading = false;
    st.layers = layers;
    st.moe = 0;
    f.runner.glue = .{ .ctx = f, .run = pf_glue.glueFn };
    try longpf.window(&st.long, f.gpa, f.runner, f.kv, s.r0, cs);
}

test "scored prompt: rows scored by several threads equal the rows scored one by one, and a refused row is an error" {
    const t = std.testing;
    const vocab = 7;
    for ([_]usize{ 1, 2, 7, 8, 9, 32 }) |n| {
        var c: pipe.Capture = .{ .vocab = vocab };
        defer c.deinit(t.allocator);
        var next: [32]u32 = undefined;
        for (0..n * vocab) |i| try c.values.append(t.allocator, @floatFromInt((i * 37) % 11));
        for (next[0..n], 0..) |*x, i| x.* = @intCast((i * 5) % vocab);
        var got: [32]Row = undefined;
        try scoreRows(&c, next[0..n], 2, got[0..n]);
        for (got[0..n], next[0..n], 0..) |g, id, i| {
            const w = try pipe.score(c.values.items[i * vocab ..][0..vocab], id, 2);
            try t.expectEqual([3]u32{ w.token, @bitCast(w.logprob), w.rank }, [3]u32{ g.token, @bitCast(g.logprob), g.rank });
            try t.expectEqualSlices(u32, w.ids[0..w.count], g.ids[0..g.count]);
            try t.expectEqualSlices(f32, w.logprobs[0..w.count], g.logprobs[0..g.count]);
        }
        c.values.items[(n - 1) * vocab] = std.math.nan(f32);
        try t.expectError(error.NonFiniteLogit, scoreRows(&c, next[0..n], 2, got[0..n]));
    }
}

test "scored prompt: which rows are scored as written" {
    const t = std.testing;
    try t.expectEqual(@as(u64, 32_000), writtenFrom(32_000, 0)); // off: none
    try t.expectEqual(@as(u64, 29_952), writtenFrom(32_000, 2048));
    try t.expectEqual(@as(u64, 6144), writtenFrom(8192, 2048)); // from four times as many rows on
    try t.expectEqual(@as(u64, 8191), writtenFrom(8191, 2048));
    try t.expectEqual(@as(u64, 0), writtenFrom(0, 2048));
}

test "scored prompt: every row once, in passes of the replay's 127 rows or from row 0" {
    const t = std.testing;
    // hand-worked: a 300-row prompt read as one segment: 0..127, 127..254, then rows 173..300 again for the last 46
    try t.expectEqual(Slice{ .r0 = 0, .m = 127, .aside = true }, sliceOf(0, 300));
    try t.expectEqual(Slice{ .r0 = 127, .m = 127, .aside = true }, sliceOf(127, 300));
    try t.expectEqual(Slice{ .r0 = 173, .m = 127, .aside = false }, sliceOf(254, 300));
    // a short prompt: one pass from row 0; its next piece reaches back into it
    try t.expectEqual(Slice{ .r0 = 0, .m = 40, .aside = false }, sliceOf(0, 40));
    try t.expectEqual(Slice{ .r0 = 0, .m = 90, .aside = false }, sliceOf(40, 90));
    for ([_][2]u64{ .{ 0, 1 }, .{ 0, 2048 }, .{ 2048, 4096 }, .{ 4096, 4101 }, .{ 30_720, 32_767 } }) |x| {
        var done = x[0];
        while (done < x[1]) {
            const s = sliceOf(done, x[1]);
            try t.expect(s.r0 <= done and s.r0 + s.m > done and s.r0 + s.m <= x[1]);
            try t.expect(s.m == ced.keep or s.r0 == 0);
            // from the segment only rows of it; from the stash only its last `ring` rows
            try t.expect(if (s.aside) s.r0 >= x[0] else s.r0 + s.m == x[1] and s.m <= ced.ring);
            done = s.r0 + s.m;
        }
        try t.expectEqual(x[1], done);
    }
    // hidden 5,120: 51,296 bytes a row, 105 MB for a 2,048-row segment
    var sum: u64 = 0;
    for (rowBytes(5120)) |b| sum += b;
    try t.expectEqual(@as(u64, 51_296), sum);
}
