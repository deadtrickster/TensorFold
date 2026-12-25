//! TF_DSV41_SHORT_JOIN: short prompts of several chats read in one program, every row by the kernels its own prompt gets alone.

// Read one after another, eight prompts of 150 tokens cost eight encoder passes and eight decoder replays, each of a launch's
// fixed price more than of its rows. The multi-segment runs (block_prefill_emit.zig emitMulti) take several slots' rows in one
// program already, but choose kernels by the whole run's rows, and some of those round otherwise: a dense layer reads in 8 bits
// from 128 rows on, so eight tails of 127 rows, 16 bits each alone, would turn to 8 bits together. Here a run holds pieces of
// one class only, a class being a range of rows over which a piece alone gets the same kernels; the run chooses by its smallest
// piece (Emitter.like), and a library's product, whose kernel follows its shape, stays a launch a piece.
const std = @import("std");
const sys = @import("sys");
const lockstep = @import("lockstep.zig");

pub const Get = *const fn ([]const u8) ?[]const u8;

pub fn setting(get: Get) !bool {
    return sys.environment.value(bool, "TF_DSV41_SHORT_JOIN", get("TF_DSV41_SHORT_JOIN"), false);
}

/// Fewer rows take the split mHC programs and the forward's second streams (32), or the writing kernels (16).
pub const min_rows: i64 = 33;
/// From 512 rows a piece alone is mixed in halves, one a rank (mhc_split.zig), and gains little here.
pub const max_rows: i64 = 511;
/// The most rows of a run: one router launch.
pub const cap: i64 = 2048;
pub const most = 16;

/// The first rows of each class: dense layers in 8 bits from 128, the wide mHC kernels from 256 (block_prefill.zig pf_rows).
pub const classes = [_]i64{ min_rows, 128, 256 };

/// The class of a piece of `n` rows; null: read alone.
pub fn class(n: i64) ?usize {
    if (n < min_rows or n > max_rows) return null;
    var c: usize = 0;
    while (c + 1 < classes.len and n >= classes[c + 1]) c += 1;
    return c;
}

/// The last row count of class `c`.
pub fn last(c: usize) i64 {
    return if (c + 1 < classes.len) classes[c + 1] - 1 else max_rows;
}

/// The rows a run over `spans` chooses its kernels by: its smallest piece's. Pieces of two classes are no run.
pub fn like(spans: anytype) !i64 {
    var least: i64 = max_rows;
    const c = class(spans[0].n) orelse return error.Unsupported;
    for (spans) |sp| {
        if (class(sp.n) != c) return error.Unsupported;
        least = @min(least, sp.n);
    }
    return least;
}

/// The pieces read together with piece `first`: itself, then every later one not `taken` of its class while the rows fit.
/// `rows`: each piece's, 0 for one that is read alone whatever its length. The chosen ones are marked taken.
pub fn gather(rows: []const i64, taken: []bool, first: usize, slots: u32, out: *[most]usize) []const usize {
    std.debug.assert(!taken[first]);
    taken[first] = true;
    out[0] = first;
    const c = class(rows[first]) orelse return out[0..1];
    var n: usize = 1;
    var total = rows[first];
    for (rows[first + 1 ..], first + 1..) |r, i| {
        if (n == @min(most, slots)) break;
        if (taken[i] or class(r) != c or total + r > cap) continue;
        taken[i] = true;
        out[n] = i;
        n += 1;
        total += r;
    }
    return out[0..n];
}

/// A round's pieces, each once: `x.together` reads a run (false: not runnable, nothing has run), `x.alone` one piece. A run that
/// every rank refused before its first launch (`x.refused`: no page free, a kernel missing) is read piece by piece, so only the
/// piece that cannot be read fails. A failure is left at the pieces it belongs to (Piece.failed) and the others go on (`leave`).
pub fn read(x: anytype, list: anytype, rows: []const i64, slots: u32) !void {
    var taken: [most]bool = @splat(false);
    for (0..list.len) |i| {
        if (taken[i]) continue;
        var at: [most]usize = undefined;
        const with = gather(rows, taken[0..list.len], i, slots, &at);
        var run: [most]std.meta.Elem(@TypeOf(list)) = undefined;
        for (with, run[0..with.len]) |j, *q| q.* = list[j];
        if (with.len > 1) {
            if (x.together(run[0..with.len])) |done| {
                if (done) continue;
            } else |err| if (!x.refused(err)) {
                for (run[0..with.len]) |q| try leave(q, err);
                continue;
            }
        }
        for (run[0..with.len]) |q| x.alone(q) catch |err| try leave(q, err);
    }
}

/// `err` is this piece's own; without a place for it the call fails. A fault of a card or the link is nobody's own: it ends the
/// call at once, so that the supervisor hears of it before any further program or word goes out (model_health.zig).
pub fn leave(q: anytype, err: anyerror) !void {
    if (lockstep.isFatal(err)) return err;
    (q.failed orelse return err).* = err;
}

/// The row counts of the largest runs of class `c` for the buffer plan, with at most `slots` pieces and `rows` rows. `padded`:
/// each count one past a multiple of 4, where the pieces' selection counts take the most room (Span.cnt0).
pub fn largest(c: usize, slots: u32, rows: i64, padded: bool, out: *[most]i64) []const i64 {
    const first = if (padded) std.mem.alignForward(i64, classes[c] - 1, 4) + 1 else classes[c];
    const end = if (padded) @divFloor(last(c) - 1, 4) * 4 + 1 else last(c);
    const room = @min(rows, cap);
    const k: i64 = @min(@min(most, @as(i64, slots)), @divFloor(room, first));
    if (k < 1) return out[0..0];
    const step: i64 = if (padded) 4 else 1;
    const even = @min(end, first + @divFloor(@divFloor(room, k) - first, step) * step);
    var left = room - k * even;
    for (out[0..@intCast(k)]) |*n| {
        const more = @min(end - even, @divFloor(left, step) * step);
        const add = @min(more, step);
        n.* = even + add;
        left -= add;
    }
    return out[0..@intCast(k)];
}

test "a piece's class, and the pieces a run holds" {
    const t = std.testing;
    for ([_]i64{ 0, 1, 16, 17, 32, 512, 2048 }) |n| try t.expectEqual(@as(?usize, null), class(n));
    for ([_]i64{ 33, 127 }) |n| try t.expectEqual(@as(?usize, 0), class(n));
    for ([_]i64{ 128, 255 }) |n| try t.expectEqual(@as(?usize, 1), class(n));
    for ([_]i64{ 256, 511 }) |n| try t.expectEqual(@as(?usize, 2), class(n));
    const S = struct { n: i64 };
    try t.expectEqual(@as(i64, 40), try like(&[_]S{ .{ .n = 127 }, .{ .n = 40 } }));
    try t.expectError(error.Unsupported, like(&[_]S{ .{ .n = 127 }, .{ .n = 128 } }));
    try t.expectError(error.Unsupported, like(&[_]S{ .{ .n = 144 }, .{ .n = 16 } }));
}

test "every piece is read once, in runs of one class, none over the rows or the chats a run may hold" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(20261224);
    const r = prng.random();
    for (0..20_000) |_| {
        var rows: [most]i64 = undefined;
        const n = r.intRangeAtMost(usize, 1, most);
        for (rows[0..n]) |*x| x.* = switch (r.uintLessThan(u8, 5)) {
            0 => 0,
            1 => r.intRangeAtMost(i64, 1, 32),
            2 => r.intRangeAtMost(i64, 33, 255),
            3 => r.intRangeAtMost(i64, 256, 511),
            else => r.intRangeAtMost(i64, 512, 8192),
        };
        const slots = r.intRangeAtMost(u32, 2, most);
        var taken: [most]bool = @splat(false);
        var seen: [most]u8 = @splat(0);
        for (0..n) |i| {
            if (taken[i]) continue;
            var out: [most]usize = undefined;
            const g = gather(rows[0..n], taken[0..n], i, slots, &out);
            try t.expectEqual(i, g[0]);
            var total: i64 = 0;
            for (g) |j| {
                seen[j] += 1;
                total += rows[j];
                if (g.len > 1) try t.expectEqual(class(rows[i]).?, class(rows[j]).?);
            }
            if (g.len > 1) try t.expect(total <= cap and g.len <= slots);
        }
        for (seen[0..n]) |s| try t.expectEqual(@as(u8, 1), s);
    }
}

test "the planned runs stay in their class and hold as many rows as any run of it" {
    const t = std.testing;
    for (0..classes.len) |c| for ([_]u32{ 2, 3, 4, 6, 8, 12, 16 }) |slots| for ([_]bool{ false, true }) |padded| {
        var out: [most]i64 = undefined;
        const ns = largest(c, slots, 2048, padded, &out);
        var total: i64 = 0;
        for (ns) |n| {
            try t.expectEqual(c, class(n).?);
            if (padded) try t.expectEqual(@as(i64, 1), @mod(n, 4));
            total += n;
        }
        try t.expect(ns.len <= slots and total <= cap);
        if (!padded) try t.expectEqual(@min(cap, @as(i64, slots) * last(c)), if (total == cap) cap else total);
    };
}

test "a round's failures: each stays with its own piece, a refused run is read piece by piece, the others go on" {
    const t = std.testing;
    const Piece = struct { slot: u32, failed: ?*?anyerror = null };
    const Reader = struct {
        bad: ?u32 = null, // this chat's piece cannot be read alone
        refuse: ?anyerror = null, // what a run says before its first launch
        runs: usize = 0,
        read_: [8]u8 = @splat(0),

        fn together(x: *@This(), run: []const Piece) !bool {
            x.runs += 1;
            if (x.refuse) |e| return e;
            for (run) |q| x.read_[q.slot] += 1;
            return true;
        }
        fn refused(_: *@This(), e: anyerror) bool {
            return e == error.PoolExhausted or e == error.MissingTritonVariant;
        }
        fn alone(x: *@This(), q: Piece) !void {
            if (x.bad == q.slot) return error.Bad;
            x.read_[q.slot] += 1;
        }
    };
    // chats 0, 1 and 3 have short pieces, chat 2 a long one that is read alone
    const rows = [_]i64{ 144, 140, 2048, 150 };
    for ([_]struct { r: Reader, want: [4]?anyerror, read_: [4]u8 }{
        .{ .r = .{}, .want = .{ null, null, null, null }, .read_ = .{ 1, 1, 1, 1 } },
        .{ .r = .{ .bad = 2 }, .want = .{ null, null, error.Bad, null }, .read_ = .{ 1, 1, 0, 1 } },
        .{ .r = .{ .refuse = error.PoolExhausted }, .want = .{ null, null, null, null }, .read_ = .{ 1, 1, 1, 1 } },
        .{ .r = .{ .refuse = error.PoolExhausted, .bad = 1 }, .want = .{ null, error.Bad, null, null }, .read_ = .{ 1, 0, 1, 1 } },
        // a run that broke by a rule of our own, not a fault of a card or the link
        .{ .r = .{ .refuse = error.StashGap }, .want = .{ error.StashGap, error.StashGap, null, error.StashGap }, .read_ = .{ 0, 0, 1, 0 } },
    }) |c| {
        var x = c.r;
        var own: [4]?anyerror = @splat(null);
        var list: [4]Piece = undefined;
        for (&list, &own, 0..) |*q, *e, i| q.* = .{ .slot = @intCast(i), .failed = e };
        try read(&x, @as([]const Piece, &list), &rows, 8);
        try t.expectEqual(@as(usize, 1), x.runs);
        try t.expectEqualSlices(?anyerror, &c.want, &own);
        try t.expectEqualSlices(u8, &c.read_, x.read_[0..4]);
        // a caller that gives no place for a piece's failure hears it as the call's
        for (&list) |*q| q.failed = null;
        var y = c.r;
        var first: ?anyerror = null;
        for (c.want) |e| first = first orelse e;
        if (first) |err| try t.expectError(err, read(&y, @as([]const Piece, &list), &rows, 8)) else try read(&y, @as([]const Piece, &list), &rows, 8);
    }
}

test "a round's failures: a fault of a card or the link ends the call at once, no later piece is read" {
    const t = std.testing;
    const Piece = struct { slot: u32, failed: ?*?anyerror = null };
    const Reader = struct {
        err: anyerror,
        calls: usize = 0,

        fn together(x: *@This(), _: []const Piece) !bool {
            x.calls += 1;
            return x.err;
        }
        fn refused(_: *@This(), _: anyerror) bool {
            return false;
        }
        fn alone(x: *@This(), _: Piece) !void {
            x.calls += 1;
            return x.err;
        }
    };
    // the fault comes in the first call: a run of three (chat 2's long piece is still to read), or a long piece (a run is still to read)
    for ([_]anyerror{ error.CudaFailed, error.PeerFailed, error.PeerClosed, error.Timeout }) |err| for ([_][4]i64{ .{ 144, 140, 2048, 150 }, .{ 2048, 144, 140, 150 } }) |rows| {
        var own: [4]?anyerror = @splat(null);
        var list: [4]Piece = undefined;
        for (&list, &own, 0..) |*q, *e, i| q.* = .{ .slot = @intCast(i), .failed = e };
        var x: Reader = .{ .err = err };
        try t.expectError(err, read(&x, @as([]const Piece, &list), &rows, 8));
        try t.expectEqual(@as(usize, 1), x.calls);
    };
}
