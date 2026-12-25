//! TF_DSV41_CALIB_DIGEST=<repeats> (with a boot measurement): SHA-256 of rank 0's logits over fixed windows, logged.
//! Two boots that print the same lines computed the same bits: every layer, both ranks' partials, 1-16 rows, two slots,
//! and 17-32 rows over four (four replies writing at once). Rank 1's share of the last projection is seen through the
//! tokens the rows pick, hashed with the logits: rank 1 only follows a measurement and logs nothing.

const std = @import("std");
const quiet = @import("builtin").is_test; // a test's stderr is the build runner's channel
const model = @import("cuda_model.zig");
const iface = @import("draft/iface.zig");
const cm = @import("draft/calib_measure.zig");
const partition = @import("partition.zig");
const Allocator = std.mem.Allocator;
const Sha = std.crypto.hash.sha2.Sha256;

const log = std.log.scoped(.dsv41);

/// A window's rows a slot: slot 0, slots 0 and 1, or all four (0: a slot that is not in it).
pub const Case = struct {
    rows: [4]u32,

    pub fn slots(c: Case) usize {
        for (c.rows, 0..) |r, i| if (r == 0) return i;
        return c.rows.len;
    }
    pub fn total(c: Case) u32 {
        return c.rows[0] + c.rows[1] + c.rows[2] + c.rows[3];
    }
};

pub const max_cases = 3 * cm.max_rows;

/// One slot at 1..`rows` rows; with a second slot, r + r and r + (r + 1) rows up to `rows` in all; with four, evenly
/// filled windows of one row past `rows` to twice `rows`, as far as a window may go (`cap`).
pub fn casesOf(buf: *[max_cases]Case, rows: u32, slots: u32, cap: u32) []const Case {
    var n: usize = 0;
    for (1..rows + 1) |r| {
        buf[n] = .{ .rows = .{ @intCast(r), 0, 0, 0 } };
        n += 1;
    }
    if (slots >= 2) for (2..rows + 1) |t| {
        const a: u32 = @intCast(t / 2);
        buf[n] = .{ .rows = .{ a, @as(u32, @intCast(t)) - a, 0, 0 } };
        n += 1;
    };
    if (slots >= 4) for (rows + 1..@min(2 * rows, cap) + 1) |t| {
        const x: u32 = @intCast(t);
        buf[n] = .{ .rows = .{ x / 4, (x + 1) / 4, (x + 2) / 4, (x + 3) / 4 } };
        n += 1;
    };
    return buf[0..n];
}

/// Each case's first digest and how many of its repeats differed from it.
pub const Tally = struct {
    first: [max_cases][Sha.digest_length]u8 = undefined,
    seen: [max_cases]u32 = @splat(0),
    differ: [max_cases]u32 = @splat(0),

    pub fn add(t: *Tally, case: usize, logits: []const u8, picks: []const []const u32) void {
        var d: [Sha.digest_length]u8 = undefined;
        var h = Sha.init(.{});
        h.update(logits);
        for (picks) |p| h.update(std.mem.sliceAsBytes(p));
        h.final(&d);
        if (t.seen[case] == 0) t.first[case] = d else if (!std.mem.eql(u8, &d, &t.first[case])) t.differ[case] += 1;
        t.seen[case] += 1;
    }

    /// The first digests of `n` cases as one, and the repeats that differed over all of them.
    pub fn all(t: *const Tally, n: usize) struct { digest: [Sha.digest_length]u8, differ: u32 } {
        var h = Sha.init(.{});
        var bad: u32 = 0;
        for (t.first[0..n], t.differ[0..n]) |*d, x| {
            h.update(d);
            bad += x;
        }
        return .{ .digest = h.finalResult(), .differ = bad };
    }
};

/// The timed runs are done and their slots still prefilled: the same windows again, untimed, their logits hashed.
pub fn run(gpa: Allocator, m: *model.Model, repeats: u32, lens: []const usize, toks: *const [4][cm.max_rows]u32, rows: u32) !void {
    const f = &m.f;
    const r = f.runner;
    const V: usize = (try partition.share(f.cfg.vocab, f.comm.rank(), f.comm.world())).len;
    var cb: [max_cases]Case = undefined;
    const cases = casesOf(&cb, rows, @intCast(lens.len), try @import("batch.zig").capFromEnv());
    const host = try gpa.alloc(f32, @as(usize, 2 * rows) * V);
    defer gpa.free(host);
    var tally: Tally = .{};
    var chosen: [4][cm.max_rows]u32 = undefined;
    const draws: [cm.max_rows]u64 = @splat(0);
    for (0..repeats) |_| for (cases, 0..) |c, ci| {
        var segs: [4]iface.Segment = undefined;
        var outs: [4][]u32 = undefined;
        for (0..c.slots()) |s| {
            segs[s] = .{ .slot = @intCast(s), .start = lens[s] - 1, .tokens = toks[s][0..c.rows[s]], .parents = null, .draws = draws[0..c.rows[s]], .sampling = null };
            outs[s] = chosen[s][0..c.rows[s]];
        }
        try m.gt.target().window(segs[0..c.slots()], outs[0..c.slots()]);
        const got = host[0 .. @as(usize, c.total()) * V];
        const logits = r.addressOf("w.logits") orelse return error.Unbound;
        try r.stream.synchronize();
        try r.d.check(r.d.api.cuMemcpyDtoH_v2(got.ptr, logits, 4 * got.len), "cuMemcpyDtoH");
        tally.add(ci, std.mem.sliceAsBytes(got), outs[0..c.slots()]);
        for (0..c.slots()) |s| try m.gt.dropWindow(@intCast(s));
    };
    var text: [Sha.digest_length]u8 = undefined;
    var h = Sha.init(.{});
    for (toks[0..lens.len]) |*t| h.update(std.mem.sliceAsBytes(t[0..rows]));
    h.final(&text);
    for (cases, 0..) |c, i| log.info("calib digest: rows {d}+{d}+{d}+{d} logits {x} repeats {d} differ {d}", .{ c.rows[0], c.rows[1], c.rows[2], c.rows[3], &tally.first[i], tally.seen[i], tally.differ[i] });
    const a = tally.all(cases.len);
    log.info("calib digest: all {x} over {d} windows of {d} cases, text {x}", .{ &a.digest, repeats * cases.len, cases.len, text[0..8] });
    if (a.differ > 0 and !quiet) log.err("calib digest: {d} repeats gave other bits than their first run: this build does not repeat itself", .{a.differ});
}

test "calib digest: every total from 1 to 16 rows alone, from 2 over two slots, from 17 to 32 over four, each once" {
    const t = std.testing;
    var b: [max_cases]Case = undefined;
    try t.expectEqual(@as(usize, 16), casesOf(&b, 16, 1, 64).len);
    try t.expectEqual(@as(usize, 31), casesOf(&b, 16, 2, 64).len);
    try t.expectEqual(@as(usize, 31), casesOf(&b, 16, 4, 16).len);
    try t.expectEqual(@as(usize, 35), casesOf(&b, 16, 4, 20).len);
    const cs = casesOf(&b, 16, 4, 64);
    try t.expectEqual(@as(usize, 47), cs.len);
    for (cs[0..16], 1..) |c, r| try t.expectEqual(Case{ .rows = .{ @intCast(r), 0, 0, 0 } }, c);
    for (cs[16..31], 2..) |c, r| {
        try t.expectEqual(@as(u32, @intCast(r)), c.total());
        try t.expectEqual(@as(usize, 2), c.slots());
        try t.expect(c.rows[1] - c.rows[0] <= 1);
    }
    for (cs[31..], 17..) |c, r| {
        try t.expectEqual(@as(u32, @intCast(r)), c.total());
        try t.expectEqual(@as(usize, 4), c.slots());
        try t.expect(c.rows[3] - c.rows[0] <= 1);
    }
}

test "calib digest: one flipped bit in a repeat is counted, and in a first run changes the whole digest" {
    const t = std.testing;
    var x = [_]f32{ 1.0, -0.0, 3.5 };
    var a: Tally = .{};
    a.add(0, std.mem.sliceAsBytes(&x), &.{&.{7}});
    a.add(0, std.mem.sliceAsBytes(&x), &.{&.{7}});
    try t.expectEqual(@as(u32, 0), a.all(1).differ);
    x[1] = 0.0; // equal as numbers, not as bits
    a.add(0, std.mem.sliceAsBytes(&x), &.{&.{7}});
    try t.expectEqual(@as(u32, 1), a.all(1).differ);
    var b: Tally = .{};
    b.add(0, std.mem.sliceAsBytes(&x), &.{&.{7}});
    try t.expect(!std.mem.eql(u8, &a.all(1).digest, &b.all(1).digest));
    b.add(0, std.mem.sliceAsBytes(&x), &.{&.{8}}); // the same logits here, another token picked: the other rank's differ
    try t.expectEqual(@as(u32, 1), b.all(1).differ);
}
