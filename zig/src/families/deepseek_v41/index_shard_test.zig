//! Host tests of TF_DSV41_INDEX_TP_SHARD: the reader, the shares, and the encoder's long-prompt program on both ranks
//! against the whole selection. That a share's rows are the whole's bytes is the device's test.
const std = @import("std");
const testing = std.testing;
const calls = @import("block_calls.zig");
const block = @import("block.zig");
const bp = @import("block_prefill.zig");
const buffers = @import("buffers.zig");
const check = @import("calls_check.zig");
const pk = @import("serve_knobs.zig");
const sel = @import("block_prefill_select.zig");
const Config = @import("config.zig").Config;

const Fake = struct {
    var pairs: []const [2][]const u8 = &.{};
    fn get(name: []const u8) ?[]const u8 {
        for (pairs) |p| if (std.mem.eql(u8, p[0], name)) return p[1];
        return null;
    }
};

test "TF_DSV41_INDEX_TP_SHARD: off unless 1, anything else refused" {
    defer Fake.pairs = &.{};
    Fake.pairs = &.{};
    try testing.expect(!try pk.indexTpShard(&Fake.get));
    for ([_][]const u8{ "0", "", " " }) |v| {
        Fake.pairs = &.{.{ "TF_DSV41_INDEX_TP_SHARD", v }};
        try testing.expect(!try pk.indexTpShard(&Fake.get));
    }
    Fake.pairs = &.{.{ "TF_DSV41_INDEX_TP_SHARD", "1" }};
    try testing.expect(try pk.indexTpShard(&Fake.get));
    for ([_][]const u8{ "yes", "2" }) |v| {
        Fake.pairs = &.{.{ "TF_DSV41_INDEX_TP_SHARD", v }};
        try testing.expectError(error.InvalidEnvironment, pk.indexTpShard(&Fake.get));
    }
}

test "index shares: every row once and in rank order, the gathered rows inside a multiple of 16 a rank" {
    for ([_]i64{ 2, 4 }) |world| {
        var n: i64 = 1;
        while (n <= 4096) : (n += 1) {
            var next: i64 = 0;
            for (0..@intCast(world)) |r| {
                const s = sel.Shard.of(n, world, @intCast(r)) orelse {
                    // under 128 rows, and where equal shares of whole 16s leave the last of 4 ranks none (3 x 48 >= 129-144)
                    try testing.expect(r == 0 and (n < 128 or (world == 4 and n >= 129 and n <= 144)));
                    next = n;
                    break;
                };
                try testing.expectEqual(next, s.lo);
                try testing.expectEqual(@as(i64, @intCast(r)) * s.h, s.lo); // its place in the gathered rows
                try testing.expect(s.hi > s.lo and s.hi - s.lo <= s.h);
                try testing.expect(world * s.h <= std.mem.alignForward(i64, n, 16 * world));
                next = s.hi;
            }
            try testing.expectEqual(n, next);
        }
    }
    try testing.expectEqual(@as(?sel.Shard, null), sel.Shard.of(2048, 1, 0));
}

fn arg(c: calls.Call, name: []const u8) ?calls.Arg {
    for (c.args) |x| if (std.mem.eql(u8, x.name, name)) return x.arg;
    return null;
}

fn isSelect(c: calls.Call) bool {
    for ([_][]const u8{ "_stream", "_stream_pf", "_stream_rb2", "_stream_rb4", "glue.stream_merge", "glue.block_pos", "glue.select_gather" }) |n| if (std.mem.eql(u8, c.name, n)) return true;
    return false;
}

/// A program's calls outside the selections.
fn others(a: std.mem.Allocator, cs: []const calls.Call) ![]calls.Call {
    var rest: std.ArrayList(calls.Call) = .empty;
    for (cs) |c| if (!isSelect(c)) try rest.append(a, c);
    return rest.items;
}

/// What a program should select: rows [lo, hi) of the segment at `start`, gathered from `h` rows a rank (0: no gather).
const Want = struct { start: i64, lo: i64, hi: i64, h: i64 = 0 };

/// The first thing wrong with a program's three selections (layers 2, 8 and 14 past 4,096 keys), null when nothing is.
fn fault(cs: []const calls.Call, want: Want) ?[]const u8 {
    const topk: i64 = (Config{}).index_topk;
    const eql = std.mem.eql;
    var at = want.lo; // the next row a launch should start at
    var done: usize = 0;
    var gathers: usize = 0;
    var placed: ?calls.Call = null; // the last block position set
    var merge: ?[2]i64 = null; // the launch whose rows are not merged yet
    for (cs) |c| {
        if (eql(u8, c.name, "glue.block_pos")) placed = c;
        if (std.mem.startsWith(u8, c.name, "_stream")) {
            const qi = arg(c, "QI").?.t;
            const w = arg(c, "W").?.t;
            const n = if (arg(c, "R")) |r| r.i else c.grid[0];
            if (merge != null or n < 1 or qi.shape[0] != n or w.shape[0] != n) return "rows";
            if (qi.offset != at * qi.stride[0] * 2 or w.offset != at * w.stride[0] * 4) return "rows";
            // the row a block starts at decides the keys it may see
            const pos = arg(c, "POS").?.t.role.buf;
            if (eql(u8, pos, "w.pos")) {
                if (at != 0 or want.h > 0) return "position";
            } else {
                const set = placed orelse return "position";
                if (!eql(u8, set.args[0].arg.t.role.buf, pos) or set.args[1].arg.i != want.start + at) return "position";
            }
            const keys = @divFloor(want.start + at + n, arg(c, "RATIO").?.i);
            if (arg(c, "nsplit").?.i != @import("longpf.zig").splits(keys)) return "keys";
            merge = .{ at, n };
        } else if (eql(u8, c.name, "glue.stream_merge")) {
            const m = merge orelse return "rows";
            merge = null;
            const to = c.args[1].arg.t;
            const first = if (want.h > 0) m[0] - want.lo else m[0];
            if (to.shape[0] != m[1] or to.offset != first * topk * 4) return "destination";
            if (eql(u8, to.role.buf, "L.ix.sel_part") != (want.h > 0)) return "destination";
            at = m[0] + m[1];
            if (at == want.hi) {
                at = want.lo;
                done += 1;
            }
        } else if (eql(u8, c.name, "glue.select_gather")) {
            gathers += 1;
            const from = c.args[0].arg.t;
            const to = c.args[1].arg.t;
            if (at != want.lo or gathers != done or from.shape[0] != want.h or to.shape[0] != 2 * want.h) return "gather";
            if (from.shape[1] != topk or to.shape[1] != topk or from.offset != 0 or to.offset != 0) return "gather";
            if (!eql(u8, from.role.buf, "L.ix.sel_part") or !std.mem.startsWith(u8, to.role.buf, "w.sel")) return "gather";
        }
    }
    if (at != want.lo or merge != null or done != 3) return "rows";
    return if (gathers != if (want.h > 0) done else 0) "gather" else null;
}

/// `cs` with argument `k` of call `i` replaced.
fn with(a: std.mem.Allocator, cs: []const calls.Call, i: usize, k: usize, x: calls.Arg) ![]calls.Call {
    const out = try a.dupe(calls.Call, cs);
    const args = try a.dupe(calls.Named, cs[i].args);
    args[k].arg = x;
    out[i].args = args;
    return out;
}

test "the check on the encoder's selections catches a share's wrong rows, position, keys, place and a missing gather" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    var w: block.Widths = .{};
    try check.parseDense(a, &w, @embedFile("fixtures/dense-k2.txt"));
    try check.parseExperts(a, &w, @embedFile("fixtures/expert-k2.txt"));
    var enc: [21]u32 = undefined;
    for (&enc, 0..) |*l, i| l.* = @intCast(i);
    const start: i64 = 96 * 1024;
    const o: block.Options = .{ .gm_v2 = .one, .world = 2, .rank = 1, .limit = 1 << 20, .rope_rows = (1 << 20) + 2048, .index_budget = 64 << 20, .stream_rb = 2, .index_tp_shard = true };
    const cs = try bp.emitReplay(a, &cfg, &w, o, &enc, 2048, start, .encoder);
    const want: Want = .{ .start = start, .lo = 1024, .hi = 2048, .h = 1024 };
    try testing.expectEqual(@as(?[]const u8, null), fault(cs, want));
    var spoiled: usize = 0;
    for (cs, 0..) |c, i| {
        if (std.mem.eql(u8, c.name, "glue.block_pos")) {
            // the block's place in the share, not in the segment
            try testing.expectEqualStrings("position", fault(try with(a, cs, i, 1, .{ .i = c.args[1].arg.i - want.lo }), want).?);
            spoiled += 1;
        } else if (std.mem.eql(u8, c.name, "_stream_rb2")) {
            for (c.args, 0..) |x, k| {
                if (std.mem.eql(u8, x.name, "QI")) {
                    var t = x.arg.t;
                    t.offset -= want.lo * t.stride[0] * 2; // the other rank's queries
                    try testing.expectEqualStrings("rows", fault(try with(a, cs, i, k, .{ .t = t }), want).?);
                    spoiled += 1;
                } else if (std.mem.eql(u8, x.name, "nsplit")) {
                    try testing.expectEqualStrings("keys", fault(try with(a, cs, i, k, .{ .i = x.arg.i - 1 }), want).?);
                    spoiled += 1;
                }
            }
        } else if (std.mem.eql(u8, c.name, "glue.stream_merge")) {
            var t = c.args[1].arg.t;
            t.offset += want.lo * cfg.index_topk * 4; // the share's rows at the whole's place
            try testing.expectEqualStrings("destination", fault(try with(a, cs, i, 1, .{ .t = t }), want).?);
            spoiled += 1;
        } else if (std.mem.eql(u8, c.name, "glue.select_gather")) {
            const less = try std.mem.concat(a, calls.Call, &.{ cs[0..i], cs[i + 1 ..] });
            try testing.expectEqualStrings("gather", fault(less, want).?);
            spoiled += 1;
        }
    }
    try testing.expect(spoiled >= 3 * 5); // five spoils a selection at least
    try testing.expectEqualStrings("rows", fault(cs, .{ .start = start, .lo = 0, .hi = 1024, .h = 1024 }).?); // the other rank's share
}

test "TF_DSV41_INDEX_TP_SHARD on the encoder: the ranks' rows are the whole's, one gather a selection, all else unchanged" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const cfg: Config = .{};
    var w: block.Widths = .{};
    try check.parseDense(aa, &w, @embedFile("fixtures/dense-k2.txt"));
    try check.parseExperts(aa, &w, @embedFile("fixtures/expert-k2.txt"));
    var enc: [21]u32 = undefined;
    for (&enc, 0..) |*l, i| l.* = @intCast(i);
    const base: block.Options = .{ .gm_v2 = .one, .world = 2, .limit = 1 << 20, .rope_rows = (1 << 20) + 2048, .index_budget = 64 << 20 };
    var plans: [2]buffers.Plan = .{ .{ .a = aa }, .{ .a = aa } };
    var whole: buffers.Plan = .{ .a = aa };
    for ([_]i64{ 0, 2 }) |rb| for ([_]i64{ 2048, 2047, 1041, 512, 129, 128, 127 }) |n| for ([_]i64{ 2 * 4096, 96 * 1024, (1 << 20) - 2048 }) |start| {
        for (0..2) |rank| {
            var o = base;
            o.rank = @intCast(rank);
            o.stream_rb = rb;
            const off_cs = try bp.emitReplay(aa, &cfg, &w, o, &enc, n, start, .encoder);
            try whole.add(off_cs);
            try testing.expectEqual(@as(?[]const u8, null), fault(off_cs, .{ .start = start, .lo = 0, .hi = n }));
            o.index_tp_shard = true;
            const on_cs = try bp.emitReplay(aa, &cfg, &w, o, &enc, n, start, .encoder);
            try plans[rank].add(on_cs);
            const share = sel.Shard.of(n, 2, @intCast(rank)) orelse {
                try testing.expectEqualDeep(off_cs, on_cs);
                continue;
            };
            try testing.expectEqualDeep(try others(aa, off_cs), try others(aa, on_cs)); // every launch and argument outside the selections
            try testing.expectEqual(@as(?[]const u8, null), fault(on_cs, .{ .start = start, .lo = share.lo, .hi = share.hi, .h = share.h }));
        }
    };
    // the ranks plan the same buffers, and none but the share's own grows: the scratch a boot counts stays enough
    try testing.expectEqual(plans[0].sizes.count(), plans[1].sizes.count());
    for (plans[0].sizes.keys(), plans[0].sizes.values()) |k, v| {
        try testing.expectEqual(v, plans[1].sizes.get(k).?);
        if (std.mem.eql(u8, k, "L.ix.sel_part")) {
            try testing.expectEqual(@as(u64, 1024 * 512 * 4), v);
        } else try testing.expect(v <= whole.sizes.get(k).?);
    }
}
