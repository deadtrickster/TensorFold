//! TF_DSV41_LAYER_TURNS on the host: a cut segment reads what an uncut one reads; the slices; the renaming and its memory.
const std = @import("std");
const testing = std.testing;
const calls = @import("block_calls.zig");
const buffers = @import("buffers.zig");
const block = @import("block.zig");
const block_prefill = @import("block_prefill.zig");
const rowmode = @import("rowmode.zig");
const dspark_emit = @import("dspark_emit.zig");
const check = @import("calls_check.zig");
const ced = @import("ced.zig");
const turns = @import("turns.zig");
const vals = @import("pfgroup_test.zig");
const Config = @import("config.zig").Config;

const Seen = struct { first: usize, last: usize, bytes: u64, arg: []const u8, call: []const u8 };
const Roles = std.StringArrayHashMapUnmanaged(Seen);

fn note(a: std.mem.Allocator, m: *Roles, at: usize, c: *const calls.Call, name: []const u8, x: calls.Arg) !void {
    switch (x) {
        .list => |l| for (l) |y| try note(a, m, at, c, name, y),
        .t, .opaque_table => |t| if (t.role == .buf) {
            const g = try m.getOrPut(a, t.role.buf);
            if (!g.found_existing) g.value_ptr.* = .{ .first = at, .last = at, .bytes = 0, .arg = name, .call = c.name };
            g.value_ptr.last = at;
            g.value_ptr.bytes = @max(g.value_ptr.bytes, buffers.extent(t));
        },
        else => {},
    }
}

const Shape = struct { cfg: Config = .{}, w: block.Widths = .{}, o: block.Options = undefined, layers: [64]u32 = undefined };

fn served(a: std.mem.Allocator, s: *Shape) !void {
    try check.parseDense(a, &s.w, @embedFile("fixtures/dense-k2.txt"));
    try check.parseExperts(a, &s.w, @embedFile("fixtures/expert-k2.txt"));
    for (0..s.cfg.layers) |L| try s.w.gm.put(a, @intCast(L), .{ (1 << 4) | (1 << 6) | (1 << 8), (1 << 4) | (1 << 10) });
    try s.w.dense.put(a, "dspark.main_proj", try s.w.k2("L40.attn.wkv"));
    const limit: i64 = 1048576;
    const pages = @divExact(limit, block.Pool.page);
    s.o = .{ .world = 2, .rank = 0, .r1 = true, .limit = limit, .rope_rows = limit + 2048, .taps = true, .gm_v2 = .one, .branches = true, .index_budget = 64 << 20 };
    s.o.pool = .{ .comp_pages = pages + 1, .ik_pages = pages + 1, .pts = pages, .split = false, .early = false, .union_cap = 128 << 20 };
    for (s.layers[0..s.cfg.layers], 0..) |*l, i| l.* = @intCast(i);
}

/// Every role a writing round or a drafter pass of 1 to 4 replies names.
fn writing(a: std.mem.Allocator, s: *Shape) !std.StringArrayHashMapUnmanaged(void) {
    var wr: Roles = .empty;
    var ro = s.o;
    ro.rows = true;
    for ([_]i64{ 1, 4, 16, 64 }) |R| for ([_]i64{ 0, s.o.limit - 64 }) |start| {
        const one = try block.emit(a, &s.cfg, &s.w, ro, s.layers[0..s.cfg.layers], R, start, true);
        for (try rowmode.transform(a, one, @intCast(R), .{ .slots = 4, .rmax = 64, .pts = s.o.pool.?.pts })) |*c| for (c.args) |x| try note(a, &wr, 0, c, x.name, x.arg);
    };
    for ([_]i64{ 1, 2, 4 }) |k| for (try dspark_emit.emitPassSlots(a, &s.cfg, &s.w, s.o, 3, k, 4)) |*c| for (c.args) |x| try note(a, &wr, 0, c, x.name, x.arg);
    for ([_]i64{ 1, 16 }) |k| for (try dspark_emit.emitIngest(a, &s.cfg, &s.w, s.o, k, 0)) |*c| for (c.args) |x| try note(a, &wr, 0, c, x.name, x.arg);
    var out: std.StringArrayHashMapUnmanaged(void) = .empty;
    for (wr.keys()) |k| try out.put(a, k, {});
    return out;
}

/// The segments `rows` from `start`, each committed; `cut`: renamed as the switch does and with a writing round at every layer.
fn read(m: *vals.Machine, s: *Shape, rows: []const i64, start: i64, cut: bool, renamed: bool) !void {
    for (try vals.placed(m.a, rows, start, 0)) |at| {
        const cs = try block_prefill.emitReplay(m.a, &s.cfg, &s.w, s.o, &vals.enc, at.n, at.start, .encoder);
        for (if (renamed) try turns.rename(m.a, cs) else cs) |*c| {
            if (cut and c.begin == .layer) try m.round();
            try m.run(c, at, &.{at});
        }
        if (cut) try m.round();
        try vals.commit(m, "w.", at);
    }
}

test "layer turns: a single segment cut at every layer leaves what it leaves uncut, writing rounds over every role they use" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var s: Shape = .{};
    try served(a, &s);
    const pool = block.Pool{ .comp_pages = 4097, .ik_pages = 4097, .pts = 4096, .split = false, .early = false, .union_cap = 128 << 20 };
    // whole mixing, then TF_DSV41_MHC_PF_SPLIT on either rank, with and without its one-pass kernel (which reads this
    // rank's sum where the experts left it, across the cut) and TF_DSV41_PF_ATTN_OWN; TF_DSV41_INDEX_TP_SHARD
    var forms: [8]block.Options = undefined;
    forms[0] = vals.served;
    forms[0].world = 2;
    var k: usize = 1;
    for ([_]u32{ 0, 1 }) |rank| for ([_]bool{ false, true }) |on| {
        forms[k] = vals.halves(vals.served, rank, on, on);
        k += 1;
    };
    forms[5] = vals.halves(vals.served, 1, true, true);
    forms[5].index_tp_shard = true;
    // TF_DSV41_ROUTER_OWN: the picks travel with the experts' input
    forms[6] = vals.routed(vals.halves(vals.served, 0, true, true));
    forms[7] = vals.routed(vals.halves(vals.served, 1, false, true));
    for (&forms) |*o| {
        o.pool = pool;
        o.r1 = true;
        s.o = o.*;
        const used = try writing(a, &s);
        try testing.expect(used.contains("w.x0") and used.count() > 100);
        for ([_]struct { rows: []const i64, start: i64 }{ .{ .rows = &.{ 2048, 2048 }, .start = 0 }, .{ .rows = &.{ 2048, 300 }, .start = 900000 }, .{ .rows = &.{ 1024, 1024, 777 }, .start = 40960 } }) |c| {
            errdefer std.debug.print("split {}, rank {d}, fused {}, shard {}, {d} segments at {d}\n", .{ o.mhc_pf_split, o.rank, o.mhc_pf_fused, o.index_tp_shard, c.rows.len, c.start });
            var one: vals.Machine = .{ .a = a, .rank = o.rank };
            var all: vals.Machine = .{ .a = a, .rank = o.rank, .used = &used };
            var bare: vals.Machine = .{ .a = a, .rank = o.rank, .used = &used };
            try read(&one, &s, c.rows, c.start, false, false);
            try read(&all, &s, c.rows, c.start, true, true);
            try read(&bare, &s, c.rows, c.start, true, false);
            try testing.expect(vals.sameReads(one.log.items, all.log.items, c.rows.len, true));
            var end = c.start;
            for (c.rows) |n| end += n;
            try testing.expectEqual(try one.left(end), try all.left(end));
            // under the forward's own names the same rounds spoil it: the test can tell
            try testing.expect(!vals.sameReads(one.log.items, bare.log.items, c.rows.len, false));
        }
    }
}

test "layer turns: a renamed program is the program but for the names" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var s: Shape = .{};
    try served(a, &s);
    const enc = s.layers[0 .. try ced.decoderStart(&s.cfg) + 1];
    const plain = try block_prefill.emitReplay(a, &s.cfg, &s.w, s.o, enc, 1024, 4096, .encoder);
    var off: turns.State = .{};
    try testing.expectEqual(plain.ptr, (try turns.own(&off, a, plain)).ptr);
    off.slice_ns = 1;
    const cs = try turns.own(&off, a, plain);
    var p: buffers.Plan = .{ .a = a };
    var q: buffers.Plan = .{ .a = a };
    try p.add(plain);
    try q.add(cs);
    try testing.expectEqual(p.sizes.count(), q.sizes.count());
    for (p.sizes.keys(), p.sizes.values()) |k, v| {
        const name = if (turns.crosses(k)) try std.fmt.allocPrint(a, "w." ++ turns.tag ++ "{s}", .{k[2..]}) else k;
        try testing.expectEqual(@as(?u64, v), if (q.sizes.get(name)) |x| @as(?u64, x) else null);
    }
    for (plain, cs) |x, y| try testing.expect(std.mem.eql(u8, x.name, y.name) and x.begin == y.begin and x.args.len == y.args.len and std.meta.eql(x.grid, y.grid));
    var extra: u64 = 0;
    for (q.sizes.keys(), q.sizes.values()) |k, v| if (!p.sizes.contains(k)) {
        extra += v;
    };
    std.debug.print("layer turns: a 1,024-row segment's own names take {d} MiB\n", .{extra >> 20});
    // a workspace's names stay
    try testing.expect(!turns.crosses("w.k4~x0") and !turns.crosses("w.L2.proj") and turns.crosses("w.x0") and !turns.crosses("L.recv.moe"));
}

test "layer turns: slices by the time a piece will take, cuts spread over its layers" {
    var p: turns.Price = .{ .row_ns = 350_000 };
    const ms = std.time.ns_per_ms;
    try testing.expectEqual(@as(usize, 1), p.slices(8192, 0, 21)); // off
    try testing.expectEqual(@as(usize, 1), p.slices(512, 250 * ms, 21)); // 179 ms
    try testing.expectEqual(@as(usize, 3), p.slices(2048, 250 * ms, 21)); // 717 ms
    try testing.expectEqual(@as(usize, 11), p.slices(8192, 250 * ms, 21)); // 2,867 ms
    try testing.expectEqual(@as(usize, 21), p.slices(8192, ms, 21)); // at most a layer a slice
    var last: usize = 0;
    for (1..11) |k| {
        const at = turns.cutLayer(21, 11, k);
        try testing.expect(at > last and at < 21 and at - last <= 2);
        last = at;
    }
    // half the cost seen for long enough is the price
    for (0..64) |_| p.saw(8192 * 175_000 / 21 * 2, 8192, 2, 21);
    try testing.expect(p.row_ns > 174_000 and p.row_ns < 176_100);
}
