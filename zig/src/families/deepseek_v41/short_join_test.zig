//! Host tests of TF_DSV41_SHORT_JOIN on the real emitter (`zig build test-dsv41-short-join`).
const std = @import("std");
const testing = std.testing;
const block = @import("block.zig");
const bp = @import("block_prefill.zig");
const buffers = @import("buffers.zig");
const calls = @import("block_calls.zig");
const ced = @import("ced.zig");
const check = @import("calls_check.zig");
const fp = @import("forward_prefill.zig");
const short_join = @import("short_join.zig");
const turns = @import("turns.zig");
const group = @import("block_prefill_group.zig");
const Config = @import("config.zig").Config;

const limit: i64 = 1 << 20;
const dense: @import("knob_types.zig").PfDense = .{};

/// The live server's reading of 2026-12-24 with round three's switches, on `rank`.
fn served(rank: u32) block.Options {
    const pages = @divExact(limit, block.Pool.page);
    return .{ .limit = limit, .rope_rows = limit + 2048, .world = 2, .rank = rank, .gm_v2 = .one, .r1 = true, .pfd = &dense, .pfd_join = true, .pf_moe_bf16_y = true, .gm_gu2 = true, .gm_fp8_wide = 4096, .mhc_pf_split = true, .mhc_pf_fused = true, .pf_attn_own = true, .pf_router_own = true, .mhc_site_rows = 512, .attn_pf_cuda = true, .attn_pf_x8 = true, .attn_rms2_cuda = true, .engram_wkv_shard = true, .cuda_fuse_dec = true, .non_bos_guard = true, .index_tp_shard = true, .short_join = 8, .pool = .{ .comp_pages = pages + 1, .ik_pages = pages + 1, .pts = pages, .split = false } };
}

fn widths(a: std.mem.Allocator) !block.Widths {
    var w: block.Widths = .{};
    try check.parseDense(a, &w, @embedFile("fixtures/dense-k2.txt"));
    try check.parseExperts(a, &w, @embedFile("fixtures/expert-k2.txt"));
    for (0..40) |L| try w.gm.put(a, @intCast(L), .{ (1 << 6) | (1 << 8), (1 << 6) | (1 << 8) });
    // our pack keeps Engram's projection as floats
    for ([_][]const u8{ "L1.engram.wkv", "L14.engram.wkv" }) |name| (w.dense.getPtr(name) orelse return error.TestUnexpectedResult).* = 0;
    return w;
}

const all = blk: {
    var x: [40]u32 = undefined;
    for (&x, 0..) |*l, i| l.* = i;
    break :blk x;
};

fn layersOf(cfg: *const Config, part: bp.Part) ![]const u32 {
    const d = try ced.decoderStart(cfg);
    return if (part == .decoder) all[d..] else all[0 .. d + 1];
}

fn ends(x: []const u8, y: []const u8) bool {
    return std.mem.eql(u8, x, y);
}

fn library(c: *const calls.Call) bool {
    return std.mem.startsWith(u8, c.name, "tf_dsv41_plain_bf16.");
}

/// The bits a launch reads its rows in where the launcher chooses by their count (kernels_ops.zig pfdGemm and pfdGemmRotFp8 with
/// TF_DSV41_PF_DENSE_FP8, kernels_replay_experts.zig gateup2 / down2 / rot with TF_DSV41_PF_MOE_FP8); 0: it has no such choice.
fn bits(c: *const calls.Call) u8 {
    if (ends(c.name, "tf_dsv41_pfdense_v1.gemm16")) return 16;
    if (ends(c.name, "tf_dsv41_pfdense_v1.gemm")) return if ((c.args[7].arg.i == 8 or c.args[7].arg.i == 10 or c.args[7].arg.i == 12) and c.args[0].arg.t.shape[0] >= 128) 8 else 16;
    if (std.mem.startsWith(u8, c.name, "tf_dsv41_x3gm_v1.")) {
        const i: usize = if (std.mem.endsWith(u8, c.name, ".rot")) 5 else 0;
        return if (c.args[i].arg.t.shape[0] >= 64) 8 else 16;
    }
    return 0;
}

fn told(comptime f: []const u8, args: anytype, loud: bool) bool {
    if (loud) std.debug.print(f ++ "\n", args);
    return false;
}

/// Whether `run`'s launch does for a piece of `n` rows what `own`, its launch alone, does: the same kernel, the same bits, the same
/// numbers and roles; only row counts are the run's `total`. `whole`: the launch holds every piece's rows.
fn alike(own: *const calls.Call, run: *const calls.Call, n: i64, total: i64, whole: bool, loud: bool) bool {
    const renamed = ends(run.name, "tf_dsv41_pfdense_v1.gemm16") and ends(own.name, "tf_dsv41_pfdense_v1.gemm");
    if (!renamed and !ends(own.name, run.name)) return told("{s} alone, {s} in the run", .{ own.name, run.name }, loud);
    if (bits(own) != bits(run)) return told("{s}: {d} bits alone, {d} in the run ({d} rows of {d})", .{ own.name, bits(own), bits(run), n, total }, loud);
    if (own.args.len != run.args.len) return told("{s}: {d} arguments alone, {d} in the run", .{ own.name, own.args.len, run.args.len }, loud);
    for (own.args, run.args, 0..) |x, y, i| {
        // pfdense's tile (cfg): one sum in one order at each, by its own heuristic's comparison (kernels_shapes.zig: 0 diffs)
        if (i == 9 and std.mem.startsWith(u8, run.name, "tf_dsv41_pfdense_v1.gemm")) continue;
        if (std.meta.activeTag(x.arg) != std.meta.activeTag(y.arg)) return told("{s} argument {d}: another kind", .{ own.name, i }, loud);
        switch (x.arg) {
            .i => |v| if (v != y.arg.i and !(whole and v == n and y.arg.i == total) and !(planeRows(own.name, y.name, i) and v == n and y.arg.i == total) and !rowsTimes(v, y.arg.i, n, total, whole))
                return told("{s} argument {d} {s}: {d} alone, {d} in the run", .{ own.name, i, x.name, v, y.arg.i }, loud),
            .f => |v| if (v != y.arg.f) return told("{s} argument {d}: {d} alone, {d} in the run", .{ own.name, i, v, y.arg.f }, loud),
            .b => |v| if (v != y.arg.b) return told("{s} argument {d} {s}: {} alone, {} in the run", .{ own.name, i, x.name, v, y.arg.b }, loud),
            .t => |t| {
                const u = y.arg.t;
                const rt = role(t);
                if (!ends(rt, role(u)) or t.dt != u.dt or t.shape.len != u.shape.len) return told("{s} argument {d}: {s} alone, {s} in the run", .{ own.name, i, rt, role(u) }, loud);
                for (t.shape, u.shape) |p, q| if (p != q and !rowsTimes(p, q, n, total, whole) and !(whole and passes(rt))) return told("{s} {s}: a side of {d} alone, {d} in the run", .{ own.name, rt, p, q }, loud);
            },
            else => {},
        }
    }
    return true;
}

/// The rows of the attention output's plane, the one number of a piece's own step that is the whole run's.
fn planeRows(name: []const u8, arg: []const u8, i: usize) bool {
    return ends(arg, "OR") or (ends(name, "tf_dsv41_attn_cuda_v1.pf") and i == 16);
}

/// The experts' plan lists passes, as many as its pairs need: a pair's output is of its own input whatever passes there are.
fn passes(name: []const u8) bool {
    // Engram's halves travel at most 256 rows at a time through this buffer: a copy
    if (ends(name, "L.engram.kv_recv")) return true;
    if (!std.mem.startsWith(u8, name, "L.gm.")) return false;
    for ([_][]const u8{ ".pe", ".poff", ".pcnt" }) |x| if (std.mem.endsWith(u8, name, x)) return true;
    return false;
}

/// A side that counts rows, or the pairs of rows and experts.
fn rowsTimes(p: i64, q: i64, n: i64, total: i64, whole: bool) bool {
    return whole and @mod(p, n) == 0 and q == @divExact(p, n) * total;
}

fn role(t: calls.Tensor) []const u8 {
    const r = switch (t.role) {
        .buf => |b| b,
        .weight => |w| w,
        .empty => "",
    };
    return if (ends(r, "w.mpos64")) "w.pos64" else r;
}

fn positions(c: *const calls.Call) bool {
    for ([_][]const u8{ "glue.positions", "glue.mpositions", "glue.pf_seg" }) |x| if (ends(c.name, x)) return true;
    return false;
}

/// What the run does for each piece, call for call, against the piece's own program.
fn asAlone(a: std.mem.Allocator, cfg: *const Config, w: *const block.Widths, run_o: block.Options, spans: []const bp.Span, part: bp.Part, loud: bool) !bool {
    // a piece alone may share its search out between the ranks and gather it (0202): the same rows, so left out of the comparison
    var o = run_o;
    o.index_tp_shard = false;
    // a piece alone of 128 rows and more takes TF_DSV41_ATTN_PF_X8, which leaves the bytes of the launches without it; a run never does (tested below)
    o.attn_pf_x8 = false;
    const layers = try layersOf(cfg, part);
    const run = try bp.emitMulti(a, cfg, w, o, layers, spans, part);
    var total: i64 = 0;
    for (spans) |sp| total += sp.n;
    var row0: i64 = 0;
    for (spans, 0..) |sp, j| {
        defer row0 += sp.n;
        const own = try bp.emitReplay(a, cfg, w, o, layers, sp.n, sp.start, part);
        var at: usize = 0;
        var seg: ?usize = null;
        var nth: usize = 0; // which of a library launch's pieces comes next
        for (run) |*c| {
            if (ends(c.name, "glue.pf_seg")) {
                seg = if (c.args[0].arg.i < 0) null else @intCast(c.args[0].arg.i);
                continue;
            }
            if (positions(c)) continue;
            if (seg) |s| if (s != j) continue;
            var whole = seg == null;
            if (whole and library(c) and run_o.short_join > 0) {
                defer nth = (nth + 1) % spans.len;
                if (nth != j) continue;
                whole = false;
                // its rows of the run's input and output
                for ([_]usize{ 0, 2 }) |i| {
                    const t = c.args[i].arg.t;
                    if (t.offset != row0 * t.stride[0] * bp.size(t.dt)) return told("{s} argument {d} of piece {d}: offset {d}", .{ c.name, i, j, t.offset }, loud);
                }
            }
            while (at < own.len and positions(&own[at])) at += 1;
            if (at == own.len) return told("the run has {s} more than piece {d} alone", .{ c.name, j }, loud);
            if (!alike(&own[at], c, sp.n, total, whole, loud)) return false;
            at += 1;
        }
        while (at < own.len and positions(&own[at])) at += 1;
        if (at != own.len) return told("piece {d} alone has {s} more", .{ j, own[at].name }, loud);
    }
    return true;
}

fn draw(r: std.Random, c: usize, part: bp.Part, out: *[8]bp.Span) []const bp.Span {
    const k = r.intRangeAtMost(usize, 2, 8);
    var total: i64 = 0;
    var n: usize = 0;
    for (out[0..k], 0..) |*sp, i| {
        const rows = if (r.boolean()) short_join.last(c) - r.intRangeAtMost(i64, 0, 3) else r.intRangeAtMost(i64, short_join.classes[c], short_join.last(c));
        if (total + rows > short_join.cap) break;
        const start: i64 = switch (r.uintLessThan(u8, 4)) {
            0 => 0,
            1 => r.intRangeAtMost(i64, 0, 4096),
            2 => r.intRangeAtMost(i64, 0, 200_000),
            else => limit - rows - 1 - r.intRangeAtMost(i64, 0, 64),
        };
        sp.* = .{ .slot = @intCast(i), .start = if (part == .decoder) start else @divFloor(start, 16) * 16, .n = rows };
        total += rows;
        n += 1;
    }
    return out[0..n];
}

test "TF_DSV41_SHORT_JOIN: every row of a run gets the launches its own prompt gets alone, on both ranks" {
    const cfg: Config = .{};
    var prng = std.Random.DefaultPrng.init(509);
    const r = prng.random();
    for ([_]u32{ 0, 1 }) |rank| for ([_]bp.Part{ .encoder, .decoder }) |part| for (0..short_join.classes.len) |c| {
        if (part == .decoder and c > 0) continue;
        for (0..16) |round| {
            var arena = std.heap.ArenaAllocator.init(testing.allocator);
            defer arena.deinit();
            var w = try widths(arena.allocator());
            if (round % 4 == 3) { // weights with 4-bit dense layers (TF_DSV41_PF_DENSE_FP8 at K2 8)
                var it = w.dense.valueIterator();
                while (it.next()) |k2| if (k2.* == 10) {
                    k2.* = 8;
                };
            }
            var out: [8]bp.Span = undefined;
            const spans = draw(r, c, part, &out);
            errdefer std.debug.print("rank {d} {t} class {d}: {any}\n", .{ rank, part, c, spans });
            try testing.expect(try asAlone(arena.allocator(), &cfg, &w, served(rank), spans, part, true));
        }
    };
}

test "TF_DSV41_SHORT_JOIN with TF_DSV41_ATTN_PF_X8: a run's attention stays on the launches without it, a piece alone takes it" {
    const cfg: Config = .{};
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const w = try widths(a);
    var off = served(0);
    off.attn_pf_x8 = false;
    const layers = try layersOf(&cfg, .encoder);
    for (short_join.classes) |n| {
        const spans = [_]bp.Span{ .{ .slot = 0, .start = 0, .n = n }, .{ .slot = 1, .start = 4096, .n = n + 7 } };
        const on = try bp.emitMulti(a, &cfg, &w, served(0), layers, &spans, .encoder);
        const without = try bp.emitMulti(a, &cfg, &w, off, layers, &spans, .encoder);
        try testing.expectEqualDeep(without, on);
        var taken: usize = 0;
        for (try bp.emitReplay(a, &cfg, &w, served(0), layers, n, 0, .encoder)) |c| taken += @intFromBool(ends(c.name, "tf_dsv41_attn_cuda_v1.pf_x8"));
        try testing.expect((taken > 0) == (n >= 128));
    }
}

test "TF_DSV41_SHORT_JOIN: a run that chooses its kernels by its own rows is told, tails in 8 bits first of all" {
    const cfg: Config = .{};
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const w = try widths(a);
    var o = served(0);
    o.short_join = 0; // TF_DSV41_PIECE_RUNS / _REPLAY_RUNS as they are
    const tails = [_]bp.Span{ .{ .slot = 0, .start = 0, .n = 127 }, .{ .slot = 1, .start = 21, .n = 127 } };
    const heads = [_]bp.Span{ .{ .slot = 0, .start = 0, .n = 144 }, .{ .slot = 1, .start = 0, .n = 144 } };
    try testing.expect(!try asAlone(a, &cfg, &w, o, &tails, .decoder, false));
    try testing.expect(!try asAlone(a, &cfg, &w, o, &heads, .encoder, false));
    // and the name alone decides: the same call without its "16" reads other bits
    o.short_join = 8;
    var named: usize = 0;
    for (try bp.emitMulti(a, &cfg, &w, o, try layersOf(&cfg, .decoder), &tails, .decoder)) |c| {
        if (!ends(c.name, "tf_dsv41_pfdense_v1.gemm16")) continue;
        var x = c;
        x.name = "tf_dsv41_pfdense_v1.gemm";
        if (c.args[7].arg.i == 8 or c.args[7].arg.i == 10 or c.args[7].arg.i == 12) try testing.expect(bits(&x) == 8 and bits(&c) == 16);
        named += 1;
    }
    try testing.expect(named > 100);
}

test "TF_DSV41_SHORT_JOIN: pieces of two classes, too short, too long, too many or too many rows are no run" {
    const cfg: Config = .{};
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const w = try widths(a);
    const enc = try layersOf(&cfg, .encoder);
    for ([_][2]i64{ .{ 127, 128 }, .{ 255, 256 }, .{ 144, 32 }, .{ 144, 16 }, .{ 511, 512 }, .{ 512, 512 } }) |p| {
        const sp = [_]bp.Span{ .{ .slot = 0, .start = 0, .n = p[0] }, .{ .slot = 1, .start = 0, .n = p[1] } };
        try testing.expectError(error.Unsupported, bp.emitMulti(a, &cfg, &w, served(0), enc, &sp, .encoder));
    }
    var nine: [9]bp.Span = undefined;
    for (&nine, 0..) |*sp, i| sp.* = .{ .slot = @intCast(i), .start = 0, .n = 144 };
    try testing.expectError(error.Unsupported, bp.emitMulti(a, &cfg, &w, served(0), enc, &nine, .encoder));
    _ = try bp.emitMulti(a, &cfg, &w, served(0), enc, nine[0..8], .encoder);
    for (nine[0..5]) |*sp| sp.n = 500;
    try testing.expectError(error.Unsupported, bp.emitMulti(a, &cfg, &w, served(0), enc, nine[0..5], .encoder));
}

/// The live server's buffer plan (forward_prefill.planPrograms): replay mode, groups of `members`, pictures and their bias on; `turned`: layer turns.
fn planned(a: std.mem.Allocator, cfg: *const Config, w: *const block.Widths, o: block.Options, turned: bool, members: u32) !buffers.Plan {
    var state: fp.State = .{ .mode = .replay, .group = members, .group_fp8 = true, .scores = true };
    if (turned) state.turns.slice_ns = 250 * std.time.ns_per_ms;
    var f = @import("forward.zig").Forward.init(a, cfg, w, o, undefined, undefined);
    f.layers = &all;
    f.prefill_state = &state;
    f.images = true;
    f.image_bias = true;
    var p: buffers.Plan = .{ .a = a };
    try fp.planPrograms(&f, &p, 2048, &all);
    return p;
}

fn bytes(p: *const buffers.Plan) u64 {
    var sum: u64 = 0;
    for (p.sizes.values()) |b| sum += b;
    return sum;
}

test "TF_DSV41_SHORT_JOIN: with pictures and layer turns on, every run's buffers are in the plan, at any lengths and starts, aligned" {
    const cfg: Config = .{};
    var keep = std.heap.ArenaAllocator.init(testing.allocator);
    defer keep.deinit();
    const w = try widths(keep.allocator());
    const st: turns.State = .{ .slice_ns = 1 };
    var prng = std.Random.DefaultPrng.init(1224);
    const r = prng.random();
    for ([_]u32{ 0, 1 }) |rank| {
        const o = served(rank);
        var off = o;
        off.short_join = 0;
        const plan = try planned(keep.allocator(), &cfg, &w, o, true, 4);
        // the plan without the switch holds the runs of TF_DSV41_PIECE_RUNS / _REPLAY_RUNS in their place, which are larger
        const today = try planned(keep.allocator(), &cfg, &w, off, true, 4);
        errdefer std.debug.print("plan: {d} MiB without the switch, {d} with it\n", .{ bytes(&today) >> 20, bytes(&plan) >> 20 });
        try testing.expect(bytes(&plan) <= bytes(&today));
        var missed: usize = 0;
        for ([_]bp.Part{ .encoder, .decoder }) |part| for (0..short_join.classes.len) |c| {
            if (part == .decoder and c > 0) continue;
            for (0..60) |_| {
                var arena = std.heap.ArenaAllocator.init(testing.allocator);
                defer arena.deinit();
                const a = arena.allocator();
                var out: [8]bp.Span = undefined;
                const spans = draw(r, c, part, &out);
                const plain = try bp.emitMulti(a, &cfg, &w, o, try layersOf(&cfg, part), spans, part);
                const cs = if (part == .encoder) try turns.own(&st, a, plain) else plain;
                if (@import("multi_test.zig").misaligned(cs)) |m| {
                    std.debug.print("{s} {s}: offset {d}\n", .{ m.call, m.arg, m.offset });
                    return error.TestMisaligned;
                }
                var need: buffers.Plan = .{ .a = a };
                try need.add(cs);
                for (need.sizes.keys(), need.sizes.values()) |name, b| {
                    errdefer std.debug.print("rank {d} {t} {any}: {s} needs {d} bytes, the plan holds {d}\n", .{ rank, part, spans, name, b, plan.sizes.get(name) orelse 0 });
                    try testing.expect((plan.sizes.get(name) orelse 0) >= b);
                    missed += @intFromBool((today.sizes.get(name) orelse 0) < b);
                }
            }
        };
        try testing.expect(missed > 0); // the check sees a plan without the runs
    }
}

/// Every role of `cs` the forward holds is in `plan` at its size; the workspace's (`ws`) in that.
fn holds(plan: *const buffers.Plan, ws: ?*const buffers.Plan, what: []const u8, rows: i64, cs: []const calls.Call) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var need: buffers.Plan = .{ .a = arena.allocator() };
    try need.add(cs);
    for (need.sizes.keys(), need.sizes.values()) |name, b| {
        const p = if (ws != null and std.mem.indexOf(u8, name, fp.K4.tag) != null) ws.? else plan;
        const have = p.sizes.get(name) orelse 0;
        if (have < b) {
            std.debug.print("{s} of {d} rows: {s} needs {d} bytes, the plan holds {d}\n", .{ what, rows, name, b, have });
            return error.TestBufferTooSmall;
        }
    }
}

test "TF_DSV41_SHORT_JOIN: the plan holds every program that is no run too: groups, pieces, pictures, scores, rewinds, decoder passes" {
    const cfg: Config = .{};
    const scoring = @import("forward_score.zig");
    const seg: i64 = 2048;
    const enc = try layersOf(&cfg, .encoder);
    const dec = try layersOf(&cfg, .decoder);
    for ([_]struct { rank: u32, turned: bool, trace: bool, members: u32 = 4 }{
        .{ .rank = 0, .turned = true, .trace = false },
        .{ .rank = 1, .turned = true, .trace = false },
        .{ .rank = 0, .turned = false, .trace = false },
        .{ .rank = 0, .turned = true, .trace = false, .members = group.max_members }, // TF_DSV41_PF_GROUP=8
        .{ .rank = 1, .turned = true, .trace = false, .members = group.max_members },
        .{ .rank = 1, .turned = false, .trace = false, .members = 6 },
        .{ .rank = 1, .turned = true, .trace = true }, // TF_DSV41_LAYER_HASH without _UPPER: a layer's streams at a group's rows
    }) |v| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const w = try widths(a);
        var o = served(v.rank);
        o.trace = v.trace;
        errdefer std.debug.print("rank {d}, layer turns {}, checksums {}, groups of {d}\n", .{ v.rank, v.turned, v.trace, v.members });
        const plan = try planned(a, &cfg, &w, o, v.turned, v.members);
        const st: turns.State = .{ .slice_ns = if (v.turned) 1 else 0 };
        var ws: buffers.Plan = .{ .a = a };
        const full: [group.max_members]i64 = @splat(seg);
        for ([_]i64{ 0, limit - @as(i64, v.members) * seg - 2 }) |start| try ws.add(try group.emitGroup(a, &cfg, &w, o, true, enc, full[0..v.members], start));
        for ([_]i64{ 256, 1024, 1500, seg }) |last| for (1..v.members) |k| {
            var ta = std.heap.ArenaAllocator.init(testing.allocator);
            defer ta.deinit();
            var rows = full;
            rows[k] = last;
            try holds(&plan, &ws, "a group with a last piece", last, try group.emitGroup(ta.allocator(), &cfg, &w, o, true, enc, rows[0 .. k + 1], 16384));
        };
        for ([_]i64{ 1, 5, 16, 17, 33, 64, 127, 128, 255, 256, 400, 511, 512, 513, 1024, 1025, 1777, 2047, seg }) |n| for ([_]i64{ 0, limit - seg }) |start| {
            var ta = std.heap.ArenaAllocator.init(testing.allocator);
            defer ta.deinit();
            const b = ta.allocator();
            try holds(&plan, null, "a piece", n, try turns.own(&st, b, try bp.emitReplay(b, &cfg, &w, o, enc, n, start, .encoder)));
            try holds(&plan, null, "a rewind", n, try turns.own(&st, b, try bp.emitReplay(b, &cfg, &w, o, enc, n, start, .rewind)));
            try holds(&plan, null, "a scored piece", n, try turns.own(&st, b, try bp.emitReplay(b, &cfg, &w, scoring.segmentOptions(o), enc, n, start, .encoder)));
            var io = o;
            io.image_rows = @max(1, @divFloor(n, 2));
            io.image_keep = true;
            try holds(&plan, null, "a piece with a picture", n, try turns.own(&st, b, try bp.emitReplay(b, &cfg, &w, io, enc, n, start, .encoder)));
            if (n <= ced.keep) try holds(&plan, null, "a decoder pass", n, try bp.emitReplay(b, &cfg, &w, o, dec, n, start, .decoder));
        };
    }
}

test {
    _ = short_join;
}
