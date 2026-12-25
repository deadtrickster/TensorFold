//! TF_DSV41_BRANCHES / TF_DSV41_MHC_DEFER on the real decode emitter: same launches, order, marks and shared roles.

const std = @import("std");
const calls = @import("block_calls.zig");
const br = @import("branches.zig");

const testing = std.testing;
const block = @import("block.zig");
const check = @import("calls_check.zig");
const rowmode = @import("rowmode.zig");
const Config = @import("config.zig").Config;

test "TF_DSV41_BRANCHES on the decode emitter: the same launches in the same order, the plan's marks, no role shared across the streams but read-only inputs" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w: block.Widths = .{};
    try check.parseDense(a, &w, @embedFile("fixtures/dense-k2.txt"));
    try check.parseExperts(a, &w, @embedFile("fixtures/expert-k2.txt"));
    const cfg: Config = .{};
    var backbone: [40]u32 = undefined;
    for (&backbone, 0..) |*l, i| l.* = @intCast(i);
    var seen: std.StringArrayHashMapUnmanaged(void) = .empty;
    var dseen: std.StringArrayHashMapUnmanaged(void) = .empty;
    for ([_]bool{ false, true }) |r1| for ([_]i64{ 1, 5, 16, 24, 25 }) |n| {
        const o: block.Options = .{ .limit = 8192, .r1 = r1, .expert_topp = 0.85 };
        var ob = o;
        ob.branches = true;
        ob.mhc_defer = r1;
        ob.branch_rows = 24; // the 25-row window stays on one stream
        const off = try block.emit(a, &cfg, &w, o, &backbone, n, 4000, true);
        const on = try block.emit(a, &cfg, &w, ob, &backbone, n, 4000, true);
        try testing.expectEqual(off.len, on.len);
        var sides: usize = 0;
        var forks: usize = 0;
        var joins: usize = 0;
        for (off, on) |x, y| {
            try testing.expectEqualStrings(x.name, y.name);
            try testing.expectEqual(x.args.len, y.args.len);
            try testing.expect(!x.side and !x.fork and !x.join and !x.defer_side and !x.defer_join);
            sides += @intFromBool(y.side);
            forks += @intFromBool(y.fork);
            joins += @intFromBool(y.join);
        }
        // MHC_DEFER: every coefficient launch deferred and joined by the next mHC call, at any window size
        var deferred: usize = 0;
        for (on) |y| {
            if (y.defer_side) {
                deferred += 1;
                try testing.expectEqualStrings("tf_dsv41_mhc_cuda_v1.coef", y.name);
            }
        }
        // the coefficient launch is mhc_cuda's (<= 16 rows; wider windows take Triton's _site, block_wide.zig)
        if (r1 and n <= 16) try testing.expect(deferred >= 2 * backbone.len) else try testing.expectEqual(@as(usize, 0), deferred);
        for (try br.sharedDeferred(a, on)) |role| try dseen.put(a, role, {});
        if (n > ob.branch_rows) {
            try testing.expectEqual(@as(usize, 0), sides + forks + joins);
            continue;
        }
        // a join a layer; index layers fork twice, the others once
        try testing.expectEqual(@as(usize, backbone.len), joins);
        try testing.expect(forks > joins and sides > 2 * joins);
        for (try br.shared(a, on)) |role| try seen.put(a, role, {});
    };
    // read only inside the region (rope, positions, mHC input, q low-rank rows); a new role here fails until reviewed
    const read_only = [_][]const u8{ "s.rope.main", "s.rope.comp", "w.pos", "w.pos64", "w.out", "L.qa", "L.qn" };
    for (seen.keys()) |k| {
        const ok = for (read_only) |r| {
            if (std.mem.eql(u8, r, k)) break true;
        } else false;
        if (!ok) std.debug.print("branches: role {s} touched by both streams in a fork region\n", .{k});
        try testing.expect(ok);
    }
    try testing.expectEqual(@as(usize, 0), dseen.count()); // the deferred coefficients share nothing before their join
}

test "TF_DSV41_MHC_PROJ_DEFER modes 1..5: zero shared deferred roles on backbone and compacted DSpark" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w: block.Widths = .{};
    try check.parseDense(a, &w, @embedFile("fixtures/dense-k2.txt"));
    try check.parseExperts(a, &w, @embedFile("fixtures/expert-k2.txt"));
    const cfg: Config = .{};
    var backbone: [40]u32 = undefined;
    for (&backbone, 0..) |*l, i| l.* = @intCast(i);
    for ([_]u8{ 1, 2, 3, 4, 5, 11, 12, 13, 14, 15 }) |mode| {
        const ob: block.Options = .{ .limit = 8192, .r1 = true, .expert_topp = 0.85, .branches = true, .mhc_defer = true, .coef_late = true, .mhc_proj_defer = mode, .branch_rows = 24 };
        for ([_]i64{ 1, 8, 12, 16 }) |n| {
            const on = try block.emit(a, &cfg, &w, ob, &backbone, n, 4000, true);
            var proj_n: usize = 0;
            for (on) |y| {
                if (y.defer_side) {
                    try testing.expect(!y.side and !y.fork and !y.join and !y.defer_join);
                    if (std.mem.eql(u8, y.name, "tf_dsv41_mhc_cuda_v1.proj_coef")) proj_n += 1;
                }
            }
            try testing.expectEqual(@as(usize, 77), proj_n);
            const shared_d = try br.sharedDeferred(a, on);
            try testing.expectEqual(@as(usize, 0), shared_d.len);
        }
        const ds_compact = try @import("dspark_emit.zig").emitPassSlotsCompact(a, &cfg, &w, ob, 3, 2, 4, 4);
        var ds_proj_n: usize = 0;
        for (ds_compact) |y| {
            if (y.defer_side and std.mem.eql(u8, y.name, "tf_dsv41_mhc_cuda_v1.proj_coef")) ds_proj_n += 1;
        }
        if (mode >= 10) try testing.expectEqual(@as(usize, 0), ds_proj_n) else try testing.expect(ds_proj_n > 0);
        const shared_ds = try br.sharedDeferred(a, ds_compact);
        try testing.expectEqual(@as(usize, 0), shared_ds.len);
    }
    // Verify mhc_proj_min_rows leaves small windows on legacy coef_late with zero shared deferred roles.
    {
        const ob_min: block.Options = .{ .limit = 8192, .r1 = true, .expert_topp = 0.85, .branches = true, .mhc_defer = true, .coef_late = true, .mhc_proj_defer = 14, .mhc_proj_min_rows = 4, .branch_rows = 24 };
        const small = try block.emit(a, &cfg, &w, ob_min, &backbone, 2, 4000, true);
        var proj_small: usize = 0;
        for (small) |y| if (y.defer_side and std.mem.eql(u8, y.name, "tf_dsv41_mhc_cuda_v1.proj_coef")) {
            proj_small += 1;
        };
        try testing.expectEqual(@as(usize, 0), proj_small);
        try testing.expectEqual(@as(usize, 0), (try br.sharedDeferred(a, small)).len);
    }
}

test "TF_DSV41_MHC_DEFER on CED encoder replay: ced_stash joins deferred coefs before reading them" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w: block.Widths = .{};
    try check.parseDense(a, &w, @embedFile("fixtures/dense-k2.txt"));
    try check.parseExperts(a, &w, @embedFile("fixtures/expert-k2.txt"));
    const cfg: Config = .{};
    const dec = try @import("ced.zig").decoderStart(&cfg);
    const enc = try a.alloc(u32, dec + 1);
    for (enc, 0..) |*l, i| {
        l.* = @intCast(i);
        try w.gm.put(a, @intCast(i), .{ (1 << 3) | (1 << 4), (1 << 3) | (1 << 4) });
    }
    for ([_]u8{ 0, 14 }) |proj_mode| {
        const ob: block.Options = .{
            .world = 2,
            .limit = 8192,
            .r1 = true,
            .expert_topp = 0.85,
            .branches = true,
            .mhc_defer = true,
            .coef_late = true,
            .mhc_proj_defer = proj_mode,
            .mhc_proj_min_rows = 6,
            .branch_rows = 24,
        };
        for ([_]i64{ 1, 6, 12, 16 }) |n| {
            const cs = try @import("block_prefill.zig").emitReplay(a, &cfg, &w, ob, enc, n, 4000, .encoder);
            const shared_d = try br.sharedDeferred(a, cs);
            try testing.expectEqual(@as(usize, 0), shared_d.len);
            var saw_stash = false;
            for (cs) |c| if (std.mem.eql(u8, c.name, "glue.ced_stash")) {
                try testing.expect(c.defer_join);
                saw_stash = true;
            };
            try testing.expect(saw_stash);
        }
    }
}

test "TF_DSV41_SEARCH_FIRST: the same launches in another order, the search behind keys and query, and nothing written on one stream while the other uses it" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w: block.Widths = .{};
    try check.parseDense(a, &w, @embedFile("fixtures/dense-k2.txt"));
    try check.parseExperts(a, &w, @embedFile("fixtures/expert-k2.txt"));
    const cfg: Config = .{};
    const float = try @import("float_linear.zig").floatWidths(a, &cfg, &w); // as served: the compressor's products are plain ones
    var backbone: [40]u32 = undefined;
    for (&backbone, 0..) |*l, i| l.* = @intCast(i);
    // the served set of the decode's streams; 8,000 rows in: every index layer searches
    var o: block.Options = .{ .world = 2, .limit = 1 << 20, .rope_rows = 1 << 20, .r1 = true, .expert_topp = 0.85, .index_bound = true, .branches = true, .branch_rows = 64, .mhc_defer = true, .mhc_proj_defer = 14, .mhc_proj_min_rows = 2, .pool = .{ .pts = 512, .comp_pages = 512, .ik_pages = 512 } };
    var layers: usize = 0;
    for (backbone) |L| layers += @intFromBool(cfg.mode(L) == .full);
    try testing.expectEqual(@as(usize, 4), layers);
    for ([_]i64{ 1, 2, 5, 12, 16, 24 }) |n| {
        o.search_first = false;
        const off = try block.emit(a, &cfg, &float, o, &backbone, n, 8000, true);
        o.search_first = true;
        const on = try block.emit(a, &cfg, &float, o, &backbone, n, 8000, true);
        // the same launches with the same arguments, each as often
        try testing.expectEqual(off.len, on.len);
        const used = try a.alloc(bool, on.len);
        @memset(used, false);
        for (off) |x| {
            const at = for (on, 0..) |y, i| {
                if (!used[i] and std.mem.eql(u8, x.name, y.name) and std.meta.eql(x.grid, y.grid) and sameArgs(x.args, y.args)) break i;
            } else return error.LaunchMissing;
            used[at] = true;
        }
        // a search reads its keys, its query and its head weights: each is written before it, on its own stream or behind its fork
        var searches: usize = 0;
        for (on, 0..) |y, i| if (y.side and std.mem.startsWith(u8, y.name, "_scores")) {
            searches += 1;
            const fork = lastWhere(on[0 .. i + 1], struct {
                fn f(c: calls.Call) bool {
                    return c.fork;
                }
            }.f).?;
            for ([_][]const u8{ "L.qi", "L.ix_w" }) |role| {
                const made = lastUse(on[0..i], role).?;
                try testing.expect(on[made].side or made < fork);
            }
        };
        try testing.expect(searches >= 8);
        var stores: usize = 0;
        for (on) |y| stores += @intFromBool(y.wait == 1 and std.mem.eql(u8, y.name, "_kv_store") and !y.side);
        try testing.expectEqual(layers, stores);
        // read only wherever both streams touch them
        const read_only = [_][]const u8{ "s.rope.main", "s.rope.comp", "s.kv.pt", "w.pos", "w.pos64", "w.out", "L.qa", "L.qn" };
        for (try br.shared(a, on)) |k| {
            const ok = for (read_only) |x| {
                if (std.mem.eql(u8, x, k)) break true;
            } else false;
            if (!ok) std.debug.print("search first, {d} rows: role {s} touched by both streams in a fork region\n", .{ n, k });
            try testing.expect(ok);
        }
        try testing.expectEqual(@as(usize, 0), (try br.sharedDeferred(a, on)).len);
    }
    // a compressor fused with wq_a cannot leave the main stream: said, not passed over
    try testing.expectError(error.SearchFirstNeedsFloatCompressor, block.emit(a, &cfg, &w, o, &backbone, 5, 8000, true));
}

fn sameArgs(x: []const calls.Named, y: []const calls.Named) bool {
    if (x.len != y.len) return false;
    for (x, y) |p, q| if (!std.mem.eql(u8, p.name, q.name) or !sameArg(p.arg, q.arg)) return false;
    return true;
}

fn sameArg(x: calls.Arg, y: calls.Arg) bool {
    if (std.meta.activeTag(x) != std.meta.activeTag(y)) return false;
    return switch (x) {
        .i => |v| v == y.i,
        .f => |v| v == y.f,
        .b => |v| v == y.b,
        .none => true,
        .list => |v| v.len == y.list.len and for (v, y.list) |p, q| {
            if (!sameArg(p, q)) break false;
        } else true,
        .t => |v| sameTensor(v, y.t),
        .opaque_table => |v| sameTensor(v, y.opaque_table),
    };
}

fn sameTensor(x: calls.Tensor, y: calls.Tensor) bool {
    if (std.meta.activeTag(x.role) != std.meta.activeTag(y.role) or x.dt != y.dt or x.offset != y.offset) return false;
    if (!std.mem.eql(i64, x.shape, y.shape) or !std.mem.eql(i64, x.stride, y.stride)) return false;
    return switch (x.role) {
        .empty => true,
        inline else => |v, tag| std.mem.eql(u8, v, @field(y.role, @tagName(tag))),
    };
}

fn lastWhere(cs: []const calls.Call, f: *const fn (calls.Call) bool) ?usize {
    var i = cs.len;
    while (i > 0) {
        i -= 1;
        if (f(cs[i])) return i;
    }
    return null;
}

/// The last call of `cs` with `role` among its tensors.
fn lastUse(cs: []const calls.Call, role: []const u8) ?usize {
    var i = cs.len;
    while (i > 0) {
        i -= 1;
        for (cs[i].args) |x| if (x.arg == .t and x.arg.t.role == .buf and std.mem.eql(u8, x.arg.t.role.buf, role)) return i;
    }
    return null;
}
