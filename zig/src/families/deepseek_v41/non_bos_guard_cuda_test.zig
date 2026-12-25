//! Host tests of TF_DSV41_NON_BOS_GUARD's CUDA half; those of the port come from ashhart/TensorFold bff83f21cb (Apache-2.0).
const std = @import("std");
const t = std.testing;
const adapter = @import("cuda_non_bos_guard.zig");
const block = @import("block.zig");
const calls = @import("block_calls.zig");

fn widths(a: std.mem.Allocator) !block.Widths {
    var w: block.Widths = .{};
    try @import("widths_listing.zig").parseDense(a, &w, @embedFile("fixtures/dense-k2.txt"));
    try @import("widths_listing.zig").parseExperts(a, &w, @embedFile("fixtures/expert-k2.txt"));
    return w;
}

test "non-BOS CUDA: uploaded pair keeps every original byte and excludes drafts and image biases" {
    var source: [384]f32 align(16) = @splat(0.25);
    var out: [768]f32 align(16) = undefined;
    var key: [96]u8 = undefined;
    var n: @import("named.zig").Named = .{ .name = "L15.moe.bias", .kind = .f32, .shape = .{ 384, 1, 1, 1 }, .rank = 1, .bytes = std.mem.sliceAsBytes(&source) };
    const guarded = (try adapter.bias(n, &out, &key)).?;
    try t.expectEqualStrings("L15.moe.bias.non_bos", guarded.name);
    try t.expectEqualSlices(u8, n.bytes, guarded.bytes[0..n.bytes.len]);
    try t.expectEqual(@as(f32, -10000), out[384 + 355]);
    try t.expectEqual(@as(f32, 0.25), source[355]);
    for ([_][]const u8{ "L0.moe.bias", "L40.moe.bias", "L15.moe.bias_vl", "mtp.gate.bias" }) |name| {
        n.name = name;
        try t.expectEqual(@as(?@import("named.zig").Named, null), try adapter.bias(n, &out, &key));
    }
}

test "non-BOS CUDA: real decode calls retain the off ABI, guard reads live graph positions, draft stays off" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: @import("config.zig").Config = .{};
    var w = try widths(a);
    for ([_]i64{ 0, 7 }) |start| for ([_]bool{ false, true }) |enabled| {
        const cs = try block.emit(a, &cfg, &w, .{ .non_bos_guard = enabled }, &.{15}, 3, start, false);
        var found = false;
        for (cs) |c| if (std.mem.startsWith(u8, c.name, "tf_dsv41_router_gemv_v2.route")) {
            found = true;
            try t.expectEqualStrings(if (enabled) "tf_dsv41_router_gemv_v2.route_guard" else "tf_dsv41_router_gemv_v2.route", c.name);
            try t.expectEqualStrings(if (enabled) "L15.moe.bias.non_bos" else "L15.moe.bias", c.args[2].arg.t.role.weight);
            if (enabled) {
                try t.expectEqual(@as(usize, 24), c.args.len);
                try t.expectEqualStrings("w.pos64", c.args[adapter.position_arg].arg.t.role.buf);
                const transformed = try @import("rowmode.zig").transform(a, &.{c}, 3, .{ .slots = 2, .rmax = 16, .pts = 8 });
                try t.expectEqualStrings("s.rows.tab", transformed[0].args[adapter.position_arg].arg.t.role.buf);
                try t.expectEqual(@as(usize, @intCast(transformed[0].args[adapter.position_arg].arg.t.offset)), @import("rowtab.zig").colOffset(.pos, 16));
            }
        };
        try t.expect(found);
    };
    var e: block.Emitter = .{ .a = a, .cfg = &cfg, .w = &w, .o = .{ .non_bos_guard = true }, .n = 3, .start = 0 };
    try e.ext("tf_dsv41_router_gemv_v2.route", &.{.{ .i = 40 }});
    try adapter.route(&e, 40, "w.pos64", 0);
    try t.expectEqualStrings("tf_dsv41_router_gemv_v2.route", e.out.items[0].name);
    try t.expectEqual(@as(usize, 1), e.out.items[0].args.len);
}

test "non-BOS CUDA: prompt chunks and compacted text have the correct position role and offset" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: @import("config.zig").Config = .{};
    const w: block.Widths = .{};
    for ([_][]const u8{ "w.pos64", "w.mpos64", "w.guard.text_pos" }) |role| {
        var e: block.Emitter = .{ .a = a, .cfg = &cfg, .w = &w, .o = .{ .non_bos_guard = true }, .n = 3000, .start = 0 };
        const x = try e.buf("w.out", .{}, .bf16, &.{ 952, cfg.hidden });
        const b = try e.weight("L15.moe.bias", .{}, .f32, &.{384});
        var args: [20]calls.Arg = @splat(.{ .i = 0 });
        args[0] = x;
        args[2] = b;
        try e.ext("tf_dsv41_router_gemv_v2.route", &args);
        try adapter.route(&e, 15, role, 2048);
        const pos = e.out.items[0].args[adapter.position_arg].arg.t;
        try t.expectEqualStrings(role, pos.role.buf);
        try t.expectEqual(@as(i64, 2048 * 8), pos.offset);
        try t.expectEqual(@as(i64, 952), pos.shape[0]);
    }
}

fn uploadLifetime(a: std.mem.Allocator) !void {
    const mock = @import("load_mock.zig");
    var driver = mock.init();
    var source: [384]f32 align(16) = @splat(0.25);
    var b: @import("named.zig").Builder = .{ .gpa = a, .io = t.io, .pack = undefined };
    // Borrow a stack tensor here; the builder's owning deinit is not used.
    defer b.out.deinit(a);
    try b.out.append(a, .{ .name = "L15.moe.bias", .kind = .f32, .shape = .{ 384, 1, 1, 1 }, .rank = 1, .bytes = std.mem.sliceAsBytes(&source) });
    var w: @import("cuda_weights.zig").Weights = .{ .gpa = a, .non_bos_guard = true, .pair_stacks = false };
    defer {
        w.close() catch unreachable;
        t.expectEqual(mock.allocated, mock.freed) catch unreachable;
        t.expectEqual(@as(usize, 0), mock.double_free) catch unreachable;
        t.expectEqual(@as(usize, 0), mock.early_free) catch unreachable;
    }
    try w.upload(&driver, &b);
    try t.expect(w.get("L15.moe.bias") != null);
    try t.expect(w.get("L15.moe.bias.non_bos") != null);
    try t.expectEqual(@as(usize, 2), w.bufs.items.len);
    try t.expectEqual(@as(usize, 3 * 384 * 4), w.bytes);
}

test "non-BOS CUDA: bias buffers drain and free on every host allocation failure" {
    try t.checkAllAllocationFailures(t.allocator, uploadLifetime, .{});
}

test "non-BOS CUDA: image compaction keeps absolute text positions across prompt chunks" {
    const Fake = struct {
        gpa: std.mem.Allocator = t.allocator,
        ids: []const u32,
        slot: struct { pending: ?struct { start: u64 } },
        values: [4]i64 = @splat(-1),
        count: usize = 0,
        pub fn upload(f: *@This(), destination: u64, bytes: []const u8) !void {
            try t.expectEqual(@as(u64, 256), destination);
            f.count = bytes.len / 8;
            @memcpy(std.mem.sliceAsBytes(f.values[0..f.count]), bytes);
        }
    };
    const v = @import("image_opts.zig").VBASE;
    for ([_]u64{ 0, 17, 2048 }) |start| {
        const ids = [_]u32{ 5, v, v + 1, 6 };
        const before = ids;
        var f: Fake = .{ .ids = &ids, .slot = .{ .pending = .{ .start = start } } };
        try adapter.textPositions(&f, 256);
        try t.expectEqual(@as(usize, 2), f.count);
        try t.expectEqualSlices(i64, &.{ @intCast(start), @intCast(start + 3) }, f.values[0..f.count]);
        try t.expectEqualSlices(u32, &before, &ids);
    }
    var leading_image: Fake = .{ .ids = &.{ v, 5, 6 }, .slot = .{ .pending = .{ .start = 0 } } };
    try adapter.textPositions(&leading_image, 256);
    try t.expectEqualSlices(i64, &.{ 1, 2 }, leading_image.values[0..leading_image.count]);
}

/// The backbone layer a route call serves, from its gate's name ("L15.moe.gate"); null for a drafter's block.
fn layerOf(c: calls.Call) !u32 {
    const w = c.args[1].arg.t.role.weight;
    return std.fmt.parseInt(u32, w[1..std.mem.indexOfScalar(u8, w, '.').?], 10);
}

const guard = @import("non_bos_guard.zig");

/// `on` is `off` call for call, but for the guarded layers' text routes: the pair of biases and each row's position.
fn onlyRoutes(off: []const calls.Call, on: []const calls.Call, pos_role: []const u8) !usize {
    const rg = @import("dsv41_kernels").ops.rg;
    try t.expectEqual(off.len, on.len);
    var seen: usize = 0;
    var first_row: i64 = 0;
    var at: ?u32 = null;
    for (off, on) |x, y| {
        const is_route = std.mem.eql(u8, x.name, "tf_dsv41_router_gemv_v2.route");
        if (!is_route or !guard.affected(try layerOf(x))) {
            try t.expectEqualDeep(x, y);
            continue;
        }
        const L = try layerOf(x);
        if (at != L) first_row = 0; // a layer's launches of router_chunk rows follow each other
        at = L;
        seen += 1;
        try t.expectEqualStrings("tf_dsv41_router_gemv_v2.route_guard", y.name);
        try t.expectEqual(@as(usize, 24), y.args.len);
        for (x.args, y.args[0..x.args.len], 0..) |p, q, i| if (i != 2) try t.expectEqualDeep(p, q);
        const b = y.args[2].arg.t;
        try t.expect(std.mem.startsWith(u8, b.role.weight, x.args[2].arg.t.role.weight) and std.mem.endsWith(u8, b.role.weight, ".moe.bias.non_bos"));
        const rows = x.args[0].arg.t.shape[0];
        const pos = y.args[adapter.position_arg].arg.t;
        try t.expectEqualStrings(pos_role, pos.role.buf);
        try t.expectEqual(rows, pos.shape[0]);
        try t.expectEqual(first_row * 8, pos.offset);
        first_row += rows;
        // the drafter's anchor_stride (22) stays 0: no row of the backbone is held back from the prune
        try t.expectEqual(@as(i64, 0), y.args[22].arg.i);
        // the guard's image holds this launch's kernel
        const rt: u32 = @intCast(y.args[10].arg.i);
        const nw: u32 = @intCast(y.args[11].arg.i);
        const ew: u32 = @intCast(y.args[12].arg.i);
        var held = false;
        for (rg.narrow_extra) |c| held = held or (ew == 0 and c[0] == rt and c[1] == nw);
        const tile = std.mem.indexOfScalar(u32, &rg.rts, rt) != null;
        held = held or (ew == 0 and tile and std.mem.indexOfScalar(u32, &rg.narrow, nw) != null);
        for (rg.wide) |c| held = held or (tile and c[0] == nw and c[1] == ew);
        try t.expect(held);
    }
    return seen;
}

test "non-BOS CUDA: every program, writing and prompt, changes in the 19 layers' text routes and nowhere else" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const cfg: @import("config.zig").Config = .{};
    const bp = @import("block_prefill.zig");
    var w = try widths(arena.allocator());
    for (0..40) |L| try w.gm.put(arena.allocator(), @intCast(L), .{ (1 << 3) | (1 << 4), (1 << 3) | (1 << 4) });
    // layer 15's kind and its neighbours: guarded 15, 16, 18; not 14, 17, 19
    const layers = [_]u32{ 14, 15, 16, 17, 18, 19 };
    for ([_]bool{ false, true }) |r1| {
        const base: block.Options = .{ .limit = 1 << 14, .rope_rows = (1 << 14) + 4096, .r1 = r1, .expert_topp = if (r1) 0.9 else null };
        var set = base;
        set.non_bos_guard = true;
        for ([_]i64{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 24, 33, 64 }) |n| for ([_]i64{ 0, 9 }) |start| {
            const a = arena.allocator();
            try t.expectEqual(@as(usize, 3), try onlyRoutes(try block.emit(a, &cfg, &w, base, &layers, n, start, false), try block.emit(a, &cfg, &w, set, &layers, n, start, false), "w.pos64"));
        };
        for ([_]i64{ 1, 5, 16, 17, 127, 512, 2048 }) |n| {
            const a = arena.allocator();
            try t.expectEqual(@as(usize, 3), try onlyRoutes(try bp.emitPrefill(a, &cfg, &w, base, &layers, n, 0, false), try bp.emitPrefill(a, &cfg, &w, set, &layers, n, 0, false), "w.pos64"));
        }
        // a 4,096-row piece: two launches a layer, the second from row 2,048
        var four = base;
        four.pf4k = true;
        four.gm_v2 = .one;
        four.prefill_rows = 4096;
        var four_on = four;
        four_on.non_bos_guard = true;
        const a = arena.allocator();
        try t.expectEqual(@as(usize, 6), try onlyRoutes(try bp.emitPrefill(a, &cfg, &w, four, &layers, 4096, 0, false), try bp.emitPrefill(a, &cfg, &w, four_on, &layers, 4096, 0, false), "w.pos64"));
        // two prompts in one run: each row's own position
        const lower = [_]u32{ 14, 15, 16, 17, 18, 19, 20 }; // ends at the replay's first layer, before that layer's MoE
        const spans = [_]bp.Span{ .{ .slot = 0, .n = 200, .start = 0 }, .{ .slot = 1, .n = 300, .start = 0 } };
        try t.expectEqual(@as(usize, 3), try onlyRoutes(try bp.emitMulti(a, &cfg, &w, base, &lower, &spans, .encoder), try bp.emitMulti(a, &cfg, &w, set, &lower, &spans, .encoder), "w.mpos64"));
        // the upper layers' replay of a prompt's last rows
        const upper = [_]u32{ 20, 21, 32, 37, 38 };
        try t.expectEqual(@as(usize, 3), try onlyRoutes(try bp.emitReplay(a, &cfg, &w, base, &upper, 128, 0, .decoder), try bp.emitReplay(a, &cfg, &w, set, &upper, 128, 0, .decoder), "w.pos64"));
    }
}

test "non-BOS CUDA: the drafter's blocks keep every argument, its anchor stride included" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: @import("config.zig").Config = .{};
    const ds = @import("dspark_emit.zig");
    const w = try widths(a);
    var o: block.Options = .{ .r1 = true, .expert_topp = 0.9, .ds_expert_topp = 0.8, .ds_expert_topp_mode = 3 };
    const off = try ds.emitPassSlots(a, &cfg, &w, o, 12, 2, 2);
    o.non_bos_guard = true;
    const on = try ds.emitPassSlots(a, &cfg, &w, o, 12, 2, 2);
    try t.expectEqualDeep(off, on);
    var anchored: usize = 0;
    for (on) |c| if (std.mem.eql(u8, c.name, "tf_dsv41_router_gemv_v2.route") and c.args.len == 23) {
        anchored += 1;
    };
    try t.expect(anchored > 0); // the 23-argument route upstream's port would have read as a guarded one
}

test "non-BOS CUDA: a start refuses gates that are not DeepSeek's, and a start that checked none or only some" {
    const rows = try t.allocator.alignedAlloc(u8, .@"16", 384 * 5120 * 2);
    defer t.allocator.free(rows);
    @memset(rows, 0);
    var n: @import("named.zig").Named = .{ .name = "L15.moe.gate", .kind = .bf16, .shape = .{ 384, 5120, 1, 1 }, .rank = 2, .bytes = rows };
    var seen: guard.Checked = .none;
    try t.expectError(error.NonBosGuardOtherWeights, adapter.gate(n, &seen));
    try t.expectEqual(guard.Checked.none, seen);
    n.name = "L14.moe.gate"; // no guarded layer: not read
    try adapter.gate(n, &seen);
    try t.expectEqual(guard.Checked.none, seen);
    try t.expectEqual(@as(?guard.Rows, null), try adapter.complete(false, .none));
    try t.expectError(error.NonBosGuardGatesNotChecked, adapter.complete(true, .none));
    for (guard.gates) |g| {
        try t.expectError(error.NonBosGuardGatesNotChecked, adapter.complete(true, seen));
        try seen.see(g.layer, g.published);
    }
    try t.expectEqual(@as(?guard.Rows, .published), try adapter.complete(true, seen));
}

test "non-BOS CUDA: in a group of a prompt's pieces every member's routes read the positions its own rotary step reads" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: @import("config.zig").Config = .{};
    const group = @import("block_prefill_group.zig");
    var w = try widths(a);
    for (0..40) |L| try w.gm.put(a, @intCast(L), .{ (1 << 3) | (1 << 4), (1 << 3) | (1 << 4) });
    var enc: [21]u32 = undefined;
    for (&enc, 0..) |*x, i| x.* = @intCast(i);
    var o: block.Options = .{ .gm_v2 = .one, .branches = true, .limit = 1 << 20, .rope_rows = (1 << 20) + 2048, .index_budget = 64 << 20, .taps = true, .mhc_site_rows = 512, .stream_rb = 2, .cuda_fuse_dec = true }; // pfgroup_test.zig served
    const off = try group.emitGroup(a, &cfg, &w, o, false, &enc, &.{ 2048, 2048, 2048, 2048 }, 0);
    o.non_bos_guard = true;
    const on = try group.emitGroup(a, &cfg, &w, o, false, &enc, &.{ 2048, 2048, 2048, 2048 }, 0);
    try t.expectEqual(off.len, on.len);
    var guarded: [4]usize = @splat(0);
    for (off, on) |x, y| {
        const route = std.mem.eql(u8, x.name, "tf_dsv41_router_gemv_v2.route");
        if (!route or !guard.affected(try layerOf(x))) {
            try t.expectEqualDeep(x, y);
            continue;
        }
        try t.expectEqualStrings("tf_dsv41_router_gemv_v2.route_guard", y.name);
        // the member's own copy, written by its own "positions" step
        const want = try group.memberRole(a, "w.pos64", y.member);
        try t.expectEqualStrings(want, y.args[adapter.position_arg].arg.t.role.buf);
        var written = false;
        for (on) |c| if (std.mem.eql(u8, c.name, "glue.positions") and c.member == y.member) {
            written = std.mem.eql(u8, want, c.args[1].arg.t.role.buf);
        };
        try t.expect(written);
        guarded[y.member] += 1;
    }
    for (guarded) |n| try t.expectEqual(@as(usize, 3), n); // layers 15, 16, 18; 20's experts run in the replay
}

/// Every guarded text route of a program, and whether the last "image_split" before it fills the very buffer it reads.
fn splitFeedsRoutes(cs: []const calls.Call) !struct { routes: usize, fed: usize } {
    var routes: usize = 0;
    var fed: usize = 0;
    var filled: ?[]const u8 = null;
    for (cs) |c| {
        if (std.mem.eql(u8, c.name, "glue.image_split")) filled = if (c.args.len > 3) c.args[3].arg.t.role.buf else null;
        if (!std.mem.startsWith(u8, c.name, "tf_dsv41_router_gemv_v2.route")) continue;
        const b = c.args[2].arg.t.role.weight;
        if (std.mem.indexOf(u8, b, "bias_vl") != null or !guard.affected(try layerOf(c))) continue;
        try t.expectEqualStrings("tf_dsv41_router_gemv_v2.route_guard", c.name);
        routes += 1;
        fed += @intFromBool(filled != null and std.mem.eql(u8, filled.?, c.args[adapter.position_arg].arg.t.role.buf));
    }
    return .{ .routes = routes, .fed = fed };
}

test "non-BOS CUDA: a prompt with pictures fills the positions its text routes read, whatever its roles are called" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: @import("config.zig").Config = .{};
    const bp = @import("block_prefill.zig");
    var w = try widths(a);
    for (0..40) |L| try w.gm.put(a, @intCast(L), .{ (1 << 3) | (1 << 4), (1 << 3) | (1 << 4) });
    var enc: [21]u32 = undefined;
    for (&enc, 0..) |*x, i| x.* = @intCast(i);
    const o: block.Options = .{ .gm_v2 = .one, .branches = true, .limit = 1 << 20, .rope_rows = (1 << 20) + 2048, .index_budget = 64 << 20, .taps = true, .non_bos_guard = true, .image_keep = true, .image_rows = 700 };
    for ([_]i64{ 0, 4096 }) |start| {
        const plain = try bp.emitReplay(a, &cfg, &w, o, &enc, 2048, start, .encoder);
        const forms = [_][]const calls.Call{ plain, try @import("turns.zig").rename(a, plain), try bp.ownCalls(a, plain, "k4~") };
        for (forms) |cs| {
            const got = try splitFeedsRoutes(cs);
            try t.expectEqual(@as(usize, 3), got.routes); // layers 15, 16, 18
            try t.expectEqual(got.routes, got.fed);
        }
        // the fault this is for: a fill by the plain name reaches no route of a renamed program
        for (forms, [_]usize{ 3, 0, 0 }) |cs, by_name| {
            var n: usize = 0;
            for (cs) |c| if (std.mem.eql(u8, c.name, "tf_dsv41_router_gemv_v2.route_guard")) {
                n += @intFromBool(std.mem.eql(u8, c.args[adapter.position_arg].arg.t.role.buf, adapter.text_role));
            };
            try t.expectEqual(by_name, n);
        }
    }
    // the switch off, and a segment of nothing but image rows: the split as it was
    var off = o;
    off.non_bos_guard = false;
    var all = o;
    all.image_rows = 2048;
    for ([_]block.Options{ off, all }) |x| for (try bp.emitReplay(a, &cfg, &w, x, &enc, 2048, 0, .encoder)) |c|
        if (std.mem.eql(u8, c.name, "glue.image_split")) try t.expectEqual(@as(usize, 3), c.args.len);
}
