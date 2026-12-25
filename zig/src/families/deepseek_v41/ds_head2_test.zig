//! Host tests of TF_DSV41_DS_HEAD2 (0311): the rewritten drafter pass, the copy's layout, the shapes its launches refuse.

const std = @import("std");
const block = @import("block.zig");
const calls = @import("block_calls.zig");
const check = @import("calls_check.zig");
const emit = @import("dspark_emit.zig");
const buffers = @import("buffers.zig");
const dk = @import("dsv41_kernels");
const Config = @import("config.zig").Config;
const t = std.testing;

fn same(a: std.mem.Allocator, x: calls.Call, y: calls.Call) !bool {
    return std.mem.eql(u8, try std.json.Stringify.valueAlloc(a, x, .{}), try std.json.Stringify.valueAlloc(a, y, .{})); // {any} stops short of the roles
}

test "TF_DSV41_DS_HEAD2: only the head's read, its read-ahead and ds_out differ, at every shape of the full chain" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w: block.Widths = .{};
    try check.parseDense(a, &w, @embedFile("fixtures/dense-k2.txt"));
    try check.parseExperts(a, &w, @embedFile("fixtures/expert-k2.txt"));
    const cfg: Config = .{};
    const o: block.Options = .{ .limit = 8192, .r1 = true, .rank = 1, .world = 2, .branches = true, .ds_l2pf_mask = 15, .l2pf_budget_head = 16 << 20 };
    for ([_][3]i64{ .{ 5, 1, 0 }, .{ 5, 3, 0 }, .{ 3, 1, 0 }, .{ 3, 4, 0 }, .{ 3, 3, 2 }, .{ 3, 4, 2 } }) |sh| {
        const whole = if (sh[2] == 0) try emit.emitPassSlots(a, &cfg, &w, o, sh[0], sh[1], 4) else try emit.emitPassSlotsCompact(a, &cfg, &w, o, sh[0], sh[2], sh[1], 4);
        const two = (try emit.withHead2(a, whole)).?;
        const rows = sh[1] * (if (sh[2] == 0) sh[0] else sh[2]);
        try t.expectEqual(whole.len, two.len);
        var changed: [3]usize = @splat(0);
        for (whole, two) |x, y| {
            if (try same(a, x, y)) continue;
            if (std.mem.eql(u8, y.name, "glue.ds_head2")) {
                changed[0] += 1;
                try t.expectEqualStrings("tensorfold_exl3_linear_v4.linear", x.name);
                // [rows, 5,120] rotated inputs in, half of the 129,280 words out
                try t.expectEqualStrings("L.head.xh", y.args[0].arg.t.role.buf);
                try t.expectEqualSlices(i64, &.{ rows, 5120 }, y.args[0].arg.t.shape);
                try t.expectEqualSlices(i64, &.{ rows, 64640 }, y.args[1].arg.t.shape);
            } else if (std.mem.eql(u8, y.name, "glue.ds_out")) {
                changed[1] += 1;
                try t.expectEqual(x.args.len + 1, y.args.len);
                try t.expectEqualStrings("L.head.xh", y.args[x.args.len].arg.t.role.buf);
            } else {
                changed[2] += 1;
                try t.expectEqualStrings("tf_dsv41_l2pace_v1.paced", y.name);
                try t.expectEqualStrings(emit.head2_table, y.args[0].arg.opaque_table.role.buf);
            }
        }
        try t.expectEqual([3]usize{ 1, 1, 1 }, changed);
        try t.expect(emit.headLinear(two) == null and try emit.withHead2(a, two) == null); // never twice
        // the one buffer it adds: the read-ahead's two words
        var p: buffers.Plan = .{ .a = a };
        try p.add(whole);
        const n = p.sizes.count();
        const bytes = p.totals().bytes;
        try p.add(two);
        try t.expectEqual(n + 1, p.sizes.count());
        try t.expectEqual(@as(?u64, 16), p.sizes.get(emit.head2_table));
        try t.expectEqual(bytes[1], p.totals().bytes[1]);
        try t.expectEqual(bytes[2], p.totals().bytes[2]);
    }
}

test "TF_DSV41_DS_HEAD2: the copy's parts follow each other, 2 and 4 bits a weight and a byte for 64" {
    const V = 64640;
    const h: dk.ops.Head2 = .{ .ptr = 1 << 20, .V = V };
    // 5,120 weights: 1,280 + 80 bytes, 2,560 bytes, 80 bytes
    try t.expectEqual(@as(u64, 4000 * V), dk.ops.Head2.bytes(V));
    try t.expectEqual(@as(u64, 1 << 20), h.at(0, 0));
    try t.expectEqual(@as(u64, (1 << 20) + 2048 * 1360), h.at(0, 2048));
    try t.expectEqual(h.at(0, V), h.at(1, 0));
    try t.expectEqual(h.at(1, V), h.at(2, 0));
    try t.expectEqual(h.ptr + dk.ops.Head2.bytes(V), h.at(2, V));
}
