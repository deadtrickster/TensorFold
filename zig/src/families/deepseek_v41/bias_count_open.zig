//! TF_DSV41_BIAS32_COUNT's start: rank 0 counts the picks the 16-bit router bias would change (bias_count.zig), into a file.
const std = @import("std");
const dk = @import("dsv41_kernels");
const environment = @import("sys").environment;
const bias = @import("router_bias32.zig");
const Weights = @import("cuda_weights.zig").Weights;

pub fn open(a: std.mem.Allocator, io: std.Io, kernels: *dk.Kernels, w: *const Weights, rank: u32) !void {
    const path = try environment.path("TF_DSV41_BIAS32_COUNT", environment.rawText("TF_DSV41_BIAS32_COUNT")) orelse return;
    const table = w.bias32 orelse return error.BiasCountNeedsBias32;
    // a guarded row's bias is another one: the count is of the bias alone
    if (w.non_bos_guard) return error.BiasCountWithoutGuard;
    if (rank != 0) return; // both ranks route every row alike
    const Rows = [bias.layers][bias.experts]f32;
    const b32 = try a.create(Rows);
    const b16 = try a.create(Rows);
    const c = try a.create(dk.ops.BiasCount);
    c.* = .{ .gpa = a, .io = io, .path = try a.dupe(u8, path), .b16 = b16, .b32 = b32, .at = undefined };
    for (0..bias.layers) |l| {
        @memcpy(std.mem.sliceAsBytes(&b32[l]), table.row(l));
        for (&b16[l], b32[l]) |*x, v| x.* = @as(f16, @floatCast(v));
        var name: [32]u8 = undefined;
        c.at[l] = (w.get(try std.fmt.bufPrint(&name, "L{d}.moe.bias", .{l})) orelse return error.MissingWeight).ptr;
    }
    kernels.ops.bias_count = c;
    std.log.warn("bias count: every prompt's router launch waits for the card and is picked twice, slow, for measuring only (TF_DSV41_BIAS32_COUNT={s})", .{path});
}

test "bias 32: an upload takes the 32-bit row for the plain bias and for the guard's pair, and refuses other weights" {
    const t = std.testing;
    const mock = @import("load_mock.zig");
    const values = try t.allocator.alignedAlloc(u8, .@"16", bias.bytes);
    defer t.allocator.free(values);
    for (@as([]f32, @ptrCast(values))) |*v| v.* = 10.001; // rounds to 10
    for ([_]f32{ 10, 10 + 0x1p-7 }) |held| {
        var driver = mock.init();
        var source: [bias.experts]f32 align(16) = @splat(held);
        var b: @import("named.zig").Builder = .{ .gpa = t.allocator, .io = t.io, .pack = undefined };
        defer b.out.deinit(t.allocator); // a borrowed stack tensor: the builder's owning deinit is not used
        try b.out.append(t.allocator, .{ .name = "L15.moe.bias", .kind = .f32, .shape = .{ bias.experts, 1, 1, 1 }, .rank = 1, .bytes = std.mem.sliceAsBytes(&source) });
        var w: Weights = .{ .gpa = t.allocator, .non_bos_guard = true, .pair_stacks = false, .bias32 = .{ .values = values } };
        defer w.close() catch unreachable;
        if (held != 10) {
            try t.expectError(error.Bias32OtherWeights, w.upload(&driver, &b));
            continue;
        }
        try w.upload(&driver, &b);
        try t.expectEqual(@as(u32, 1), w.bias32_rows);
        try t.expect(w.get("L15.moe.bias") != null and w.get("L15.moe.bias.non_bos") != null);
    }
}
