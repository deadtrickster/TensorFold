//! TF_DSV41_NON_BOS_GUARD in the CUDA engine: the bias pairs, each row's position, the check of the weights.
//! Ported from ashhart/TensorFold bff83f21cb (Apache-2.0; its issue #10967), after sgl-project/sglang#58929.
//! Ours: the gates' checksum, the row tiles and the wide kernel of our router, and position arguments past the
//! drafter's anchor_stride (upstream's index 22 is that argument here).
const std = @import("std");
const guard = @import("non_bos_guard.zig");
const named = @import("named.zig");

pub fn bias(n: named.Named, out: *align(16) [2 * guard.experts]f32, key: []u8) !?named.Named {
    if (!std.mem.startsWith(u8, n.name, "L") or !std.mem.endsWith(u8, n.name, ".moe.bias")) return null;
    const dot = std.mem.indexOfScalar(u8, n.name, '.') orelse return null;
    const layer = std.fmt.parseInt(u32, n.name[1..dot], 10) catch return null;
    if (!guard.affected(layer)) return null;
    if (n.bytes.len != guard.experts * 4) return error.InvalidDsNonBosBiasWidth;
    @memcpy(std.mem.sliceAsBytes(out[0..guard.experts]), n.bytes);
    try guard.copy(layer, out[0..guard.experts], out[guard.experts..]);
    var result = n;
    result.name = try std.fmt.bufPrint(key, "{s}.non_bos", .{n.name});
    result.bytes = std.mem.sliceAsBytes(out);
    result.shape = .{ 2, guard.experts, 1, 1 };
    result.rank = 2;
    return result;
}

/// A guarded layer's gate rows go into `seen` once they are DeepSeek's in the form the layers before them had: the expert numbers
/// mean nothing on others. Any other tensor is left alone.
pub fn gate(n: named.Named, seen: *guard.Checked) !void {
    if (!std.mem.startsWith(u8, n.name, "L") or !std.mem.endsWith(u8, n.name, ".moe.gate")) return;
    const dot = std.mem.indexOfScalar(u8, n.name, '.') orelse return;
    const layer = std.fmt.parseInt(u32, n.name[1..dot], 10) catch return;
    if (!guard.affected(layer)) return;
    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(n.bytes, &sha, .{});
    const sum = std.mem.readInt(u128, sha[0..16], .big);
    const before = seen.*;
    seen.see(layer, sum) catch |e| {
        const log = std.log.scoped(.dsv41);
        if (guard.rowsOf(layer, sum)) |rows| {
            log.warn("TF_DSV41_NON_BOS_GUARD=1: layer {d}'s router is {s}, the layers before it are {s}: no one pack holds both", .{ layer, rows.words(), before.some.rows.words() });
        } else log.warn("TF_DSV41_NON_BOS_GUARD=1: layer {d}'s router is not DeepSeek-V4.1-Flash-1214's in either form the guard knows; its expert numbers do not hold for these weights", .{layer});
        return e;
    };
}

/// The form of the router rows once every guarded layer's were read and checked (a check that saw nothing is not a check);
/// null with the guard off.
pub fn complete(on: bool, seen: guard.Checked) !?guard.Rows {
    if (!on) return null;
    return seen.all() orelse error.NonBosGuardGatesNotChecked;
}

/// The guarded route's argument holding each row's position; 20 to 22 are prune, eps and the drafter's anchor_stride.
pub const position_arg = 23;

/// A backbone text route just emitted: its bias pair and its rows' positions. Off, or on another layer: untouched.
pub fn route(e: anytype, layer: u32, pos_role: []const u8, offset: i64) !void {
    if (!e.o.non_bos_guard or !guard.affected(layer)) return;
    const index = e.out.items.len - 1;
    if (!std.mem.eql(u8, e.out.items[index].name, "tf_dsv41_router_gemv_v2.route")) return error.NotARoute;
    const old = e.out.items[index].args[2].arg.t;
    @constCast(e.out.items[index].args)[2].arg = try e.weight("{s}.non_bos", .{old.role.weight}, .f32, &.{ 2, guard.experts });
    const Arg = @import("block_calls.zig").Arg;
    const fill = [_]Arg{ .{ .list = &.{} }, .{ .f = 0 }, .{ .i = 0 } };
    while (e.out.items[index].args.len < position_arg) try e.appendLast(&.{fill[e.out.items[index].args.len - 20]});
    const rows = e.out.items[index].args[0].arg.t.shape[0];
    try e.appendLast(&.{try e.view(.{ .buf = pos_role }, .i64, &.{rows}, &.{1}, offset * 8)});
    e.out.items[index].name = "tf_dsv41_router_gemv_v2.route_guard";
}

/// The buffer a prompt with images keeps its text rows' positions in.
pub const text_role = "w.guard.text_pos";
/// The "image_split" argument that names it. The call that fills the buffer carries it, so that whoever gives a program's
/// roles other names (turns.zig, block_prefill_emit.zig ownCalls) names it alike for the fill and for the routes.
pub const split_arg = 3;

/// An "image_split" just emitted before layer `layer`'s text rows: the buffer their positions go to. Off, or on another layer: untouched.
pub fn splitPositions(e: anytype, layer: u32, rows: i64) !void {
    if (!e.o.non_bos_guard or !guard.affected(layer) or rows == 0) return;
    try e.appendLast(&.{try e.buf(text_role, .{}, .i64, &.{rows})});
}

/// The image split preserves order within text rows; position 0 remains 0 even if preceding rows are images.
/// `to`: the device address of the split's own buffer (`split_arg`).
pub fn textPositions(f: anytype, to: u64) !void {
    const positions = try f.gpa.alloc(i64, f.ids.len);
    defer f.gpa.free(positions);
    var n: usize = 0;
    for (f.ids, 0..) |id, i| if (!@import("image_opts.zig").isVid(id)) {
        positions[n] = @intCast(f.slot.pending.?.start + i);
        n += 1;
    };
    if (n > 0) try f.upload(to, std.mem.sliceAsBytes(positions[0..n]));
}
