//! TF_DSV41_EXPERT_TAP=1 (debug): distinct routed experts a layer, per verify window, summed by the window's rows.
//! block_moe.zig copies each layer's group count into "s.ex.tap"; the window's end reads it here (a stream sync).

const std = @import("std");

pub const max_rows = 64;
pub const layers = 64;

pub const Tap = struct {
    windows: [max_rows + 1]u64 = @splat(0),
    /// sum over windows of the per-layer distinct counts, summed over layers
    distinct: [max_rows + 1]u64 = @splat(0),
    layers_seen: [max_rows + 1]u64 = @splat(0),
    total: u64 = 0,

    /// One window of `rows` rows: the first `n` layers' counts (a layer at 0 did not run and is left out).
    pub fn add(t: *Tap, rows: usize, counts: []const i32) void {
        const r = @min(rows, max_rows);
        t.windows[r] += 1;
        for (counts) |c| if (c > 0) {
            t.distinct[r] += @intCast(c);
            t.layers_seen[r] += 1;
        };
        t.total += 1;
    }

    /// Mean distinct experts a layer for windows of `rows` rows (0 when none was seen).
    pub fn mean(t: *const Tap, rows: usize) f64 {
        const r = @min(rows, max_rows);
        if (t.layers_seen[r] == 0) return 0;
        return @as(f64, @floatFromInt(t.distinct[r])) / @as(f64, @floatFromInt(t.layers_seen[r]));
    }

    pub fn log(t: *const Tap) void {
        for (0..max_rows + 1) |r| if (t.windows[r] > 0)
            std.log.scoped(.dsv41).info("expert tap: {d} rows: {d} windows, {d:.1} distinct experts a layer", .{ r, t.windows[r], t.mean(r) });
    }
};

pub var tap: Tap = .{};

test "expert tap: means by rows, layers that did not run left out" {
    var t: Tap = .{};
    t.add(3, &.{ 12, 14, 0 });
    t.add(3, &.{ 10, 12, 0 });
    t.add(9, &.{ 30, 0, 0 });
    try std.testing.expectEqual(@as(u64, 2), t.windows[3]);
    try std.testing.expectApproxEqAbs(@as(f64, 12.0), t.mean(3), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 30.0), t.mean(9), 1e-9);
    try std.testing.expectEqual(@as(f64, 0), t.mean(5));
    t.add(200, &.{7});
    try std.testing.expectEqual(@as(u64, 1), t.windows[max_rows]);
}
