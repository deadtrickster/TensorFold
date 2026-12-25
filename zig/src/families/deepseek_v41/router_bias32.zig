//! TF_DSV41_BIAS32: the router's bias as DeepSeek publishes it, 32 bits a value, in place of the pack's 16.
//! The 40 rows of 384 sit on a common offset of 10 to 57, where 16 bits step by 0.0078 to 0.031 while most experts lie
//! within 0.15 of each other: 14 % of the pairs become ties and go to the lower expert number. The rows replace
//! `L<n>.moe.bias` on their way to the card: the pack, its digest and the prepared load images stay as they are.
//! The file is no part of this repository: 61,440 bytes, fp32 little-endian, layer 0 first, read from the published weights.

const std = @import("std");
const named = @import("named.zig");

pub const layers = 40;
pub const experts = 384;
pub const bytes = layers * experts * 4;
const published = "7d192545562a4df01a7da07bb41fb43cd4472779cf963297121189a41e03b888";

pub const Table = struct {
    values: []align(16) u8,

    pub fn open(a: std.mem.Allocator, io: std.Io, path: []const u8) !Table {
        const values = try std.Io.Dir.cwd().readFileAllocOptions(io, path, a, .limited(1 << 20), .@"16", null);
        errdefer a.free(values);
        try check(values, published);
        return .{ .values = values };
    }

    pub fn row(t: Table, layer: usize) []align(16) u8 {
        return @alignCast(t.values[layer * experts * 4 ..][0 .. experts * 4]);
    }

    /// `n` with DeepSeek's own values when it is a backbone layer's bias, else null. Every value rounded to 16 bits must be
    /// the pack's: a file, or a pack, of other weights is refused here.
    pub fn replace(t: Table, n: named.Named) !?named.Named {
        if (!std.mem.startsWith(u8, n.name, "L") or !std.mem.endsWith(u8, n.name, ".moe.bias")) return null;
        const dot = std.mem.indexOfScalar(u8, n.name, '.') orelse return null;
        const layer = std.fmt.parseInt(u32, n.name[1..dot], 10) catch return null;
        if (layer >= layers) return null; // the drafter's blocks: the file has none of them
        if (n.kind != .f32 or n.bytes.len != experts * 4) return error.Bias32Width;
        const own = t.row(layer);
        for (0..experts) |e| {
            const full: f32 = @bitCast(std.mem.readInt(u32, own[4 * e ..][0..4], .little));
            const held: f32 = @bitCast(std.mem.readInt(u32, n.bytes[4 * e ..][0..4], .little));
            if (!(@as(f32, @as(f16, @floatCast(full))) == held)) return error.Bias32OtherWeights;
        }
        var out = n;
        out.bytes = own;
        return out;
    }
};

fn check(values: []const u8, want: []const u8) !void {
    if (values.len != bytes) return error.Bias32File;
    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(values, &sha, .{});
    if (!std.mem.eql(u8, &std.fmt.bytesToHex(sha, .lower), want)) return error.Bias32File;
}

/// Every backbone layer took its row (a replacement that touched nothing would pass unseen).
pub fn complete(on: bool, rows: u32) !void {
    if (on and rows != layers) return error.Bias32Incomplete;
}

test "bias 32: a row goes to its layer when it rounds to the pack's, and to no other tensor" {
    const t = std.testing;
    const values = try t.allocator.alignedAlloc(u8, .@"16", bytes);
    defer t.allocator.free(values);
    const f: []f32 = @ptrCast(values);
    // 16-bit steps between 8 and 16 are 2^-7: both 10 + 2^-9 and 10 - 2^-9 round to 10
    for (f, 0..) |*v, i| v.* = 10 + @as(f32, if (i % 2 == 0) 0x1p-9 else -0x1p-9);
    const table: Table = .{ .values = values };
    var held: [experts]f32 align(16) = @splat(10);
    var n: named.Named = .{ .name = "L7.moe.bias", .kind = .f32, .shape = .{ experts, 1, 1, 1 }, .rank = 1, .bytes = std.mem.sliceAsBytes(&held) };
    const got = (try table.replace(n)).?;
    try t.expectEqualSlices(u8, table.row(7), got.bytes);
    try t.expectEqualStrings(n.name, got.name);
    try t.expectEqual(n.shape, got.shape);
    try t.expectEqual(@as(f32, 10), held[0]); // the image read from the drive is not written
    for ([_][]const u8{ "L40.moe.bias", "L7.moe.bias_vl", "L7.moe.gate", "embed", "mtp.gate.bias" }) |name| {
        n.name = name;
        try t.expectEqual(@as(?named.Named, null), try table.replace(n));
    }
    n.name = "L39.moe.bias";
    held[383] = 10 + 0x1p-7; // one step of 16 bits off, one expert
    try t.expectError(error.Bias32OtherWeights, table.replace(n));
    held[383] = std.math.nan(f32);
    try t.expectError(error.Bias32OtherWeights, table.replace(n));
    n.bytes = n.bytes[0..1532];
    try t.expectError(error.Bias32Width, table.replace(n));
}

test "bias 32: only the published file is taken, and a start that replaced fewer than 40 rows refuses" {
    const t = std.testing;
    const values = try t.allocator.alloc(u8, bytes);
    defer t.allocator.free(values);
    @memset(values, 0);
    try t.expectError(error.Bias32File, check(values, published));
    try t.expectError(error.Bias32File, check(values[0 .. bytes - 4], published));
    try check(values, "0693f6bfa2117a9b14f9ceca13d3a5611de5dca226bf999f20a7f615fbd08dff"); // sha256sum of 61,440 zeros
    try complete(false, 0);
    try complete(true, 40);
    for ([_]u32{ 0, 39, 41 }) |k| try t.expectError(error.Bias32Incomplete, complete(true, k));
}
