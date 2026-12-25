//! TF_DSV41_BIAS32_COUNT: how often the 16-bit router bias picks other experts than the 32-bit one, on the rows really read.
//! A measuring tool, never for serving: after every router launch of more than 64 rows rank 0 waits for the card, reads the
//! logits back and picks twice on the processor. Writing rounds (graphs, 64 rows at most) are not counted.

const std = @import("std");
const cuda = @import("cuda");
const rg = @import("kernels_shapes.zig").rg;

pub const layers = 40;
pub const experts = 384;
/// The distance between the last expert taken and the first left out, under the 16-bit bias; the last bin holds the rest.
pub const edges = [_]f32{ 0.0039, 0.0078, 0.0155, 0.031, 0.062, 0.125 };

pub const Layer = struct {
    rows: u64 = 0,
    /// rows whose 32-bit picks here are the card's own, in its order: the count is only worth something if this is nearly all
    as_card: u64 = 0,
    /// rows whose set of experts differs between the two biases, and the experts exchanged in them
    changed: u64 = 0,
    exchanged: u64 = 0,
    /// the exchanged experts' share of their row's weights, summed
    share: f64 = 0,
    gaps: [edges.len + 1]u64 = @splat(0),
};

/// The kernel's sqrt(softplus(logit)), router_gemv.cu's operations.
fn score(z: f32) f32 {
    if (z > 20) return @sqrt(z);
    const e = @exp(z);
    if (z < -10) return @sqrt(e - 0.5 * (e * e));
    return @sqrt(@log(1 + e));
}

const Top = struct { id: [rg.KMAX + 1]u32, at: [rg.KMAX + 1]f32 };

/// The `k` highest of s + bias, highest first, the lower expert on a tie.
fn top(s: *const [experts]f32, bias: *const [experts]f32, k: usize) Top {
    var out: Top = .{ .id = @splat(experts), .at = @splat(-std.math.inf(f32)) };
    for (s, bias, 0..) |x, b, e| {
        const v = x + b;
        if (!(v > out.at[k - 1])) continue;
        var i = k - 1;
        while (i > 0 and v > out.at[i - 1]) : (i -= 1) {
            out.at[i] = out.at[i - 1];
            out.id[i] = out.id[i - 1];
        }
        out.at[i] = v;
        out.id[i] = @intCast(e);
    }
    return out;
}

pub fn tally(l: *Layer, logits: []const f32, picks: []const i32, slots: usize, k: usize, b16: *const [experts]f32, b32: *const [experts]f32) void {
    for (0..logits.len / experts) |r| {
        var s: [experts]f32 = undefined;
        for (&s, logits[r * experts ..][0..experts]) |*x, z| x.* = score(z);
        const a = top(&s, b16, k + 1);
        const b = top(&s, b32, k + 1);
        l.rows += 1;
        if (a.id[k] == experts or b.id[k] == experts) continue; // a row with values that are no number: counted, not as the card's
        var same = true;
        for (b.id[0..k], picks[r * slots ..][0..k]) |x, y| same = same and x == y;
        l.as_card += @intFromBool(same);
        var total: f32 = 0;
        for (a.id[0..k]) |e| total += s[e];
        var out: u64 = 0;
        for (a.id[0..k]) |e| if (std.mem.indexOfScalar(u32, b.id[0..k], e) == null) {
            out += 1;
            l.share += s[e] / total;
        };
        l.exchanged += out;
        l.changed += @intFromBool(out > 0);
        const gap = a.at[k - 1] - a.at[k];
        const bin = for (edges, 0..) |edge, i| {
            if (gap < edge) break i;
        } else edges.len;
        l.gaps[bin] += 1;
    }
}

pub const Count = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    b16: *const [layers][experts]f32,
    b32: *const [layers][experts]f32,
    /// each layer's bias on the card: how a launch tells its layer
    at: [layers]u64,
    of: [layers]Layer = @splat(.{}),

    pub fn after(c: *Count, s: cuda.Stream, a: rg.Args) !void {
        if (a.R <= 64 or a.E != experts or a.select == 0) return;
        const layer = std.mem.indexOfScalar(u64, &c.at, a.bias) orelse return;
        const rows: usize = @intCast(a.R);
        const slots: usize = @intCast(a.slots);
        const logits = try c.gpa.alloc(f32, rows * experts);
        defer c.gpa.free(logits);
        const picks = try c.gpa.alloc(i32, rows * slots);
        defer c.gpa.free(picks);
        try s.synchronize();
        try read(s.d, a.lg, std.mem.sliceAsBytes(logits));
        try read(s.d, a.pick, std.mem.sliceAsBytes(picks));
        tally(&c.of[layer], logits, picks, slots, @intCast(a.K), &c.b16[layer], &c.b32[layer]);
        if (layer == layers - 1) try c.write();
    }

    fn read(d: *const cuda.Driver, src: u64, out: []u8) !void {
        const view: cuda.DeviceBuffer = .{ .d = d, .ptr = src, .len = out.len, .borrowed = true };
        try view.download(0, out);
    }

    fn write(c: *Count) !void {
        var w: std.Io.Writer.Allocating = .init(c.gpa);
        defer w.deinit();
        try w.writer.print("{{\"edges\":{any},\"layers\":[\n", .{edges});
        for (c.of, 0..) |l, i| try w.writer.print("{s}{{\"layer\":{d},\"rows\":{d},\"as_card\":{d},\"changed\":{d},\"exchanged\":{d},\"share\":{d:.6},\"gaps\":{any}}}", .{ if (i == 0) "" else ",\n", i, l.rows, l.as_card, l.changed, l.exchanged, l.share, l.gaps });
        try w.writer.writeAll("\n]}\n");
        try std.Io.Dir.cwd().writeFile(c.io, .{ .sub_path = c.path, .data = w.written() });
    }
};

test "bias count: a tie that 32 bits undo is one changed row, its expert's weight the share" {
    const t = std.testing;
    // experts 0 to 4 far ahead, 5 and 6 alike, the rest nowhere: 16 bits take 5 (the lower number), 32 bits take 6
    var logits: [2 * experts]f32 = @splat(-30);
    for (0..2) |r| for (0..7) |e| {
        logits[r * experts + e] = if (e < 5) 16 else 1;
    };
    logits[experts + 5] = 9; // the second row: 5 well ahead of 6
    const b16: [experts]f32 = @splat(10);
    var b32: [experts]f32 = @splat(10);
    b32[6] = 10.002;
    const picks = [_]i32{ 0, 1, 2, 3, 4, 6, 384, 0, 1, 2, 3, 4, 5, 384 };
    var l: Layer = .{};
    tally(&l, &logits, &picks, 7, 6, &b16, &b32);
    try t.expectEqual(@as(u64, 2), l.rows);
    try t.expectEqual(@as(u64, 2), l.as_card);
    try t.expectEqual(@as(u64, 1), l.changed);
    try t.expectEqual(@as(u64, 1), l.exchanged);
    try t.expectEqual([_]u64{ 1, 0, 0, 0, 0, 0, 1 }, l.gaps);
    // ln(1 + e^1) = 1.3132617, its root 1.1459763; ln(1 + e^16) = 16.0000001, its root 4: 1.1459763 / 21.1459763
    try t.expectApproxEqAbs(@as(f64, 0.0541936), l.share, 1e-6);
    // the card's picks under another bias are told
    var other: Layer = .{};
    tally(&other, &logits, &picks, 7, 6, &b16, &b16);
    try t.expectEqual(@as(u64, 1), other.as_card);
    try t.expectEqual(@as(u64, 0), other.changed);
}
