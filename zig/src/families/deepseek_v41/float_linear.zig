//! TF_DSV41_FLOAT_LINEAR: a projection a pack keeps as a float matrix alone, planned and run as that matrix.

const std = @import("std");
const block = @import("block.zig");
const knobs = @import("serve_knobs.zig");
const Config = @import("config.zig").Config;
const Emitter = block.Emitter;

/// The width table's names, under a block, of the projections `names.plainOf` covers.
pub const projections = [_][]const u8{ "wq_a", "comp_wkv", "comp_wgate", "ix_wk", "ix_wq_b" };

pub fn isEngramWkv(w: []const u8) bool {
    return std.mem.endsWith(u8, w, ".engram.wkv");
}

pub fn engramFp8Bytes(rows: usize, cols: usize) usize {
    return std.mem.alignForward(usize, rows * cols, 256) + rows * 4;
}

/// A float projection: cuBLASLt BF16xBF16 (or FP8 E4M3 + per-row FP32 scale for engram.wkv) -> BF16 output into `p.y` from column `p.col`.
pub fn plain(e: *Emitter, p: Emitter.Proj) !void {
    const k: i64 = @intCast(p.k);
    const n: i64 = @intCast(p.n);
    const y = p.y.t;
    if (y.dt != .bf16 or p.x.t.dt != .bf16 or y.shape.len != 2 or p.x.t.shape.len != 2) return error.Unsupported;
    const stride = y.stride[0];
    const out = try e.view(y.role, .bf16, &.{ e.n, n }, &.{ stride, 1 }, y.offset + 2 * @as(i64, @intCast(p.col)));
    if (e.o.engram_wkv_fp8 and isEngramWkv(p.w) and (p.k & 31) == 0) {
        const packed_bytes: i64 = @intCast(engramFp8Bytes(p.n, p.k));
        try e.ext("tf_dsv41_plain_bf16.engram_fp8", &.{
            p.x,
            try e.weight("{s}.plain", .{p.w}, .u8, &.{packed_bytes}),
            out,
            .{ .i = e.n },
            .{ .i = n },
            .{ .i = k },
            .{ .i = p.x.t.stride[0] },
            .{ .i = stride },
        });
        return;
    }
    try e.ext("tf_dsv41_plain_bf16.gemm", &.{
        p.x,
        try e.weight("{s}.plain", .{p.w}, .bf16, &.{ n, k }),
        out,
        .{ .i = e.n },
        .{ .i = n },
        .{ .i = k },
        .{ .i = p.x.t.stride[0] },
        .{ .i = stride },
    });
}

/// `w` with every projection a backbone block may keep float at width 0, which `block.Widths.plain` reads.
pub fn floatWidths(a: std.mem.Allocator, cfg: *const Config, w: *const block.Widths) !block.Widths {
    var out: block.Widths = .{ .dense = try w.dense.clone(a), .experts = w.experts, .gm = w.gm };
    var nb: [64]u8 = undefined;
    for (0..cfg.layers) |L| {
        for (projections) |proj| {
            if (out.dense.getPtr(try std.fmt.bufPrint(&nb, "L{d}.attn.{s}", .{ L, proj }))) |k2| k2.* = 0;
        }
        if (out.dense.getPtr(try std.fmt.bufPrint(&nb, "L{d}.engram.wkv", .{L}))) |k2| k2.* = 0;
    }
    return out;
}

/// `aot-needs`: the width tables its programs are enumerated over, the second the setting's float projections.
pub fn tables(a: std.mem.Allocator, cfg: *const Config, w: *const block.Widths, get: knobs.Get, log: *std.Io.Writer) ![]const block.Widths {
    if (!try knobs.floatLinear(get)) return a.dupe(block.Widths, &.{w.*});
    try log.print("aot-needs: TF_DSV41_FLOAT_LINEAR, a second pass with every projection a pack may keep float\n", .{});
    try log.flush();
    return a.dupe(block.Widths, &.{ w.*, try floatWidths(a, cfg, w) });
}

test "the float width table takes a backbone block's five projections to width 0, and nothing else" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    var w: block.Widths = .{};
    var nb: [64]u8 = undefined;
    for (projections) |proj| {
        try w.dense.put(a, try std.fmt.allocPrint(a, "L2.attn.{s}", .{proj}), 10);
        try w.dense.put(a, try std.fmt.allocPrint(a, "L{d}.attn.{s}", .{ cfg.layers, proj }), 10);
    }
    try w.dense.put(a, "L2.attn.wkv", 10);
    const f = try floatWidths(a, &cfg, &w);
    for (projections) |proj| {
        try std.testing.expect(f.plain(try std.fmt.bufPrint(&nb, "L2.attn.{s}", .{proj})));
        try std.testing.expect(!f.plain(try std.fmt.bufPrint(&nb, "L{d}.attn.{s}", .{ cfg.layers, proj })));
        try std.testing.expect(!w.plain(try std.fmt.bufPrint(&nb, "L2.attn.{s}", .{proj})));
    }
    try std.testing.expect(!f.plain("L2.attn.wkv") and !f.plain("L2.attn.wq_b"));
}

test "aot-needs enumerates the float width table only when TF_DSV41_FLOAT_LINEAR is set" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    var w: block.Widths = .{};
    try w.dense.put(a, "L2.attn.wq_a", 10);
    var log: std.Io.Writer.Allocating = .init(a);
    const Env = struct {
        var value: ?[]const u8 = null;
        fn get(name: []const u8) ?[]const u8 {
            return if (std.mem.eql(u8, name, "TF_DSV41_FLOAT_LINEAR")) value else null;
        }
    };
    for ([_]?[]const u8{ null, "0", "1" }, [_]usize{ 1, 1, 2 }) |value, count| {
        Env.value = value;
        const ts = try tables(a, &cfg, &w, &Env.get, &log.writer);
        try std.testing.expectEqual(count, ts.len);
        try std.testing.expect(!ts[0].plain("L2.attn.wq_a"));
        if (count == 2) try std.testing.expect(ts[1].plain("L2.attn.wq_a"));
    }
}

test "engram.wkv emits engram_fp8 when engram_wkv_fp8 is on and keeps attn plain projections on BF16 gemm" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    var w: block.Widths = .{};
    try w.dense.put(a, "L1.engram.wkv", 0);
    try w.dense.put(a, "L2.attn.comp_wgate", 0);

    var e_fp8: Emitter = .{ .a = a, .cfg = &cfg, .w = &w, .o = .{ .engram_wkv_fp8 = true }, .n = 4, .start = 0 };
    const x_eng = try e_fp8.buf("L.engram.rows", .{}, .bf16, &.{ 4, 6144 });
    const y_eng = try e_fp8.buf("L.engram.kv", .{}, .bf16, &.{ 4, 12800 });
    try plain(&e_fp8, .{ .w = "L1.engram.wkv", .x = x_eng, .y = y_eng, .k = 6144, .n = 12800 });
    const x_att = try e_fp8.buf("L.xn", .{}, .bf16, &.{ 4, 5120 });
    const y_att = try e_fp8.buf("L.comp", .{}, .bf16, &.{ 4, 512 });
    try plain(&e_fp8, .{ .w = "L2.attn.comp_wgate", .x = x_att, .y = y_att, .k = 5120, .n = 512 });

    try std.testing.expectEqual(@as(usize, 2), e_fp8.out.items.len);
    try std.testing.expectEqualStrings("tf_dsv41_plain_bf16.engram_fp8", e_fp8.out.items[0].name);
    try std.testing.expectEqual(@as(i64, @intCast(engramFp8Bytes(12800, 6144))), e_fp8.out.items[0].args[1].arg.t.shape[0]);
    try std.testing.expectEqualStrings("tf_dsv41_plain_bf16.gemm", e_fp8.out.items[1].name);

    var e_bf16: Emitter = .{ .a = a, .cfg = &cfg, .w = &w, .o = .{ .engram_wkv_fp8 = false }, .n = 4, .start = 0 };
    try plain(&e_bf16, .{ .w = "L1.engram.wkv", .x = x_eng, .y = y_eng, .k = 6144, .n = 12800 });
    try std.testing.expectEqualStrings("tf_dsv41_plain_bf16.gemm", e_bf16.out.items[0].name);
}
