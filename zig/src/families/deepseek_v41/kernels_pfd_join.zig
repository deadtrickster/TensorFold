//! TF_DSV41_PF_DENSE_JOIN: a prompt's 8-bit dense projections with fewer launches and larger tiles, the bytes of today's
//! (images dsv41_pfdense_k8 and _k10; the rotations, which know no width, in _k10). One rotation for two products of the same rows (wq_a + wkv; the shared experts' w1 + w3), SwiGLU inside
//! w2's rotation, and the multiply's 256-row tile or its interleaved 128-row one where the Spark was measured faster with it.
//! The kernels are jayleaton/deepseek-v41-tensorfold-spark's (Copyright 2026 Jay Leaton, Apache-2.0): pfdense_fp8.cuh.

const std = @import("std");
const cuda = @import("cuda");
const ops = @import("kernels_ops.zig");
const pfd = @import("kernels_shapes.zig").pfd;
const fitShared = cuda.qlinear.block.experts.fitShared;

pub const name: [:0]const u8 = "TF_DSV41_PF_DENSE_JOIN";
/// The widths the tiles are built for (4 and 5 bits), and the paired rotation's widest row: it keeps the row in registers.
pub const k2s = [_]u32{ 8, 10 };
pub const pair_max_k: i64 = 5120;
/// Shorter pieces keep today's launches: nothing was measured below.
pub const min_rows: i64 = 1024;

pub const pair_symbol: [:0]const u8 = "tf_dsv41_pfd_rot_quant2_e4m3";
pub const swiglu_symbol: [:0]const u8 = "tf_dsv41_pfd_swiglu_rot_quant_e4m3";

/// The multiply's tiles (pfdense_fp8.cuh's Lay): rows a tile, threads, shared memory.
pub const Tile = enum {
    rows128,
    rows256,

    pub fn rows(t: Tile) usize {
        return if (t == .rows128) 128 else 256;
    }
    pub fn threads(t: Tile) u32 {
        return if (t == .rows128) 256 else 512;
    }
    pub fn smem(t: Tile, k2: u32) u32 {
        const stages: u32 = if (t == .rows128) 2 else 3;
        const words = 4 * 8 * (4 * k2) * 4;
        return stages * (@as(u32, @intCast(t.rows())) * 64 + words) + 2 * (4 * 8 * 32 * 8);
    }
    pub fn symbol(comptime t: Tile, comptime k2: u32) [:0]const u8 {
        return comptime std.fmt.comptimePrint("tf_dsv41_pfd_fp8_{d}_lanes_k{d}", .{ t.rows(), k2 });
    }
};

fn slot(k2: u32) ?usize {
    return std.mem.indexOfScalar(u32, &k2s, k2);
}

/// Whether today's 8-bit kernels are there for every width a joined call may hold: the products the tiles leave go to them.
pub fn served(fp8: @FieldType(ops.Functions, "pfd_fp8")) bool {
    for (k2s) |k2| for (fp8[pfd.fp8Slot(k2).?]) |f| if (f == null) return false;
    return true;
}

/// The tile of a product, null: today's kernel. MEASURED on a Spark (2026-12-24) at 1,024 to 8,192 rows; every other product was
/// as fast or faster with today's. Measured at 5 bits; 4 bits take the same.
pub fn tile(k: usize, n: usize, k2: u32, lanes: bool, m: usize) ?Tile {
    if (slot(k2) == null or !lanes or m < min_rows) return null;
    if (k == 5120 and n == 1280) return .rows256; // wq_a
    if (k == 4096 and (n == 1024 or n == 5120)) return .rows256; // wo_a, wo_b
    if (k == 1280 and n == 16384) return .rows128; // wq_b
    return null;
}

/// Row tiles a band: the band's 8-bit rows stay within 12 MiB of the L2.
pub fn group(t: Tile, k: usize, m: usize) usize {
    const nm = (m + t.rows() - 1) / t.rows();
    return @min(@max((12 << 20) / (t.rows() * k), 1), @min(nm, 1024));
}

/// Outputs from 16 MiB up are stored past the L2.
pub fn pastL2(m: usize, n: usize, elem: usize) bool {
    return m * n * elem >= 16 << 20;
}

pub const Set = struct {
    pair: cuda.Function,
    swiglu: cuda.Function,
    /// [place in `k2s`][Tile]
    tiles: [k2s.len][2]cuda.Function,

    /// `m`: the images of `k2s`' widths, in their order.
    pub fn resolve(m: *const [k2s.len]cuda.Module, optin: u32) !Set {
        var s: Set = .{ .pair = try m[1].function(pair_symbol), .swiglu = try m[1].function(swiglu_symbol), .tiles = undefined };
        inline for (k2s, m, &s.tiles) |k2, mod, *of| inline for ([_]Tile{ .rows128, .rows256 }, of) |t, *f| {
            f.* = try mod.function(t.symbol(k2));
            if (!try fitShared(f.*, t.symbol(k2), t.smem(k2), optin)) return error.SharedMemoryTooSmall;
        };
        return s;
    }
};

pub fn knob(raw: ?[]const u8) !bool {
    return @import("sys").environment.value(bool, name, raw, false);
}

/// The products one launch can rotate together, or w2 behind its SwiGLU: the emitter's question and the launch's check.
pub fn takes(k: i64, n: i64, k2: u32, m: i64) bool {
    return slot(k2) != null and m >= min_rows and k > 0 and k <= pair_max_k and @rem(k, 128) == 0 and n > 0 and @rem(n, 128) == 0;
}

/// The multiply on the faster tile; false: today's kernel has the product.
pub fn multiply(o: ops.Ops, a: pfd.Args, xsc: u64, k2: u32, lanes: bool) !bool {
    const s = o.f.pfd_join orelse return false;
    const M: usize = @intCast(a.M);
    const K: usize = @intCast(a.K);
    const N: usize = @intCast(a.N);
    const t = tile(K, N, k2, lanes, M) orelse return false;
    var b = a;
    b.group = @intCast(group(t, K, M));
    var args: cuda.Args = .{};
    args.add(b);
    args.add(xsc);
    args.add(@as(c_int, @intFromBool(pastL2(M, N, if (a.out_type == @backingInt(pfd.OutType.f32)) 4 else 2))));
    try o.go(s.tiles[slot(k2).?][@backingInt(t)], .{ ((M + t.rows() - 1) / t.rows()) * (N >> 7), 1, 1 }, t.threads(), t.smem(k2), null, &args);
    return true;
}

/// One product of a joined call as the emitter lists it: words, stride_k, stride_nb, svh, out, lanes, cfg, group, suh.
const Product = struct {
    a: pfd.Args,
    /// from the words' last extent, a tile's 4 K2
    k2: u32,
    lanes: bool,
    suh: u64,

    const len = 9;

    fn read(c: anytype, at: usize, m: usize, k: usize) !Product {
        const T = try c.tensor(at);
        const out = try c.tensor(at + 4);
        if (out.shape.len != 2 or out.shape[0] != m or out.stride[1] != 1) return error.WrongArgument;
        const ot: pfd.OutType = switch (out.dtype) {
            .f32 => .f32,
            .bf16 => .bf16,
            .f16 => .f16,
            else => return error.WrongArgument,
        };
        if (T.shape.len < 2 or @rem(T.shape[T.shape.len - 1], 4) != 0) return error.WrongArgument;
        const p: Product = .{
            .k2 = std.math.cast(u32, @divExact(T.shape[T.shape.len - 1], 4)) orelse return error.WrongArgument,
            .a = .{
                .T = T.ptr,
                .stride_k = try c.int(at + 1),
                .stride_nb = try c.int(at + 2),
                .svh = try c.ptr(at + 3),
                .out = out.ptr,
                .o_stride = out.stride[0],
                .M = @intCast(m),
                .K = @intCast(k),
                .N = @intCast(out.shape[1]),
                .group = @intCast(try c.int(at + 7)),
                .out_type = @backingInt(ot),
            },
            .lanes = try c.boolean(at + 5, false),
            .suh = try c.ptr(at + 8),
        };
        var words: usize = 1;
        for (T.shape) |d| words *= @intCast(d);
        try pfd.check(p.a, p.k2, p.lanes, try c.usz(at + 6), words);
        if (!takes(p.a.K, p.a.N, p.k2, p.a.M)) return error.Shape;
        return p;
    }
};

const product_names = [_][]const u8{ "T", "stride_k", "stride_nb", "svh", "out", "lanes", "cfg", "group", "suh" };

/// tf_dsv41_pfdense_v1.pair(x, xh, product, product) and .swiglu_gemm(g, u, act, limit, product). `xh` and `act` are the workspaces of
/// the launches these replace: listed so that a shorter piece, which still uses them, finds them planned; not touched.
pub fn ext(o: ops.Ops, func: []const u8, args: anytype, kwargs: anytype, comptime rp: type) !bool {
    const s = o.f.pfd_join orelse return error.PfDenseJoinNotLoaded;
    const sc = o.pfd_scratch orelse return error.PfDenseJoinNotLoaded;
    if (std.mem.eql(u8, func, "pair")) {
        const c: rp.Call = .{ .args = args, .kwargs = kwargs, .names = &([_][]const u8{ "x", "xh" } ++ product_names ++ product_names) };
        const x = try c.tensor(0);
        if (x.shape.len != 2 or x.stride[0] != x.shape[1] or x.stride[1] != 1 or (x.dtype != .bf16 and x.dtype != .f16)) return error.WrongArgument;
        const M: usize = @intCast(x.shape[0]);
        const K: usize = @intCast(x.shape[1]);
        const p = [2]Product{ try .read(c, 2, M, K), try .read(c, 2 + Product.len, M, K) };
        const x8_bytes = std.mem.alignForward(usize, M * K, 256);
        const each = x8_bytes + std.mem.alignForward(usize, M * @sizeOf(f32), 256);
        const lease = try sc.acquire(o.s, 2 * each);
        defer lease.release();
        const x8 = [2]u64{ lease.ptr, lease.ptr + each };
        var q: cuda.Args = .{};
        q.add(x.ptr);
        q.add(@as(c_int, @backingInt(try rp.ioType(x.dtype))));
        q.add(p[0].suh);
        q.add(p[1].suh);
        for (x8) |at| {
            q.add(at);
            q.add(at + x8_bytes);
        }
        q.add(p[0].a.M);
        q.add(p[0].a.K);
        try o.go(s.pair, .{ M, 1, 1 }, 256, 0, null, &q);
        for (p, x8) |one, at| try o.pfdFp8(one.a, at, at + x8_bytes, one.k2, one.lanes);
        return true;
    }
    if (std.mem.eql(u8, func, "swiglu_gemm")) {
        const c: rp.Call = .{ .args = args, .kwargs = kwargs, .names = &([_][]const u8{ "g", "u", "act", "limit" } ++ product_names) };
        const g = try c.tensor(0);
        const u = try c.tensor(1);
        for ([_]@TypeOf(g){ g, u }) |t|
            if (t.dtype != .f32 or t.shape.len != 2 or t.shape[0] != g.shape[0] or t.shape[1] != g.shape[1] or t.stride[0] != t.shape[1] or t.stride[1] != 1) return error.WrongArgument;
        const M: usize = @intCast(g.shape[0]);
        const K: usize = @intCast(g.shape[1]);
        const p: Product = try .read(c, 4, M, K);
        const x8_bytes = std.mem.alignForward(usize, M * K, 256);
        const lease = try sc.acquire(o.s, x8_bytes + M * @sizeOf(f32));
        defer lease.release();
        var q: cuda.Args = .{};
        q.add(g.ptr);
        q.add(u.ptr);
        q.add(p.suh);
        q.add(lease.ptr);
        q.add(lease.ptr + x8_bytes);
        q.add(p.a.M);
        q.add(p.a.K);
        q.add(@as(f32, @floatCast(try c.float(3))));
        try o.go(s.swiglu, .{ M, 1, 1 }, 256, @intCast(K * 2), null, &q);
        try o.pfdFp8(p.a, lease.ptr, lease.ptr + x8_bytes, p.k2, p.lanes);
        return true;
    }
    return error.WrongArgument;
}

test "pfd_join: the switch, the tiles' sizes and which products take them" {
    const t = std.testing;
    try t.expect(!try knob(null) and !try knob("0") and try knob("1"));
    try t.expectEqual(@as(u32, 43008), Tile.rows128.smem(10));
    try t.expectEqual(@as(u32, 80896), Tile.rows256.smem(10));
    // pfdense_fp8.cuh's Lay at K2 8: 2 x (8,192 + 4,096) + 16,384 and 3 x (16,384 + 4,096) + 16,384 bytes
    try t.expectEqual(@as(u32, 40960), Tile.rows128.smem(8));
    try t.expectEqual(@as(u32, 77824), Tile.rows256.smem(8));
    for (pfd.fp8_k2s, [_]u32{ 40960, 43008, 45056 }) |k2, bytes| try t.expectEqual(bytes, pfd.fp8Smem(k2));
    try t.expectEqualStrings("tf_dsv41_pfd_fp8_256_lanes_k8", Tile.rows256.symbol(8));
    for (k2s) |k2| {
        try t.expectEqual(@as(?Tile, .rows256), tile(5120, 1280, k2, true, 4096));
        try t.expectEqual(@as(?Tile, .rows256), tile(4096, 5120, k2, true, 1024));
        try t.expectEqual(@as(?Tile, .rows128), tile(1280, 16384, k2, true, 4096));
    }
    // other widths, strips, short pieces and the products today's kernel is as fast with
    for ([_]?Tile{ tile(5120, 1280, 12, true, 4096), tile(5120, 1280, 10, false, 4096), tile(5120, 1280, 10, true, 1023), tile(5120, 512, 10, true, 4096), tile(1152, 5120, 10, false, 4096), tile(1280, 4096, 10, true, 4096) }) |x| try t.expectEqual(@as(?Tile, null), x);
    // 12 MiB of 256 x 4,096-byte tiles is 12; never more than the tiles there are
    try t.expectEqual(@as(usize, 12), group(.rows256, 4096, 4096));
    try t.expectEqual(@as(usize, 4), group(.rows256, 4096, 1024));
    try t.expectEqual(@as(usize, 32), group(.rows128, 1280, 4096));
    try t.expect(pastL2(4096, 5120, 2) and !pastL2(4096, 1280, 2));
    try t.expect(takes(5120, 512, 8, 1024) and takes(5120, 512, 10, 1024) and !takes(5120, 512, 10, 1023) and !takes(5120, 512, 12, 4096) and !takes(8192, 512, 10, 4096));
}
