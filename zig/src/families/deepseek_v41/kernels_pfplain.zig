//! TF_DSV41_PF_DENSE_PLAIN: a prompt's dense products on plain 8-bit copies of the weights (pfplain.cu, image dsv41_pfplain).
//! A copy is the EXL3 matrix with its rotations multiplied in, e4m3 under one scale a column. pfplain.zig says which weights have one,
//! pfplain_load.zig makes them at the start; the 5-bit weights stay, since writing reads them.

const std = @import("std");
const cuda = @import("cuda");
const ops = @import("kernels_ops.zig");
const OutType = @import("kernels_shapes.zig").pfd.OutType;
const fitShared = cuda.qlinear.block.experts.fitShared;

pub const name: [:0]const u8 = "TF_DSV41_PF_DENSE_PLAIN";

/// Which weights are copied: none, the three largest products of a layer, or all seven.
pub const Setting = enum(u2) { off = 0, large = 1, all = 2 };

pub fn knob(raw: ?[]const u8) !Setting {
    return @fromBackingInt(@as(u2, @intCast(try @import("sys").environment.value(u32, name, raw, 0))));
}

/// Shorter pieces keep today's launches, as the 8-bit EXL3 path does.
pub const min_rows: i64 = 128;

/// The multiply's tiles: rows and columns of a block. A row's sums are one chain in ascending k, so no tile changes a byte.
pub const Tile = enum {
    r128c128,
    r256c128,
    r128c256,

    pub fn rows(t: Tile) usize {
        return if (t == .r256c128) 256 else 128;
    }
    pub fn cols(t: Tile) usize {
        return if (t == .r128c256) 256 else 128;
    }
    pub fn threads(t: Tile) u32 {
        return @intCast(t.rows() * t.cols() / 64);
    }
    /// Three stages of 64 k (inputs, weights), or half the block's sums if larger.
    pub fn smem(t: Tile) u32 {
        const stage = t.rows() * 64 + t.cols() / 128 * 8192;
        return @intCast(@max(3 * stage, t.rows() / 2 * (t.cols() + 4) * 4));
    }
    pub fn symbol(t: Tile) [:0]const u8 {
        return switch (t) {
            .r128c128 => "tf_dsv41_pfplain_128x128",
            .r256c128 => "tf_dsv41_pfplain_256x128",
            .r128c256 => "tf_dsv41_pfplain_128x256",
        };
    }
};

/// The tile of an [m, k] @ [k, n] product.
pub fn tile(m: usize, k: usize, n: usize) Tile {
    if (n % 256 == 0 and n >= 4 * k) return .r128c256; // wq_b: few k, many columns
    return if (m >= 256) .r256c128 else .r128c128;
}

/// Row tiles a band: the band's 8-bit rows stay within 12 MiB of the L2.
pub fn group(t: Tile, m: usize, k: usize) usize {
    const nm = (m + t.rows() - 1) / t.rows();
    return @min(@max((12 << 20) / (t.rows() * k), 1), nm);
}

/// ABI mirror of dsv41_pfplain::Args.
pub const Args = extern struct {
    x8: u64,
    xsc: u64,
    w8: u64,
    cs: u64,
    out: u64,
    o_stride: i64,
    m: c_int,
    k: c_int,
    n: c_int,
    group: c_int,
    out_type: c_int,
};
comptime {
    std.debug.assert(@offsetOf(Args, "o_stride") == 40 and @offsetOf(Args, "m") == 48 and @sizeOf(Args) == 72);
}

pub fn check(a: Args) error{Shape}!void {
    if (a.m < 1 or a.k < 128 or @rem(a.k, 128) != 0 or a.n < 128 or @rem(a.n, 128) != 0) return error.Shape;
    if (a.o_stride < a.n or @rem(a.o_stride, 128) != 0 or a.group < 1 or a.out_type < 0 or a.out_type > 2) return error.Shape;
    for ([_]u64{ a.x8, a.xsc, a.w8, a.cs, a.out }) |p| if (p == 0 or p % 16 != 0) return error.Shape;
}

const rot_symbol: [:0]const u8 = "tf_dsv41_pfplain_rot";
/// a block of 128 x 128 fp32
const rot_smem: u32 = 65536;

pub const Set = struct {
    mod: cuda.Module,
    rot: cuda.Function,
    scale: cuda.Function,
    pack: cuda.Function,
    quant: cuda.Function,
    tiles: [3]cuda.Function,

    pub fn load(d: *const cuda.Driver, image: []const u8, optin: u32) !Set {
        if (image.len == 0) return error.PfDensePlainKernelsNotBuilt;
        var m = try cuda.Module.load(d, image);
        errdefer m.unload();
        var s: Set = .{
            .mod = m,
            .rot = try m.function(rot_symbol),
            .scale = try m.function("tf_dsv41_pfplain_scale"),
            .pack = try m.function("tf_dsv41_pfplain_pack"),
            .quant = try m.function("tf_dsv41_pfplain_quant"),
            .tiles = undefined,
        };
        if (!try fitShared(s.rot, rot_symbol, rot_smem, optin)) return error.SharedMemoryTooSmall;
        for (std.enums.values(Tile), &s.tiles) |t, *f| {
            f.* = try m.function(t.symbol());
            if (!try fitShared(f.*, t.symbol(), t.smem(), optin)) return error.SharedMemoryTooSmall;
        }
        return s;
    }
};

/// A stored EXL3 matrix and where its copy goes. `wq` [K, N] fp16 and `w` [K, N] fp32 are workspaces.
pub const Source = struct { trellis: u64, suh: u64, svh: u64, k: usize, n: usize, k2: u32, wq: u64, w: u64, w8: u64, cs: u64 };

/// Makes one copy: decode, both rotations and scales in, a scale a column, e4m3.
pub fn make(o: ops.Ops, x: Source) !void {
    const s = o.f.pf_plain orelse return error.PfDensePlainNotLoaded;
    if (x.k < 128 or x.k % 128 != 0 or x.n < 128 or x.n % 128 != 0) return error.Shape;
    const k: c_int = @intCast(x.k);
    const n: c_int = @intCast(x.n);
    const words: i64 = 4 * @as(i64, x.k2);
    try o.pfdDequant(x.trellis, @as(i64, @intCast(x.n / 16)) * words, 8 * words, x.wq, x.k, x.n, x.k2, false);
    var r: cuda.Args = .{};
    r.add(x.wq);
    r.add(x.suh);
    r.add(x.svh);
    r.add(x.w);
    r.add(n);
    try o.go(s.rot, .{ x.k / 128, x.n / 128, 1 }, 256, rot_smem, null, &r);
    var c: cuda.Args = .{};
    c.add(x.w);
    c.add(x.cs);
    c.add(k);
    c.add(n);
    try o.go(s.scale, .{ x.n / 128, 1, 1 }, 256, 0, null, &c);
    var p: cuda.Args = .{};
    p.add(x.w);
    p.add(x.cs);
    p.add(x.w8);
    p.add(k);
    p.add(n);
    try o.go(s.pack, .{ x.k / 16, x.n / 128, 1 }, 256, 0, null, &p);
}

/// One product of rows already in 8 bits. `with`: a tile of the caller's (the kit); null: `tile`'s.
pub fn multiply(o: ops.Ops, a: Args, with: ?Tile) !void {
    const s = o.f.pf_plain orelse return error.PfDensePlainNotLoaded;
    try check(a);
    const m: usize = @intCast(a.m);
    const n: usize = @intCast(a.n);
    const t = with orelse tile(m, @intCast(a.k), n);
    if (n % t.cols() != 0) return error.Shape;
    var args: cuda.Args = .{};
    args.add(a);
    try o.go(s.tiles[@backingInt(t)], .{ (m + t.rows() - 1) / t.rows() * (n / t.cols()), 1, 1 }, t.threads(), t.smem(), null, &args);
}

/// tf_dsv41_pfplain_v1.gemm(x, w8, cs, out) and .pair(x, w8, cs, out, w8, cs, out): one or two products of the same rows, which are
/// brought to 8 bits once.
pub fn ext(o: ops.Ops, func: []const u8, args: anytype, kwargs: anytype, comptime rp: type) !bool {
    const s = o.f.pf_plain orelse return error.PfDensePlainNotLoaded;
    const sc = o.pfd_scratch orelse return error.PfDensePlainNotLoaded;
    const products: usize = if (std.mem.eql(u8, func, "gemm")) 1 else if (std.mem.eql(u8, func, "pair")) 2 else return error.WrongArgument;
    const c: rp.Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "x", "w8", "cs", "out", "w8_b", "cs_b", "out_b" } };
    const x = try c.tensor(0);
    if (x.shape.len != 2 or x.stride[0] != x.shape[1] or x.stride[1] != 1 or x.ptr % 16 != 0) return error.WrongArgument;
    const m: usize = @intCast(x.shape[0]);
    const k: usize = @intCast(x.shape[1]);
    if (m < 1 or k < 128 or k % 128 != 0) return error.Shape;
    const x8_bytes = std.mem.alignForward(usize, m * k, 256);
    var a: [2]Args = undefined;
    for (a[0..products], 0..) |*p, i| {
        const w8 = try c.tensor(1 + 3 * i);
        const cs = try c.tensor(2 + 3 * i);
        const out = try c.tensor(3 + 3 * i);
        if (out.shape.len != 2 or out.shape[0] != x.shape[0] or out.stride[1] != 1) return error.WrongArgument;
        const n: usize = @intCast(out.shape[1]);
        if (w8.dtype != .u8 or cs.dtype != .f32 or rp.numel(w8) != @as(i64, @intCast(k * n)) or rp.numel(cs) != @as(i64, @intCast(n))) return error.WrongArgument;
        const ot: OutType = switch (out.dtype) {
            .f32 => .f32,
            .bf16 => .bf16,
            .f16 => .f16,
            else => return error.WrongArgument,
        };
        p.* = .{ .x8 = 256, .xsc = 256, .w8 = w8.ptr, .cs = cs.ptr, .out = out.ptr, .o_stride = out.stride[0], .m = @intCast(m), .k = @intCast(k), .n = @intCast(n), .group = @intCast(group(tile(m, k, n), m, k)), .out_type = @backingInt(ot) };
        try check(p.*); // before anything is launched; the scratch's addresses come below
    }
    const lease = try sc.acquire(o.s, x8_bytes + m * @sizeOf(f32));
    defer lease.release();
    var q: cuda.Args = .{};
    q.add(x.ptr);
    q.add(@as(c_int, @backingInt(try rp.ioType(x.dtype))));
    q.add(lease.ptr);
    q.add(lease.ptr + x8_bytes);
    q.add(a[0].m);
    q.add(a[0].k);
    try o.go(s.quant, .{ m, 1, 1 }, 256, 0, null, &q);
    for (a[0..products]) |*p| {
        p.x8 = lease.ptr;
        p.xsc = lease.ptr + x8_bytes;
        try multiply(o, p.*, null);
    }
    return true;
}

test "pfplain: the switch, the tiles' sizes and choice, the checks" {
    const t = std.testing;
    try t.expectEqual(Setting.off, try knob(null));
    try t.expectEqual(Setting.off, try knob("0"));
    try t.expectEqual(Setting.large, try knob("1"));
    try t.expectEqual(Setting.all, try knob("2"));
    try t.expectError(error.InvalidEnvironment, knob("3"));
    // three stages: 128 x 64 + 8,192; 256 x 64 + 8,192; 128 x 64 + 16,384. Half a block's sums are 33,792, 67,584 and 66,560
    for (std.enums.values(Tile), [_]u32{ 49152, 73728, 73728 }, [_]u32{ 256, 512, 512 }) |x, bytes, threads| {
        try t.expectEqual(bytes, x.smem());
        try t.expectEqual(threads, x.threads());
    }
    try t.expectEqual(Tile.r128c256, tile(2048, 1280, 16384)); // wq_b
    try t.expectEqual(Tile.r256c128, tile(2048, 4096, 1024)); // wo_a
    try t.expectEqual(Tile.r256c128, tile(256, 4096, 5120)); // wo_b
    try t.expectEqual(Tile.r128c128, tile(255, 5120, 1152)); // w1
    try t.expectEqual(@as(usize, 9), group(.r256c128, 4096, 5120));
    try t.expectEqual(@as(usize, 4), group(.r256c128, 1024, 5120));
    const ok: Args = .{ .x8 = 256, .xsc = 256, .w8 = 256, .cs = 256, .out = 256, .o_stride = 1024, .m = 300, .k = 4096, .n = 1024, .group = 2, .out_type = 1 };
    try check(ok);
    inline for (.{ .{ "m", 0 }, .{ "k", 4160 }, .{ "n", 1000 }, .{ "o_stride", 896 }, .{ "group", 0 }, .{ "out_type", 3 }, .{ "out", 264 }, .{ "w8", 0 } }) |bad| {
        var a = ok;
        @field(a, bad[0]) = bad[1];
        try t.expectError(error.Shape, check(a));
    }
}
