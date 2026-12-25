//! TF_DSV41_ENGRAM_X8: engram.wkv held a second time in 8 bits, every weight unchanged, for windows of 2-16 rows.
//! It gives the bytes of the BF16 GEMM it stands in for (plain_blas.zig swaps it in), so the emitted programs, the
//! options, the kept conversations' identity and the prepared load images are the same with it on and off.
//! engram_x8_load.zig makes the copies when the weights are up.

const std = @import("std");
const cuda = @import("cuda");

const log = std.log.scoped(.dsv41);

/// One row stays on the GEMM: there cuBLASLt 13.6 on a DGX Spark runs another algorithm than at 2-16 rows (its own attributes say
/// so) and adds up in an order the kernel does not have: 16 and 21 of 108,800 outputs differed in the last bit (MEASURED).
pub const rows_min = 2;
pub const rows_max = 16;
const block = 32; // both sides of the blocks that share a scale

pub const Functions = struct {
    pack: cuda.Function,
    linear: cuda.Function,

    /// `m_rg`: router_gemv's module, which carries engram_x8.cuh.
    pub fn resolve(m_rg: cuda.Module) !Functions {
        return .{ .pack = try m_rg.function("tf_dsv41_engram_x8_pack"), .linear = try m_rg.function("tf_dsv41_engram_x8") };
    }
};

const PackArgs = extern struct { src: u64, codes: u64, fac: u64, bad: u64, n: i32, k: i32 };
const LinearArgs = extern struct { codes: u64, fac: u64, x: u64, xs: i64, y: u64, ys: i64, m: i32, n: i32, k: i32, parts: i32, stored: i32 };
comptime {
    std.debug.assert(@sizeOf(PackArgs) == 40 and @sizeOf(LinearArgs) == 72);
}

/// The order in which an output's terms are added: cuBLASLt's own at that shape, where the kernel can follow it.
pub const Order = struct {
    /// parts of k, each summed on its own in fp32 and joined in order
    parts: i32,
    /// the sum so far is stored as BF16 before the next part joins it
    stored: bool,

    /// CUBLASLT_REDUCTION_SCHEME_NONE, _INPLACE (1, "using the output buffer (and output data type)") and _COMPUTE_TYPE
    /// (2), each compared with the library's own bytes at 2, 3, 4 and 8 parts. _OUTPUT_TYPE (4) adds up in another way.
    pub fn of(s: cuda.cublaslt.Gemm.Split, k: u64) error{EngramX8UnknownOrder}!Order {
        if (s.parts == 1 and s.scheme == 0) return .{ .parts = 1, .stored = false };
        if (s.parts > 1 and (s.scheme == 1 or s.scheme == 2) and k % (block * @as(u64, @intCast(s.parts))) == 0) return .{ .parts = s.parts, .stored = s.scheme == 1 };
        return error.EngramX8UnknownOrder;
    }
};

/// A matrix's 8-bit form beside the BF16 one at `w`: codes [n, k], then a scale a 32 x 32 block.
pub const Twin = struct {
    w: u64,
    n: u64,
    k: u64,
    codes: u64,
    linear: cuda.Function,

    pub fn bytes(n: u64, k: u64) u64 {
        return n * k + n / block * (k / block) * @sizeOf(f32);
    }

    pub fn standsFor(t: *const Twin, w: u64, m: u64, n: u64, k: u64) bool {
        return w == t.w and n == t.n and k == t.k and m >= rows_min and m <= rows_max;
    }

    /// Row-major out[m, n] = x[m, k] . W^T, BF16 in and out.
    pub fn run(t: *const Twin, s: cuda.Stream, x: u64, out: u64, m: u64, x_rs: u64, y_rs: u64, order: Order) !void {
        var args: cuda.Args = .{};
        args.add(LinearArgs{ .codes = t.codes, .fac = t.codes + t.n * t.k, .x = x, .xs = @intCast(x_rs), .y = out, .ys = @intCast(y_rs), .m = @intCast(m), .n = @intCast(t.n), .k = @intCast(t.k), .parts = order.parts, .stored = @intFromBool(order.stored) });
        try cuda.launch.launch(t.linear, .{ .grid = .{ .x = @intCast((t.n / 16 + 3) / 4) }, .block = .{ .x = 128 } }, s, &args);
    }
};

/// Packs the BF16 matrix at `w` into `codes` (Twin.bytes); a value that does not come back bit for bit is an error.
pub fn pack(d: *const cuda.Driver, f: Functions, s: cuda.Stream, w: u64, n: u64, k: u64, codes: u64) !Twin {
    if (n == 0 or k == 0 or n % block != 0 or k % block != 0) return error.Shape;
    var bad = try cuda.DeviceBuffer.allocVia(d, 256, null);
    defer bad.free();
    try bad.fill8(0, s.handle); // before the count on the same stream
    var args: cuda.Args = .{};
    args.add(PackArgs{ .src = w, .codes = codes, .fac = codes + n * k, .bad = bad.ptr, .n = @intCast(n), .k = @intCast(k) });
    try cuda.launch.launch(f.pack, .{ .grid = .{ .x = @intCast(k / block), .y = @intCast(n / block) }, .block = .{ .x = 256 } }, s, &args);
    try s.synchronize();
    var lost: i32 = undefined;
    try bad.download(0, std.mem.asBytes(&lost));
    if (lost != 0) {
        log.err("TF_DSV41_ENGRAM_X8: {d} values of a {d} x {d} matrix are not 8-bit codes times a power of two", .{ lost, n, k });
        return error.EngramX8NotExact;
    }
    return .{ .w = w, .n = n, .k = k, .codes = codes, .linear = f.linear };
}

/// The next BF16 input of the comparison at boot: either sign, any mantissa, a size from 2^-8 to under 2^4.
pub fn probe(r: *u64) u16 {
    r.* ^= r.* << 13;
    r.* ^= r.* >> 7;
    r.* ^= r.* << 17;
    const sign = (r.* >> 63) << 15;
    const exponent = (119 + (r.* >> 40) % 12) << 7;
    const mantissa = (r.* >> 20) & 0x7f;
    return @intCast(sign | exponent | mantissa);
}

test "the inputs of the comparison at boot are ordinary numbers, of either sign and every size" {
    const t = std.testing;
    var r: u64 = 0x9e3779b97f4a7c15;
    var negative: usize = 0;
    var small: usize = 0; // under 2^-7, one size in twelve
    var large: usize = 0; // 8 and more, one size in twelve
    for (0..12000) |_| {
        const v: f32 = @bitCast(@as(u32, probe(&r)) << 16);
        try t.expect(@abs(v) >= 1.0 / 256.0 and @abs(v) < 16.0);
        negative += @intFromBool(v < 0);
        small += @intFromBool(@abs(v) < 1.0 / 128.0);
        large += @intFromBool(@abs(v) >= 8.0);
    }
    try t.expect(negative > 5500 and negative < 6500);
    try t.expect(small > 800 and small < 1200);
    try t.expect(large > 800 and large < 1200);
}

test "the orders the kernel follows, and no other" {
    try std.testing.expectEqual(Order{ .parts = 1, .stored = false }, try Order.of(.{ .parts = 1, .scheme = 0 }, 6144));
    try std.testing.expectEqual(Order{ .parts = 2, .stored = true }, try Order.of(.{ .parts = 2, .scheme = 1 }, 6144));
    try std.testing.expectEqual(Order{ .parts = 4, .stored = false }, try Order.of(.{ .parts = 4, .scheme = 2 }, 6144));
    for ([_][2]c_int{ .{ 2, 4 }, .{ 2, 0 }, .{ 1, 1 }, .{ 0, 0 }, .{ 5, 1 } }) |x|
        try std.testing.expectError(error.EngramX8UnknownOrder, Order.of(.{ .parts = x[0], .scheme = x[1] }, 6144));
}

test "a twin stands in for its own matrix at 2-16 rows" {
    const t: Twin = .{ .w = 4096, .n = 12800, .k = 6144, .codes = 8192, .linear = undefined };
    try std.testing.expect(t.standsFor(4096, 2, 12800, 6144) and t.standsFor(4096, 16, 12800, 6144));
    try std.testing.expect(!t.standsFor(4096, 1, 12800, 6144) and !t.standsFor(4096, 17, 12800, 6144));
    try std.testing.expect(!t.standsFor(4352, 4, 12800, 6144) and !t.standsFor(4096, 4, 25600, 6144) and !t.standsFor(4096, 4, 12800, 5120));
    try std.testing.expectEqual(@as(u64, 12800 * 6144 + 400 * 192 * 4), Twin.bytes(12800, 6144));
}
