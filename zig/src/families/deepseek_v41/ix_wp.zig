//! TF_DSV41_IX_WP_KERNEL: the search's head weights (attn.ix_wp) by our own kernel (ix_wp.cuh) in small windows.
//! It gives the bytes of the cuBLASLt product it stands in for (plain_blas.zig swaps it in), so the emitted programs, the
//! kept conversations' identity and the prepared load images are the same with it on and off.
//! ix_wp_load.zig compares the two when the weights are up.

const std = @import("std");
const cuda = @import("cuda");
const engram_x8 = @import("engram_x8.zig");

const log = std.log.scoped(.dsv41);

/// The row counts offered to the kernel. One row is fast in the library, and on a GB10 it adds there in another order although
/// its plan says one chain too; from 13 rows it cuts the sums or is fast (cuBLASLt 13.x).
pub const rows_min = 2;
pub const rows_max = 12;
/// The most rows the kernel can sum at once.
pub const rows_kernel = 16;
const cols = 16; // ix_wp.cuh COLS: outputs a CTA
const chunk = 256; // ix_wp.cuh KC

const Args = extern struct { w: u64, x: u64, xs: i64, y: u64, ys: i64, m: i32, n: i32, k: i32 };
comptime {
    std.debug.assert(@sizeOf(Args) == 56);
}

/// A matrix the kernel may read in cuBLASLt's place.
pub const Direct = struct {
    w: u64,
    n: u64,
    k: u64,
    f: cuda.Function,
    /// where the kernel reads: `w`, but for a test that must see the comparison fail
    run_on: u64,

    pub fn init(w: u64, n: u64, k: u64, f: cuda.Function) error{Shape}!Direct {
        if (n == 0 or k == 0 or n % cols != 0 or k % chunk != 0) return error.Shape;
        return .{ .w = w, .n = n, .k = k, .f = f, .run_on = w };
    }

    /// Only where the library says it sums k in one chain. That is needed, not enough: `compare` decides.
    pub fn standsFor(t: *const Direct, w: u64, m: u64, n: u64, k: u64, split: cuda.cublaslt.Gemm.Split) bool {
        return w == t.w and n == t.n and k == t.k and m >= rows_min and m <= rows_max and split.parts == 1 and split.scheme == 0;
    }

    /// Row-major out[m, n] = x[m, k] . W^T, BF16 in and out.
    pub fn run(t: *const Direct, s: cuda.Stream, x: u64, out: u64, m: u64, x_rs: u64, y_rs: u64) !void {
        var args: cuda.Args = .{};
        args.add(Args{ .w = t.run_on, .x = x, .xs = @intCast(x_rs), .y = out, .ys = @intCast(y_rs), .m = @intCast(m), .n = @intCast(t.n), .k = @intCast(t.k) });
        try cuda.launch.launch(t.f, .{ .grid = .{ .x = @intCast(t.n / cols) }, .block = .{ .x = 64 } }, s, &args);
    }
};

/// Rows compared a row count: the first matrix on more than 200,000 values (another order of sums shows in about 1 of 200 to
/// 14,000), the others on enough to show a matrix read wrongly.
pub const rows_first = 6400;
pub const rows_other = 160;

/// What the comparison reads and writes; made once for all matrices of a shape.
pub const Input = struct {
    d: *const cuda.Driver,
    n: usize,
    k: usize,
    x: cuda.DeviceBuffer,
    y: cuda.DeviceBuffer, // the library's rows, then the kernel's
    host: []u16,

    pub fn init(d: *const cuda.Driver, gpa: std.mem.Allocator, n: usize, k: usize) !Input {
        const hx = try gpa.alloc(u16, rows_first * k);
        defer gpa.free(hx);
        var r: u64 = 0x9e3779b97f4a7c15;
        for (hx) |*v| v.* = engram_x8.probe(&r);
        var x = try cuda.DeviceBuffer.allocVia(d, 2 * hx.len, null);
        errdefer x.free();
        try x.upload(0, std.mem.sliceAsBytes(hx));
        var y = try cuda.DeviceBuffer.allocVia(d, 2 * 2 * (rows_first + 1) * n, null); // a row more: nobody may write it
        errdefer y.free();
        return .{ .d = d, .n = n, .k = k, .x = x, .y = y, .host = try gpa.alloc(u16, 2 * (rows_first + 1) * n) };
    }

    pub fn deinit(i: *Input, gpa: std.mem.Allocator) void {
        i.x.free();
        i.y.free();
        gpa.free(i.host);
    }
};

/// How many of the values at `m` rows a launch differ from the library's, `rows` rows or a few less compared.
pub fn differing(pb: *@import("plain_blas.zig").PlainBlas, t: Direct, i: *Input, rows: usize, m: u64) !usize {
    const s: cuda.Stream = .borrowed(i.d, null);
    const n = i.n;
    const half = (rows_first + 1) * n;
    const nan: u16 = 0x7fc1;
    const gemm = try pb.planned(.{ .m = m, .n = n, .k = i.k, .x_rs = i.k, .y_rs = n, .out_dt = .bf16 });
    try i.y.fill32(@as(u32, nan) << 16 | nan, null);
    const end = rows / m * m;
    var at: usize = 0;
    while (at < end) : (at += m) {
        const x = i.x.ptr + 2 * at * i.k;
        try gemm.run(1.0, t.w, x, 0.0, i.y.ptr + 2 * at * n, pb.ws[0].ptr, pb.ws[0].len, s.handle);
        try t.run(s, x, i.y.ptr + 2 * (half + at * n), m, i.k, n);
    }
    try s.synchronize();
    try i.y.download(0, std.mem.sliceAsBytes(i.host));
    var bad: usize = 0;
    for (i.host[0..half], i.host[half..], 0..) |a, b, j| bad += @intFromBool(a != b or (a & 0x7f80 == 0x7f80) != (j >= end * n));
    return bad;
}

/// The row counts the kernel takes, bit m for m rows; one value that is not the library's refuses all.
pub fn compare(pb: *@import("plain_blas.zig").PlainBlas, t: Direct, i: *Input, rows: usize) !u32 {
    var mask: u32 = 0;
    for (rows_min..rows_max + 1) |m| {
        const gemm = try pb.planned(.{ .m = m, .n = i.n, .k = i.k, .x_rs = i.k, .y_rs = i.n, .out_dt = .bf16 });
        if (!t.standsFor(t.w, m, i.n, i.k, try gemm.split())) continue;
        const bad = try differing(pb, t, i, rows, m);
        if (bad != 0) {
            log.err("TF_DSV41_IX_WP_KERNEL: at {d} rows {d} of {d} values are not cuBLASLt's: not started", .{ m, bad, rows / m * m * i.n });
            return error.IxWpOtherBytes;
        }
        mask |= @as(u32, 1) << @intCast(m);
    }
    return mask;
}

test "the kernel takes its own matrix, small windows and one chain of sums, and nothing else" {
    const t = std.testing;
    const d: Direct = try .init(4096, 32, 5120, undefined);
    const one: cuda.cublaslt.Gemm.Split = .{ .parts = 1, .scheme = 0 };
    try t.expect(d.standsFor(4096, 2, 32, 5120, one) and d.standsFor(4096, 12, 32, 5120, one));
    try t.expect(!d.standsFor(4096, 13, 32, 5120, one) and !d.standsFor(4096, 1, 32, 5120, one) and !d.standsFor(8192, 2, 32, 5120, one) and !d.standsFor(4096, 2, 32, 1280, one));
    try t.expect(!d.standsFor(4096, 12, 32, 5120, .{ .parts = 32, .scheme = 4 }) and !d.standsFor(4096, 2, 32, 5120, .{ .parts = 16, .scheme = 2 }));
    try t.expectError(error.Shape, Direct.init(4096, 24, 5120, undefined));
    try t.expectError(error.Shape, Direct.init(4096, 32, 5000, undefined));
}
