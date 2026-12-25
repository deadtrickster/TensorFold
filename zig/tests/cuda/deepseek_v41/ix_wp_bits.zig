//! `ix-wp-bits`: TF_DSV41_IX_WP_KERNEL's kernel against cuBLASLt's own bytes, in the head weights' shape on made-up numbers.
//! At every row count how many values differ, and both times with the matrix out of the L2; then the comparison the server
//! makes at its start, and two wrong matrices it must refuse.

const std = @import("std");
const cuda = @import("cuda");
const dsv41 = @import("dsv41_kernels");
const check = @import("../check.zig");

const own = dsv41.ix_wp;
const N = 32;
const K = 5120;
const repeats = 25;

pub fn run(gpu: check.Gpu) !void {
    const gpa = gpu.gpa;
    const d = gpu.d;
    // the served kernel's module and the library, as engram-bits: the family's whole set is not needed
    var image = try cuda.Module.load(d, dsv41.images.router_gemv);
    defer image.unload();
    const pb = try dsv41.plain_blas.PlainBlas.init(d);
    defer pb.deinit();
    const hw = try gpa.alloc(u16, N * K);
    defer gpa.free(hw);
    var r: u64 = 0xa0761d6478bd642f;
    for (hw) |*v| v.* = dsv41.engram_x8.probe(&r);
    var w = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(hw));
    defer w.free();
    const one: own.Direct = try .init(w.ptr, N, K, try image.function("tf_dsv41_ix_wp"));
    var x: own.Input = try .init(d, gpa, N, K);
    defer x.deinit(gpa);

    var stream = try cuda.Stream.init(d, false);
    defer stream.deinit();
    var sweep = try cuda.DeviceBuffer.alloc(d, 128 << 20); // more than any L2: what was in it is gone
    defer sweep.free();
    var fresh = try cuda.DeviceBuffer.alloc(d, 2 * own.rows_kernel * K);
    defer fresh.free();
    var a = try cuda.Event.init(d, true);
    defer a.deinit();
    var b = try cuda.Event.init(d, true);
    defer b.deinit();
    // every row count, also those the server leaves to the library: what it says of its sums, and what the bytes say
    for (1..own.rows_kernel + 1) |m| {
        const gemm = try pb.planned(.{ .m = m, .n = N, .k = K, .x_rs = K, .y_rs = N, .out_dt = .bf16 });
        const split = try gemm.split();
        const bad = try own.differing(pb, one, &x, own.rows_first, m);
        var ms: [2][repeats]f64 = undefined;
        for (0..repeats) |i| for (&ms, 0..) |*t, which| {
            try sweep.fill8(@truncate(i), stream.handle);
            // the window's rows are fresh in the L2, as they are behind the layer's norm
            try fresh.copyFrom(0, x.x.ptr, 2 * m * K, stream.handle);
            try a.record(stream);
            if (which == 0) try gemm.run(1.0, w.ptr, fresh.ptr, 0.0, x.y.ptr, pb.ws[0].ptr, pb.ws[0].len, stream.handle) else try one.run(stream, fresh.ptr, x.y.ptr, m, K, N);
            try b.record(stream);
            try b.synchronize();
            t[i] = try cuda.Event.elapsedMs(a, b);
        };
        std.debug.print("RESULT ix-wp {d} rows: cuBLASLt {d:.1} us (k in {d}, scheme {d}), own kernel {d:.1} us, {d} of {d} values differ{s}\n", .{ m, 1e3 * check.median(&ms[0]), split.parts, split.scheme, 1e3 * check.median(&ms[1]), bad, own.rows_first / m * m * N, if (one.standsFor(w.ptr, m, N, K, split)) ", taken" else "" });
    }
    // the server's own comparison at its start
    const mask = own.compare(pb, one, &x, own.rows_first) catch |e| return check.expect(false, "ix-wp: not the library's bytes at every row count taken ({t})", .{e});
    try check.expect(mask != 0, "ix-wp: this library cuts the sums at every row count: nothing for the kernel to do", .{});
    // each must be refused by the same comparison: the kernel on another matrix (one value's lowest bit), and on one a row off
    var other = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(hw));
    defer other.free();
    const at = 7 * K + 1234;
    try other.upload(2 * at, std.mem.asBytes(&(hw[at] ^ 1)));
    for ([_]u64{ other.ptr, w.ptr + 2 * 256 }) |wrong| {
        var bad = one;
        bad.run_on = wrong;
        if (own.compare(pb, bad, &x, own.rows_first)) |_| return check.expect(false, "ix-wp: the comparison lets a wrong matrix pass, so it proves nothing", .{}) else |e| if (e != error.IxWpOtherBytes) return e;
    }
    check.pass("ix-wp: cuBLASLt's bytes at the row counts of mask 0x{x}, {d} values a row count; two wrong matrices refused", .{ mask, own.rows_first * N });
}
