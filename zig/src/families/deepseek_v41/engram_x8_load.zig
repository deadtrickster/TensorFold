//! TF_DSV41_ENGRAM_X8's copies (engram_x8.zig), made once the weights are up; the weights own their memory.

const std = @import("std");
const cuda = @import("cuda");
const dk = @import("dsv41_kernels");
const Weights = @import("cuda_weights.zig").Weights;

const x8 = dk.engram_x8;
const log = std.log.scoped(.dsv41);

/// Every engram.wkv this rank holds, packed; the order of its sums asked, and its bytes compared with the GEMM's, at
/// every row count: an unknown order or another byte stops the boot here, not a window later.
pub fn install(d: *const cuda.Driver, k: *const dk.Kernels, weights: *Weights, rank: u32) !void {
    const pb = k.plain_blas orelse return error.EngramX8NeedsCublasLt;
    const f = try k.engramX8();
    var added: usize = 0;
    var it = weights.map.iterator();
    while (it.next()) |e| if (std.mem.endsWith(u8, e.key_ptr.*, ".engram.wkv.plain")) {
        const t = e.value_ptr;
        if (t.kind != .bf16) return error.EngramX8NeedsBf16; // TF_DSV41_ENGRAM_WKV_FP8 holds it in another form
        const n = t.shape[0];
        const kk = t.shape[1];
        try weights.bufs.ensureUnusedCapacity(weights.gpa, 1);
        const buf = try cuda.DeviceBuffer.alloc(d, x8.Twin.bytes(n, kk));
        weights.bufs.appendAssumeCapacity(buf);
        weights.bytes += buf.len;
        added += buf.len;
        const twin = try x8.pack(d, f, .borrowed(d, null), t.ptr, n, kk, buf.ptr);
        var parts: [x8.rows_max - x8.rows_min + 1]i32 = undefined;
        for (&parts, x8.rows_min..) |*p, m| {
            const split = try (try pb.planned(.{ .m = m, .n = n, .k = kk, .x_rs = kk, .y_rs = n, .out_dt = .bf16 })).split();
            const order = x8.Order.of(split, kk) catch |err| {
                log.err("TF_DSV41_ENGRAM_X8: at {d} rows cuBLASLt cuts k in {d} with reduction scheme {d}, which the kernel does not follow", .{ m, split.parts, split.scheme });
                return err;
            };
            p.* = order.parts;
        }
        try pb.compareTwin(d, weights.gpa, twin);
        try pb.addTwin(twin);
        if (rank == 0) log.info("engram x8: {s} also in 8 bits, every value exact, the same bytes out at 2-16 rows; parts of k at 2-16 rows as cuBLASLt cuts it: {any}", .{ e.key_ptr.*, parts });
    };
    if (added == 0) return error.EngramX8NoMatrix;
    if (rank == 0) log.info("engram x8: +{d} MiB (TF_DSV41_ENGRAM_X8=1)", .{added >> 20});
}
