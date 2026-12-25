//! TF_DSV41_IX_WP_KERNEL at the start: which row counts our kernel takes, and its bytes against cuBLASLt's (ix_wp.zig).

const std = @import("std");
const cuda = @import("cuda");
const dk = @import("dsv41_kernels");
const Weights = @import("cuda_weights.zig").Weights;

const log = std.log.scoped(.dsv41);

/// Every attn.ix_wp this rank holds. No row count with one chain of sums, or another byte, stops the start here.
pub fn install(d: *const cuda.Driver, k: *const dk.Kernels, weights: *const Weights, gpa: std.mem.Allocator, rank: u32) !void {
    const pb = k.plain_blas orelse return error.IxWpNeedsCublasLt;
    const f = try k.ixWp();
    var x: dk.ix_wp.Input = undefined;
    var found: usize = 0;
    var taken: u32 = 0;
    defer if (found > 0) x.deinit(gpa);
    var it = weights.map.iterator();
    while (it.next()) |e| if (std.mem.endsWith(u8, e.key_ptr.*, ".attn.ix_wp")) {
        const t = e.value_ptr;
        if (t.kind != .bf16) return error.IxWpNeedsBf16;
        const one: dk.ix_wp.Direct = try .init(t.ptr, t.shape[0], t.shape[1], f);
        if (found == 0) x = try .init(d, gpa, one.n, one.k) else if (one.n != x.n or one.k != x.k) return error.IxWpShapes;
        const mask = try dk.ix_wp.compare(pb, one, &x, if (found == 0) dk.ix_wp.rows_first else dk.ix_wp.rows_other);
        if (found == 0) taken = mask else if (mask != taken) return error.IxWpShapes;
        found += 1;
        try pb.addDirect(one);
    };
    if (found == 0) return error.IxWpNoMatrix;
    if (taken == 0) {
        log.err("TF_DSV41_IX_WP_KERNEL: this cuBLASLt cuts the sums at every row count, so the kernel would never run", .{});
        return error.IxWpNoRowCount;
    }
    if (rank == 0) log.info("search head weights: {d} matrices on our own kernel, cuBLASLt's bytes, at the row counts of mask 0x{x} (TF_DSV41_IX_WP_KERNEL=1)", .{ found, taken });
}
