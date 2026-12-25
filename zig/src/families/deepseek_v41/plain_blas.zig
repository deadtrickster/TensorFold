//! cuBLASLt BF16 Tensor Core GEMM for TF_DSV41_FLOAT_LINEAR `.plain` projections.
//! Replaces the 1-element-per-CTA FP64 Triton `_plain` kernel with FP32-accumulating BF16 GEMM.

const std = @import("std");
const cuda = @import("cuda");
const lt_mod = cuda.cublaslt;
const engram_x8 = @import("engram_x8.zig");
const ix_wp = @import("ix_wp.zig");

pub const PlainBlas = struct {
    const capacity = 256;
    const max_streams = 4;
    pub const workspace_bytes: usize = 8 * 1024 * 1024;

    pub const Key = struct {
        m: u64,
        n: u64,
        k: u64,
        x_rs: u64,
        y_rs: u64,
        out_dt: lt_mod.DataType,
    };

    const Entry = struct {
        key: Key,
        gemm: lt_mod.Gemm,
    };

    lt: lt_mod.Library,
    handle: lt_mod.Handle,
    // One pre-allocated workspace per distinct CUDA stream (e.g., main + TF_DSV41_BRANCHES side stream)
    // so concurrent cublasLtMatmul calls never collide on split-K workspace memory, and no allocations
    // happen during CUDA graph capture.
    ws: [max_streams]cuda.DeviceBuffer,
    streams: [max_streams]cuda.abi.Stream = @splat(null),
    n_streams: usize = 0,
    entries: [capacity]Entry = undefined,
    len: usize = 0,
    next_evict: usize = 0,
    /// TF_DSV41_ENGRAM_X8: matrices also held in 8 bits, which a window of 2-16 rows reads instead, for the same bytes
    twins: std.ArrayList(engram_x8.Twin) = .empty,
    /// TF_DSV41_IX_WP_KERNEL: matrices our own kernel reads where the library sums k in one chain, for the same bytes
    directs: std.ArrayList(ix_wp.Direct) = .empty,

    pub fn init(d: *const cuda.Driver) !*PlainBlas {
        const pb = try std.heap.page_allocator.create(PlainBlas);
        errdefer std.heap.page_allocator.destroy(pb);
        pb.lt = try lt_mod.Library.open();
        errdefer pb.lt.close();
        pb.handle = try lt_mod.createHandle(&pb.lt);
        errdefer _ = pb.lt.api.cublasLtDestroy(pb.handle);
        var allocated: usize = 0;
        errdefer for (pb.ws[0..allocated]) |*b| b.free();
        for (&pb.ws) |*b| {
            b.* = try cuda.DeviceBuffer.alloc(d, workspace_bytes);
            allocated += 1;
        }
        pb.streams = @splat(null);
        pb.n_streams = 0;
        pb.len = 0;
        pb.next_evict = 0;
        pb.twins = .empty;
        pb.directs = .empty;
        // Tiny warmup on scratch inside ws[0] so cuBLASLt initializes its context before any graph capture.
        if (lt_mod.Gemm.init(&pb.lt, pb.handle, .{
            .ta = .t,
            .tb = .n,
            .m = 16,
            .n = 16,
            .k = 16,
            .a = .bf16,
            .b = .bf16,
            .c = .bf16,
            .lda = 16,
            .ldb = 16,
            .ldc = 16,
        }, workspace_bytes - 4096)) |warm_val| {
            var warm = warm_val;
            defer warm.deinit();
            warm.run(1.0, pb.ws[0].ptr, pb.ws[0].ptr + 1024, 0.0, pb.ws[0].ptr + 2048, pb.ws[0].ptr + 4096, workspace_bytes - 4096, null) catch {};
            d.synchronize() catch {};
        } else |_| {}
        std.log.scoped(.dsv41).info("plain_blas: cuBLASLt BF16 Tensor Core GEMM enabled ({d}x{d} MiB per-stream workspaces)", .{ max_streams, workspace_bytes >> 20 });
        return pb;
    }

    pub fn deinit(pb: *PlainBlas) void {
        for (pb.entries[0..pb.len]) |*e| e.gemm.deinit();
        pb.twins.deinit(std.heap.page_allocator);
        pb.directs.deinit(std.heap.page_allocator);
        for (&pb.ws) |*b| b.free();
        _ = pb.lt.api.cublasLtDestroy(pb.handle);
        pb.lt.close();
        std.heap.page_allocator.destroy(pb);
    }

    /// From here on `run` reads `t` in its matrix's place where it stands for it.
    pub fn addTwin(pb: *PlainBlas, t: engram_x8.Twin) !void {
        try pb.twins.append(std.heap.page_allocator, t);
    }

    pub fn addDirect(pb: *PlainBlas, t: ix_wp.Direct) !void {
        try pb.directs.append(std.heap.page_allocator, t);
    }

    /// Before `t` serves: its bytes against the GEMM's own at every row count it takes, on this device with this library.
    /// How the library joins the parts of k it says (engram_x8.Order); in which order it adds inside a part it does not, and a
    /// change of that shows in about 1 of 14,000 BF16 values. So each row count is compared on 16 rows or more: 200,000 values.
    pub fn compareTwin(pb: *PlainBlas, d: *const cuda.Driver, gpa: std.mem.Allocator, t: engram_x8.Twin) !void {
        const most = engram_x8.rows_max;
        const s: cuda.Stream = .borrowed(d, null);
        const n: usize = @intCast(t.n);
        const k: usize = @intCast(t.k);
        const hx = try gpa.alloc(u16, 2 * most * k);
        defer gpa.free(hx);
        var r: u64 = 0x9e3779b97f4a7c15;
        for (hx) |*v| v.* = engram_x8.probe(&r);
        var x = try cuda.DeviceBuffer.allocVia(d, 2 * hx.len, null);
        defer x.free();
        try x.upload(0, std.mem.sliceAsBytes(hx));
        var y = try cuda.DeviceBuffer.allocVia(d, 2 * 2 * most * n, null); // the GEMM's rows, then the twin's
        defer y.free();
        const hy = try gpa.alloc(u16, 2 * most * n);
        defer gpa.free(hy);
        for (engram_x8.rows_min..most + 1) |m| {
            const gemm = try pb.planned(.{ .m = m, .n = n, .k = k, .x_rs = k, .y_rs = n, .out_dt = .bf16 });
            const order: engram_x8.Order = try .of(try gemm.split(), k);
            var from: usize = 0;
            while (from < most) : (from += m) {
                try y.fill32(0x7fc1_7fc1, s.handle); // before the two products on the same stream
                const xp = x.ptr + 2 * from * k;
                try gemm.run(1.0, t.w, xp, 0.0, y.ptr, pb.ws[0].ptr, pb.ws[0].len, s.handle);
                try t.run(s, xp, y.ptr + 2 * most * n, m, k, n, order);
                try s.synchronize();
                try y.download(0, std.mem.sliceAsBytes(hy));
                for (hy[0 .. most * n], hy[most * n ..], 0..) |a, b, i| if (a != b or (a & 0x7f80 == 0x7f80) != (i >= m * n)) {
                    std.log.scoped(.dsv41).err("TF_DSV41_ENGRAM_X8: at {d} rows output {d} is {x:0>4} from cuBLASLt and {x:0>4} from the 8-bit kernel: not started", .{ m, i, a, b });
                    return error.EngramX8OtherBytes;
                };
            }
        }
    }

    pub fn workspaceFor(pb: *PlainBlas, stream: cuda.Stream) !cuda.DeviceBuffer {
        for (pb.streams[0..pb.n_streams], 0..) |h, i| {
            if (h == stream.handle) return pb.ws[i];
        }
        if (pb.n_streams < max_streams) {
            const idx = pb.n_streams;
            pb.streams[idx] = stream.handle;
            pb.n_streams += 1;
            return pb.ws[idx];
        }
        return error.TooManyBlasStreams;
    }

    /// Row-major OUT[m, n] (stride y_rs) = X[m, k] (stride x_rs) @ W[n, k]^T (stride k), BF16 inputs, FP32 accumulate.
    pub fn run(pb: *PlainBlas, stream: cuda.Stream, x: u64, w: u64, out: u64, m: u64, n: u64, k: u64, x_rs: u64, y_rs: u64) !void {
        return pb.runTyped(stream, x, w, out, m, n, k, x_rs, y_rs, .bf16);
    }

    pub fn runF32(pb: *PlainBlas, stream: cuda.Stream, x: u64, w: u64, out: u64, m: u64, n: u64, k: u64, x_rs: u64, y_rs: u64) !void {
        return pb.runTyped(stream, x, w, out, m, n, k, x_rs, y_rs, .f32);
    }

    fn runTyped(pb: *PlainBlas, stream: cuda.Stream, x: u64, w: u64, out: u64, m: u64, n: u64, k: u64, x_rs: u64, y_rs: u64, out_dt: lt_mod.DataType) !void {
        const ws = try pb.workspaceFor(stream);
        const gemm = try pb.planned(.{ .m = m, .n = n, .k = k, .x_rs = x_rs, .y_rs = y_rs, .out_dt = out_dt });
        if (out_dt == .bf16) for (pb.twins.items) |*t| {
            if (t.standsFor(w, m, n, k)) return t.run(stream, x, out, m, x_rs, y_rs, try engram_x8.Order.of(try gemm.split(), k));
        };
        if (out_dt == .bf16) for (pb.directs.items) |*t| {
            if (w == t.w and t.standsFor(w, m, n, k, try gemm.split())) return t.run(stream, x, out, m, x_rs, y_rs);
        };
        return gemm.run(1.0, w, x, 0.0, out, ws.ptr, ws.len, stream.handle);
    }

    /// The plan of a shape, made the first time it is asked for; valid until the next call.
    pub fn planned(pb: *PlainBlas, key: Key) !*const lt_mod.Gemm {
        for (pb.entries[0..pb.len]) |*e| {
            if (std.meta.eql(e.key, key)) return &e.gemm;
        }
        const gemm = try lt_mod.Gemm.init(&pb.lt, pb.handle, .{
            .ta = .t,
            .tb = .n,
            .m = key.n,
            .n = key.m,
            .k = key.k,
            .a = .bf16,
            .b = .bf16,
            .c = key.out_dt,
            .lda = key.k,
            .ldb = key.x_rs,
            .ldc = key.y_rs,
        }, workspace_bytes);
        const slot = if (pb.len < capacity) blk: {
            const idx = pb.len;
            pb.len += 1;
            break :blk idx;
        } else blk: {
            const idx = pb.next_evict;
            pb.entries[idx].gemm.deinit();
            pb.next_evict = (pb.next_evict + 1) % capacity;
            break :blk idx;
        };
        pb.entries[slot] = .{ .key = key, .gemm = gemm };
        return &pb.entries[slot].gemm;
    }
};
