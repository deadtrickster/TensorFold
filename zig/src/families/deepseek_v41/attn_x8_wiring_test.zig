//! TF_DSV41_ATTN_PF_X8 on the prefill emitter and at the driver: the attention is given what tf_dsv41_attn_cuda_v1.pf gets, wo_a's
//! four products what their fused calls name, each group's rows, scales and factors its own; every other call is the one before.
const std = @import("std");
const cuda = @import("cuda");
const dk = @import("dsv41_kernels");
const block = @import("block.zig");
const bp = @import("block_prefill.zig");
const calls = @import("block_calls.zig");
const buffers = @import("buffers.zig");
const Config = @import("config.zig").Config;
const rp = dk.replay;
const t = std.testing;

const pfd: @import("knob_types.zig").PfDense = .{};
const pages = @divExact(1 << 20, block.Pool.page);
const base: block.Options = .{ .world = 2, .rank = 1, .limit = 1 << 20, .rope_rows = (1 << 20) + 2048, .branches = true, .r1 = true, .taps = true, .pfd = &pfd, .attn_pf_cuda = true, .pool = .{ .comp_pages = pages + 1, .ik_pages = pages + 1, .pts = pages } };
const layers = [_]u32{ 0, 2, 5, 20 };

/// Every projection of attention at `k2` / 2 bits: the served pack's 5, or 4 (0224).
fn widths(a: std.mem.Allocator, k2: u32) !block.Widths {
    var w = try @import("prefill_heads_test.zig").widths(a);
    var it = w.dense.iterator();
    while (it.next()) |d| if (std.mem.indexOf(u8, d.key_ptr.*, ".attn.w") != null) {
        d.value_ptr.* = k2;
    };
    return w;
}

fn is(c: calls.Call, name: []const u8) bool {
    return std.mem.eql(u8, c.name, name);
}

/// Pairs `on` with `off` call for call; returns how many attentions moved.
fn compare(off: []const calls.Call, on: []const calls.Call, n: i64) !usize {
    try t.expectEqual(off.len, on.len);
    var moved: usize = 0;
    var left: usize = 0; // wo_a products still to come after a moved attention
    var suh: [4]calls.Arg = undefined;
    for (off, on) |f, c| {
        if (is(c, "tf_dsv41_attn_cuda_v1.pf_x8")) {
            try t.expect(is(f, "tf_dsv41_attn_cuda_v1.pf") and left == 0);
            for (f.args[0..17], c.args[0..17], 0..) |x, y, i| if (i != 12) try t.expectEqualDeep(x.arg, y.arg);
            const o = f.args[12].arg.t;
            const x8 = c.args[12].arg.t;
            const sc = c.args[17].arg.t;
            try t.expectEqualStrings(o.role.buf, x8.role.buf);
            try t.expectEqualStrings(o.role.buf, sc.role.buf);
            try t.expect(x8.dt == .u8 and sc.dt == .f32 and x8.offset == 0 and o.offset == 0);
            try t.expectEqualSlices(i64, o.shape, x8.shape);
            try t.expectEqualSlices(i64, o.stride, x8.stride);
            try t.expectEqualSlices(i64, &.{ 4, n }, sc.shape);
            // rows, then scales, inside the bytes the 16-bit rows take, and to their very end
            try t.expect(@as(i64, @intCast(buffers.extent(x8))) <= sc.offset);
            try t.expectEqual(buffers.extent(o), buffers.extent(sc));
            for (&suh, c.args[18..22]) |*s, x| s.* = x.arg;
            left = 4;
            moved += 1;
        } else if (is(c, "tf_dsv41_pfdense_v1.gemm_x8")) {
            try t.expect(is(f, "tf_dsv41_pfdense_v1.gemm") and left > 0);
            const g: i64 = @intCast(4 - left);
            left -= 1;
            const x = f.args[11].arg.t; // the group's 16-bit rows
            const x8 = c.args[0].arg.t;
            const sc = c.args[1].arg.t;
            try t.expectEqualDeep(f.args[12].arg, suh[@intCast(g)]); // the factors attention was given are this product's
            try t.expect(x8.dt == .u8 and x8.offset * 2 == x.offset and x.offset == g * n * 4096 * 2);
            try t.expectEqualSlices(i64, x.shape, x8.shape);
            try t.expectEqualSlices(i64, x.stride, x8.stride);
            try t.expect(sc.dt == .f32 and sc.offset == 4 * n * (8192 - 4) + g * n * 4 and sc.shape[0] == n);
            // words, strides, svh, out, K2, lanes, cfg, group
            for ([_]usize{ 1, 2, 3, 4, 6, 7, 8, 9, 10 }, c.args[2..11]) |from, y| try t.expectEqualDeep(f.args[from].arg, y.arg);
        } else try t.expectEqualDeep(f, c);
    }
    try t.expectEqual(@as(usize, 0), left);
    return moved;
}

test "TF_DSV41_ATTN_PF_X8 on the prefill emitter: the calls it replaces, nothing else; what it cannot take stays as it is" {
    const cfg: Config = .{};
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const w = try widths(a, 10);
    var on = base;
    on.attn_pf_x8 = true;
    var plan: buffers.Plan = .{ .a = a };
    var before: buffers.Plan = .{ .a = a };
    try plan.add(try bp.emitPrefill(a, &cfg, &w, on, &layers, 2048, 8192, true));
    try before.add(try bp.emitPrefill(a, &cfg, &w, base, &layers, 2048, 8192, true));
    // no byte of workspace more or less, role for role
    try t.expectEqual(before.sizes.count(), plan.sizes.count());
    for (before.sizes.keys(), before.sizes.values()) |role, v| try t.expectEqual(@as(?@TypeOf(v), v), plan.sizes.get(role));
    for ([_]i64{ 2048, 2047, 1024, 300, 129, 128, 127, 17, 12, 1 }) |n| {
        const off = try bp.emitPrefill(a, &cfg, &w, base, &layers, n, 8192, true);
        try t.expectEqual(@as(usize, if (n >= 128) layers.len else 0), try compare(off, try bp.emitPrefill(a, &cfg, &w, on, &layers, n, 8192, true), n));
        // with the joined dense products too
        var j = base;
        j.pfd_join = true;
        var jx = j;
        jx.attn_pf_x8 = true;
        try t.expectEqual(@as(usize, if (n >= 128) layers.len else 0), try compare(try bp.emitPrefill(a, &cfg, &w, j, &layers, n, 8192, true), try bp.emitPrefill(a, &cfg, &w, jx, &layers, n, 8192, true), n));
    }
    // one group of layer 5 at another width, on a plain copy, or kept as floats: that layer's four stay on the fused calls
    var narrow = try widths(a, 10);
    try narrow.dense.put(a, "L5.attn.wo_a.2", 16);
    try t.expectEqual(@as(usize, 3), try compare(try bp.emitPrefill(a, &cfg, &narrow, base, &layers, 2048, 0, true), try bp.emitPrefill(a, &cfg, &narrow, on, &layers, 2048, 0, true), 2048));
    // 4-bit projections (0224), alone and one group among 5-bit ones: they move as the 5-bit ones do
    var one = try widths(a, 10);
    try one.dense.put(a, "L5.attn.wo_a.2", 8);
    for ([_]block.Widths{ try widths(a, 8), one }) |f| for ([_]i64{ 2048, 128, 127 }) |n| {
        try t.expectEqual(@as(usize, if (n >= 128) layers.len else 0), try compare(try bp.emitPrefill(a, &cfg, &f, base, &layers, n, 0, true), try bp.emitPrefill(a, &cfg, &f, on, &layers, n, 0, true), n));
    };
    // whole programs that stay call for call: no fused dense, Triton's attention, split KV, one rank (64 heads), row pieces
    const Case = struct { what: enum { dense, triton, split, alone, pieces } };
    for (std.enums.values(@FieldType(Case, "what"))) |what| {
        var o = base;
        switch (what) {
            .dense => o.pfd = null,
            .triton => o.attn_pf_cuda = false,
            .split => o.pool.?.split = true,
            .alone => {
                o.world = 1;
                o.rank = 0;
            },
            .pieces => o.pf_overlap = 2,
        }
        var x = o;
        x.attn_pf_x8 = true;
        try t.expectEqualDeep(try bp.emitPrefill(a, &cfg, &w, o, &layers, 2048, 0, true), try bp.emitPrefill(a, &cfg, &w, x, &layers, 2048, 0, true));
    }
    // several chats' segments in one run
    const spans = [_]bp.Span{ .{ .slot = 0, .start = 0, .n = 1000 }, .{ .slot = 1, .start = 4096, .n = 1048 } };
    const many = try bp.emitMulti(a, &cfg, &w, on, &layers, &spans, .whole);
    try t.expectEqualDeep(try bp.emitMulti(a, &cfg, &w, base, &layers, &spans, .whole), many);
    var multi: buffers.Plan = .{ .a = a };
    try multi.add(many);
    try t.expect(multi.sizes.get("L.o").? <= plan.sizes.get("L.o").?);
}

/// An address for a tensor: its own terabyte by name, the offset inside kept.
fn addr(x: calls.Tensor) u64 {
    const name = switch (x.role) {
        .weight, .buf => |r| r,
        .empty => return 0,
    };
    return (1 << 60) + ((std.hash.Wyhash.hash(3, name) & 0xffff) << 40) + ((std.hash.Wyhash.hash(4, name) & 0xff) << 8) + @as(u64, @intCast(x.offset));
}

fn argsOf(a: std.mem.Allocator, c: calls.Call) ![]rp.Arg {
    const out = try a.alloc(rp.Arg, c.args.len);
    for (c.args, out) |x, *q| q.* = switch (x.arg) {
        .i => |v| .{ .int = v },
        .f => |v| .{ .float = v },
        .b => |v| .{ .boolean = v },
        .none => .none,
        .t, .opaque_table => |v| .{ .tensor = .{ .ptr = addr(v), .dtype = std.meta.stringToEnum(rp.DType, @tagName(v.dt)).?, .shape = v.shape, .stride = v.stride } },
        .list => return error.Unexpected,
    };
    return out;
}

/// The driver's launch call: the last launch, its first argument as bytes, its second as given.
const Fake = struct {
    var f: usize = 0;
    var grid: [3]c_uint = undefined;
    var block_smem: [2]c_uint = undefined;
    var params: ?[*]?*anyopaque = null;
    var seen: usize = 0;
    var pf: dk.attn_pf.Args = undefined;
    var x8: dk.attn_pf.x8.Out = undefined;
    var mul: dk.ops.pfd.Args = undefined;
    var xsc: u64 = 0;
    fn launch(h: cuda.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, smem: c_uint, _: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        f = @intFromPtr(h.?);
        grid = .{ gx, gy, gz };
        block_smem = .{ bx * by * bz, smem };
        seen += 1;
        if (f < 10) pf = @as(*const dk.attn_pf.Args, @ptrCast(@alignCast(args.?[0].?))).* else mul = @as(*const dk.ops.pfd.Args, @ptrCast(@alignCast(args.?[0].?))).*;
        if (f == 3 or f == 4) x8 = @as(*const dk.attn_pf.x8.Out, @ptrCast(@alignCast(args.?[1].?))).*;
        if (f >= 10) xsc = @as(*const u64, @ptrCast(@alignCast(args.?[1].?))).*;
        return cuda.abi.success;
    }
};

test "TF_DSV41_ATTN_PF_X8 at the driver: the present attention's arguments, wo_a's rows, scales and factors, and the multiply of them" {
    var driver: cuda.Driver = undefined;
    driver.func_name = null;
    driver.api.cuLaunchKernel = Fake.launch;
    const ctx: cuda.abi.Context = @ptrFromInt(0x70b3);
    const was = cuda.launch.currentContext();
    try cuda.launch.retainSharedOptin(ctx, 101_376);
    cuda.launch.setCurrentContext(ctx);
    defer {
        cuda.launch.setCurrentContext(was);
        _ = cuda.launch.releaseSharedOptin(ctx);
    }
    const h = struct {
        fn h(d: *cuda.Driver, i: usize) cuda.Function {
            return .{ .d = d, .handle = @ptrFromInt(i) };
        }
    }.h;
    var k: dk.Kernels = undefined;
    k.pfd_fp8_scratch = null;
    k.plain_blas = null;
    k.attn_pf = .{ .swa = h(&driver, 1), .comp = h(&driver, 2) };
    k.attn_pf_x8 = .{ .swa = h(&driver, 3), .comp = h(&driver, 4) };
    for (&k.ops.pfd_fp8, 0..) |*row, i| for (row, 0..) |*f, j| {
        f.* = h(&driver, 10 + 2 * i + j);
    };
    const stream: cuda.Stream = .{ .d = &driver, .handle = null };
    var scratch: rp.Scratch = .{ .ptr = 0, .len = 0 };
    const cfg: Config = .{};
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var on = base;
    on.attn_pf_x8 = true;
    for ([_]u32{ 10, 8 }) |k2| for ([_]i64{ 2048, 300, 128 }) |n| for ([_]bool{ false, true }) |join| {
        const w = try widths(a, k2);
        k.ops.pfd_join = if (join) .{ .pair = h(&driver, 20), .swiglu = h(&driver, 21), .tiles = .{ .{ h(&driver, 22), h(&driver, 23) }, .{ h(&driver, 24), h(&driver, 25) } } } else null;
        const off = try bp.emitPrefill(a, &cfg, &w, base, &layers, n, 8192, true);
        var attentions: usize = 0;
        var g: usize = 4;
        for (off, try bp.emitPrefill(a, &cfg, &w, on, &layers, n, 8192, true)) |old, c| {
            if (is(c, "tf_dsv41_attn_cuda_v1.pf_x8")) {
                try t.expectEqual(@as(usize, 4), g);
                try t.expect(try rp.call(&k, stream, "tf_dsv41_attn_cuda_v1", "pf", try argsOf(a, old), &.{}, &scratch));
                const now = Fake.pf;
                const now_f = Fake.f;
                const now_grid = Fake.grid;
                const now_block = Fake.block_smem;
                try t.expect(try rp.call(&k, stream, "tf_dsv41_attn_cuda_v1", "pf_x8", try argsOf(a, c), &.{}, &scratch));
                try t.expectEqualDeep(now, Fake.pf); // the output's address too: the same role's first byte
                try t.expectEqual(now_f + 2, Fake.f);
                try t.expectEqualDeep(now_grid, Fake.grid);
                try t.expectEqualDeep(now_block, Fake.block_smem);
                try t.expectEqual(now.out, Fake.x8.x8);
                try t.expectEqual(now.out + @as(u64, @intCast(4 * n * 8188)), Fake.x8.xsc);
                g = 0;
                attentions += 1;
            } else if (is(c, "tf_dsv41_pfdense_v1.gemm_x8")) {
                try t.expect(try rp.call(&k, stream, "tf_dsv41_pfdense_v1", "gemm_x8", try argsOf(a, c), &.{}, &scratch));
                const nn: u64 = @intCast(n);
                try t.expectEqual(addr(old.args[12].arg.t), Fake.x8.suh[g]);
                try t.expectEqual(Fake.x8.x8 + g * nn * 4096, Fake.mul.xh);
                try t.expectEqual(Fake.x8.xsc + g * nn * 4, Fake.xsc);
                try t.expectEqual(addr(old.args[1].arg.t), Fake.mul.T);
                try t.expectEqual(addr(old.args[4].arg.t), Fake.mul.svh);
                try t.expectEqual(addr(old.args[6].arg.t), Fake.mul.out);
                try t.expect(Fake.mul.M == n and Fake.mul.K == 4096 and Fake.mul.N == 1024 and Fake.mul.o_stride == 4096 and Fake.mul.bias == 0);
                const big = join and n >= 1024;
                // the lanes kernel and the 256-row tile of this width: pfd.fp8_k2s 8, 10, 12 and pfd_join.k2s 8, 10
                try t.expectEqual(@as(usize, if (k2 == 8) (if (big) 23 else 11) else (if (big) 25 else 13)), Fake.f);
                const tile: i64 = if (big) 256 else 128;
                try t.expectEqual(@as(c_uint, @intCast(@divFloor(n + tile - 1, tile) * 8)), Fake.grid[0]);
                g += 1;
            }
        }
        try t.expectEqual(@as(usize, 4), g);
        try t.expectEqual(layers.len, attentions);
    };
    // no kernel of the set, or rows the multiply cannot take: refused, never another path
    const cs = try bp.emitPrefill(a, &cfg, &try widths(a, 10), on, &layers, 2048, 8192, true);
    for (cs) |c| if (is(c, "tf_dsv41_attn_cuda_v1.pf_x8")) {
        const args = try argsOf(a, c);
        const before = Fake.seen;
        k.attn_pf_x8 = null;
        try t.expectError(error.AttnPfNotLoaded, rp.call(&k, stream, "tf_dsv41_attn_cuda_v1", "pf_x8", args, &.{}, &scratch));
        k.attn_pf_x8 = .{ .swa = h(&driver, 3), .comp = h(&driver, 4) };
        args[12].tensor.dtype = .bf16;
        try t.expectError(error.WrongArgument, rp.call(&k, stream, "tf_dsv41_attn_cuda_v1", "pf_x8", args, &.{}, &scratch));
        try t.expectEqual(before, Fake.seen);
        break;
    };
}
