//! TF_DSV41_ATTN_WRITE and _FEW: with a switch on, a written round's attention with chosen keys goes to attn_wr.cuh with the very argument
//! block split_kernel gets, five blocks a row, up to 8 rows in one cluster; every other attention launch is the one before.
const std = @import("std");
const cuda = @import("cuda");
const dk = @import("dsv41_kernels");
const block = @import("block.zig");
const calls = @import("block_calls.zig");
const Config = @import("config.zig").Config;
const rp = dk.replay;
const Args = dk.ops.attn.Args;
const t = std.testing;

/// An address for a tensor: its own terabyte by name, the offset inside kept.
fn addr(x: calls.Tensor) u64 {
    const name = switch (x.role) {
        .weight, .buf => |r| r,
        .empty => return 0,
    };
    return (1 << 60) + ((std.hash.Wyhash.hash(3, name) & 0xffff) << 40) + ((std.hash.Wyhash.hash(4, name) & 0xff) << 8) + @as(u64, @intCast(x.offset));
}

fn arg(a: std.mem.Allocator, x: calls.Arg) !rp.Arg {
    return switch (x) {
        .i => |v| .{ .int = v },
        .f => |v| .{ .float = v },
        .b => |v| .{ .boolean = v },
        .none => .none,
        .t, .opaque_table => |v| .{ .tensor = .{ .ptr = addr(v), .dtype = std.meta.stringToEnum(rp.DType, @tagName(v.dt)).?, .shape = v.shape, .stride = v.stride } },
        .list => |l| blk: {
            const out = try a.alloc(rp.Arg, l.len);
            for (l, out) |v, *q| q.* = try arg(a, v);
            break :blk .{ .list = out };
        },
    };
}

const Launch = struct { f: usize, grid: [3]c_uint, threads: c_uint, shared: c_uint, cluster: c_uint, args: Args };

/// The driver's two launch calls: keeps the last launch.
const Fake = struct {
    var last: Launch = undefined;
    var n: usize = 0;
    fn keep(f: cuda.abi.Function, grid: [3]c_uint, threads: c_uint, shared: c_uint, cluster: c_uint, args: ?[*]?*anyopaque) cuda.abi.Result {
        last = .{ .f = @intFromPtr(f.?), .grid = grid, .threads = threads, .shared = shared, .cluster = cluster, .args = @as(*const Args, @ptrCast(@alignCast(args.?[0].?))).* };
        n += 1;
        return cuda.abi.success;
    }
    fn plain(f: cuda.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, smem: c_uint, _: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        return keep(f, .{ gx, gy, gz }, bx * by * bz, smem, 1, args);
    }
    fn ex(c: *const cuda.abi.LaunchConfig, f: cuda.abi.Function, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        if (c.num_attrs != 1) return 1;
        return keep(f, .{ c.grid_x, c.grid_y, c.grid_z }, c.block_x * c.block_y * c.block_z, c.shared_bytes, c.attrs.?[0].value.cluster_dim.x, args);
    }
};

test "a written round's attention: the new kernel is given split_kernel's arguments, every other launch stays" {
    var driver: cuda.Driver = undefined;
    driver.func_name = null;
    driver.api.cuLaunchKernel = Fake.plain;
    driver.api.cuLaunchKernelEx = Fake.ex;
    const ctx: cuda.abi.Context = @ptrFromInt(0x70b2);
    const was = cuda.launch.currentContext();
    try cuda.launch.retainSharedOptin(ctx, 101_376);
    cuda.launch.setCurrentContext(ctx);
    defer {
        cuda.launch.setCurrentContext(was);
        _ = cuda.launch.releaseSharedOptin(ctx);
    }
    var k: dk.Kernels = undefined;
    k.pfd_fp8_scratch = null;
    k.plain_blas = null;
    k.ops.attn_part = null;
    for (&k.ops.attn, 0..) |*f, i| f.* = .{ .d = &driver, .handle = @ptrFromInt(10 + i) };
    for (&k.ops.attn_split, 0..) |*row, p| for (row, 0..) |*f, i| {
        f.* = .{ .d = &driver, .handle = @ptrFromInt(100 * (p + 1) + i) };
    };
    const stream: cuda.Stream = .{ .d = &driver, .handle = null };
    const cfg: Config = .{};
    const pages = @divExact(1 << 20, block.Pool.page);
    const live: block.Options = .{ .world = 2, .rank = 1, .limit = 1 << 20, .rope_rows = (1 << 20) + 2048, .branches = true, .r1 = true, .taps = true, .pool = .{ .comp_pages = pages + 1, .ik_pages = pages + 1, .pts = pages } };
    var alone = live;
    alone.world = 1; // 64 heads: the new kernel is built for 32
    alone.rank = 0;
    var plain = live;
    plain.r1 = false; // q arrives rotated: attn_kernel
    var moved: usize = 0;
    var few: usize = 0;
    var stayed: usize = 0;
    for ([_]block.Options{ live, alone, plain }) |o| for ([_]i64{ 1, 2, 3, 4, 5, 8, 9, 16, 32, 33, 64 }) |n| for ([_]bool{ false, true }) |chats| {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const w = try @import("prefill_heads_test.zig").widths(a);
        for (try block.emit(a, &cfg, &w, o, &.{ 0, 2, 5, 20 }, n, 2048, true)) |*c| {
            if (!std.mem.eql(u8, c.name, "tf_dsv41_attn_cuda_v1.attn")) continue;
            const args = try a.alloc(rp.Arg, c.args.len);
            for (c.args, args) |v, *q| q.* = try arg(a, v.arg);
            if (chats) { // rowmode.zig: each row's position and slot, the page tables a slot apart
                args[9] = .{ .tensor = .{ .ptr = 0x4000, .dtype = .i64, .shape = &.{n}, .stride = &.{1} } };
                args[10] = .{ .tensor = .{ .ptr = 0x5000, .dtype = .i64, .shape = &.{n}, .stride = &.{1} } };
                args[21] = .{ .int = pages };
            }
            var scratch: rp.Scratch = .{ .ptr = 0, .len = 0 };
            const before = Fake.n;
            k.ops.attn_wr = null;
            k.ops.attn_few = null;
            try t.expect(try rp.call(&k, stream, "tf_dsv41_attn_cuda_v1", "attn", args, &.{}, &scratch));
            const old = Fake.last;
            const f = struct {
                fn f(d: *cuda.Driver, h: usize) cuda.Function {
                    return .{ .d = d, .handle = @ptrFromInt(h) };
                }
            }.f;
            for ([_][2]bool{ .{ true, false }, .{ false, true }, .{ true, true } }) |on| {
                k.ops.attn_wr = if (on[0]) .{ .cl = .{ f(&driver, 1), f(&driver, 2) }, .one = .{ f(&driver, 3), f(&driver, 4) } } else null;
                k.ops.attn_few = if (on[1]) .{ .four = .{ f(&driver, 5), f(&driver, 6) }, .two = .{ f(&driver, 7), f(&driver, 8) } } else null;
                try t.expect(try rp.call(&k, stream, "tf_dsv41_attn_cuda_v1", "attn", args, &.{}, &scratch));
                var want = old;
                const ours = o.world == 2 and o.r1 and old.args.has_comp != 0;
                if (ours and on[1] and n <= 4) {
                    want.f = @as(usize, if (n <= 2) 5 else 7) + @intFromBool(chats);
                    want.grid = .{ 5, if (n <= 2) 4 else 2, @intCast(n) };
                    want.shared = 87680;
                    want.cluster = 5;
                    few += 1;
                } else if (ours and on[0] and n >= 3 and n <= 32) {
                    want.f = @as(usize, if (n <= 8) 1 else 3) + @intFromBool(chats);
                    want.grid = .{ 5, 1, @intCast(n) };
                    want.shared = 90240;
                    want.cluster = if (n <= 8) 5 else 1;
                    moved += 1;
                } else stayed += 1;
                if (ours) try t.expect(old.args.q != 0 and old.args.cv != 0 and old.args.tok != 0 and old.args.pt != 0 and (old.args.pts != 0) == chats and old.args.qrope == 1 and old.args.H == 32);
                want.threads = 256;
                try t.expectEqualDeep(want, Fake.last);
            }
            try t.expectEqual(before + 4, Fake.n);
        }
    };
    try t.expect(moved > 0 and few > 0 and stayed > 0);
}
