//! Actual resolver calls and launches must agree with the measured resource contract.
const std = @import("std");
const cuda = @import("cuda");
const dk = @import("dsv41_kernels");
const contract = @import("core").contract;
const catalog = @import("catalog.zig");
const t = std.testing;

test "DeepSeek bounds: grouped resolver raises the dynamic shared-memory limit" {
    try catalog.collect();
    for (catalog.entries[0..catalog.count]) |e| {
        if (!std.mem.eql(u8, e.image, "dsv41_exl3_experts") or !std.mem.startsWith(u8, e.name[0..e.len], "_ZN15tf_exl3_experts12group_kernel")) continue;
        try t.expect(e.opt_in);
        try t.expectEqual(@as(u32, 49152), e.shared);
        return;
    }
    return error.MissingGroupKernel;
}

test "DeepSeek bounds: declarations match actual shared-memory opt-in calls" {
    try catalog.collect();
    for (catalog.entries[0..catalog.count]) |e| {
        if (!std.mem.startsWith(u8, e.image, "dsv41_")) continue;
        const r = for (contract.registry.all_cuda) |r| {
            if (std.mem.eql(u8, r.launch.image, e.image) and std.mem.eql(u8, r.launch.symbol, e.name[0..e.len])) break r;
        } else return error.MissingContract;
        try t.expectEqual(e.opt_in, r.launch.opt_in);
    }
}

test "DeepSeek bounds: supplied 13.2 usage fits every applicable target and planted excesses refuse" {
    const a = t.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    var problems: usize = 0;
    var checked: usize = 0;
    for (contract.registry.all_cuda) |r| {
        if (!std.mem.startsWith(u8, r.launch.image, "dsv41_")) continue;
        const usage = contract.registry.usageFor(r, .{ .major = 13, .minor = 2 });
        for (contract.limits.sms, usage) |sm, u| {
            if (contract.registry.targetDecision(r, sm, u) != .applicable) continue;
            problems += try contract.limits.cuda(r.launch, u, sm, &out, a);
            checked += 1;
            if (sm.sm == 121 and std.mem.eql(u8, r.launch.image, "dsv41_exl3_experts") and r.launch.dynamic == 49152) {
                var bad = r.launch;
                bad.opt_in = false;
                try t.expectEqual(@as(usize, 1), try contract.limits.cuda(bad, u, sm, &out, a));
                out.clearRetainingCapacity();
            }
            if (sm.sm == 121 and std.mem.eql(u8, r.launch.image, "dsv41_l2pf")) {
                var bad = r.launch;
                bad.threads = 1024;
                try t.expectEqual(@as(usize, 1), try contract.limits.cuda(bad, u, sm, &out, a));
                out.clearRetainingCapacity();
            }
        }
    }
    if (problems > 0) std.debug.print("DeepSeek bounds: {d} problems across {d} applicable measured pairs\n{s}", .{ problems, checked, out.items });
    try t.expect(checked > 0);
    try t.expectEqual(@as(usize, 0), problems);
}

test "DeepSeek bounds: L2 prefetch refuses excess threads before either driver launch" {
    const abi = cuda.abi;
    const Fake = struct {
        var calls: usize = 0;
        var threads: u32 = 0;
        fn launch(_: abi.Function, _: u32, _: u32, _: u32, x: u32, _: u32, _: u32, _: u32, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            calls += 1;
            threads = x;
            return abi.success;
        }
    };
    var driver: cuda.Driver = undefined;
    driver.api.cuLaunchKernel = Fake.launch;
    var f: dk.ops.Functions = undefined;
    f.segments = .{ .{ .d = &driver, .handle = @ptrFromInt(1) }, .{ .d = &driver, .handle = @ptrFromInt(2) } };
    const ops: dk.ops.Ops = .{ .f = &f, .s = .{ .d = &driver, .handle = null } };
    Fake.calls = 0;
    for ([_]bool{ false, true }) |bulk| {
        for ([_]usize{ 32, 256 }) |threads| {
            try ops.l2Segments(0x1000, 1, 4, threads, 4096, bulk);
            try t.expectEqual(threads, Fake.threads);
        }
        const before = Fake.calls;
        for ([_]usize{ 257, 1024 }) |threads|
            try t.expectError(error.Unsupported, ops.l2Segments(0x1000, 1, 4, threads, 4096, bulk));
        try t.expectEqual(before, Fake.calls);
    }
    try t.expectEqual(@as(usize, 4), Fake.calls);
}

test "DeepSeek bounds: the 1214 additions carry measured SM 121 use only on 13.3" {
    const reg = contract.registry;
    const a = t.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    var checked: usize = 0;
    for (reg.dsv41_1214) |r| {
        const usage = reg.usageFor(r, .{ .major = 13, .minor = 3 });
        try t.expectEqualDeep(reg.none, reg.usageFor(r, null));
        for ([_]u32{ 0, 2, 4, 5 }) |minor| {
            try t.expectEqualDeep(reg.none, reg.usageFor(r, .{ .major = 13, .minor = minor }));
        }
        for (contract.limits.sms, usage) |sm, u| {
            if (sm.sm != 121) {
                try t.expectEqual(@as(u32, 0), u.regs);
                continue;
            }
            try t.expect(u.regs > 0 and u.bound > 0 and r.launch.threads > 0);
            try t.expectEqual(@as(usize, 0), try contract.limits.cuda(r.launch, u, sm, &out, a));
            checked += 1;
        }
    }
    try t.expectEqual(@as(usize, 97), checked); // 80, the five kernels of TF_DSV41_DS_HEAD2, the four of TF_DSV41_PF_DENSE_JOIN, the four at 4 bits, four of the router's
}

test "DeepSeek bounds: a dense selection past 45 entries a thread launches topk_wide, its candidate blocks topk_b" {
    const abi = cuda.abi;
    const topk = dk.ops.topk;
    const Seen = struct { f: usize, grid: [3]u32, threads: u32, shared: u32, cluster: u32, args: topk.Args };
    const Fake = struct {
        var seen: [4]Seen = undefined;
        var n: usize = 0;
        fn launchEx(c: *const abi.LaunchConfig, f: abi.Function, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            const a: *align(1) const topk.Args = @ptrCast(args.?[0].?);
            seen[n] = .{ .f = @intFromPtr(f.?), .grid = .{ c.grid_x, c.grid_y, c.grid_z }, .threads = c.block_x, .shared = c.shared_bytes, .cluster = @intCast(c.attrs.?[0].value.cluster_dim.x), .args = a.* };
            n += 1;
            return abi.success;
        }
    };
    var driver: cuda.Driver = undefined;
    driver.func_name = null;
    driver.api.cuLaunchKernelEx = Fake.launchEx;
    const ctx: abi.Context = @ptrFromInt(0x70b1);
    const was = cuda.launch.currentContext();
    try cuda.launch.retainSharedOptin(ctx, 101_376);
    cuda.launch.setCurrentContext(ctx);
    defer {
        cuda.launch.setCurrentContext(was);
        _ = cuda.launch.releaseSharedOptin(ctx);
    }
    var f: dk.ops.Functions = undefined;
    f.topk_b = .{ .d = &driver, .handle = @ptrFromInt(1) };
    f.topk_wide = .{ .d = &driver, .handle = @ptrFromInt(2) };
    const ops: dk.ops.Ops = .{ .f = &f, .s = .{ .d = &driver, .handle = null } };
    var a: topk.Args = .{ .job = .{ .{ .nk = 1 << 20, .k = 512, .mode = 0, .ept = 257 }, .{ .nk = 1 << 17, .k = 2048, .mode = 2, .ept = 33 } }, .pos64 = 1, .ratio = 1, .bs = 8 };
    // 1M keys of the candidate source: the selection alone, then its blocks, each over the same rows and cluster
    Fake.n = 0;
    try ops.topKB(a, 2, 16, 8, 257);
    try t.expectEqual(@as(usize, 2), Fake.n);
    try t.expectEqualDeep([3]u32{ 8, 16, 1 }, Fake.seen[0].grid);
    try t.expect(Fake.seen[0].f == 2 and Fake.seen[0].shared == 0 and Fake.seen[0].cluster == 8 and Fake.seen[0].threads == topk.NT);
    try t.expectEqualDeep(a, Fake.seen[0].args);
    try t.expectEqualDeep([3]u32{ 8, 16, 1 }, Fake.seen[1].grid);
    try t.expect(Fake.seen[1].f == 1 and Fake.seen[1].shared == topk.smem(33) and Fake.seen[1].cluster == 8);
    try t.expectEqualDeep(a.job[1], Fake.seen[1].args.job[0]);
    // at the limit of the stored images both jobs stay one launch of topk_b
    a.job[0].ept = 45;
    a.job[0].nk = 184_320;
    a.job[1].ept = 7;
    Fake.n = 0;
    try ops.topKB(a, 2, 16, 8, 45);
    try t.expectEqual(@as(usize, 1), Fake.n);
    try t.expect(Fake.seen[0].f == 1 and Fake.seen[0].grid[2] == 2 and Fake.seen[0].shared == topk.smem(45));
    // only dense selections have the wide kernel
    a.job[0].ept = 47;
    a.job[0].mode = 2;
    try t.expectError(error.Shape, ops.topKB(a, 1, 16, 8, 47));
    try t.expectEqual(@as(usize, 1), Fake.n);
}

test "DeepSeek bounds: gate/up's forms take the emitted arguments; the fill form gets the down launch's tables and a plane of blocks more" {
    const abi = cuda.abi;
    const exl3 = dk.exl3;
    const Arg = dk.replay.Arg;
    const Seen = struct { f: usize, grid: [3]c_uint, block: [3]c_uint, shared: c_uint, ptrs: [10]u64, ints: [6]c_int, epi: exl3.Epi, fill: ?exl3.Fill };
    const Fake = struct {
        const fill_handle = 500;
        var seen: Seen = undefined;
        var n: usize = 0;
        fn read(comptime T: type, p: ?*anyopaque) T {
            const v: *align(1) const T = @ptrCast(p.?);
            return v.*;
        }
        fn launch(f: abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, shared: c_uint, _: abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            const p = args.?;
            const h = @intFromPtr(f.?);
            seen = .{ .f = h, .grid = .{ gx, gy, gz }, .block = .{ bx, by, bz }, .shared = shared, .ptrs = undefined, .ints = undefined, .epi = read(exl3.Epi, p[16]), .fill = if (h >= fill_handle) read(exl3.Fill, p[17]) else null };
            for (&seen.ptrs, 0..) |*v, i| v.* = read(u64, p[i]);
            for (&seen.ints, 10..) |*v, i| v.* = read(c_int, p[i]);
            n += 1;
            return abi.success;
        }
    };
    var driver: cuda.Driver = undefined;
    driver.func_name = null;
    driver.api.cuLaunchKernel = Fake.launch;
    var k: dk.Kernels = undefined;
    for (&k.exl3.epi, 0..) |*kind, a| for (kind, 0..) |*pd, b| for (pd, 0..) |*f, c| {
        f.* = .{ .d = &driver, .handle = @ptrFromInt(100 + 100 * a + 10 * b + c) };
    };
    for (&k.exl3.epi_fill, 0..) |*f, c| f.* = .{ .d = &driver, .handle = @ptrFromInt(Fake.fill_handle + c) };
    const s: cuda.Stream = .{ .d = &driver, .handle = null };
    const at = struct {
        fn at(ptr: u64, shape: []const i64) Arg {
            return .{ .tensor = .{ .ptr = ptr, .dtype = .i32, .shape = shape, .stride = &.{ 1, 1 } } };
        }
    }.at;
    // five rows of nine picks (the shared expert is one), 5,120 columns in and 1,152 out on one Spark, widths 2 to 10
    var args = [_]Arg{
        at(0x100, &.{45}),      at(0x200, &.{45}), at(0x300, &.{385}), at(0x400, &.{385}), at(0x500, &.{385}), at(0x600, &.{385}), at(0x700, &.{45}),   at(0x800, &.{1}),
        at(0x900, &.{ 45, 5 }), at(0xa00, &.{1}),  .{ .int = 2 },      .{ .int = 5120 },   .{ .int = 1152 },   .{ .int = 45 },     .{ .int = 4 },       .{ .int = 9 },
        .{ .int = 2 },          .{ .int = 8 },     .{ .int = 2 },      .{ .int = 2 },      .{ .int = 10 },     at(0xb00, &.{45}),  at(0xc00, &.{1}),    at(0xd00, &.{1}),
        at(0xe00, &.{1}),       at(0xf00, &.{1}),  .{ .int = 385 },    .{ .float = 10.0 }, .{ .int = 1 },      at(0x1000, &.{1}),  at(0x1100, &.{385}), at(0x1200, &.{385}),
        .{ .int = 1152 },       .{ .int = 5120 },  .{ .int = 2 },
    };
    var scratch: dk.replay.Scratch = .{ .ptr = 0, .len = 0 };
    const ext = "tf_dsv41_x3ld_epi_v1";
    const range = 1; // widths 2 to 10, the second of the three kernels of a form
    Fake.n = 0;
    for ([_][]const u8{ "gateup", "gateup_wide", "gateup_fill" }, [_]usize{ 100 + 10 + range, 400 + 10 + range, Fake.fill_handle + range }, [_]c_uint{ 45, 45, 46 }, 1..) |func, handle, planes, calls| {
        const fill = calls == 3;
        try t.expect(try dk.replay.call(&k, s, ext, func, args[0..if (fill) 35 else 30], &.{}, &scratch));
        try t.expectEqual(calls, Fake.n);
        const seen = Fake.seen;
        try t.expectEqual(handle, seen.f);
        // 1,152 / 128 columns of blocks, two matrices of four splits, a plane an expert
        try t.expectEqualDeep([3]c_uint{ 9, 8, planes }, seen.grid);
        try t.expectEqualDeep([3]c_uint{ 128, 1, 1 }, seen.block);
        try t.expectEqual(@as(c_uint, 0), seen.shared);
        try t.expectEqualDeep([10]u64{ 0x100, 0x200, 0x300, 0x400, 0x500, 0x600, 0x700, 0x800, 0x900, 0xa00 }, seen.ptrs);
        try t.expectEqualDeep([6]c_int{ 5120, 1152, 45, 4, 5, 9 }, seen.ints); // K, N, P, SK, maxm, slots
        try t.expectEqualDeep(exl3.Epi{ .pick = 0xb00, .sv0 = 0xc00, .sv1 = 0xd00, .sd = 0xe00, .xd = 0xf00, .ticket = 0x1000, .E = 385, .limit = 10.0, .act_mode = 1 }, seen.epi);
        try t.expectEqualDeep(if (fill) @as(?exl3.Fill, .{ .tp = 0x1100, .k2 = 0x1200, .K = 1152, .N = 5120, .blocks = 2 }) else null, seen.fill);
    }
    // refused before any launch: one tile ahead, more column blocks than the down matrix has (40), a list shorter than the pairs
    const bad = [_]struct { usize, Arg, anyerror }{ .{ 18, .{ .int = 1 }, error.Unsupported }, .{ 34, .{ .int = 41 }, error.Shape }, .{ 34, .{ .int = 0 }, error.Shape }, .{ 6, at(0x700, &.{44}), error.Shape } };
    for (bad) |b| {
        const kept = args[b[0]];
        args[b[0]] = b[1];
        try t.expectError(b[2], dk.replay.call(&k, s, ext, "gateup_fill", &args, &.{}, &scratch));
        args[b[0]] = kept;
    }
    try t.expectEqual(@as(usize, 3), Fake.n);
}

test "DeepSeek bounds: a pair of 8-bit dense products of 4 and of 5 bits launches each width's own kernels, joined and not" {
    const abi = cuda.abi;
    const Arg = dk.replay.Arg;
    const join = dk.pfd_join;
    const Seen = struct { f: usize, blocks: c_uint, threads: c_uint, shared: c_uint };
    const Fake = struct {
        var seen: [4]Seen = undefined;
        var n: usize = 0;
        fn launch(f: abi.Function, gx: c_uint, _: c_uint, _: c_uint, bx: c_uint, _: c_uint, _: c_uint, shared: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            seen[n] = .{ .f = @intFromPtr(f.?), .blocks = gx, .threads = bx, .shared = shared };
            n += 1;
            return abi.success;
        }
    };
    var driver: cuda.Driver = undefined;
    driver.func_name = null;
    driver.api.cuLaunchKernel = Fake.launch;
    const ctx: abi.Context = @ptrFromInt(0x70b3);
    const was = cuda.launch.currentContext();
    try cuda.launch.retainSharedOptin(ctx, 101_376);
    cuda.launch.setCurrentContext(ctx);
    defer {
        cuda.launch.setCurrentContext(was);
        _ = cuda.launch.releaseSharedOptin(ctx);
    }
    const fun = struct {
        fn fun(d: *const cuda.Driver, h: usize) cuda.Function {
            return .{ .d = d, .handle = @ptrFromInt(h) };
        }
    }.fun;
    var scratch: dk.replay.Scratch = .{ .ptr = 0, .len = 0 };
    var sc: dk.ops.PfdFp8Scratch = .{};
    sc.slots[0] = .{ .used = true, .handle = null, .buf = .{ .d = &driver, .ptr = 0x100000, .len = 1 << 30, .borrowed = true }, .cap = 1 << 30 };
    var k: dk.Kernels = undefined;
    k.plain_blas = null;
    k.pfd_fp8_scratch = &sc;
    // handles: 1 the rotation, 2 the paired one, <K2>0 / <K2>1 strips / lanes, <K2>2 / <K2>3 the tiles of 128 and 256 rows
    k.ops.pfd_rot_quant_e4m3 = fun(&driver, 1);
    for (dk.ops.pfd.fp8_k2s, &k.ops.pfd_fp8) |k2, *of| of.* = .{ fun(&driver, 10 * k2), fun(&driver, 10 * k2 + 1) };
    k.ops.pfd_join = .{ .pair = fun(&driver, 2), .swiglu = fun(&driver, 3), .tiles = undefined };
    for (join.k2s, &k.ops.pfd_join.?.tiles) |k2, *of| of.* = .{ fun(&driver, 10 * k2 + 2), fun(&driver, 10 * k2 + 3) };
    try t.expect(join.served(k.ops.pfd_fp8));
    const s: cuda.Stream = .{ .d = &driver, .handle = null };
    const at = struct {
        fn at(ptr: u64, dtype: anytype, shape: []const i64, stride: []const i64) Arg {
            return .{ .tensor = .{ .ptr = ptr, .dtype = dtype, .shape = shape, .stride = stride } };
        }
    }.at;
    const m: i64 = 2048;
    const x = at(0x1000, .bf16, &.{ m, 5120 }, &.{ 5120, 1 });
    const h = struct {
        fn h(ptr: u64, len: []const i64) Arg {
            return .{ .tensor = .{ .ptr = ptr, .dtype = .f16, .shape = len, .stride = &.{1} } };
        }
    }.h;
    // wq_a [5120, 1280] and wkv [5120, 512] in lanes, each width with each
    for ([_][2]u32{ .{ 8, 8 }, .{ 10, 10 }, .{ 8, 10 }, .{ 10, 8 } }) |bits| {
        var args: [20]Arg = undefined;
        args[0] = x;
        args[1] = at(0x2000, .f16, &.{ m, 5120 }, &.{ 5120, 1 });
        var shapes: [2][4]i64 = undefined;
        for (bits, [_]i64{ 1280, 512 }, 0..) |k2, n, i| {
            const tw: i64 = 4 * @as(i64, k2);
            shapes[i] = .{ @divExact(n, 128), 320, 8, tw };
            const from: u64 = 0x10000 * (i + 1);
            args[2 + 9 * i ..][0..9].* = .{ at(from, .i32, &shapes[i], &.{ 2560 * tw, 8 * tw, tw, 1 }), .{ .int = 8 * tw }, .{ .int = 2560 * tw }, h(from + 0x1000, if (i == 0) &.{1280} else &.{512}), at(from + 0x2000, .bf16, if (i == 0) &.{ m, 1280 } else &.{ m, 512 }, if (i == 0) &.{ 1280, 1 } else &.{ 512, 1 }), .{ .boolean = true }, .{ .int = 0 }, .{ .int = 8 }, h(from + 0x3000, &.{5120}) };
        }
        Fake.n = 0;
        try t.expect(try dk.replay.call(&k, s, "tf_dsv41_pfdense_v1", "pair", &args, &.{}, &scratch));
        try t.expectEqual(@as(usize, 3), Fake.n);
        try t.expectEqualDeep(Seen{ .f = 2, .blocks = 2048, .threads = 256, .shared = 0 }, Fake.seen[0]);
        // shared: two or three stages of (rows x 64 bytes + 32 tiles of 16 K2 bytes), and 16,384 of decoded fragments
        try t.expectEqualDeep(Seen{ .f = 10 * bits[0] + 3, .blocks = 8 * 10, .threads = 512, .shared = if (bits[0] == 8) 77824 else 80896 }, Fake.seen[1]);
        try t.expectEqualDeep(Seen{ .f = 10 * bits[1] + 1, .blocks = 16 * 4, .threads = 256, .shared = if (bits[1] == 8) 40960 else 43008 }, Fake.seen[2]);
        // the same product alone, as TF_DSV41_PF_DENSE_JOIN off emits it
        const kept = k.ops.pfd_join;
        k.ops.pfd_join = null;
        defer k.ops.pfd_join = kept;
        var one = [_]Arg{ args[1], args[2], args[3], args[4], args[5], .none, args[6], .{ .int = bits[0] }, args[7], args[8], args[9], x, args[10] };
        Fake.n = 0;
        try t.expect(try dk.replay.call(&k, s, "tf_dsv41_pfdense_v1", "gemm", &one, &.{}, &scratch));
        try t.expectEqual(@as(usize, 2), Fake.n);
        try t.expectEqualDeep(Seen{ .f = 1, .blocks = 2048, .threads = 256, .shared = 10240 }, Fake.seen[0]);
        try t.expectEqualDeep(Seen{ .f = 10 * bits[0] + 1, .blocks = 16 * 10, .threads = 256, .shared = if (bits[0] == 8) 40960 else 43008 }, Fake.seen[1]);
        // words of no width the kernels have: refused, nothing launched
        shapes[0][3] = 33;
        Fake.n = 0;
        k.ops.pfd_join = kept;
        try t.expectError(error.WrongArgument, dk.replay.call(&k, s, "tf_dsv41_pfdense_v1", "pair", &args, &.{}, &scratch));
        try t.expectEqual(@as(usize, 0), Fake.n);
    }
}

test "DeepSeek bounds: TF_DSV41_PF_DENSE_PLAIN's launches, two products of the same rows and the making of a copy" {
    const abi = cuda.abi;
    const Arg = dk.replay.Arg;
    const pfplain = dk.pfplain;
    const Seen = struct { f: usize, grid: [3]c_uint, threads: c_uint, shared: c_uint, bytes: [72]u8 };
    const Fake = struct {
        // each kernel's argument sizes, by its handle: the decode, quant, rot, scale, pack, then the three tiles
        const sizes = [_][]const usize{ &.{ 8, 8, 8, 8, 4 }, &.{ 8, 4, 8, 8, 4, 4 }, &.{ 8, 8, 8, 8, 4 }, &.{ 8, 8, 4, 4 }, &.{ 8, 8, 8, 4, 4 }, &.{72}, &.{72}, &.{72} };
        var seen: [4]Seen = undefined;
        var n: usize = 0;
        fn launch(f: abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, _: c_uint, _: c_uint, shared: c_uint, _: abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            const h = @intFromPtr(f.?);
            var x: Seen = .{ .f = h, .grid = .{ gx, gy, gz }, .threads = bx, .shared = shared, .bytes = @splat(0) };
            var at: usize = 0;
            for (sizes[h - 1], 0..) |size, i| {
                const p: [*]const u8 = @ptrCast(args.?[i].?);
                @memcpy(x.bytes[at..][0..size], p[0..size]);
                at += size;
            }
            seen[n] = x;
            n += 1;
            return abi.success;
        }
        fn u(i: usize, at: usize) u64 {
            return std.mem.readInt(u64, seen[i].bytes[at..][0..8], .little);
        }
        fn w(i: usize, at: usize) u32 {
            return std.mem.readInt(u32, seen[i].bytes[at..][0..4], .little);
        }
    };
    var driver: cuda.Driver = undefined;
    driver.func_name = null;
    driver.api.cuLaunchKernel = Fake.launch;
    const ctx: abi.Context = @ptrFromInt(0x70b2);
    const was = cuda.launch.currentContext();
    try cuda.launch.retainSharedOptin(ctx, 101_376);
    cuda.launch.setCurrentContext(ctx);
    defer {
        cuda.launch.setCurrentContext(was);
        _ = cuda.launch.releaseSharedOptin(ctx);
    }
    const fun = struct {
        fn fun(d: *const cuda.Driver, h: usize) cuda.Function {
            return .{ .d = d, .handle = @ptrFromInt(h) };
        }
    }.fun;
    var scratch: dk.replay.Scratch = .{ .ptr = 0, .len = 0 };
    var sc: dk.ops.PfdFp8Scratch = .{};
    sc.slots[0] = .{ .used = true, .handle = null, .buf = .{ .d = &driver, .ptr = 0x100000, .len = 1 << 30, .borrowed = true }, .cap = 1 << 30 };
    var k: dk.Kernels = undefined;
    k.plain_blas = null;
    k.pfd_fp8_scratch = &sc;
    k.ops.pfd_dequant = @splat(@splat(null));
    k.ops.pfd_dequant[1][0] = fun(&driver, 1); // 5 bits, as the weights are stored
    k.ops.pf_plain = .{ .mod = undefined, .quant = fun(&driver, 2), .rot = fun(&driver, 3), .scale = fun(&driver, 4), .pack = fun(&driver, 5), .tiles = .{ fun(&driver, 6), fun(&driver, 7), fun(&driver, 8) } };
    const s: cuda.Stream = .{ .d = &driver, .handle = null };
    const m: i64 = 1000;
    const row = [_]i64{ 5120, 1 };
    const at = struct {
        fn at(ptr: u64, dtype: anytype, shape: []const i64, stride: []const i64) Arg {
            return .{ .tensor = .{ .ptr = ptr, .dtype = dtype, .shape = shape, .stride = stride } };
        }
    }.at;
    // wq_a and wkv of the same 1,000 rows
    var args = [_]Arg{
        at(0x1000, .bf16, &.{ m, 5120 }, &row),
        at(0x2000, .u8, &.{ 10, 320, 2048 }, &.{ 655360, 2048, 1 }),
        at(0x3000, .f32, &.{1280}, &.{1}),
        at(0x4000, .bf16, &.{ m, 1280 }, &.{ 1280, 1 }),
        at(0x5000, .u8, &.{ 4, 320, 2048 }, &.{ 655360, 2048, 1 }),
        at(0x6000, .f32, &.{512}, &.{1}),
        at(0x7000, .f32, &.{ m, 512 }, &.{ 4096, 1 }),
    };
    Fake.n = 0;
    try t.expect(try dk.replay.call(&k, s, "tf_dsv41_pfplain_v1", "pair", &args, &.{}, &scratch));
    try t.expectEqual(@as(usize, 3), Fake.n);
    const scales: u64 = 0x100000 + 5_120_000; // behind the rows, which end on a multiple of 256
    // the rows once: x, its type (1 bf16), where to, the scales, M, K; a block a row
    try t.expectEqualDeep(Seen{ .f = 2, .grid = .{ 1000, 1, 1 }, .threads = 256, .shared = 0, .bytes = Fake.seen[0].bytes }, Fake.seen[0]);
    try t.expect(Fake.u(0, 0) == 0x1000 and Fake.w(0, 8) == 1 and Fake.u(0, 12) == 0x100000 and Fake.u(0, 20) == scales and Fake.w(0, 28) == 1000 and Fake.w(0, 32) == 5120);
    // four blocks of 256 rows by ten, then by four, of 128 columns; bf16 with rows 1,280 apart, fp32 with rows 4,096 apart
    for ([_]usize{ 1, 2 }, [_]c_uint{ 40, 16 }, [_][3]u64{ .{ 0x2000, 0x3000, 0x4000 }, .{ 0x5000, 0x6000, 0x7000 } }, [_]u64{ 1280, 4096 }, [_]u32{ 1280, 512 }, [_]u32{ 1, 2 }) |i, blocks, p, stride, n, form| {
        try t.expectEqualDeep(Seen{ .f = 7, .grid = .{ blocks, 1, 1 }, .threads = 512, .shared = 73728, .bytes = Fake.seen[i].bytes }, Fake.seen[i]);
        try t.expect(Fake.u(i, 0) == 0x100000 and Fake.u(i, 8) == scales);
        for (p, 2..) |want, j| try t.expectEqual(want, Fake.u(i, 8 * j));
        try t.expectEqual(stride, Fake.u(i, 40));
        // M, K, N, row blocks a band (all four fit), the output's type
        for ([_]u32{ 1000, 5120, n, 4, form }, 12..) |want, j| try t.expectEqual(want, Fake.w(i, 4 * j));
    }
    // rows with gaps, a copy of another size, an output off the 16-byte grid: refused, and nothing is launched
    Fake.n = 0;
    const good = args;
    args[0] = at(0x1000, .bf16, &.{ m, 5120 }, &.{ 5248, 1 });
    try t.expectError(error.WrongArgument, dk.replay.call(&k, s, "tf_dsv41_pfplain_v1", "gemm", args[0..4], &.{}, &scratch));
    args = good;
    args[4] = good[1];
    try t.expectError(error.WrongArgument, dk.replay.call(&k, s, "tf_dsv41_pfplain_v1", "pair", &args, &.{}, &scratch));
    args = good;
    args[6] = at(0x7008, .f32, &.{ m, 512 }, &.{ 4096, 1 });
    try t.expectError(error.Shape, dk.replay.call(&k, s, "tf_dsv41_pfplain_v1", "pair", &args, &.{}, &scratch));
    try t.expectEqual(@as(usize, 0), Fake.n);
    // a copy of wo_b: decoded, rotated, a scale a column, packed
    try pfplain.make(k.others(s), .{ .trellis = 0x1000, .suh = 0x2000, .svh = 0x3000, .k = 4096, .n = 5120, .k2 = 10, .wq = 0x4000, .w = 0x5000, .w8 = 0x6000, .cs = 0x7000 });
    try t.expectEqual(@as(usize, 4), Fake.n);
    for ([_]usize{ 1, 3, 4, 5 }, [_][3]c_uint{ .{ 128, 40, 1 }, .{ 32, 40, 1 }, .{ 40, 1, 1 }, .{ 256, 40, 1 } }, [_]c_uint{ 128, 256, 256, 256 }, [_]c_uint{ 0, 65536, 0, 0 }, 0..) |f, grid, threads, shared, i|
        try t.expectEqualDeep(Seen{ .f = f, .grid = grid, .threads = threads, .shared = shared, .bytes = Fake.seen[i].bytes }, Fake.seen[i]);
    // words between k tiles (320 column tiles of 40 words) and between blocks of 128 columns
    try t.expect(Fake.u(0, 0) == 0x1000 and Fake.u(0, 8) == 12800 and Fake.u(0, 16) == 320 and Fake.u(0, 24) == 0x4000 and Fake.w(0, 32) == 5120);
    try t.expect(Fake.u(1, 0) == 0x4000 and Fake.u(1, 8) == 0x2000 and Fake.u(1, 16) == 0x3000 and Fake.u(1, 24) == 0x5000 and Fake.w(1, 32) == 5120);
    try t.expect(Fake.u(2, 0) == 0x5000 and Fake.u(2, 8) == 0x7000 and Fake.w(2, 16) == 4096 and Fake.w(2, 20) == 5120);
    try t.expect(Fake.u(3, 0) == 0x5000 and Fake.u(3, 8) == 0x7000 and Fake.u(3, 16) == 0x6000 and Fake.w(3, 24) == 4096 and Fake.w(3, 28) == 5120);
}
