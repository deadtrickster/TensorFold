//! `router-wide GATES [IMAGE ...]`: TF_DSV41_ROUTER_WIDE on against off, byte for byte, on real gates. The served launch
//! (Ops.route, 16 rows x 8 warps x 2 experts) at row counts on both sides of a tile, into buffers of junk, 20 repeats at
//! 2,048 rows; rows of ordinary, huge, tiny, zero and NaN inputs; each as a prompt's launch and as a writing round's, with the expert skip. GATES: per layer 384 x 5120 bf16, then 384 fp32 biases.
//! An IMAGE bad-*.fatbin is the kernel built wrong on purpose and must be caught; tile24-*.fatbin is the 24-expert tile,
//! held to the same bytes. Then the times, off / on / tile24 and back, the L2 flushed before every launch.

const std = @import("std");
const cuda = @import("cuda");
const dsv41 = @import("dsv41_kernels");
const check = @import("../check.zig");

const rg = dsv41.ops.rg;
const Buf = cuda.DeviceBuffer;

const E = 384;
const K = 6;
const slots = K + 1;
const rows_most = 2048;
const gate_bytes = E * rg.D * 2 + E * 4;
const row_counts = [_]u32{ 17, 31, 32, 33, 48, 64, 129, 512, 1000, 1024, 1920, 2033, 2047, 2048 };
const timed_rows = [_]u32{ 128, 512, 1024, 2048 };
const repeats = 20;
const flush_bytes = 64 << 20;
const tile24_symbol = "_ZN8dsv41_rg11wide_kernelILi6EEEvNS_4ArgsE";

/// Which kernel takes the launch: the served one, the switch's, or an image's.
const Form = struct { name: []const u8, f: ?cuda.Function = null, tile24: bool = false };

const Side = struct {
    gpu: check.Gpu,
    f: *const dsv41.ops.Functions,
    s: cuda.Stream,
    x: Buf,
    w: Buf,
    bias: Buf,
    pick: Buf,
    wts: Buf,
    lg: Buf,
    cnt: Buf,
    flush: Buf,
    /// a writing round's launch: the kit's rounding and the expert skip (TF_DSV41_EXPERT_TOPP) in the selection
    skip: bool = false,

    fn args(t: Side, rows: u32) rg.Args {
        var a = t.plain(rows);
        if (t.skip) {
            a.kit = 1;
            a.prune = .{ .topp = 0.5, .scale = 1.5, .min_k = 3, .drop = E + 1, .on = 1 };
        }
        return a;
    }

    fn plain(t: Side, rows: u32) rg.Args {
        return .{ .x = t.x.ptr, .xs = rg.D, .w = t.w.ptr, .bias = t.bias.ptr, .pick = t.pick.ptr, .wts = t.wts.ptr, .lg = t.lg.ptr, .cnt = t.cnt.ptr, .R = @intCast(rows), .E = E, .K = K, .slots = slots, .select = 1, .scale = 1.5 };
    }

    fn launch(t: Side, form: Form, rows: u32) !void {
        var fns = t.f.*;
        fns.router_wide = if (form.tile24) null else form.f;
        const o: dsv41.ops.Ops = .{ .f = &fns, .s = t.s };
        if (form.tile24) {
            var a: cuda.Args = .{};
            a.add(t.args(rows));
            return o.go(form.f.?, .{ E / 24, (rows + 15) / 16, 1 }, rg.wide_threads, 0, null, &a);
        }
        try o.route(t.args(rows), 16, 8, 2, t.lg.len / 4, t.cnt.len / 4);
    }

    /// Picks, weights, logits (each with the junk past its last row) and the tile counters, as one string of bytes.
    fn outputs(t: Side, form: Form, rows: u32) ![]u8 {
        inline for (.{ "pick", "wts", "lg" }) |n| try @field(t, n).fill8(0x7f, t.s.handle);
        try t.launch(form, rows);
        try t.s.synchronize();
        var all: std.ArrayList(u8) = .empty;
        errdefer all.deinit(t.gpu.gpa);
        inline for (.{ "pick", "wts", "lg", "cnt" }) |n| {
            const b = try check.download(t.gpu, @field(t, n));
            defer t.gpu.gpa.free(b);
            try all.appendSlice(t.gpu.gpa, b);
        }
        return all.toOwnedSlice(t.gpu.gpa);
    }

    fn same(t: Side, form: Form, rows: u32, want: []const u8) !bool {
        const got = try t.outputs(form, rows);
        defer t.gpu.gpa.free(got);
        return std.mem.eql(u8, got, want);
    }

    fn median(t: Side, form: Form, rows: u32) !f64 {
        var a = try cuda.Event.init(t.gpu.d, true);
        defer a.deinit();
        var b = try cuda.Event.init(t.gpu.d, true);
        defer b.deinit();
        var ms: [40]f64 = undefined;
        for (&ms, 0..) |*v, i| {
            try t.flush.fill8(@truncate(i), t.s.handle);
            try a.record(t.s);
            try t.launch(form, rows);
            try b.record(t.s);
            try b.synchronize();
            v.* = try cuda.Event.elapsedMs(a, b);
        }
        return check.median(&ms);
    }
};

fn bf16(v: f32) u16 {
    return @truncate(@as(u32, @bitCast(v)) >> 16);
}

fn inputs(x: []u16, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (0..rows_most) |r| {
        const row = x[r * rg.D ..][0..rg.D];
        const size = @exp2(rnd.floatNorm(f32) * 2 - 2);
        for (row, 0..) |*v, i| v.* = bf16(rnd.floatNorm(f32) * size * @as(f32, if (i % 97 == 0) 40 else 1));
        switch (r % 256) {
            40 => @memset(row, 0),
            41 => for (row) |*v| {
                v.* = bf16(rnd.floatNorm(f32) * 1e30);
            },
            42 => for (row) |*v| {
                v.* = bf16(rnd.floatNorm(f32) * 1e-39);
            },
            43 => row[rnd.uintLessThan(usize, rg.D)] = 0x7fc0,
            else => {},
        }
    }
}

/// Needs one image, not the family's whole set, so it also runs on a card older than the server takes.
pub fn run(gpu: check.Gpu, gates_path: []const u8, images: []const [:0]const u8) !void {
    const gpa = gpu.gpa;
    try check.info(gpu);
    const gates = try std.Io.Dir.cwd().readFileAlloc(gpu.io, gates_path, gpa, .limited(1 << 28));
    defer gpa.free(gates);
    try check.expect(gates.len > 0 and gates.len % gate_bytes == 0, "router-wide: {s} is {d} bytes, not whole gates of {d}", .{ gates_path, gates.len, gate_bytes });
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var image = try cuda.Module.load(gpu.d, dsv41.images.router_gemv);
    defer image.unload();
    // Ops.route reads these three and no others for a launch of 16 rows x 8 warps x 2 experts
    var fns: dsv41.ops.Functions = undefined;
    fns.pf_router_tc = false;
    fns.router_wide = null;
    const rt_at = std.mem.indexOfScalar(u32, &rg.rts, 16).?;
    for (rg.wide, 0..) |c, i| if (c[0] == 8 and c[1] == 2) {
        fns.gemv[rt_at][i] = try image.function(rg.gemvSymbol(16, 8, 2));
    };
    var t: Side = .{
        .gpu = gpu,
        .f = &fns,
        .s = s,
        .x = try Buf.alloc(gpu.d, rows_most * rg.D * 2),
        .w = try Buf.alloc(gpu.d, E * rg.D * 2),
        .bias = try Buf.alloc(gpu.d, E * 4),
        // one row past the most: it must keep its junk
        .pick = try Buf.alloc(gpu.d, (rows_most + 1) * slots * 4),
        .wts = try Buf.alloc(gpu.d, (rows_most + 1) * slots * 4),
        .lg = try Buf.alloc(gpu.d, (rows_most + 1) * E * 4),
        .cnt = try Buf.alloc(gpu.d, 128 * 4),
        .flush = try Buf.alloc(gpu.d, flush_bytes),
    };
    defer inline for (.{ "x", "w", "bias", "pick", "wts", "lg", "cnt", "flush" }) |n| @field(t, n).free();
    try t.cnt.fill8(0, null);
    const x = try gpa.alloc(u16, rows_most * rg.D);
    defer gpa.free(x);

    const off: Form = .{ .name = "off" };
    var good: std.ArrayList(Form) = .empty;
    defer good.deinit(gpa);
    try good.append(gpa, .{ .name = "on", .f = try image.function(rg.wide_symbol) });
    var bad: std.ArrayList(Form) = .empty;
    defer bad.deinit(gpa);
    for (images) |path| {
        const img = try std.Io.Dir.cwd().readFileAllocOptions(gpu.io, path, gpa, .limited(1 << 26), .@"8", null);
        defer gpa.free(img);
        const m = try cuda.Module.load(gpu.d, img); // lives as long as the program
        const name = std.fs.path.basename(path);
        if (std.mem.startsWith(u8, name, "tile24-")) {
            try good.append(gpa, .{ .name = "tile24", .f = try m.function(tile24_symbol), .tile24 = true });
        } else if (std.mem.startsWith(u8, name, "bad-")) {
            try bad.append(gpa, .{ .name = name, .f = try m.function(rg.wide_symbol) });
        } else return error.UnknownImage;
    }

    const caught = try gpa.alloc(usize, bad.items.len);
    defer gpa.free(caught);
    @memset(caught, 0);
    const layers = gates.len / gate_bytes;
    var compared: usize = 0;
    for (0..layers) |l| {
        const g = gates[l * gate_bytes ..][0..gate_bytes];
        try t.w.upload(0, g[0 .. E * rg.D * 2]);
        try t.bias.upload(0, g[E * rg.D * 2 ..]);
        inputs(x, 0x5eed + l);
        try t.x.upload(0, std.mem.sliceAsBytes(x));
        for ([_]bool{ false, true }) |skip| for (row_counts) |rows| {
            t.skip = skip;
            const want = try t.outputs(off, rows);
            defer gpa.free(want);
            try check.expect(try t.same(off, rows, want), "router-wide: the served kernel differs from itself at {d} rows", .{rows});
            for (good.items) |form| for (0..if (rows == rows_most) repeats else 1) |i| {
                try check.expect(try t.same(form, rows, want), "router-wide: {s} differs from the served kernel, gate {d}, {d} rows, run {d}", .{ form.name, l, rows, i });
                compared += 1;
            };
            for (bad.items, caught) |form, *n| {
                n.* += @intFromBool(!try t.same(form, rows, want));
                try t.cnt.fill8(0, null); // a wrong kernel may leave them
            }
        };
        t.skip = false;
    }
    for (bad.items, caught) |form, n| {
        try check.expect(n > 0, "router-wide: {s} was built wrong and went through", .{form.name});
        std.debug.print("caught {s} at {d} of {d} comparisons\n", .{ form.name, n, 2 * layers * row_counts.len });
    }

    for (timed_rows) |rows| {
        // off, on, (tile24), then back: a drift of the clock falls on every form alike
        var ms: [3][2]f64 = undefined;
        ms[0][0] = try t.median(off, rows);
        for (good.items, 1..) |form, i| ms[i][0] = try t.median(form, rows);
        var i = good.items.len;
        while (i > 0) : (i -= 1) ms[i][1] = try t.median(good.items[i - 1], rows);
        ms[0][1] = try t.median(off, rows);
        const base = (ms[0][0] + ms[0][1]) / 2;
        std.debug.print("RESULT rows {d}: off {d:.3} / {d:.3} ms", .{ rows, ms[0][0], ms[0][1] });
        for (good.items, 1..) |form, j| std.debug.print(", {s} {d:.3} / {d:.3} ({d:.1} %)", .{ form.name, ms[j][0], ms[j][1], 100 * ((ms[j][0] + ms[j][1]) / 2 - base) / base });
        std.debug.print("\n", .{});
    }
    check.pass("BITEXACT router-wide: {d} forms at {d} row counts of {d} gates, {d} comparisons, {d} wrong kernels caught", .{ good.items.len, row_counts.len, layers, compared, bad.items.len });
}
