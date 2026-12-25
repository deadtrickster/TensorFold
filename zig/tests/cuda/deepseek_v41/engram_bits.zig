//! `engram-bits SHARD OFFSET [IMAGE ...]`: TF_DSV41_ENGRAM_X8 on against off, byte for byte, on one real engram.wkv,
//! both ranks' halves. The served call (PlainBlas.run) at 1-17 rows into buffers filled with NaN, 20 repeats a row
//! count, two inputs in turn; then spoiled runs and the IMAGEs (x8-*.fatbin, the kernel built wrong on purpose), each
//! of which must be caught; then the time of both at each row count.

const std = @import("std");
const cuda = @import("cuda");
const dsv41 = @import("dsv41_kernels");
const check = @import("../check.zig");
const switch_bits = @import("switch_bits.zig");

const x8 = dsv41.engram_x8;
const Buf = cuda.DeviceBuffer;

const outputs = 25600;
const K = 6144;
const N = outputs / 2; // a rank's half of the outputs
const repeats = 20;
const rows_most = x8.rows_max + 1; // one more than the twin takes: that window stays on the GEMM, as does one row

const Side = struct {
    gpu: check.Gpu,
    pb: *dsv41.plain_blas.PlainBlas,
    s: cuda.Stream,
    w: Buf,
    x: [2]Buf,
    y: Buf,

    /// What stands in the matrix's place from here on: `twin`, or with null nothing, the GEMM (`one` made room for it).
    fn place(t: Side, twin: ?x8.Twin) void {
        t.pb.twins.clearRetainingCapacity();
        if (twin) |v| t.pb.twins.appendAssumeCapacity(v);
    }
    /// The served product of `m` rows of input `in` into a NaN-filled buffer, with `twin` in place; every byte of it.
    fn product(t: Side, m: usize, in: usize, twin: ?x8.Twin) ![]u8 {
        try t.y.fill32(0x7fc1_7fc1, null);
        t.place(twin);
        try t.pb.run(t.s, t.x[in].ptr, t.w.ptr, t.y.ptr, m, N, K, K, N);
        return t.bytes();
    }
    fn bytes(t: Side) ![]u8 {
        try t.s.synchronize();
        return check.download(t.gpu, t.y);
    }
    /// The bits `mask` of `b`'s byte `at` turned over.
    fn flip(t: Side, b: Buf, at: usize, mask: u8) !void {
        var v: [1]u8 = undefined;
        try t.s.synchronize();
        try b.download(at, &v);
        v[0] ^= mask;
        try b.upload(at, &v);
    }
    fn median(t: Side, m: usize, twin: ?x8.Twin) !f64 {
        var a = try cuda.Event.init(t.gpu.d, true);
        defer a.deinit();
        var b = try cuda.Event.init(t.gpu.d, true);
        defer b.deinit();
        var ms: [repeats]f64 = undefined;
        t.place(twin);
        for (&ms) |*v| {
            try a.record(t.s);
            try t.pb.run(t.s, t.x[0].ptr, t.w.ptr, t.y.ptr, m, N, K, K, N);
            try b.record(t.s);
            try b.synchronize();
            v.* = try cuda.Event.elapsedMs(a, b);
        }
        return check.median(&ms);
    }
};

/// The shard's F16 values as the server holds them: BF16, which must keep each one.
fn half(gpu: check.Gpu, shard: []const u8, offset: u64) ![]u16 {
    const f = try std.Io.Dir.cwd().openFile(gpu.io, shard, .{});
    defer f.close(gpu.io);
    const h = try gpu.gpa.alloc(u16, N * K);
    errdefer gpu.gpa.free(h);
    if (try f.readPositionalAll(gpu.io, std.mem.sliceAsBytes(h), offset) != 2 * N * K) return error.ShortRead;
    const table = try gpu.gpa.alloc(u16, 1 << 16);
    defer gpu.gpa.free(table);
    const kept = try gpu.gpa.alloc(bool, 1 << 16);
    defer gpu.gpa.free(kept);
    for (table, kept, 0..) |*t, *ok, i| {
        const v: f32 = @as(f16, @bitCast(@as(u16, @intCast(i))));
        t.* = switch_bits.bf16(v);
        ok.* = !std.math.isNan(v) and @as(u32, t.*) << 16 == @as(u32, @bitCast(v));
    }
    var lost: usize = 0;
    for (h) |*v| {
        lost += @intFromBool(!kept[v.*]);
        v.* = table[v.*];
    }
    try check.expect(lost == 0, "{d} F16 values change when served as BF16", .{lost});
    return h;
}

const Broken = struct { name: []const u8, module: cuda.Module, linear: cuda.Function };

/// Needs one image and cuBLASLt, not the family's whole set, so it also runs on a card older than the server takes.
pub fn run(gpu: check.Gpu, shard: []const u8, offset: []const u8, wrong: []const [:0]const u8) !void {
    const at = try std.fmt.parseInt(u64, offset, 10);
    var broken: std.ArrayList(Broken) = .empty;
    defer broken.deinit(gpu.gpa);
    defer for (broken.items) |*b| b.module.unload();
    for (wrong) |path| {
        const image = try std.Io.Dir.cwd().readFileAllocOptions(gpu.io, path, gpu.gpa, .limited(1 << 26), .@"8", null);
        defer gpu.gpa.free(image);
        const m = try cuda.Module.load(gpu.d, image);
        try broken.append(gpu.gpa, .{ .name = std.fs.path.basename(path), .module = m, .linear = (try x8.Functions.resolve(m)).linear });
    }
    var image = try cuda.Module.load(gpu.d, dsv41.images.router_gemv);
    defer image.unload();
    const pb = try dsv41.plain_blas.PlainBlas.init(gpu.d);
    defer pb.deinit();
    for (0..2) |rank| try one(gpu, pb, try x8.Functions.resolve(image), shard, at + rank * 2 * N * K, rank, broken.items);
}

fn one(gpu: check.Gpu, pb: *dsv41.plain_blas.PlainBlas, f: x8.Functions, shard: []const u8, offset: u64, rank: usize, broken: []const Broken) !void {
    const gpa = gpu.gpa;
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    const h = try half(gpu, shard, offset);
    defer gpa.free(h);
    var w = try Buf.fromHost(gpu.d, std.mem.sliceAsBytes(h));
    defer w.free();
    var codes = try Buf.alloc(gpu.d, x8.Twin.bytes(N, K));
    defer codes.free();
    const twin = try x8.pack(gpu.d, f, s, w.ptr, N, K, codes.ptr);
    check.pass("engram x8: half {d}, all {d} values come back from 8 bits", .{ rank, N * K });
    // the server's own comparison at boot: the good kernel starts, none of the wrong ones does
    try pb.compareTwin(gpu.d, gpa, twin);
    for (broken) |b| {
        var t = twin;
        t.linear = b.linear;
        if (pb.compareTwin(gpu.d, gpa, t)) |_| return check.expect(false, "{s}: the comparison at boot lets this wrong kernel start", .{b.name}) else |e| if (e != error.EngramX8OtherBytes) return e;
        std.debug.print("REFUSED AT BOOT {s} on half {d}\n", .{ b.name, rank });
    }
    // a value with five significant bits must be refused
    const kept = h[N * K / 2 + 77];
    h[N * K / 2 + 77] = 0x3f88; // 1.0625
    var w5 = try Buf.fromHost(gpu.d, std.mem.sliceAsBytes(h));
    defer w5.free();
    h[N * K / 2 + 77] = kept;
    var spare = try Buf.alloc(gpu.d, codes.len);
    defer spare.free();
    if (x8.pack(gpu.d, f, s, w5.ptr, N, K, spare.ptr)) |_| return check.expect(false, "a matrix with a five-bit value was packed", .{}) else |e| if (e != error.EngramX8NotExact) return e;

    var rng: switch_bits.Rng = .{};
    const hx = try gpa.alloc(u16, rows_most * K);
    defer gpa.free(hx);
    var x: [2]Buf = undefined;
    for (&x) |*b| {
        for (hx) |*v| v.* = switch_bits.bf16(rng.draw(0.5));
        b.* = try Buf.fromHost(gpu.d, std.mem.sliceAsBytes(hx));
    }
    defer for (&x) |*b| b.free();
    var y = try Buf.alloc(gpu.d, 2 * rows_most * N);
    defer y.free();
    if (pb.twins.items.len != 0) return error.TwinAlreadyThere;
    try pb.addTwin(twin);
    defer pb.twins.clearRetainingCapacity();
    const t: Side = .{ .gpu = gpu, .pb = pb, .s = s, .w = w, .x = x, .y = y };

    var what: [96]u8 = undefined;
    for (1..rows_most + 1) |m| {
        var want: [2][]u8 = undefined;
        for (&want, 0..) |*b, in| {
            b.* = try t.product(m, in, null);
            for (std.mem.bytesAsSlice(u16, b.*), 0..) |v, i| {
                if ((v & 0x7f80 == 0x7f80) != (i >= m * N)) return check.expect(false, "{d} rows: output {d} of the GEMM is {x:0>4}", .{ m, i, v });
            }
        }
        defer for (want) |b| gpa.free(b);
        for (0..repeats) |r| {
            const got = try t.product(m, r % 2, twin);
            defer gpa.free(got);
            try check.sameBytes(try std.fmt.bufPrint(&what, "engram x8, half {d}, {d} rows, repeat {d}", .{ rank, m, r }), got, want[r % 2]);
        }
    }
    for (broken) |b| {
        var caught: usize = 0;
        for (1..rows_most + 1) |m| {
            const want = try t.product(m, 0, null);
            defer gpa.free(want);
            var bad = twin;
            bad.linear = b.linear;
            const got = try t.product(m, 0, bad);
            defer gpa.free(got);
            const differs = !std.mem.eql(u8, want, got);
            // where the GEMM must run, a wrong kernel in the twin's place changes nothing
            if (m < x8.rows_min or m > x8.rows_max) try check.expect(!differs, "{d} rows: {s} ran where the GEMM must", .{ m, b.name });
            caught += @intFromBool(differs);
        }
        try check.expect(caught > 0, "{s}: a kernel built wrong gave the right bytes, so this test proves nothing about that fault", .{b.name});
        std.debug.print("CAUGHT {s} on half {d}: {d} of {d} row counts\n", .{ b.name, rank, caught, x8.rows_max - x8.rows_min + 1 });
    }
    for ([_]usize{ 4, 6 }) |m| {
        const want = try t.product(m, 0, null);
        defer gpa.free(want);
        const split = try (try pb.planned(.{ .m = m, .n = N, .k = K, .x_rs = K, .y_rs = N, .out_dt = .bf16 })).split();
        inline for (.{ "a code's exponent", "a block's scale", "an input's bit", "a row fewer", "another order of sums" }, 0..) |name, i| {
            const spoil = [_]?struct { Buf, usize, u8 }{ .{ codes, 200 * K + 1234, 0x40 }, .{ codes, N * K + 4 * 4321 + 3, 1 }, .{ x[0], 2 * (3 * K + 100) + 1, 1 }, null, null };
            if (spoil[i]) |b| try t.flip(b[0], b[1], b[2]);
            const got = switch (i) {
                0...2 => try t.product(m, 0, twin),
                3 => try t.product(m - 1, 0, twin),
                else => other: {
                    try y.fill32(0x7fc1_7fc1, null);
                    try twin.run(s, x[0].ptr, y.ptr, m, K, N, if (split.parts == 1) .{ .parts = 2, .stored = true } else .{ .parts = 1, .stored = false });
                    break :other try t.bytes();
                },
            };
            defer gpa.free(got);
            if (spoil[i]) |b| try t.flip(b[0], b[1], b[2]);
            try check.expect(!std.mem.eql(u8, want, got), "{d} rows, {s}: a spoiled run passed, so this test proves nothing", .{ m, name });
        }
    }
    check.pass("engram x8 = the served GEMM: half {d}, 1-{d} rows, {d} repeats each on two inputs in turn, {d} broken kernels and five spoiled runs caught", .{ rank, rows_most, repeats, broken.len });
    for (1..rows_most + 1) |m| {
        const split = try (try pb.planned(.{ .m = m, .n = N, .k = K, .x_rs = K, .y_rs = N, .out_dt = .bf16 })).split();
        const off = try t.median(m, null);
        const on = try t.median(m, twin);
        std.debug.print("RESULT engram x8 half {d}, {d} rows: GEMM {d:.3} ms (k in {d}, scheme {d}), 8 bits {d:.3} ms\n", .{ rank, m, off, split.parts, split.scheme, on });
    }
}
