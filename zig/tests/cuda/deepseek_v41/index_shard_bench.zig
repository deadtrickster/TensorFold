//! TF_DSV41_INDEX_TP_SHARD: each rank's share of a streamed selection against the whole one, byte for byte, then timed.
//! Five shares spoiled on purpose must differ first, so a PASS says the comparison can fail.

const std = @import("std");
const cuda = @import("cuda");
const dsv41 = @import("dsv41_kernels");
const check = @import("../check.zig");
const rb = @import("stream_rb_bench.zig");

const aot = cuda.aot;
const Gpu = check.Gpu;
const H = rb.H;
const D = rb.D;
const K = rb.K;
const CAP = rb.CAP;
const ROW_KEY = D + 4;

const starts = [_]i64{ 2 * 4096, 32768, 96 * 1024, 200 * 1024, (1 << 20) - 4096 };
const row_counts = [_]i64{ 4096, 2048, 2047, 1041, 512, 129, 128 };
const max_rows = 4096;
/// _stream_rb2, the server's (TF_DSV41_STREAM_RB=2): its asset set holds no other.
const twin: u32 = 2;
/// longpf.zig's scratch budget: the rows a launch selects for.
const budget: i64 = 256 << 20;

const Spoil = enum { none, position, query, weights, order, keys };

/// block_prefill_select.Shard at two ranks (its host test holds the emitter to these rows).
fn shareRows(n: i64) i64 {
    return std.mem.alignForward(i64, @divFloor(n + 1, 2), 16);
}

const Bed = struct {
    set: aot.Set,
    stream: cuda.Stream,
    ops: dsv41.ops.Ops,
    a: std.mem.Allocator,
    qi: cuda.DeviceBuffer,
    w: cuda.DeviceBuffer,
    ik: cuda.DeviceBuffer,
    pt: cuda.DeviceBuffer,
    pos: cuda.DeviceBuffer,
    even: cuda.DeviceBuffer,
    buf: cuda.DeviceBuffer,
    keys: cuda.DeviceBuffer,

    /// streamSelect over rows [lo, hi) of a segment at `start`, into `out`'s first rows.
    fn select(b: *Bed, start: i64, lo: i64, hi: i64, out: u64, spoil: Spoil) !void {
        const all = @max(@divFloor(start + hi, rb.RATIO), 1);
        const step = @max(1, @min(hi - lo, @divFloor(budget, splits(all) * CAP * 8)));
        var at = lo;
        while (at < hi) : (at += step) {
            const rows = @min(step, hi - at);
            const first: i32 = @intCast(start + if (spoil == .position) at - lo else at);
            try b.stream.synchronize(); // the launch before still reads the position
            try b.pos.upload(0, std.mem.asBytes(&first));
            var nk = @max(@divFloor(start + at + rows, rb.RATIO), 1);
            if (spoil == .keys) nk -= 1 << rb.PSH;
            const ns = splits(nk);
            const q: u64 = @intCast(if (spoil == .query) at - lo else at);
            const wr: u64 = @intCast(if (spoil == .weights) at - lo else at);
            const c: rb.Case = .{ .set = &b.set, .stream = b.stream, .qi = b.qi.ptr + q * H * D * 2, .w = b.w.ptr + wr * H * 4, .ik = b.ik.ptr, .pos = b.pos.ptr, .pt = b.pt.ptr, .rows = rows, .nk = nk, .ns = ns };
            try c.launch(b.a, twin, b.buf.ptr);
            // longpf.merge
            const R: usize = @intCast(rows);
            const n: usize = @intCast(ns);
            const to = out + @as(u64, @intCast(at - lo)) * K * 4;
            if (n == 1) {
                try b.ops.topPositions(b.buf.ptr, CAP, R, K, K, to);
            } else {
                try b.ops.kvGather(b.buf.ptr, 8 * K, b.even.ptr, @intCast(R * n), b.keys.ptr);
                try b.ops.topPositions(b.keys.ptr, n * K, R, n * K, K, to);
            }
        }
        try b.stream.synchronize();
    }
};

fn splits(nk: i64) i64 {
    return @divFloor(nk + rb.SPLIT - 1, rb.SPLIT);
}

/// The gathered rows of both ranks' shares, each run on this GPU in turn; `out` takes [2 h, K].
fn gathered(b: *Bed, start: i64, n: i64, parts: [2]cuda.DeviceBuffer, out: []i32, spoil: Spoil) !void {
    const h = shareRows(n);
    const words: usize = @intCast(h * K);
    try b.select(start, 0, h, parts[0].ptr, .none);
    try b.select(start, h, n, parts[1].ptr, spoil);
    for (0..2) |r| try parts[if (spoil == .order) 1 - r else r].download(0, std.mem.sliceAsBytes(out[r * words ..][0..words]));
}

fn ms(gpu: Gpu, since: i96) f32 {
    return @as(f32, @floatFromInt(std.Io.Clock.awake.now(gpu.io).toNanoseconds() - since)) / 1e6;
}

pub fn run(gpu: Gpu, k: *const dsv41.Kernels, rest: []const [:0]const u8) !void {
    if (rest.len < 1 or rest.len > 2) return error.MissingArgument;
    const asked: usize = if (rest.len == 2) try std.fmt.parseInt(usize, rest[1], 10) else 20;
    if (asked < 4 or asked > 64) return error.BadArgument;
    const gpa = gpu.gpa;
    const d = gpu.d;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var rng: rb.Rng = .{ .s = 0x9e3779b97f4a7c15 };
    const pages: usize = (((1 << 20) / rb.RATIO) >> rb.PSH) + 2;
    const key_rows = pages << rb.PSH;

    const qh = try gpa.alloc(u16, max_rows * H * D);
    defer gpa.free(qh);
    for (qh) |*v| v.* = @truncate(@as(u32, @bitCast(2.0 * rng.unit() - 1.0)) >> 16);
    // every 61st row asks nothing: all its scores are equal and the order alone decides
    var r: usize = 7;
    while (r < max_rows) : (r += 61) @memset(qh[r * H * D ..][0 .. H * D], 0);
    const wh = try gpa.alloc(f32, max_rows * H);
    defer gpa.free(wh);
    for (wh) |*v| v.* = 2.0 * rng.unit() - 1.0;
    // FP8 keys (no NaN), their scale after them; every third key is an earlier one again: ties across the splits
    const ikh = try gpa.alloc(u8, key_rows * ROW_KEY);
    defer gpa.free(ikh);
    const scale: [4]u8 = @bitCast(@as(f32, 0.0625));
    for (0..key_rows) |i| {
        const row = ikh[i * ROW_KEY ..][0..ROW_KEY];
        if (i % 3 == 2) {
            @memcpy(row, ikh[(rng.next() % i) * ROW_KEY ..][0..ROW_KEY]);
            continue;
        }
        for (row[0..D]) |*x| {
            x.* = @truncate(rng.next() >> 32);
            while (x.* & 0x7F == 0x7F) x.* = @truncate(rng.next() >> 32);
        }
        @memcpy(row[D..], &scale);
    }
    const pth = try gpa.alloc(i32, pages);
    defer gpa.free(pth);
    for (pth, 0..) |*p, j| p.* = @intCast(j);
    const evens = try gpa.alloc(i32, @intCast(@divFloor(budget, CAP * 8)));
    defer gpa.free(evens);
    for (evens, 0..) |*v, i| v.* = @intCast(2 * i);

    var stream = try cuda.Stream.init(d, false);
    defer stream.deinit();
    var b: Bed = .{
        .set = try aot.Set.load(gpa, gpu.io, d, gpu.ctx.device, rest[0]),
        .stream = stream,
        .ops = k.others(stream),
        .a = arena.allocator(),
        .qi = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(qh)),
        .w = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(wh)),
        .ik = try cuda.DeviceBuffer.fromHost(d, ikh),
        .pt = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(pth)),
        .pos = try cuda.DeviceBuffer.alloc(d, 4),
        .even = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(evens)),
        .buf = try cuda.DeviceBuffer.alloc(d, budget),
        .keys = try cuda.DeviceBuffer.alloc(d, budget / 2),
    };
    var whole = try cuda.DeviceBuffer.alloc(d, max_rows * K * 4);
    var parts: [2]cuda.DeviceBuffer = undefined;
    for (&parts) |*p| p.* = try cuda.DeviceBuffer.alloc(d, max_rows / 2 * K * 4);
    const want = try gpa.alloc(i32, max_rows * K);
    defer gpa.free(want);
    const got = try gpa.alloc(i32, max_rows * K);
    defer gpa.free(got);

    var failed: usize = 0;
    var spoiled: usize = 0;
    for (starts) |start| for (row_counts) |n| {
        const reps = if (start == starts[4]) asked / 4 else asked; // a selection over 1M costs ten of the others'
        _ = arena.reset(.retain_capacity);
        const cells: usize = @intCast(n * K);
        var tw: [64]f32 = undefined;
        var ts: [64]f32 = undefined;
        var same = true;
        for (0..reps) |i| {
            // what a launch leaves unwritten must not reach the rows: other bytes under it each time
            const poison: u8 = switch (i % 3) {
                0 => 0xFF,
                1 => 0x7F,
                else => 0x00,
            };
            for ([_]cuda.DeviceBuffer{ b.buf, b.keys, whole, parts[0], parts[1] }) |x| try x.fill8(poison, stream.handle);
            try stream.synchronize();
            const t0 = std.Io.Clock.awake.now(gpu.io).toNanoseconds();
            try b.select(start, 0, n, whole.ptr, .none);
            tw[i] = ms(gpu, t0);
            try whole.download(0, std.mem.sliceAsBytes(want[0..cells]));
            try gathered(&b, start, n, parts, got, .none);
            same = same and std.mem.eql(i32, want[0..cells], got[0..cells]);
            const t1 = std.Io.Clock.awake.now(gpu.io).toNanoseconds();
            try b.select(start, 0, shareRows(n), parts[0].ptr, .none);
            ts[i] = ms(gpu, t1);
        }
        if (!same) failed += 1;
        std.debug.print("index-shard start {d} rows {d}: {s} in {d} repeats, whole {d:.3} ms, a share {d:.3} ms\n", .{ start, n, if (same) "SAME" else "DIFFERENT", reps, rb.median(tw[0..reps]), rb.median(ts[0..reps]) });
        if (n < 512 or start == starts[0]) continue; // few rows or keys may not show a spoiled share
        for ([_]Spoil{ .position, .query, .weights, .order, .keys }) |s| {
            try gathered(&b, start, n, parts, got, s);
            if (std.mem.eql(i32, want[0..cells], got[0..cells])) {
                std.debug.print("  a share with the wrong {t} was NOT caught\n", .{s});
                failed += 1;
            } else spoiled += 1;
        }
    };
    if (failed != 0) {
        std.debug.print("index-shard: FAIL ({d})\n", .{failed});
        return error.TestFailed;
    }
    std.debug.print("index-shard: PASS ({d} spoiled shares caught)\n", .{spoiled});
}
