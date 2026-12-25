//! The routed experts of a read piece on synthetic data, every launch of the chain in the server's order (x3gm-fp8-bench): in 16 bits (exact, asking
//! ahead), in 8 bits as served, in 8 bits asking ahead (TF_DSV41_GM_FP8_AHEAD), and in 8 bits asking ahead with 128 members a pass
//! (TF_DSV41_GM_FP8_WIDE) and with 128 in gate/up only (TF_DSV41_GM_GU2). The 8-bit chains must give the same bytes in every run; every launch is timed. Needs TF_DSV41_PF_MOE_FP8=1 and TF_DSV41_GM_V2=1.

const std = @import("std");
const cuda = @import("cuda");
const dsv41 = @import("dsv41_kernels");
const check = @import("../check.zig");
const base = @import("x3gm3_bench.zig");

const exl3 = dsv41.exl3;
const Gpu = check.Gpu;
const Buf = cuda.DeviceBuffer;
const E = base.E;
const slots = base.slots;
const D = base.D;
const I = base.I;

const Chain = enum {
    exact,
    served,
    ahead,
    wide,
    gu2,

    fn text(c: Chain) []const u8 {
        return switch (c) {
            .exact => "16 bits, asking ahead ",
            .served => "8 bits, as served     ",
            .ahead => "8 bits, asking ahead  ",
            .wide => "8 bits, ahead, 128    ",
            .gu2 => "8 bits, ahead, 128/64 ",
        };
    }
};
const chains = [_]Chain{ .exact, .served, .ahead, .wide, .gu2 };
/// The launches of a chain, in order; the last column of a line is the whole chain from the first launch's start to the last one's end.
const parts = [_][]const u8{ "rotate", "plan", "gate/up", "quantize", "down", "combine", "ALL" };
const max_reps = 32;

const Fp8Kernels = struct {
    gu64: exl3.Gm,
    gu64_ahead: exl3.Gm,
    gu128_ahead: exl3.Gm,
    dn64: exl3.Gm,
    dn64_ahead: exl3.Gm,
    dn128_ahead: exl3.Gm,

    fn init(m: cuda.Module, optin: u32) !Fp8Kernels {
        const gu64 = exl3.gmFp8Shape(2, 2, .{ 1, 8, 4, 3, 4 });
        const gu128 = exl3.gmFp8Shape(2, 2, .{ 1, 16, 4, 3, 4 });
        const dn64 = exl3.gmFp8Shape(1, 1, .{ 1, 8, 4, 4, 8 });
        const dn128 = exl3.gmFp8Shape(1, 1, .{ 1, 16, 4, 4, 8 });
        const k: Fp8Kernels = .{
            .gu64 = try exl3.gmResolvePub(m, "tf_x3gm_fp8_gu64_xm2", gu64, optin),
            .gu64_ahead = try exl3.gmResolvePub(m, "tf_x3gm_fp8_gu64_xm2_a4", gu64, optin),
            .gu128_ahead = try exl3.gmResolvePub(m, "tf_x3gm_fp8_gu128_xm2_a4", gu128, optin),
            .dn64 = try exl3.gmResolvePub(m, "tf_x3gm_fp8_dn64_bf16", dn64, optin),
            .dn64_ahead = try exl3.gmResolvePub(m, "tf_x3gm_fp8_dn64_bf16_a8", dn64, optin),
            .dn128_ahead = try exl3.gmResolvePub(m, "tf_x3gm_fp8_dn128_bf16_a8", dn128, optin),
        };
        for ([_]exl3.Gm{ k.gu64, k.gu64_ahead, k.gu128_ahead, k.dn64, k.dn64_ahead, k.dn128_ahead }) |g| if (g.per_sm == 0) return error.Unsupported;
        return k;
    }
};

const Weights = struct {
    gate: base.Mats,
    up: base.Mats,
    down: base.Mats,
    k2g: Buf,
    k2d: Buf,
    suh_g: Buf,
    suh_u: Buf,
    svh_g: Buf,
    svh_u: Buf,
    suh_d: Buf,
    svh_d: Buf,

    fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, rng: *base.Rng, one: ?u32) !Weights {
        var k2g: [E]u32 = undefined;
        var k2d: [E]u32 = undefined;
        for (0..E) |e| {
            k2g[e] = one orelse base.widths[e % 4];
            k2d[e] = one orelse base.widths[(e / 4) % 4];
        }
        return .{
            .gate = try base.Mats.init(gpa, d, rng, &k2g, D, I),
            .up = try base.Mats.init(gpa, d, rng, &k2g, D, I),
            .down = try base.Mats.init(gpa, d, rng, &k2d, I, D),
            .k2g = try Buf.fromHost(d, std.mem.sliceAsBytes(&k2g)),
            .k2d = try Buf.fromHost(d, std.mem.sliceAsBytes(&k2d)),
            .suh_g = try base.halves(gpa, d, rng, E * D, 0.5, 1.5),
            .suh_u = try base.halves(gpa, d, rng, E * D, 0.5, 1.5),
            .svh_g = try base.halves(gpa, d, rng, E * I, 0.01, 0.03),
            .svh_u = try base.halves(gpa, d, rng, E * I, 0.01, 0.03),
            .suh_d = try base.halves(gpa, d, rng, E * I, 0.5, 1.5),
            .svh_d = try base.halves(gpa, d, rng, E * D, 0.01, 0.03),
        };
    }
};

/// One piece of `R` rows: inputs, plans, scratch and outputs. `z` holds the rotated inputs, then the outputs over them, as in the server.
const Piece = struct {
    o: exl3.Ops,
    f: Fp8Kernels,
    w: *const Weights,
    R: usize,
    x: u64,
    pick: Buf,
    wts: Buf,
    sy: Buf,
    plan64: [5]Buf,
    plan128: [5]Buf,
    ticket: Buf,
    z: Buf,
    xd: Buf,
    xd8: Buf,
    sxd: Buf,
    out: Buf,

    fn free(p: *Piece) void {
        for ([_]*Buf{ &p.pick, &p.wts, &p.sy, &p.ticket, &p.z, &p.xd, &p.xd8, &p.sxd, &p.out }) |b| b.free();
        for (&p.plan64) |*b| b.free();
        for (&p.plan128) |*b| b.free();
    }

    fn planOf(p: *const Piece, pl: [5]Buf, bm: usize) !void {
        try p.o.gmPlan(p.pick.ptr, p.R * slots, E, bm, pl[0].ptr, pl[1].ptr, pl[2].ptr, pl[3].ptr, pl[4].ptr);
    }

    fn argsOf(p: *const Piece, pl: [5]Buf, ticket: usize) exl3.GmArgs {
        return .{ .x0 = 0, .x1 = 0, .order = pl[0].ptr, .pe = pl[1].ptr, .poff = pl[2].ptr, .pcnt = pl[3].ptr, .npass = pl[4].ptr, .ticket = p.ticket.ptr + 4 * ticket, .k2e = 0, .K = D, .N = I };
    }

    /// Part `i` of chain `c` (parts); the two tickets are zeroed with the plan.
    fn part(p: *const Piece, c: Chain, i: usize) !void {
        const P = p.R * slots;
        const w = p.w;
        const scales = p.z.ptr + 2 * P * D;
        switch (i) {
            0 => if (c == .exact)
                try p.o.gmRot(.bf16, p.x, D, p.pick.ptr, w.suh_g.ptr, w.suh_u.ptr, p.z.ptr, p.z.ptr + 2 * P * D, D, slots, P, 2)
            else
                try p.o.gmRotFp8(.bf16, p.x, D, p.pick.ptr, w.suh_g.ptr, w.suh_u.ptr, p.z.ptr, scales, p.z.ptr + P * D, scales + 4 * P, D, slots, P, 2),
            1 => {
                try p.ticket.fill8(0, p.o.s.handle);
                if (c != .wide) try p.planOf(p.plan64, 64);
                if (c == .wide or c == .gu2) try p.planOf(p.plan128, 128);
            },
            2 => {
                if (c == .exact) return p.o.gm3Gateup(exl3.v3_ahead.gu[1], p.z.ptr, p.z.ptr + 2 * P * D, w.gate.table.ptr, w.up.table.ptr, w.k2g.ptr, p.plan64[0].ptr, p.plan64[1].ptr, p.plan64[2].ptr, p.plan64[3].ptr, p.plan64[4].ptr, p.ticket.ptr, w.svh_g.ptr, w.svh_u.ptr, w.suh_d.ptr, p.xd.ptr, D, I, false, true, 10.0, true);
                var a = p.argsOf(if (c == .wide or c == .gu2) p.plan128 else p.plan64, 0);
                a.x0, a.x1, a.tp0, a.tp1 = .{ p.z.ptr, p.z.ptr + P * D, w.gate.table.ptr, w.up.table.ptr };
                a.k2e, a.sv0, a.sv1, a.sd = .{ w.k2g.ptr, w.svh_g.ptr, w.svh_u.ptr, w.suh_d.ptr };
                a.xd = p.xd.ptr;
                a.limit = 10.0;
                try p.o.gmFp8Launch(switch (c) {
                    .exact => unreachable,
                    .served => p.f.gu64,
                    .ahead => p.f.gu64_ahead,
                    .wide, .gu2 => p.f.gu128_ahead,
                }, a, scales, scales + 4 * P, true);
            },
            3 => if (c != .exact) try p.o.gmQuantE4m3(p.xd.ptr, p.xd8.ptr, p.sxd.ptr, P, I),
            4 => {
                if (c == .exact) return p.o.gm3Down(exl3.v3_ahead.dn, p.xd.ptr, w.down.table.ptr, w.k2d.ptr, p.plan64[0].ptr, p.plan64[1].ptr, p.plan64[2].ptr, p.plan64[3].ptr, p.plan64[4].ptr, p.ticket.ptr + 4, w.svh_d.ptr, p.z.ptr, I, D, true, true);
                var a = p.argsOf(if (c == .wide) p.plan128 else p.plan64, 1);
                a.x0, a.x1, a.tp0, a.tp1 = .{ p.xd8.ptr, p.xd8.ptr, w.down.table.ptr, w.down.table.ptr };
                a.k2e, a.sv0 = .{ w.k2d.ptr, w.svh_d.ptr };
                a.y = p.z.ptr;
                a.K, a.N = .{ I, D };
                try p.o.gmFp8Launch(switch (c) {
                    .exact => unreachable,
                    .served => p.f.dn64,
                    .ahead, .gu2 => p.f.dn64_ahead,
                    .wide => p.f.dn128_ahead,
                }, a, p.sxd.ptr, p.sxd.ptr, true);
            },
            5 => if (c == .exact)
                try p.o.combineAdd(p.z.ptr, p.wts.ptr, p.sy.ptr, p.out.ptr, p.R, D, slots)
            else
                try p.o.gmCombineAddBf16(p.z.ptr, p.wts.ptr, p.sy.ptr, p.out.ptr, p.R, D, slots),
            else => unreachable,
        }
    }

    fn all(p: *const Piece, c: Chain) !void {
        // a kernel that writes nothing must show
        try p.xd.fill8(0xff, p.o.s.handle);
        try p.out.fill8(0xff, p.o.s.handle);
        for (0..parts.len - 1) |i| try p.part(c, i);
        try p.o.s.synchronize();
    }
};

/// Equal bytes on the device, read in pieces of 64 MiB.
fn same(gpa: std.mem.Allocator, a: Buf, b: Buf, n: usize) !bool {
    const step = 64 << 20;
    const x = try gpa.alloc(u8, @min(n, step));
    defer gpa.free(x);
    const y = try gpa.alloc(u8, @min(n, step));
    defer gpa.free(y);
    var at: usize = 0;
    while (at < n) : (at += step) {
        const m = @min(step, n - at);
        try a.download(at, x[0..m]);
        try b.download(at, y[0..m]);
        if (!std.mem.eql(u8, x[0..m], y[0..m])) return false;
    }
    return true;
}

fn median(xs: []f32) f32 {
    std.mem.sort(f32, xs, {}, std.sort.asc(f32));
    return xs[xs.len / 2];
}

fn bf16(v: u16) f64 {
    return @as(f32, @bitCast(@as(u32, v) << 16));
}

/// Relative error (root mean square) of `a` against `b`, BF16, over the first `n` values.
fn distance(gpa: std.mem.Allocator, a: Buf, b: Buf, n: usize) !f64 {
    const x = try gpa.alloc(u16, n);
    defer gpa.free(x);
    const y = try gpa.alloc(u16, n);
    defer gpa.free(y);
    try a.download(0, std.mem.sliceAsBytes(x));
    try b.download(0, std.mem.sliceAsBytes(y));
    var d2: f64 = 0;
    var r2: f64 = 0;
    for (x, y) |u, v| {
        const p = bf16(u);
        const q = bf16(v);
        if (!std.math.isFinite(p) or !std.math.isFinite(q)) return error.NotFinite;
        d2 += (p - q) * (p - q);
        r2 += q * q;
    }
    if (r2 == 0) return error.EmptyOutput;
    return @sqrt(d2 / r2);
}

pub fn run(gpu: Gpu, k: *const dsv41.Kernels, rows_arg: ?[]const u8, reps_arg: ?[]const u8, width_arg: ?[]const u8, routing_arg: ?[]const u8) !void {
    const gpa = gpu.gpa;
    const d = gpu.d;
    const mod = k.x3gm_fp8_mod orelse {
        std.debug.print("x3gm-fp8-bench needs TF_DSV41_PF_MOE_FP8=1 and TF_DSV41_GM_V2=1\n", .{});
        return error.BadArgument;
    };
    const reps: usize = if (reps_arg) |r| try std.fmt.parseInt(usize, r, 10) else 9;
    if (reps == 0 or reps > max_reps) return error.BadArgument;
    const one: ?u32 = if (width_arg) |w| (if (std.mem.eql(u8, w, "mixed")) null else try std.fmt.parseInt(u32, w, 10)) else null;
    const skew = if (routing_arg) |r| (if (std.mem.eql(u8, r, "zipf")) true else if (std.mem.eql(u8, r, "uniform")) false else return error.BadArgument) else false;
    const f = try Fp8Kernels.init(mod, @intCast(try gpu.ctx.attribute(.max_shared_memory_per_block_optin)));
    var stream = try cuda.Stream.init(d, false);
    defer stream.deinit();
    const o = k.experts(stream);
    var rng: base.Rng = .{ .s = 0x9e3779b97f4a7c15 };
    // the weights live as long as the program: a run holds one set
    const w = try Weights.init(gpa, d, &rng, one);
    var marks: [parts.len]cuda.Event = undefined;
    for (&marks) |*m| m.* = try cuda.Event.init(d, true);
    defer for (&marks) |*m| m.deinit();

    var list: [16]usize = undefined;
    var n_rows: usize = 0;
    var most: usize = 0;
    var it = std.mem.tokenizeScalar(u8, rows_arg orelse "128,512,2048,8192", ',');
    while (it.next()) |t| : (n_rows += 1) {
        if (n_rows == list.len) return error.BadArgument;
        list[n_rows] = try std.fmt.parseInt(usize, t, 10);
        most = @max(most, list[n_rows]);
    }
    // rows in BF16 (the upper half of an FP32 in (-1, 1)): 2,048 different ones, repeated; a row's experts differ every time
    const distinct = 2048;
    const xh = try gpa.alloc(u16, distinct * D);
    defer gpa.free(xh);
    for (xh) |*v| v.* = @truncate(@as(u32, @bitCast(2.0 * rng.unit() - 1.0)) >> 16);
    var x = try Buf.alloc(d, 2 * D * std.mem.alignForward(usize, most, distinct));
    defer x.free();
    var at: usize = 0;
    while (at < x.len) : (at += 2 * D * distinct) try x.upload(at, std.mem.sliceAsBytes(xh));

    std.debug.print("x3gm-fp8-bench: {d} experts, {d} a row, D {d}, I {d}, half bits {s}, {s} routing, {d} runs in turns (the middle one), {d} SMs\n", .{ E, slots, D, I, width_arg orelse "mixed", if (skew) "uneven" else "even", reps, k.sms });
    std.debug.print("CTAs an SM: gate/up {d}, {d} at 128; down {d}, {d} at 128\n", .{ f.gu64.per_sm, f.gu128_ahead.per_sm, f.dn64.per_sm, f.dn128_ahead.per_sm });
    var compared: usize = 0;
    for (list[0..n_rows]) |R| {
        const P = R * slots;
        const pick = try base.routing(gpa, &rng, R, skew);
        defer gpa.free(pick);
        const wh = try gpa.alloc(f32, P);
        defer gpa.free(wh);
        for (wh) |*v| v.* = rng.unit();
        var p: Piece = .{ .o = o, .f = f, .w = &w, .R = R, .x = x.ptr, .pick = undefined, .wts = undefined, .sy = undefined, .plan64 = undefined, .plan128 = undefined, .ticket = undefined, .z = undefined, .xd = undefined, .xd8 = undefined, .sxd = undefined, .out = undefined };
        p.pick = try Buf.fromHost(d, std.mem.sliceAsBytes(pick));
        p.wts = try Buf.fromHost(d, std.mem.sliceAsBytes(wh));
        p.sy = try Buf.alloc(d, 4 * R * D);
        try p.sy.fill8(0, null);
        for ([_]*[5]Buf{ &p.plan64, &p.plan128 }, [_]usize{ 64, 128 }) |pl, bm| {
            const T = exl3.planPasses(P, E, bm);
            for (pl, [_]usize{ P, T, T, T, 1 }) |*b, n| b.* = try Buf.alloc(d, 4 * n);
        }
        p.ticket = try Buf.alloc(d, 16);
        p.z = try Buf.alloc(d, 4 * P * D); // two 16-bit inputs, or an FP32 output; 8 bits use half and the scales behind it
        p.xd = try Buf.alloc(d, 2 * P * I);
        p.xd8 = try Buf.alloc(d, P * I);
        p.sxd = try Buf.alloc(d, 4 * P);
        p.out = try Buf.alloc(d, 2 * R * D);
        defer p.free();

        // the bytes: every 8-bit chain against the served one, between the matrices, the experts' outputs and the piece's
        var kept: [3]Buf = undefined;
        const from = [3]Buf{ p.xd, p.z, p.out };
        const size = [3]usize{ 2 * P * I, 2 * P * D, 2 * R * D };
        for (&kept, size) |*b, n| b.* = try Buf.alloc(d, n);
        defer for (&kept) |*b| b.free();
        try p.all(.exact);
        const head = @as(usize, @min(R, 1024)) * D;
        var exact_out = try Buf.alloc(d, 2 * head);
        defer exact_out.free();
        try exact_out.copyFrom(0, p.out.ptr, 2 * head, null);
        try p.all(.served);
        for (kept, from, size) |b, s, n| try b.copyFrom(0, s.ptr, n, null);
        const far = try distance(gpa, p.out, exact_out, head);
        for ([_]Chain{ .served, .ahead, .wide, .gu2 }) |c| for (0..if (c == .served) 1 else 3) |_| {
            try p.all(c);
            for (kept, from, size, [_][]const u8{ "between the matrices", "the experts' outputs", "the piece's output" }) |b, s, n, what| {
                try check.expect(try same(gpa, s, b, n), "rows {d}, {s}: {s} differ from the served kernels'", .{ R, c.text(), what });
                compared += 1;
            }
        };
        // the comparison itself: one changed weight of a used expert must show
        const word_at = try wordOf(&w, @intCast(pick[0]));
        var word: [4]u8 = undefined;
        try w.gate.words.download(word_at, &word);
        const spoiled = [4]u8{ ~word[0], ~word[1], ~word[2], ~word[3] };
        try w.gate.words.upload(word_at, &spoiled);
        try p.all(.ahead);
        const told = !try same(gpa, p.xd, kept[0], size[0]);
        try w.gate.words.upload(word_at, &word);
        try check.expect(told, "rows {d}: a changed weight was not noticed, the comparison proves nothing", .{R});

        // the times: the chains take turns
        var ms: [chains.len][parts.len][max_reps]f32 = undefined;
        for (0..reps + 1) |r| for (chains, 0..) |c, ci| {
            try stream.synchronize();
            try marks[0].record(stream);
            for (0..parts.len - 1) |i| {
                try p.part(c, i);
                try marks[i + 1].record(stream);
            }
            try stream.synchronize();
            if (r == 0) continue;
            for (0..parts.len - 1) |i| ms[ci][i][r - 1] = try cuda.Event.elapsedMs(marks[i], marks[i + 1]);
            ms[ci][parts.len - 1][r - 1] = try cuda.Event.elapsedMs(marks[0], marks[parts.len - 1]);
        };
        var passes: [2]i32 = undefined;
        try p.plan64[4].download(0, std.mem.asBytes(&passes[0]));
        try p.plan128[4].download(0, std.mem.asBytes(&passes[1]));
        std.debug.print("ROWS {d}: {d} pairs, {d} passes of 64, {d} of 128; BITEXACT; 8 bits against 16: {d:.5}\n", .{ R, P, passes[0], passes[1], far });
        var exact_all: f32 = 0;
        for (chains, 0..) |c, ci| {
            std.debug.print("  {s}", .{c.text()});
            for (parts, 0..) |name, i| {
                const v = median(ms[ci][i][0..reps]);
                std.debug.print(" {s} {d:.3}", .{ name, v });
                if (i == parts.len - 1) {
                    if (c == .exact) exact_all = v;
                    std.debug.print(" ms ({d:.1} %), {d:.3} a 1,000 rows\n", .{ 100.0 * (v / exact_all - 1.0), 1000.0 * v / @as(f32, @floatFromInt(R)) });
                }
            }
        }
    }
    check.pass("BITEXACT x3gm-fp8-bench: {d} comparisons at {d} row counts", .{ compared, n_rows });
}

/// Byte offset in the gate's words of expert `e`'s first one.
fn wordOf(w: *const Weights, e: usize) !usize {
    var at: [8]u8 = undefined;
    try w.gate.table.download(8 * e, &at);
    return @intCast(std.mem.readInt(u64, &at, .little) - w.gate.words.ptr);
}
