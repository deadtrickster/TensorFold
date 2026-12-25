//! TF_DSV41_PF_GROUP's routed experts on synthetic data (x3gm-group): the members' rows in one pass of the expert kernels
//! against each member alone, every launch through the replay the server uses. Byte-exact outputs, then both timed.

const std = @import("std");
const cuda = @import("cuda");
const dsv41 = @import("dsv41_kernels");
const check = @import("../check.zig");
const base = @import("x3gm3_bench.zig");

const exl3 = dsv41.exl3;
const Arg = dsv41.replay.Arg;
const DType = dsv41.replay.DType;
const Gpu = check.Gpu;
const Buf = cuda.DeviceBuffer;

const E = 384;
const slots = 6;
const D = 5120;
const I = 1152;
const down_ticket = 7; // gm2pf.max_widths
const max_members = 8; // block_prefill_group.max_members

/// A tensor whose pointer and type are all the replay reads.
fn t1(p: u64, dt: DType) Arg {
    return .{ .tensor = .{ .ptr = p, .dtype = dt, .shape = &.{}, .stride = &.{} } };
}

/// Matrices of `cols` columns, their rows one after another.
const Shapes = struct {
    s: [32][2]i64 = undefined,
    n: usize = 0,

    fn t2(x: *Shapes, p: u64, dt: DType, rows: usize, cols: usize) Arg {
        x.s[x.n] = .{ @intCast(rows), @intCast(cols) };
        x.s[x.n + 1] = .{ @intCast(cols), 1 };
        x.n += 2;
        return .{ .tensor = .{ .ptr = p, .dtype = dt, .shape = &x.s[x.n - 2], .stride = &x.s[x.n - 1] } };
    }
};

const int = struct {
    fn f(v: usize) Arg {
        return .{ .int = @intCast(v) };
    }
}.f;

/// Members a pass of the group's gate / up and down: 64 and 64, 128 and 128 (TF_DSV41_GM_FP8_WIDE), 128 and 64 (TF_DSV41_GM_GU2).
const Pass = enum { narrow, wide, gu2 };

const Block = struct {
    k: *const dsv41.Kernels,
    stream: cuda.Stream,
    fp8: bool,
    gate: *const base.Mats,
    up: *const base.Mats,
    down: *const base.Mats,
    k2g: u64,
    k2d: u64,
    suh: [2]u64,
    svh_g: u64,
    svh_u: u64,
    suh_d: u64,
    svh_d: u64,
    ticket: Buf,
    pass: Pass,

    /// The rows of one call of the experts: where its rotated inputs, activations, outputs and plan lie.
    const Room = struct {
        z: Buf,
        xd: Buf,
        plan: [5]Buf,
        plan_gu: [5]Buf, // gate / up's own at 128 members (Pass.gu2)
        pairs: usize,

        fn init(d: *const cuda.Driver, pairs: usize) !Room {
            const passes = exl3.planPasses(pairs, E, 64);
            var r: Room = .{ .z = try Buf.alloc(d, 4 * pairs * D), .xd = undefined, .plan = undefined, .plan_gu = undefined, .pairs = pairs };
            r.xd = try Buf.alloc(d, 2 * pairs * I);
            for ([_]*[5]Buf{ &r.plan, &r.plan_gu }) |pl| for (pl, [_]usize{ pairs, passes, passes, passes, 1 }) |*b, n| {
                b.* = try Buf.alloc(d, 4 * n);
            };
            return r;
        }

        fn free(r: *Room) void {
            r.z.free();
            r.xd.free();
            for (&r.plan) |*b| b.free();
            for (&r.plan_gu) |*b| b.free();
        }
    };

    fn call(b: *const Block, name: []const u8, args: []const Arg) !void {
        var none: dsv41.replay.Scratch = .{ .ptr = 0, .len = 0 };
        if (!try dsv41.replay.call(b.k, b.stream, "tf_dsv41_x3gm_v1", name, args, &.{}, &none)) return error.NotReplayed;
    }

    /// Rotates `n` pairs of rows `x` with picks `pick` into `r` from its pair `at` on; `alone`: the segment's own layout.
    fn rotate(b: *const Block, r: *const Room, x: u64, pick: u64, n: usize, at: usize, alone: bool) !void {
        var s: Shapes = .{};
        const packed_bytes = b.fp8 and !alone; // a group's 8-bit inputs: one byte a value, the scales after all of them
        const size: usize = if (packed_bytes) 1 else 2;
        const dt: DType = if (packed_bytes) .i8 else .f16;
        const args = [_]Arg{
            s.t2(x, .bf16, n / slots, D),                        int(D),
            s.t2(pick, .i32, n / slots, slots),                  s.t2(b.suh[0], .f16, E, D),
            s.t2(b.suh[1], .f16, E, D),                          s.t2(r.z.ptr + size * at * D, dt, n, D),
            s.t2(r.z.ptr + size * (r.pairs + at) * D, dt, n, D), int(D),
            int(slots),                                          int(n),
            int(2),                                              t1(b.scales(r, 0) + 4 * at, .f32),
            t1(b.scales(r, 1) + 4 * at, .f32),
        };
        try b.call("rot", args[0..if (packed_bytes) 13 else 11]);
    }

    fn scales(_: *const Block, r: *const Room, up: usize) u64 {
        return r.z.ptr + std.mem.alignForward(usize, 2 * r.pairs * D, 256) + 4 * up * r.pairs;
    }

    /// Plan, gate / up and down over every pair of `r`; the outputs lie over the inputs, as in the server.
    fn experts(b: *const Block, r: *const Room, pick: u64, alone: bool) !void {
        const pass: Pass = if (alone) .narrow else b.pass;
        const pl = if (pass == .gu2) &r.plan_gu else &r.plan; // gate / up's
        var s: Shapes = .{};
        const o = b.k.experts(b.stream);
        const P = r.pairs;
        const packed_bytes = b.fp8 and !alone;
        const size: usize = if (packed_bytes) 1 else 2;
        const dt: DType = if (packed_bytes) .i8 else .f16;
        try b.ticket.fill8(0, b.stream.handle);
        try o.gmPlan(pick, P, E, if (pass == .wide) 128 else 64, r.plan[0].ptr, r.plan[1].ptr, r.plan[2].ptr, r.plan[3].ptr, r.plan[4].ptr);
        if (pass == .gu2) try o.gmPlan(pick, P, E, 128, pl[0].ptr, pl[1].ptr, pl[2].ptr, pl[3].ptr, pl[4].ptr);
        const gu = [_]Arg{
            s.t2(r.z.ptr, dt, P, D),   s.t2(r.z.ptr + size * P * D, dt, P, D), t1(b.gate.table.ptr, .i64),                    t1(b.up.table.ptr, .i64),
            t1(b.k2g, .i32),           t1(pl[0].ptr, .i32),                    t1(pl[1].ptr, .i32),                           t1(pl[2].ptr, .i32),
            t1(pl[3].ptr, .i32),       t1(pl[4].ptr, .i32),                    t1(b.ticket.ptr, .i32),                        s.t2(b.svh_g, .f16, E, I),
            s.t2(b.svh_u, .f16, E, I), s.t2(b.suh_d, .f16, E, I),              s.t2(r.xd.ptr, .f16, P, I),                    int(D),
            int(I),                    .{ .boolean = false },                  int(if (pass != .narrow) exl3.gu2_cfg else 1), .{ .boolean = true },
            .{ .float = 10.0 },        .{ .boolean = true },                   t1(b.scales(r, 0), .f32),                      t1(b.scales(r, 1), .f32),
        };
        try b.call("gateup2", gu[0..if (packed_bytes) 24 else 22]);
        try b.call("down2", &.{
            s.t2(r.xd.ptr, .f16, P, I),               t1(b.down.table.ptr, .i64),                  t1(b.k2d, .i32),                                 t1(r.plan[0].ptr, .i32),
            t1(r.plan[1].ptr, .i32),                  t1(r.plan[2].ptr, .i32),                     t1(r.plan[3].ptr, .i32),                         t1(r.plan[4].ptr, .i32),
            t1(b.ticket.ptr + 4 * down_ticket, .i32), s.t2(b.svh_d, .f16, E, D),                   s.t2(r.z.ptr, if (b.fp8) .bf16 else .f32, P, D), int(I),
            int(D),                                   int(if (pass == .wide) exl3.dn2_cfg else 0), .{ .boolean = true },                            .{ .boolean = true },
        });
    }
};

fn elapsed(d: *const cuda.Driver, stream: cuda.Stream, reps: usize, ctx: anytype) !f32 {
    var a = try cuda.Event.init(d, true);
    defer a.deinit();
    var b = try cuda.Event.init(d, true);
    defer b.deinit();
    var ms: [64]f32 = undefined;
    const n = @min(reps, ms.len);
    try ctx.run();
    for (ms[0..n]) |*x| {
        try a.record(stream);
        try ctx.run();
        try b.record(stream);
        try b.synchronize();
        x.* = try cuda.Event.elapsedMs(a, b);
    }
    return base.median(ms[0..n]);
}

/// Members of `rows` rows each, one after another.
const Work = struct {
    b: *const Block,
    rows: []const usize,
    x: u64,
    pick: u64,
    rooms: []const Block.Room, // the members' own, then the group's
    grouped: bool,
    wrong: bool = false,

    fn run(w: Work) !void {
        const all = &w.rooms[w.rooms.len - 1];
        var at: usize = 0;
        for (w.rows, 0..) |n, m| {
            // `wrong`: every member after the first rotated from the first one's rows
            const x = w.x + if (w.wrong) 0 else 2 * at * D;
            const pick = w.pick + 4 * at * slots;
            if (w.grouped) try w.b.rotate(all, x, pick, n * slots, at * slots, false) else {
                try w.b.rotate(&w.rooms[m], x, pick, n * slots, 0, true);
                try w.b.experts(&w.rooms[m], pick, true);
            }
            at += n;
        }
        if (w.grouped) try w.b.experts(all, w.pick, false);
    }
};

/// Whether every member's outputs in the group are the bytes of the member alone.
fn same(gpa: std.mem.Allocator, w: Work, y_size: usize) !bool {
    var at: usize = 0;
    const all = w.rooms[w.rooms.len - 1];
    var equal = true;
    for (w.rows, 0..) |n, m| {
        const bytes = n * slots * D * y_size;
        const a = try gpa.alloc(u8, bytes);
        defer gpa.free(a);
        const g = try gpa.alloc(u8, bytes);
        defer gpa.free(g);
        try w.rooms[m].z.download(0, a);
        try all.z.download(at * slots * D * y_size, g);
        // outputs of nothing would be equal too
        if (std.mem.allEqual(u8, a, a[0])) return error.EmptyOutput;
        equal = equal and std.mem.eql(u8, a, g);
        at += n;
    }
    return equal;
}

/// `pass`: the group's; its members alone are at 64 (128 in 8 bits only). `k2`: a width in half bits for every expert ("6": 3 bits); null: 2, 3, 4 and 5 bits mixed.
pub fn run(gpu: Gpu, k: *const dsv41.Kernels, reps_arg: ?[]const u8, k2_arg: ?[]const u8, pass_arg: ?[]const u8) !void {
    const gpa = gpu.gpa;
    const d = gpu.d;
    const reps: usize = if (reps_arg) |r| try std.fmt.parseInt(usize, r, 10) else 9;
    var stream = try cuda.Stream.init(d, false);
    defer stream.deinit();
    const fp8 = k.experts(stream).f.gm_fp8 != null;
    const pass: Pass = if (pass_arg) |s| std.meta.stringToEnum(Pass, s) orelse return error.BadArgument else .narrow;
    if (pass != .narrow and !fp8) return error.BadArgument;
    var rng: base.Rng = .{ .s = 0x9e3779b97f4a7c15 };
    const one: ?u32 = if (k2_arg) |s| (if (std.mem.eql(u8, s, "mixed")) null else try std.fmt.parseInt(u32, s, 10)) else null;
    const mixed = [_]u32{ 4, 6, 8, 10 };
    var kg: [E]u32 = undefined;
    var kd: [E]u32 = undefined;
    for (0..E) |e| {
        kg[e] = if (one) |x| x else mixed[e % 4];
        kd[e] = if (one) |x| x else mixed[(e / 4) % 4];
    }
    var gate = try base.Mats.init(gpa, d, &rng, &kg, D, I);
    defer gate.deinit();
    var up = try base.Mats.init(gpa, d, &rng, &kg, D, I);
    defer up.deinit();
    var down = try base.Mats.init(gpa, d, &rng, &kd, I, D);
    defer down.deinit();
    var kg_d = try Buf.fromHost(d, std.mem.sliceAsBytes(&kg));
    defer kg_d.free();
    var kd_d = try Buf.fromHost(d, std.mem.sliceAsBytes(&kd));
    defer kd_d.free();
    var h: [6]Buf = undefined;
    for (&h, [_]usize{ D, D, I, I, I, D }, [_][2]f32{ .{ 0.5, 1.5 }, .{ 0.5, 1.5 }, .{ 0.01, 0.03 }, .{ 0.01, 0.03 }, .{ 0.5, 1.5 }, .{ 0.01, 0.03 } }) |*b, n, r| b.* = try base.halves(gpa, d, &rng, E * n, r[0], r[1]);
    defer for (&h) |*b| b.free();
    var ticket = try Buf.alloc(d, 4 * 2 * down_ticket);
    defer ticket.free();
    const b: Block = .{ .k = k, .stream = stream, .fp8 = fp8, .gate = &gate, .up = &up, .down = &down, .k2g = kg_d.ptr, .k2d = kd_d.ptr, .suh = .{ h[0].ptr, h[1].ptr }, .svh_g = h[2].ptr, .svh_u = h[3].ptr, .suh_d = h[4].ptr, .svh_d = h[5].ptr, .ticket = ticket, .pass = pass };
    const total_max = max_members * 2048;
    // rows in BF16, the upper half of an FP32 in (-1, 1)
    const xh = try gpa.alloc(u16, total_max * D);
    defer gpa.free(xh);
    for (xh) |*v| v.* = @truncate(@as(u32, @bitCast(@as(f32, 2.0 * rng.unit() - 1.0))) >> 16);
    var x = try Buf.fromHost(d, std.mem.sliceAsBytes(xh));
    defer x.free();
    const ph = try gpa.alloc(i32, total_max * slots);
    defer gpa.free(ph);
    for (0..total_max) |r| {
        var n: usize = 0;
        while (n < slots) {
            const e: i32 = @intCast(rng.next() % E);
            if (std.mem.indexOfScalar(i32, ph[r * slots ..][0..n], e) != null) continue;
            ph[r * slots + n] = e;
            n += 1;
        }
    }
    var pick = try Buf.fromHost(d, std.mem.sliceAsBytes(ph));
    defer pick.free();
    const y_size: usize = if (fp8) 2 else 4;
    std.debug.print("x3gm-group: {s} inputs{s}, {s}, {d} reps (median)\n", .{ if (fp8) "8-bit" else "16-bit", switch (pass) {
        .narrow => "",
        .wide => ", the group at 128 members a pass",
        .gu2 => ", the group at 128 members a pass in gate/up",
    }, k2_arg orelse "2 to 5 bits mixed", reps });
    const full: [max_members]usize = @splat(2048);
    const groups = [_][]const usize{ &.{ 2048, 2048 }, full[0..4], &.{ 2048, 2048, 2048, 300 }, &.{ 2048, 256 }, full[0..6], &full, &.{ 2048, 2048, 2048, 2048, 2048, 2048, 2048, 300 } };
    for (groups) |rows| {
        var rooms: [max_members + 1]Block.Room = undefined;
        var made: usize = 0;
        defer for (rooms[0..made]) |*r| r.free();
        var total: usize = 0;
        for (rows) |n| {
            rooms[made] = try .init(d, n * slots);
            made += 1;
            total += n;
        }
        rooms[made] = try .init(d, total * slots);
        made += 1;
        var w: Work = .{ .b = &b, .rows = rows, .x = x.ptr, .pick = pick.ptr, .rooms = rooms[0..made], .grouped = false };
        const alone = try elapsed(d, stream, reps, w);
        w.grouped = true;
        const together = try elapsed(d, stream, reps, w);
        try stream.synchronize();
        const ok = try same(gpa, w, y_size);
        w.wrong = true;
        try w.run();
        try stream.synchronize();
        const told = !try same(gpa, w, y_size);
        std.debug.print("RESULT {d} members, {d} rows: alone {d:.3} ms, together {d:.3} ms ({d:.1} %), {s}; a wrong member is {s}\n", .{ rows.len, total, alone, together, 100.0 * (together - alone) / alone, if (ok) "BITEXACT" else "DIFFERENT", if (told) "told" else "NOT TOLD" });
        try check.expect(ok and told, "x3gm-group: {d} members, {d} rows", .{ rows.len, total });
    }
    check.pass("BITEXACT x3gm-group: {d} groups give every member's bytes alone, {s} inputs", .{ groups.len, if (fp8) "8-bit" else "16-bit" });
}
