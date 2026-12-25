//! Host tests of TF_DSV41_PF_GROUP's half in the forward: `plan`, `segments` and the workspace's way back, run as they are.
//! The driver holds no device memory (load_mock.zig) and no kernel runs: a Timer sees each call as the forward issues it,
//! with the host state its glue would read, and then turns it into a step that does nothing.
const std = @import("std");
const testing = std.testing;
const cuda = @import("cuda");
const dk = @import("dsv41_kernels");
const tp = @import("tp");
const mock = @import("load_mock.zig");
const block = @import("block.zig");
const buffers = @import("buffers.zig");
const calls = @import("block_calls.zig");
const run = @import("run.zig");
const fwd = @import("forward.zig");
const hooks = @import("forward_hooks.zig");
const pf = @import("forward_prefill.zig");
const fg = @import("forward_prefill_group.zig");
const group = @import("block_prefill_group.zig");
const Config = @import("config.zig").Config;
const emitter = @import("pfgroup_test.zig");

const keep = 3; // Engram's look-back: max_ngram - 1
const begins = 40960; // where the prompt's part in these tests starts
const short = 300; // the last member's rows

const Copy = struct { dst: u64, src: u64, n: usize };
var copies: [64]Copy = undefined;
var copied: usize = 0;
fn copyRecorded(dst: cuda.abi.DevicePtr, src: cuda.abi.DevicePtr, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
    if (copied < copies.len) copies[copied] = .{ .dst = dst, .src = src, .n = n };
    copied += 1;
    return 0;
}

fn votesRead(dst: ?*anyopaque, src: cuda.abi.DevicePtr, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
    @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], mock.memory[src / 256][src % 256 ..][0..n]);
    return 0;
}

/// A forward on the stand-in driver, and what it was seen to do.
const Bench = struct {
    arena: std.heap.ArenaAllocator,
    d: cuda.Driver,
    set: cuda.aot.Set = undefined,
    kernels: dk.Kernels = undefined,
    /// rank 0 of two; no exchange runs here, so only its place is ever asked for
    comm: tp.collective.Collective.VTable = undefined,
    cfg: Config = .{},
    widths: block.Widths = .{},
    host: @import("engram_host.zig").Host = undefined,
    runner: run.Runner = undefined,
    st: pf.State = .{},
    f: fwd.Forward = undefined,
    before_hooks: hooks.Hooks = undefined,
    /// the forward's own plan
    planned: buffers.Plan = undefined,
    /// the whole prompt: every token once, so a wrong place shows
    prompt: [begins + 2 * group.max_members * 2048]u32 = undefined,
    /// the members' rows and their sum
    rows: []const i64 = undefined,
    total: usize = 0,
    seen: usize = 0,
    /// fail at this call
    fail_at: usize = std.math.maxInt(usize),
    rank: u32 = 0,
    /// the other rank's vote where the ranks agree (graphs.Agreement), and how often they were asked
    other: i32 = 1,
    asked: usize = 0,

    fn init(b: *Bench, fp8: bool) !void {
        return b.initWith(fp8, 4, false);
    }

    /// `pictures`: the forward's plan is made for picture prompts, as on the Sparks.
    fn initWith(b: *Bench, fp8: bool, members: u32, pictures: bool) !void {
        var o = emitter.served;
        o.pf_moe_bf16_y = fp8;
        return b.initAs(fp8, members, pictures, o, emitter.widths);
    }

    fn initAs(b: *Bench, fp8: bool, members: u32, pictures: bool, o: block.Options, weights: *const fn (std.mem.Allocator) anyerror!block.Widths) !void {
        b.* = .{ .arena = .init(testing.allocator), .d = mock.init(), .rank = o.rank };
        errdefer b.arena.deinit();
        const a = b.arena.allocator();
        const own_rows = try a.alloc(i64, members);
        @memset(own_rows, 2048);
        own_rows[members - 1] = short;
        b.rows = own_rows;
        b.total = (members - 1) * 2048 + short;
        b.d.api.cuMemcpyDtoDAsync_v2 = copyRecorded;
        b.d.api.cuMemcpyDtoHAsync_v2 = votesRead;
        copied = 0;
        b.set.variants = &.{};
        b.comm.rank = rankOf;
        b.comm.world = worldOf;
        b.comm.all_gather = gather;
        b.comm.check = sound;
        b.widths = try weights(a);
        b.host.max_ngram = keep + 1;
        for (&b.prompt, 0..) |*x, i| x.* = @intCast(i);
        b.runner = .{ .gpa = a, .d = &b.d, .stream = .{ .d = &b.d, .handle = null }, .kernels = &b.kernels, .triton = &b.set, .weights = undefined };
        b.runner.params = .empty;
        b.runner.prof = .{ .ptr = b, .vtable = &watch };
        b.f = .init(a, &b.cfg, &b.widths, o, &b.runner, .{ .ptr = b, .vtable = &b.comm });
        b.f.engram = &b.host;
        b.f.images = pictures;
        b.f.image_bias = pictures;
        b.st = .{ .mode = .replay, .group = members, .group_fp8 = fp8, .ready = true };
        b.f.prefill_state = &b.st;
        b.before_hooks = hooks.set;
        hooks.install(.{ .prefill = &pf.hooks_table });
        b.planned = .{ .a = a };
        try pf.plan(&b.f, &b.planned, 2048);
        for (0..b.cfg.layers) |L| if (b.cfg.isKvSource(@intCast(L)) and b.cfg.compressRatio(@intCast(L)) == 2) try b.runner.external(try std.fmt.allocPrint(a, "s.L{d}.carry", .{L}), carryAt(L));
        b.at(begins);
    }

    fn deinit(b: *Bench) void {
        hooks.install(b.before_hooks);
        if (b.st.agreement) |*x| x.deinit();
        if (b.st.k4ws.buf) |*x| x.free();
        b.arena.deinit();
    }

    fn carryAt(L: usize) u64 {
        return (1 << 40) + 4096 * L;
    }

    /// The slot as a prompt read up to `n` leaves it.
    fn at(b: *Bench, n: u64) void {
        b.f.slot = .{ .pos = n, .tail_len = keep };
        @memcpy(b.f.slot.tail[0..keep], b.prompt[n - keep .. n]);
    }

    /// The next group of the prompt, through the forward's own segments().
    fn read(b: *Bench) !void {
        const start = b.f.slot.pos;
        const ids = b.prompt[start..][0..b.total];
        const g = fg.next(&b.f, b.total) orelse return error.NoGroup;
        try testing.expectEqualSlices(i64, b.rows, g.of());
        // the AOT guard's list of programs whose kernels are there: this one (no Triton kernel exists here)
        var ea = std.heap.ArenaAllocator.init(testing.allocator);
        defer ea.deinit();
        const cs = try group.emitGroup(ea.allocator(), &b.cfg, &b.widths, b.f.opts, b.st.group_fp8, try pf.encoderLayers(&b.f, try b.f.backbone(ea.allocator())), g.of(), @intCast(start));
        try b.runner.verified.put(b.runner.gpa, run.programKey(cs, &b.runner.params.?), {});
        b.seen = 0;
        try testing.expect(try fg.segments(&b.f, ids, g));
        try testing.expectEqual(cs.len, b.seen);
    }

    const watch: run.Timer.VTable = .{ .begin = nothing, .beginPrefill = nothing, .prefillRows = rowsDone, .before = before, .after = streamed, .end = streamed, .close = closed };
    fn rankOf(ptr: *anyopaque) u32 {
        return @as(*Bench, @ptrCast(@alignCast(ptr))).rank;
    }
    /// This rank's vote comes from its own buffer, the other's from the bench.
    fn gather(ptr: *anyopaque, send: tp.collective.DevicePtr, recv: tp.collective.DevicePtr, n: usize, _: tp.collective.DType, _: tp.collective.Stream) tp.collective.Error!void {
        const b: *Bench = @ptrCast(@alignCast(ptr));
        std.debug.assert(n == 1);
        b.asked += 1;
        const own = std.mem.readInt(i32, mock.memory[send / 256][send % 256 ..][0..4], .little);
        for (0..2) |r| std.mem.writeInt(i32, mock.memory[recv / 256][recv % 256 + 4 * r ..][0..4], if (r == b.rank) own else b.other, .little);
    }
    fn sound(_: *anyopaque) tp.collective.Error!void {}
    fn worldOf(_: *anyopaque) u32 {
        return 2;
    }
    fn nothing(_: *anyopaque) void {}
    fn rowsDone(_: *anyopaque, _: u64, _: u64, _: bool) anyerror!void {}
    fn streamed(_: *anyopaque, _: cuda.Stream) anyerror!void {}
    fn closed(_: *anyopaque, _: std.Io) void {}

    fn before(ptr: *anyopaque, _: cuda.Stream, c: *const calls.Call) anyerror!void {
        const b: *Bench = @ptrCast(@alignCast(ptr));
        if (b.seen == b.fail_at) return error.StepFailed;
        b.seen += 1;
        // a joined run's or a decoder pass's calls: every buffer is as large as it was planned
        if (b.st.flight == null) {
            for (c.args) |x| try b.room(c, x.arg);
            @constCast(c).* = .{ .triton = false, .glue = true, .name = "glue.tbo_join", .args = &.{} };
            return;
        }
        // what the member's glue reads of the host: its rows, its place, the tokens before them
        const m = &(b.st.flight orelse return error.NoGroupInFlight).members[c.member];
        const from: usize = @intCast(m.pending.?.start);
        var first: usize = @intCast(b.f.slot.pos);
        for (b.rows[0..c.member]) |n| first += @intCast(n);
        try testing.expectEqual(first, from);
        try testing.expectEqual(@as(u32, @intCast(b.rows[c.member])), m.pending.?.n);
        try testing.expectEqualSlices(u32, b.prompt[from..][0..@intCast(b.rows[c.member])], m.ids);
        try testing.expectEqualSlices(u32, b.prompt[from - keep .. from], m.tail.items());
        // every buffer it names is as large as it was planned, the group's own ones in the workspace that was taken
        for (c.args) |x| try b.room(c, x.arg);
        // nothing of it runs: kernels, exchanges and rows from the drive are not here
        @constCast(c).* = .{ .triton = false, .glue = true, .name = "glue.tbo_join", .args = &.{}, .member = c.member };
    }

    fn room(b: *Bench, c: *const calls.Call, x: calls.Arg) !void {
        switch (x) {
            .t, .opaque_table => |t| {
                if (t.role != .buf or buffers.extent(t) == 0) return;
                const r = t.role.buf;
                const own = std.mem.indexOf(u8, r, pf.K4.tag) != null;
                const size = (if (own) b.st.k4ws.plan.? else b.planned).sizes.get(r) orelse 0;
                errdefer std.debug.print("{s} reads or writes {s} up to byte {d}, planned {d}\n", .{ c.name, r, buffers.extent(t), size });
                try testing.expect(buffers.extent(t) <= size);
                if (own) try testing.expect(b.runner.addressOf(r) != null);
            },
            .list => |l| for (l) |y| try b.room(c, y),
            else => {},
        }
    }
};

test "TF_DSV41_PF_GROUP in the forward: each member's rows, place and Engram tail, the planned sizes, the commit's carries" {
    for ([_]bool{ false, true }) |fp8| for ([_]u32{ 4, 6, group.max_members }) |members| for ([_]bool{ false, true }) |pictures| {
        errdefer std.debug.print("8-bit {}, {d} members, pictures {}\n", .{ fp8, members, pictures });
        const b = try testing.allocator.create(Bench);
        defer testing.allocator.destroy(b);
        try b.initWith(fp8, members, pictures);
        defer b.deinit();
        for (1..3) |k| { // the second group goes on from what the first one's commit left
            copied = 0;
            try b.read();
            const end = begins + k * b.total;
            try testing.expectEqual(@as(u64, end), b.f.slot.pos);
            try testing.expect(b.f.slot.pending == null and b.st.flight == null);
            try testing.expectEqualSlices(u32, b.prompt[end - keep .. end], b.f.slot.tail[0..b.f.slot.tail_len]);
            // the last member's last projected row, into the slot: once for every ratio-2 source
            var sources: usize = 0;
            const row: usize = 4 * 2 * @as(usize, b.cfg.head_dim);
            for (0..b.cfg.layers) |L| if (b.cfg.isKvSource(@intCast(L)) and b.cfg.compressRatio(@intCast(L)) == 2) {
                var nb: [64]u8 = undefined;
                const proj = b.runner.addressOf(try std.fmt.bufPrint(&nb, "w.k4~gp~L{d}.proj", .{L})) orelse return error.Unbound;
                try testing.expect(sources < copied);
                try testing.expectEqual(Copy{ .dst = Bench.carryAt(L), .src = proj + (short - 1) * row, .n = row }, copies[sources]);
                sources += 1;
            };
            try testing.expect(sources > 0);
            try testing.expectEqual(sources, copied);
        }
        try testing.expectEqual(@as(u64, 1), b.st.k4ws.allocs);
    };
}

test "TF_DSV41_PF_GROUP: a prompt that leaves before its end gives the workspace back; another slot's leaving does not" {
    const b = try testing.allocator.create(Bench);
    defer testing.allocator.destroy(b);
    try b.init(false);
    defer b.deinit();
    try b.read();
    const held = b.st.k4ws.buf orelse return error.NoWorkspace;
    // another slot is emptied while this prompt waits for its next piece (slots.zig keeps the active one in f.slot)
    const mine = b.f.slot;
    b.f.slot = .{ .pos = 700 };
    try b.f.release();
    try testing.expect(mock.live[held.ptr / 256]);
    b.f.slot = mine;
    // TF_DSV41_LAYER_TURNS: not while the piece stands in a cut, its other layers still read it
    b.st.turns.in_turn = true;
    try testing.expectError(error.PromptInsideTurn, hooks.set.prefill.?.leave(&b.f));
    try testing.expect(mock.live[held.ptr / 256]);
    b.st.turns.in_turn = false;
    // the client left: its slot is emptied, on both ranks through this same call
    try b.f.release();
    try testing.expect(b.st.k4ws.buf == null);
    try testing.expect(!mock.live[held.ptr / 256]);
    try testing.expect(b.runner.addressOf("s.k4~gp~ex.z") == null);
    try testing.expectEqual(@as(u64, 0), b.f.slot.pos);
    // the next prompt takes it anew
    b.at(begins);
    try b.read();
    try testing.expectEqual(@as(u64, 2), b.st.k4ws.allocs);
    try b.f.release();
    try testing.expectEqual(mock.allocated, mock.freed);
    try testing.expectEqual(@as(usize, 0), mock.double_free + mock.early_free);
}

test "TF_DSV41_PF_GROUP: the workspace is zeroed on the engine's own stream, new and kept alike" {
    const b = try testing.allocator.create(Bench);
    defer testing.allocator.destroy(b);
    try b.init(true);
    defer b.deinit();
    const engine: @TypeOf(b.runner.stream.handle) = @ptrFromInt(0x5000);
    b.runner.stream.handle = engine;
    const k4 = @import("forward_prefill_k4.zig");
    for (0..2) |_| {
        mock.default_fills = 0;
        mock.filled_on = null;
        try k4.k4Acquire(&b.f);
        // the default stream is not waited for by a non-blocking one: the zeros could fall on what a launch has written
        try testing.expectEqual(@as(usize, 0), mock.default_fills);
        try testing.expectEqual(engine, mock.filled_on);
        try testing.expect(!mock.pending);
        b.st.k4ws.ready = false;
        b.st.k4ws.kept = true;
    }
    try testing.expectEqual(@as(u64, 1), b.st.k4ws.reuses);
}

test "TF_DSV41_PF_GROUP with TF_DSV41_PF_WS_KEEP: a chat whose prompt had the kept workspace before does not take it from the prompt that reads in it now" {
    const b = try testing.allocator.create(Bench);
    defer testing.allocator.destroy(b);
    try b.init(true);
    defer b.deinit();
    try b.read();
    const held = b.st.k4ws.buf orelse return error.NoWorkspace;
    // the first prompt's end, as k4Release leaves it when every rank has the room to keep it
    b.st.k4ws.ready = false;
    b.st.k4ws.kept = true;
    const first = b.f.slot;
    // a second prompt reads in the same buffer; between two of its pieces the first chat is emptied
    b.f.slot = .{};
    b.at(begins);
    try b.read();
    try testing.expectEqual(@as(u64, 1), b.st.k4ws.allocs);
    try testing.expectEqual(@as(u64, 1), b.st.k4ws.reuses);
    const second = b.f.slot;
    b.f.slot = first;
    try b.f.release();
    try testing.expect(b.st.k4ws.ready and !b.st.k4ws.kept);
    try testing.expect(mock.live[held.ptr / 256]);
    // the second one's own leaving gives it back
    b.f.slot = second;
    try b.f.release();
    try testing.expect(b.st.k4ws.buf == null);
    try testing.expectEqual(mock.allocated, mock.freed);
}

test "TF_DSV41_PF_GROUP: a group that fails half-way leaves the slot where it stood, and its release frees the workspace" {
    const b = try testing.allocator.create(Bench);
    defer testing.allocator.destroy(b);
    try b.init(true);
    defer b.deinit();
    b.fail_at = 1000;
    try testing.expectError(error.StepFailed, b.read());
    try testing.expectEqual(@as(u64, begins), b.f.slot.pos);
    try testing.expect(b.f.slot.pending == null and b.st.flight == null);
    try testing.expect(b.st.k4ws.buf != null);
    try b.f.release();
    try testing.expect(b.st.k4ws.buf == null);
    try testing.expectEqual(mock.allocated, mock.freed);
}

test "TF_DSV41_PF_GROUP: a client that leaves an otherwise idle server: the planner's rest gives the workspace back; without one the slot waits as before" {
    const b = try testing.allocator.create(Bench);
    defer testing.allocator.destroy(b);
    try b.init(false);
    defer b.deinit();
    var gt: @import("target.zig").GpuTarget = .{ .f = &b.f, .defer_release = true };
    var h = @import("sched_host.zig").SchedHost.init(testing.allocator, testing.io, &gt, .{});
    defer h.deinit();
    const rounds = h.rounds();
    const rest = rounds.vtable.rest orelse return error.NoRest;
    try b.read();
    const held = b.st.k4ws.buf orelse return error.NoWorkspace;
    // the client left: the lane host's release only marks the slot, the next round's admissions would empty it
    try gt.target().releaseChecked(0);
    try testing.expect(mock.live[held.ptr / 256]);
    // no round comes
    rest(rounds.ctx);
    try testing.expect(b.st.k4ws.buf == null);
    try testing.expect(!mock.live[held.ptr / 256]);
    try testing.expect(gt.target().available(0));
    try testing.expectEqual(@as(u64, 0), b.f.slot.pos);
    // a slot that holds no workspace is emptied where it always was: after the next round's admissions are decided
    b.at(700);
    try gt.target().releaseChecked(0);
    rest(rounds.ctx);
    try testing.expect(!gt.target().available(0));
    try testing.expectEqual(@as(u64, 700), b.f.slot.pos);
    try rounds.vtable.admitted(rounds.ctx);
    try testing.expect(gt.target().available(0));
    try testing.expectEqual(mock.allocated, mock.freed);
    try testing.expectEqual(@as(usize, 0), mock.double_free + mock.early_free);
}

/// Three chats' slots on one forward, as slots.zig keeps them.
const Chats = struct {
    f: *fwd.Forward,
    cur: u32 = 0,
    held: [3]@FieldType(fwd.Forward, "slot") = .{ .{}, .{}, .{} },

    fn view(ctx: *anyopaque, slot: u32) anyerror!void {
        const x: *Chats = @ptrCast(@alignCast(ctx));
        x.held[x.cur] = x.f.slot;
        x.f.slot = x.held[slot];
        x.cur = slot;
    }
};

test "TF_DSV41_SHORT_JOIN in the forward: a joined read or replay stopped before its first launch leaves every chat as it was" {
    const b = try testing.allocator.create(Bench);
    defer testing.allocator.destroy(b);
    try b.init(true);
    defer b.deinit();
    b.f.opts.short_join = 8;
    b.f.slot = .{}; // two new chats, not the bench's prompt half-way in
    var two: Chats = .{ .f = &b.f };
    b.f.pf_switch = .{ .ctx = &two, .run = Chats.view };
    const segs = [_]pf.MultiSeg{ .{ .slot = 0, .start = 0, .ids = b.prompt[0..150] }, .{ .slot = 1, .start = 0, .ids = b.prompt[200..340] } };
    b.fail_at = 0; // stopped at the program's first call, nothing launched: where a refusal for a missing kernel lands
    try verify(b, &segs, .encoder);
    for (0..2) |_| try testing.expectError(error.StepFailed, pf.promptMulti(&b.f, &segs)); // the second time too: not BadWindow
    var ends: [2]pf.MultiSeg = undefined;
    for (segs, &ends, 0..) |sg, *e, s| {
        try Chats.view(&two, @intCast(s));
        try testing.expect(b.f.slot.pending == null and b.f.slot.pos == 0);
        // the prompt is in, its last rows wait for their replay
        b.f.slot.pos = sg.ids.len;
        b.f.slot.ced.extend(0, sg.ids);
        const tl = @import("ced.zig").tailOf(sg.ids.len);
        e.* = .{ .slot = sg.slot, .start = tl.r0, .ids = sg.ids[tl.r0..] };
    }
    var out: [2]pf.Replayed = undefined;
    try verify(b, &ends, .decoder);
    for (0..2) |_| try testing.expectError(error.StepFailed, pf.finishMulti(&b.f, &.{ 0, 1 }, &out));
    for (segs, 0..) |sg, s| {
        try Chats.view(&two, @intCast(s));
        try testing.expect(b.f.slot.pending == null and b.f.slot.pos == sg.ids.len);
    }
    try testing.expect(b.f.multi == null);
}

/// The joined program over `segs` on the AOT guard's list of programs whose kernels are there (no Triton kernel exists here).
fn verify(b: *Bench, segs: []const pf.MultiSeg, comptime part: @EnumLiteral()) !void {
    const bp = @import("block_prefill.zig");
    var ea = std.heap.ArenaAllocator.init(testing.allocator);
    defer ea.deinit();
    const a = ea.allocator();
    const spans = try a.alloc(bp.Span, segs.len);
    for (segs, spans) |sg, *sp| sp.* = .{ .slot = sg.slot, .start = @intCast(sg.start), .n = @intCast(sg.ids.len) };
    const all = try b.f.backbone(a);
    const layers = if (part == .encoder) try pf.encoderLayers(&b.f, all) else try pf.decoderLayers(&b.f, all);
    const cs = try bp.emitMulti(a, &b.cfg, &b.widths, b.f.opts, layers, spans, part);
    if (b.runner.params == null) b.runner.params = .empty;
    try b.runner.verified.put(b.runner.gpa, run.programKey(if (part == .encoder) try @import("turns.zig").own(&b.st.turns, a, cs) else cs, &b.runner.params.?), {});
}

/// The install form with everything of round three: the reading switches, eight pieces a group, short prompts together.
fn everything(rank: u32) block.Options {
    var o = emitter.routed(emitter.engramHalves(rank, true, true));
    o.pfd = &emitter.fused_dense;
    o.pfd_join = true;
    o.pf_moe_bf16_y = true;
    o.gm_gu2 = true;
    o.gm_fp8_wide = 4096;
    o.attn_pf_cuda = true;
    o.attn_rms2_cuda = true;
    o.attn_pf_x8 = true;
    o.short_join = 8;
    return o;
}

/// The decoder pass of the prompt in f.slot, alone, as `finish` runs it.
fn finishAlone(b: *Bench) !void {
    const tl = @import("ced.zig").tailOf(b.f.slot.pos);
    var ea = std.heap.ArenaAllocator.init(testing.allocator);
    defer ea.deinit();
    const a = ea.allocator();
    const cs = try @import("block_prefill.zig").emitReplay(a, &b.cfg, &b.widths, b.f.opts, try pf.decoderLayers(&b.f, try b.f.backbone(a)), tl.m, @intCast(tl.r0), .decoder);
    try b.runner.verified.put(b.runner.gpa, run.programKey(cs, &b.runner.params.?), {});
    return pf.finish(&b.f);
}

test "TF_DSV41_PF_GROUP=8 with TF_DSV41_SHORT_JOIN and TF_DSV41_PF_WS_KEEP: two short chats read and replayed together between a long prompt's groups; the workspace goes from one to the other, on both ranks alike" {
    const env = @import("sys").env;
    _ = env.setenv("TF_DSV41_PF_WS_KEEP", "1", 1);
    defer _ = env.unsetenv("TF_DSV41_PF_WS_KEEP");
    // what each rank did at every step: allocations, reuses, given back, asked the other
    var story: [2][8][4]u64 = undefined;
    for (&story, 0..) |*told, rank| {
        const b = try testing.allocator.create(Bench);
        defer testing.allocator.destroy(b);
        try b.initAs(true, group.max_members, true, everything(@intCast(rank)), emitter.plusTen);
        defer b.deinit();
        errdefer std.debug.print("rank {d}: {any}\n", .{ rank, b.st.k4ws });
        // the forward's own roles have an address each, as the plan's arena gives them
        for (b.planned.sizes.keys(), 0..) |r, i| if (b.runner.addressOf(r) == null) try b.runner.external(r, (1 << 41) + (@as(u64, i) << 32));
        const ws = &b.st.k4ws;
        var step: usize = 0;
        const note = struct {
            fn f(x: *Bench, to: *[8][4]u64, at: *usize) void {
                to[at.*] = .{ x.st.k4ws.allocs, x.st.k4ws.reuses, x.st.k4ws.releases, x.asked };
                at.* += 1;
            }
        }.f;
        var chats: Chats = .{ .f = &b.f };
        b.f.pf_switch = .{ .ctx = &chats, .run = Chats.view };
        const segs = [_]pf.MultiSeg{ .{ .slot = 1, .start = 0, .ids = b.prompt[0..150] }, .{ .slot = 2, .start = 0, .ids = b.prompt[200..340] } };

        // chat 0's prompt: its first eight pieces take the workspace
        try b.read();
        const held = ws.buf orelse return error.NoWorkspace;
        try testing.expectEqual(ws.taken(), b.f.slot.workspace);
        note(b, told, &step);

        // chats 1 and 2, read together: no part of the workspace is theirs, and chat 0 stands where it stood
        try verify(b, &segs, .encoder);
        try pf.promptMulti(&b.f, &segs);
        try testing.expect(ws.ready and !ws.kept);
        for (segs) |sg| {
            try Chats.view(&chats, sg.slot);
            try testing.expectEqual(@as(u64, sg.ids.len), b.f.slot.pos);
            try testing.expect(b.f.slot.pending == null and b.f.slot.workspace == 0);
        }
        note(b, told, &step);

        // their tails together: a prompt's end, so the workspace is put by, once for both and by both ranks' word
        var ends: [2]pf.MultiSeg = undefined;
        for (segs, &ends) |sg, *e| {
            const tl = @import("ced.zig").tailOf(sg.ids.len);
            e.* = .{ .slot = sg.slot, .start = tl.r0, .ids = sg.ids[tl.r0..] };
        }
        var out: [2]pf.Replayed = undefined;
        try verify(b, &ends, .decoder);
        try pf.finishMulti(&b.f, &.{ 1, 2 }, &out);
        try testing.expect(ws.kept and !ws.ready and mock.live[held.ptr / 256]);
        try testing.expectEqual(@as(usize, 1), b.asked);
        note(b, told, &step);

        // chat 1 leaves: nothing of the workspace is its own
        try Chats.view(&chats, 1);
        try b.f.release();
        try testing.expect(ws.kept and mock.live[held.ptr / 256]);

        // chat 0 goes on where it stood, in the same buffer under a new number; chat 2 leaving then does not take it
        try Chats.view(&chats, 0);
        try testing.expectEqual(@as(u64, begins + b.total), b.f.slot.pos);
        try b.read();
        try testing.expectEqual(held.ptr, ws.buf.?.ptr);
        try testing.expect(ws.ready and !ws.kept);
        try testing.expectEqual(ws.taken(), b.f.slot.workspace);
        note(b, told, &step);
        try Chats.view(&chats, 2);
        try b.f.release();
        try testing.expect(ws.ready and mock.live[held.ptr / 256]);

        // two more short chats end while the other rank has no room to keep it: both give it back
        for (segs) |sg| {
            try Chats.view(&chats, sg.slot);
            try testing.expectEqual(@as(u64, 0), b.f.slot.pos);
        }
        try pf.promptMulti(&b.f, &segs);
        b.other = 0;
        try pf.finishMulti(&b.f, &.{ 1, 2 }, &out);
        try testing.expect(ws.buf == null and !mock.live[held.ptr / 256]);
        note(b, told, &step);

        // chat 0's next group takes a new one; its own end keeps it
        b.other = 1;
        try Chats.view(&chats, 0);
        b.at(begins); // the bench's prompt holds two groups; the third stands where the first did
        try b.read();
        try testing.expectEqual(@as(u64, 2), ws.allocs);
        try testing.expectEqual(ws.taken(), b.f.slot.workspace);
        note(b, told, &step);
        try finishAlone(b);
        try testing.expect(ws.kept);
        note(b, told, &step);
        // leaving after its end takes nothing from the next one
        try b.f.release();
        try testing.expect(ws.kept and mock.live[ws.buf.?.ptr / 256]);
        note(b, told, &step);
        try testing.expectEqual(told.len, step);
        try testing.expectEqual(@as(usize, 0), mock.double_free);
    }
    try testing.expectEqualDeep(story[0], story[1]);
}
