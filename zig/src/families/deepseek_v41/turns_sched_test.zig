//! TF_DSV41_LAYER_TURNS through the real lane host, lane core, round planner, plan link and cutting code, two ranks.
//!
//! What stands in for the Sparks: a rank is a thread with a machine that runs the real programs' calls on values
//! (pfgroup_test.zig) or, for long replays, only counts them; a writing round is one message and spoils every role a
//! writing program may use; time is a clock that the measured costs move (many/sim.py, round one's cells).
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api");
const cuda = @import("cuda");
const tp = @import("tp");
const fwd = @import("forward.zig");
const run = @import("run.zig");
const block = @import("block.zig");
const calls = @import("block_calls.zig");
const pf = @import("forward_prefill.zig");
const pg = @import("block_prefill_group.zig");
const fg = @import("forward_prefill_group.zig");
const turns = @import("turns.zig");
const block_prefill = @import("block_prefill.zig");
const vals = @import("pfgroup_test.zig");
const Config = @import("config.zig").Config;
const be = lanes.backend;
const t = std.testing;
const gpa = t.allocator;
const ms = std.time.ns_per_ms;

// -- the clock ------------------------------------------------------------------------------------------------------

/// Nanoseconds since the test began: rank 0's thread alone reads and moves it.
var clock_ns: i96 = 0;
var clocked: std.Io.VTable = undefined;

fn clockNow(_: ?*anyopaque, _: std.Io.Clock) std.Io.Timestamp {
    return .{ .nanoseconds = clock_ns };
}

fn clockIo() std.Io {
    clocked = t.io.vtable.*;
    clocked.now = clockNow;
    return .{ .userdata = t.io.userdata, .vtable = &clocked };
}

fn nowS() f64 {
    return @as(f64, @floatFromInt(clock_ns)) / 1e9;
}

fn pass(seconds: f64) void {
    clock_ns += @intFromFloat(@ceil(seconds * 1e9)); // up: a wait until a time ends at or after it
}

/// A writing round's seconds at 1 to 4 replies; a read piece's, `gr` of today's cost a row in a group (sim.py).
fn roundS(n: usize) f64 {
    return ([_]f64{ 0.03245, 0.04159, 0.0500, 0.05763 })[@min(n, 4) - 1];
}
fn pieceS(rows: f64) f64 {
    return if (rows > 2048) rows / 2048 * 0.023 + 0.338e-3 * rows * 0.85 else 0.023 + 0.338e-3 * rows;
}
const finish_s = 0.25 + 0.03245;

// -- one rank -------------------------------------------------------------------------------------------------------

/// Messages of the test's own backend beside the forward's: rank 0 sends each before it does the same itself.
const op_piece: i64 = 7;
const op_save: i64 = 45;
const op_restore: i64 = 9;
const op_round: i64 = 17;
const op_select: i64 = 16;
const op_stop: i64 = 4;

const layers = 21;
/// A program with the layers of a real one and nothing else, for the replays.
const bare: [layers]calls.Call = blk: {
    var x: [layers]calls.Call = undefined;
    for (&x, 0..) |*c, i| c.* = .{ .triton = false, .glue = true, .name = "glue.trace", .args = &.{}, .begin = if (i == 0) .window else .layer };
    break :blk x;
};

const Device = struct {
    link: *tp.planlink.PlanLink,
    s: *turns.State,
    /// what this rank did, in order: a running hash and its length
    did: std.hash.Wyhash = .init(41),
    count: u64 = 0,
    /// messages answered inside a cut
    inside: u64 = 0,
    /// the reading chat's machine (null: calls are only counted), its members' places
    m: ?*vals.Machine = null,
    parts: []const vals.Where = &.{},
    /// the reading chat's segments so far
    read: std.ArrayList(vals.Where) = .empty,
    /// rows of the piece that runs, seconds a layer of it takes (rank 0 moves the clock)
    layer_s: f64 = 0,
    buf: std.ArrayList(i64) = .empty,
    /// the slot whose state is current, as the forward's f.slot
    slot: i64 = -1,

    fn note(d: *Device, msg: []const i64) void {
        d.did.update(std.mem.sliceAsBytes(msg));
        d.count += 1;
    }

    pub fn leads(d: *const Device) bool {
        return d.link.rank == 0;
    }
    pub fn send(d: *Device, ints: []const i64) anyerror!void {
        d.note(ints);
        return d.link.send(ints);
    }
    pub fn next(d: *Device) anyerror![]const i64 {
        const msg = try d.link.recvGrow(gpa, &d.buf);
        d.note(msg);
        return msg;
    }
    pub fn now(_: *const Device) u64 {
        return @intCast(clock_ns);
    }
    pub fn drain(_: *Device) !void {}
    pub fn ready(_: *Device, _: []const calls.Call) !void {}
    pub fn say(_: *const Device, _: turns.Stats) void {}

    pub fn issue(d: *Device, cs: []const calls.Call) anyerror!void {
        if (d.slot < 0) return error.TurnLostSlot;
        d.note(&.{ -1, d.slot, @intCast(cs.len) });
        if (d.leads()) pass(d.layer_s * @as(f64, @floatFromInt(turns.layersOf(cs) - @intFromBool(cs[0].begin == .layer))));
        if (d.m) |m| if (d.slot == scene.slot) for (cs) |*c| try m.run(c, d.parts[c.member], d.parts);
    }

    /// The writers' side of a cut: another slot becomes current.
    pub fn leave(d: *Device) !i64 {
        const held = d.slot;
        return held;
    }
    pub fn lend(_: *Device) void {}
    pub fn back(d: *Device, held: i64) anyerror!void {
        if (d.slot != held) return error.TurnLostSlot;
    }

    /// What rank 0 did before this rank: inside a cut only a round, or the reading slot again.
    pub fn op(d: *Device, msg: []const i64) anyerror!void {
        d.inside += 1;
        if (msg[0] != op_round and msg[0] != op_select) return error.NotInsideAPiece;
        return d.apply(msg);
    }

    fn apply(d: *Device, msg: []const i64) anyerror!void {
        switch (msg[0]) {
            op_round => {
                d.slot = -1; // row mode: no slot is current
                if (d.m) |m| try m.round();
            },
            op_select => d.slot = msg[1],
            op_save, op_restore => {},
            op_piece => {
                d.slot = msg[1];
                try d.piece(msg[2], msg[3]);
            },
            else => return error.BadPlan,
        }
    }

    /// A program in slices, or whole with the switch off (turns.window).
    fn sliced(d: *Device, cs: []const calls.Call, rows: i64) anyerror!void {
        return if (d.s.on()) turns.slices(d, d.s, cs, @intCast(rows)) else d.issue(cs);
    }

    /// Prompt rows [start, start + rows) as the forward cuts them: groups of 2,048-row segments, then single ones.
    fn piece(d: *Device, start: i64, rows: i64) anyerror!void {
        var at = start;
        while (at < start + rows) {
            const left: usize = @intCast(start + rows - at);
            const g = fg.split(2048, @intCast(scene.group / 2048), left);
            const n: i64 = if (g) |x| @intCast(x.total()) else @intCast(@min(left, 2048));
            d.layer_s = pieceS(@floatFromInt(n)) / layers;
            if (d.m) |m| {
                const a = m.a; // the machine keeps the programs' role names
                const members: []const i64 = if (g) |*x| x.of() else &.{n};
                d.parts = try vals.placed(a, members, at, 0);
                m.log.clearRetainingCapacity();
                if (d.slot == scene.slot) try d.read.appendSlice(a, d.parts);
                if (d.slot != scene.slot) {
                    try m.round(); // another chat's rows: what they leave under the forward's names is not this one's
                    try d.sliced(&bare, n);
                } else if (g != null) {
                    try d.sliced(try pg.emitGroup(a, &scene.cfg, &scene.w, scene.o[d.link.rank], false, &vals.enc, members, at), n);
                    try vals.commit(m, "w." ++ pg.shared_tag, d.parts[d.parts.len - 1]);
                } else {
                    const cs = try block_prefill.emitReplay(a, &scene.cfg, &scene.w, scene.o[d.link.rank], &vals.enc, n, at, .encoder);
                    try d.sliced(try turns.own(d.s, a, cs), n);
                    try vals.commit(m, "w.", d.parts[0]);
                }
            } else try d.sliced(&bare, n);
            at += n;
        }
    }
};

const scene = struct {
    /// the slot whose rows the machines run
    var slot: i64 = 1;
    /// the rows of a whole group
    var group: u64 = 8192;
    var cfg: Config = .{};
    var w: block.Widths = undefined;
    /// the programs' options on each rank
    var o: [2]block.Options = @splat(vals.served);
};

fn followerLoop(d: *Device, err: *?anyerror) void {
    while (true) {
        const msg = d.next() catch |e| {
            err.* = e;
            return;
        };
        if (msg[0] == op_stop) return;
        var copy: [8]i64 = undefined;
        @memcpy(copy[0..msg.len], msg);
        d.apply(copy[0..msg.len]) catch |e| {
            err.* = e;
            return;
        };
    }
}

// -- rank 0's backend: the lane core's fake target, its pieces and rounds on the device ----------------------------------

const Card = struct {
    fake: lanes.fake.Fake,
    inner: be.Backend = undefined,
    vt: be.Backend.VTable = undefined,
    d: Device,
    slots: [4]?*lanes.Stream = @splat(null),
    reading: i64 = -1,
    /// true while a piece runs: a round then is inside a cut
    in_piece: bool = false,
    inside_rounds: u64 = 0,
    pieces: u64 = 0,
    /// rounds of 1 to 4 replies in the first 700 s
    windows: [4]u64 = @splat(0),
    /// called in the `at`-th round inside a cut
    hook: ?struct { at: u64, ctx: *anyopaque, run: *const fn (ctx: *anyopaque) void } = null,
    saves: u64 = 0,
    /// whose requests come when the clock has reached their time, inside a piece too
    clients: ?*Rig = null,
    /// spoiled: the reading slot is not made current after a cut
    forget: bool = false,

    fn backend(c: *Card) be.Backend {
        c.inner = c.fake.pieceBackend();
        c.vt = c.inner.vtable.*;
        c.vt.begin = begin;
        c.vt.piece = piece;
        c.vt.resume_piece = resumePiece;
        c.vt.finish = finish;
        c.vt.verify = verify;
        c.vt.release = release;
        return .{ .ptr = &c.fake, .vtable = &c.vt, .chunk_invariant = true };
    }

    fn self(ptr: *anyopaque) *Card {
        const f: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
        return @alignCast(@fieldParentPtr("fake", f));
    }

    fn slotOf(c: *Card, s: *lanes.Stream) i64 {
        for (c.slots, 0..) |x, i| if (x == s) return @intCast(i);
        return -1;
    }

    fn begin(ptr: *anyopaque, s: *lanes.Stream) anyerror!be.Backend.Begun {
        const c = self(ptr);
        if (c.in_piece) return error.NotInsideAPiece;
        const free = for (&c.slots) |*x| {
            if (x.* == null) break x;
        } else return error.NoSlot;
        free.* = s;
        try c.d.send(&.{ op_restore, c.slotOf(s) });
        return c.inner.vtable.begin.?(ptr, s);
    }

    fn piece(ptr: *anyopaque, s: *lanes.Stream, start: u64, end: u64, save: bool) anyerror!void {
        const c = self(ptr);
        const slot = c.slotOf(s);
        c.reading = slot;
        c.pieces += 1;
        const msg = [_]i64{ op_piece, slot, @intCast(start), @intCast(end - start) };
        try c.d.send(&msg);
        c.in_piece = true;
        defer c.in_piece = false;
        try c.d.apply(&msg);
        try c.inner.vtable.piece.?(ptr, s, start, end, save);
        if (save) {
            c.saves += 1;
            try c.d.send(&.{ op_save, slot });
        }
    }

    fn resumePiece(ptr: *anyopaque) anyerror!void {
        const c = self(ptr);
        if (c.forget) return;
        const msg = [_]i64{ op_select, c.reading };
        try c.d.send(&msg);
        return c.d.apply(&msg);
    }

    fn finish(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
        const c = self(ptr);
        if (c.in_piece) return error.NotInsideAPiece;
        pass(finish_s);
        return c.inner.vtable.finish.?(ptr, s);
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const c = self(ptr);
        var msg: [2 + 4]i64 = undefined;
        msg[0] = op_round;
        msg[1] = @intCast(windows.len);
        for (windows, msg[2..][0..windows.len]) |w, *x| x.* = c.slotOf(w.stream);
        try c.d.send(msg[0 .. 2 + windows.len]);
        try c.d.apply(msg[0 .. 2 + windows.len]);
        pass(roundS(windows.len));
        if (nowS() < 700) c.windows[windows.len - 1] += 1;
        if (c.in_piece) {
            c.inside_rounds += 1;
            if (c.clients) |x| try x.arrivals();
            if (c.hook) |h| if (h.at == c.inside_rounds) h.run(h.ctx);
        }
        return c.inner.vtable.verify(ptr, windows, out);
    }

    fn release(ptr: *anyopaque, s: *lanes.Stream) void {
        const c = self(ptr);
        for (&c.slots) |*x| if (x.* == s) {
            x.* = null;
        };
        c.inner.vtable.release(ptr, s);
    }
};

// -- the rig --------------------------------------------------------------------------------------------------------

const Chat = struct {
    at_s: f64 = 0,
    prompt: usize,
    out: u32,
    request: api.Request = undefined,
    submitted: bool = false,
    tokens: usize = 0,
    first_s: f64 = 0,
    last_s: f64 = 0,
    gap_s: f64 = 0,
    end_s: f64 = 0,
    done: ?api.Reason = null,

    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const c: *Chat = @ptrCast(@alignCast(ctx));
        const now = nowS();
        switch (e.*) {
            .tokens => |x| {
                if (c.tokens == 0) c.first_s = now else c.gap_s = @max(c.gap_s, now - c.last_s);
                c.tokens += x.len;
                c.last_s = now;
            },
            .finished => |f| {
                c.done = f.reason;
                c.end_s = now;
            },
            else => {},
        }
    }
};

const Rig = struct {
    cfg: lanes.Config,
    ticks: lanes.fake.FixedClock = .{},
    core: lanes.Engine,
    host: api.LaneHost,
    card: Card,
    driver: cuda.Driver,
    runner: run.Runner,
    fcfg: Config = .{},
    widths: block.Widths = .{},
    f: fwd.Forward,
    state: pf.State = .{},
    target: @import("target.zig").GpuTarget,
    sched: @import("sched_host.zig").SchedHost,
    links: [2]tp.planlink.PlanLink,
    other: Device,
    other_turns: turns.State,
    other_err: ?anyerror = null,
    thread: std.Thread,
    words: []u32,
    due: []Chat = &.{},

    const Options = struct { turned: bool = true, group: u64 = 8192, lanes: u32 = 4, machines: ?*[2]vals.Machine = null, forget: bool = false, short: u64 = 512 };

    fn init(r: *Rig, o: Options) !void {
        clock_ns = 0;
        r.other_err = null;
        r.due = &.{};
        r.ticks = .{};
        r.fcfg = .{};
        r.widths = .{};
        r.state = .{};
        r.words = try gpa.alloc(u32, 200_001);
        for (r.words, 0..) |*x, i| x.* = @intCast(i % 90);
        // a guess costs next to nothing, so every round of every reply holds one (the rounds' seconds are the clock's, roundS)
        var costs: [16]lanes.config.Cost = undefined;
        for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 32 + 0.01 * @as(f64, @floatFromInt(w)) };
        r.cfg = try lanes.Config.init(gpa, .{ .exact_width = 16, .copy_drafts = false, .gpu_tokens = true, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 1, .window_costs = &costs, .shared_costs = &costs, .mtp_step_ms = 0.01, .hidden_rows = true, .batch_rows = 32, .max_streams = 4, .draft_streams = true, .join_tail = false }, 16, 15);
        r.links = try linked();
        r.driver = @import("load_mock.zig").init();
        r.runner = .{ .gpa = gpa, .d = &r.driver, .stream = .{ .d = &r.driver, .handle = null }, .kernels = undefined, .triton = undefined, .weights = undefined };
        r.f = fwd.Forward.init(gpa, &r.fcfg, &r.widths, .{}, &r.runner, undefined);
        r.f.prefill_state = &r.state;
        r.target = .{ .f = &r.f, .defer_release = true };
        r.state.turns.slice_ns = if (o.turned) 250 * ms else 0;
        r.other_turns = .{ .slice_ns = r.state.turns.slice_ns };
        // replies whose tokens hang on their place alone, one guess a round and always right: two tokens a round (the served build: 2.1)
        r.card = .{ .fake = .{ .gpa = gpa, .cycle_after = 0, .head_accepts = 9 }, .d = .{ .link = &r.links[0], .s = &r.state.turns } };
        r.card.forget = o.forget;
        r.other = .{ .link = &r.links[1], .s = &r.other_turns };
        if (o.machines) |m| {
            r.card.d.m = &m[0];
            r.other.m = &m[1];
        }
        r.core = lanes.Engine.init(gpa, &r.cfg, r.card.backend(), r.ticks.clock());
        r.host = api.LaneHost.init(gpa, clockIo(), &r.core, .{ .lanes = o.lanes });
        r.sched = .init(gpa, clockIo(), &r.target, .{ .sessions = true, .share = 0.5, .rows = 2048, .alone_rows = o.group, .decode_rows = 1024, .short = o.short, .turns = o.turned, .debt_bound = true });
        r.host.rounds = r.sched.rounds();
        r.thread = try std.Thread.spawn(.{}, followerLoop, .{ &r.other, &r.other_err });
    }

    fn linked() ![2]tp.planlink.PlanLink {
        const listener = try tp.bootstrap.testListener();
        defer tp.sock.close(listener.fd);
        const deadline = tp.sock.nowNs() + 5 * std.time.ns_per_s;
        const there = try tp.sock.connect("localhost", listener.port, deadline);
        var a: [tp.planlink.max_ranks]tp.sock.Fd = @splat(-1);
        var b = a;
        a[1] = try tp.sock.accept(listener.fd, deadline);
        b[0] = there;
        return .{ .init(0, 2, a), .init(1, 2, b) };
    }

    /// Both ranks stopped; what each did is the same, in the same order.
    fn deinit(r: *Rig) !void {
        api.Rounds.Test.close(&r.host);
        r.card.d.send(&.{op_stop}) catch {};
        r.thread.join();
        r.host.stop();
        r.core.deinit();
        r.sched.deinit();
        r.card.fake.deinit();
        r.cfg.deinit(gpa);
        r.f.arena.deinit();
        r.card.d.buf.deinit(gpa);
        r.other.buf.deinit(gpa);
        for (&r.links) |*l| l.close();
        gpa.free(r.words);
        try t.expectEqual(@as(?anyerror, null), r.other_err);
        try t.expectEqual(r.card.d.count, r.other.count);
        try t.expectEqual(r.card.d.did.final(), r.other.did.final());
        try t.expectEqual(r.state.turns.stats.cuts, r.other_turns.stats.cuts);
    }

    fn submit(r: *Rig, id: api.Id, c: *Chat) !void {
        c.request = .{ .prompt = r.words[0..c.prompt], .max_tokens = c.out };
        c.submitted = true;
        try r.host.engine().submit(id, &c.request, .{ .ctx = c, .event = Chat.event });
    }

    /// Rounds until every chat has ended; each is submitted when the clock reaches its time.
    fn serve(r: *Rig, chats: []Chat) !void {
        r.due = chats;
        r.card.clients = r;
        while (true) {
            try r.arrivals();
            var left = false;
            var next: f64 = std.math.inf(f64);
            for (chats) |*c| {
                if (!c.submitted) next = @min(next, c.at_s);
                left = left or c.done == null;
            }
            if (!left) return;
            if (r.other_err) |e| return e;
            if (!try r.step()) {
                if (next == std.math.inf(f64)) return error.Stuck;
                pass(next - nowS());
            }
        }
    }

    fn arrivals(r: *Rig) anyerror!void {
        for (r.due, 1..) |*c, id| if (!c.submitted and c.at_s <= nowS()) try r.submit(id, c);
    }

    fn step(r: *Rig) !bool {
        api.Rounds.Test.cancels(&r.host);
        return api.Rounds.Test.step(&r.host);
    }
};

test "layer turns: a short prompt that arrives beside a long one cuts the writers' turns short and gets a round of today's size" {
    // TF_DSV41_BATCH_SHORT=2048, as the arm sets it; sim_replay.py: 2.8 and 1.94 s (4.99 and 3.82 when the writers are paid in full first)
    var chats = [_]Chat{ .{ .prompt = 3000, .out = 4000 }, .{ .at_s = 1, .prompt = 120000, .out = 50 }, .{ .at_s = 12, .prompt = 600, .out = 50 }, .{ .at_s = 24, .prompt = 600, .out = 50 } };
    var r: Rig = undefined;
    try r.init(.{ .short = 2048 });
    r.serve(&chats) catch |e| {
        r.deinit() catch {};
        return e;
    };
    try r.deinit();
    for (chats) |c| try t.expectEqual(@as(?api.Reason, .length), c.done);
    for (chats[2..], [_]f64{ 2.8, 1.94 }) |c, sim| {
        std.debug.print("short prompt: first token after {d:.2} s (sim {d:.2})\n", .{ c.first_s - c.at_s, sim });
        try t.expectApproxEqAbs(sim, c.first_s - c.at_s, 0.6); // two slices: the arrival's place in the piece
    }
}

const What = enum { nothing, cancel_writer, cancel_reader, fail_round, arrive };
const Scene = struct { r: *Rig, what: What, chat: *Chat };

fn sceneHook(ctx: *anyopaque) void {
    const s: *Scene = @ptrCast(@alignCast(ctx));
    switch (s.what) {
        .nothing => {},
        .cancel_writer => s.r.host.engine().cancel(1),
        .cancel_reader => s.r.host.engine().cancel(2),
        .fail_round => s.r.card.fake.fail_round = s.r.card.fake.rounds + 1,
        .arrive => s.r.submit(3, s.chat) catch unreachable,
    }
}

/// What a scene left: the read prompt's state on both ranks (equal, or the scene fails) and how the chats ended.
const Played = struct { state: u64, alone: u64, segments: usize, chats: [3]Chat, inside: u64, cuts: u64, saves: u64 };

/// A chat writes `out` tokens; another's 16,385 are read on machines that run the real programs, in groups cut between
/// layers; `what` happens in the third writing round inside the first group. `rows`: how far the prompt is read.
fn play(a: std.mem.Allocator, what: What, out: u32, slots: u32, rows: i64) !Played {
    scene.w = try vals.widths(a);
    var other = std.heap.ArenaAllocator.init(gpa); // the ranks are two threads
    defer other.deinit();
    var m = [_]vals.Machine{ .{ .a = a }, .{ .a = other.allocator(), .rank = 1 } };
    var chats = [_]Chat{ .{ .prompt = 17, .out = out }, .{ .prompt = 16385, .out = 4 }, .{ .prompt = 40, .out = 4 } };
    var r: Rig = undefined;
    try r.init(.{ .machines = &m, .lanes = slots, .group = scene.group });
    var s: Scene = .{ .r = &r, .what = what, .chat = &chats[2] };
    r.card.hook = .{ .at = 3, .ctx = &s, .run = sceneHook };
    playOut(&r, &chats, what) catch |e| {
        r.deinit() catch {};
        return e;
    };
    const p: Played = .{ .state = 0, .alone = 0, .segments = r.card.d.read.items.len, .chats = chats, .inside = r.card.inside_rounds, .cuts = r.state.turns.stats.cuts, .saves = r.card.saves };
    try r.deinit();
    var x = p;
    // the same segments one after another, nobody writing: from the prompt's first row to `rows` without a gap
    var at: i64 = 0;
    for (r.card.d.read.items) |part| {
        try t.expectEqual(at, part.start);
        at += part.n;
    }
    try t.expectEqual(rows, at);
    // (with the split mixing the ranks hold different halves, so each is compared with itself)
    for ([_]u32{ 1, 0 }) |rank| {
        var whole: vals.Machine = .{ .a = a, .rank = rank };
        var o = scene.o[rank];
        o.pf_group_side = false;
        try vals.runSingly(&whole, &scene.cfg, &scene.w, o, r.card.d.read.items, false);
        x.alone = try whole.left(rows);
        x.state = try m[rank].left(rows);
        if (rank == 1) try t.expectEqual(x.alone, x.state);
    }
    return x;
}

fn playOut(r: *Rig, chats: *[3]Chat, what: What) !void {
    try r.submit(1, &chats[0]);
    for (0..3) |_| _ = try r.step();
    try t.expect(chats[0].tokens > 0); // it writes
    try r.submit(2, &chats[1]);
    for (0..5000) |_| {
        if (r.other_err) |e| return e;
        if (chats[0].done != null and chats[1].done != null and (what != .arrive or chats[2].done != null)) return;
        _ = try r.step();
    }
    return error.Stuck;
}

test "layer turns: a prompt read in turns leaves on both ranks the state it leaves alone, whatever happens in a turn" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const plain = try play(a, .nothing, 4000, 4, 16384);
    try t.expectEqual(plain.alone, plain.state);
    try t.expectEqual(@as(usize, 8), plain.segments); // two groups of four
    try t.expect(plain.cuts >= 10 and plain.inside >= plain.cuts and plain.saves == 1);
    // a writing chat's client leaves in a turn: it ends there, long before its reply would, and the prompt is read on
    const left = try play(a, .cancel_writer, 4000, 4, 16384);
    try t.expectEqual(left.alone, left.state);
    try t.expectEqual(@as(?api.Reason, .cancelled), left.chats[0].done);
    try t.expectEqual(@as(?api.Reason, .length), left.chats[1].done);
    try t.expectEqual(@as(u64, 3), left.inside);
    // the writer's reply ends in a turn: its slot is free, and the one lane it held takes the chat that came meanwhile, after the piece
    const freed = try play(a, .arrive, 24, 2, 16384);
    try t.expectEqual(freed.alone, freed.state);
    for (freed.chats) |c| try t.expectEqual(@as(?api.Reason, .length), c.done);
    try t.expectEqual(@as(usize, 24), freed.chats[0].tokens);
    // a chat that comes in a turn while lanes are free: admitted (its session restored) between the two groups, never in one
    const came = try play(a, .arrive, 4000, 4, 16384);
    try t.expectEqual(came.alone, came.state);
    try t.expectEqual(@as(?api.Reason, .length), came.chats[2].done);
    // a writing round that fails in a turn takes the writer with it, not the prompt
    const failed = try play(a, .fail_round, 4000, 4, 16384);
    try t.expectEqual(failed.alone, failed.state);
    try t.expectEqual(@as(?api.Reason, .failed), failed.chats[0].done);
    try t.expectEqual(@as(?api.Reason, .length), failed.chats[1].done);
}

test "layer turns with TF_DSV41_PF_GROUP_SIDE, MHC_PF_SPLIT, _FUSED, PF_ATTN_OWN, ROUTER_OWN and INDEX_TP_SHARD: each rank keeps the state it leaves alone" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    defer scene.o = @splat(vals.served);
    for ([_]bool{ false, true }) |on| {
        for (&scene.o, 0..) |*o, rank| {
            o.* = vals.halves(vals.beside, @intCast(rank), on, on);
            o.index_tp_shard = on;
            o.pf_router_own = on;
        }
        // whole groups, then a short prompt that comes in a turn: groups and single segments
        for ([_]What{ .nothing, .arrive }) |what| {
            const p = try play(a, what, 4000, 4, 16384);
            try t.expectEqual(p.alone, p.state);
            try t.expect(p.cuts > 0 and p.inside >= p.cuts);
        }
    }
}

test "layer turns: a prompt read in groups of eight leaves on both ranks the state it leaves alone, a chat writing or a short prompt coming" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    scene.group = 16384;
    defer scene.group = 8192;
    for ([_]What{ .nothing, .arrive }) |what| {
        const p = try play(arena.allocator(), what, 4000, 4, 16384);
        try t.expectEqual(p.alone, p.state);
        try t.expectEqual(@as(usize, 8), p.segments);
        try t.expect(p.cuts > 0 and p.inside >= p.cuts); // the writer has its rounds between the layers of eight
    }
}

test "layer turns: a prompt whose client leaves in a turn is read to the piece's end, then dropped; the writer goes on" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const p = try play(a, .cancel_reader, 400, 4, 8192);
    try t.expectEqual(p.alone, p.state);
    try t.expectEqual(@as(?api.Reason, .cancelled), p.chats[1].done);
    try t.expectEqual(@as(?api.Reason, .length), p.chats[0].done);
    try t.expectEqual(@as(usize, 400), p.chats[0].tokens);
}

test "layer turns: a cut that leaves another slot current stops the piece on both ranks" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    scene.w = try vals.widths(arena.allocator());
    var twin = std.heap.ArenaAllocator.init(gpa);
    defer twin.deinit();
    var m = [_]vals.Machine{ .{ .a = arena.allocator() }, .{ .a = twin.allocator(), .rank = 1 } };
    var chats = [_]Chat{ .{ .prompt = 17, .out = 400 }, .{ .prompt = 16385, .out = 4 }, .{ .prompt = 40, .out = 4 } };
    var r: Rig = undefined;
    try r.init(.{ .machines = &m, .forget = true });
    playOut(&r, &chats, .nothing) catch {};
    const other = blk: {
        r.deinit() catch {};
        break :blk r.other_err;
    };
    try t.expectEqual(@as(?anyerror, error.TurnLostSlot), other);
    try t.expectEqual(@as(?api.Reason, .failed), chats[1].done);
}
