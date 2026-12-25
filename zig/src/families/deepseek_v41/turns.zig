//! TF_DSV41_LAYER_TURNS: a prompt piece cut between its layers, the writing streams' whole rounds in the cuts.

// A piece of 8,192 rows takes seconds; the streams writing beside it wait that long. Here rank 0 names the slices of a piece
// before its first launch, and after each one runs whole writing rounds until the writers' share is paid (sched_host.zig).
// The piece keeps its rows, its program and its launches' order, so its bits are the uncut piece's. What it holds across a cut
// must have a name no writing program uses: a group's roles have (block_prefill_group.zig), a single segment's get one (`own`).
//
// Every rank takes the same decisions because only rank 0 takes any: how many slices (op_slices), every operation of a writing
// round (the operations it sends for a round anyway), and when the piece goes on and whether it is cut again (op_resume). The
// others compute the cuts from the slice count and the program, which is the same on every rank, and between two slices run
// what rank 0 sends until op_resume. The clock, the debt and the requests are read on rank 0 alone.
const std = @import("std");
const calls = @import("block_calls.zig");
const longpf = @import("longpf.zig");
const fwd = @import("forward.zig");
const follow = @import("forward_follow.zig");
const ph = @import("phases.zig");
const Forward = fwd.Forward;

/// 70: [op, slices] before a piece's first launch; 71: [op, 1 cut on | 0 no further cut] rank 0 goes on with the piece
pub const op_slices: i64 = 70;
pub const op_resume: i64 = 71;

/// The namespace of the roles a single segment holds across a layer boundary.
pub const tag = "lt~";

/// Rank 0's side of a cut: the writers' rounds, then the reading slot current again; false: nobody writes, cut no more.
pub const Lead = struct {
    ctx: *anyopaque,
    run: *const fn (ctx: *anyopaque, slice_ns: u64) anyerror!bool,
};

pub const State = struct {
    /// a slice's length in ns (TF_DSV41_LAYER_TURNS, ms); 0: off, no message, no renamed role
    slice_ns: u64 = 0,
    /// set by the round planner around a round's pieces while a stream writes (rank 0)
    lead: ?Lead = null,
    /// a piece is stopped in a cut: no other prompt may be read
    in_turn: bool = false,
    /// the segment's send and gathered buffers are the workspace's (forward_prefill.zig): the writers get theirs back
    lent: ?Lent = null,
    price: Price = .{},
    stats: Stats = .{},

    pub fn on(s: *const State) bool {
        return s.slice_ns > 0;
    }
};

/// Puts the forward's own buffers in place of the workspace's, and back when called again.
pub const Lent = struct {
    ctx: *anyopaque,
    swap: *const fn (ctx: *anyopaque) void,
};

/// What rank 0 logs (the first cut piece, then every 256th).
pub const Stats = struct { pieces: u64 = 0, cuts: u64 = 0, slice_max_ns: u64 = 0 };

/// What a row of a whole piece costs, from the slices timed so far: a moving mean, one eighth of each new one.
pub const Price = struct {
    /// 2,048 rows in 0.715 s (MEASURED 2026-12-24, reading at 100,000 tokens)
    row_ns: u64 = 349_000,

    pub fn slices(p: Price, rows: u64, slice_ns: u64, layers: usize) usize {
        if (slice_ns == 0) return 1;
        const est = p.row_ns * rows;
        return @intCast(std.math.clamp((est + slice_ns / 2) / slice_ns, 1, layers));
    }

    /// A slice of `layers` of `all` layers over `rows` rows took `ns`.
    pub fn saw(p: *Price, ns: u64, rows: u64, layers: usize, all: usize) void {
        if (rows == 0 or layers == 0) return;
        const row = ns * all / layers / rows;
        p.row_ns = (7 * p.row_ns + row) / 8;
    }
};

/// The first call of slice `k` of `n` (k >= 1) falls at this layer of `layers`.
pub fn cutLayer(layers: usize, n: usize, k: usize) usize {
    return layers * k / n;
}

/// The layers of a program: one more than its boundaries.
pub fn layersOf(cs: []const calls.Call) usize {
    var n: usize = 1;
    for (cs) |c| n += @intFromBool(c.begin == .layer);
    return n;
}

/// Whether a role lives across a layer boundary under a name the writing programs use too: a window's own, but for the ones
/// other code finds by name ("w.L<i>.proj" for the commit, split KV's, the head's and the taps, which no encoder pass writes).
pub fn crosses(role: []const u8) bool {
    if (!std.mem.startsWith(u8, role, "w.") or std.mem.indexOfScalar(u8, role, '~') != null) return false;
    for ([_][]const u8{ "w.L", "w.kx.", "w.logits", "w.taps" }) |p| if (std.mem.startsWith(u8, role, p)) return false;
    return true;
}

fn ownArg(a: std.mem.Allocator, x: calls.Arg) !calls.Arg {
    return switch (x) {
        .t, .opaque_table => |t| blk: {
            if (t.role != .buf or !crosses(t.role.buf)) break :blk x;
            var u = t;
            u.role = .{ .buf = try std.fmt.allocPrint(a, "w." ++ tag ++ "{s}", .{t.role.buf[2..]}) };
            break :blk if (x == .t) .{ .t = u } else .{ .opaque_table = u };
        },
        .list => |l| blk: {
            const out = try a.alloc(calls.Arg, l.len);
            for (l, out) |y, *z| z.* = try ownArg(a, y);
            break :blk .{ .list = out };
        },
        else => x,
    };
}

/// An encoder pass with the roles it holds across a boundary under names of its own; with the switch off, `cs` itself.
pub fn own(s: *const State, a: std.mem.Allocator, cs: []const calls.Call) ![]const calls.Call {
    return if (s.on()) rename(a, cs) else cs;
}

pub fn rename(a: std.mem.Allocator, cs: []const calls.Call) ![]const calls.Call {
    const out = try a.alloc(calls.Call, cs.len);
    for (cs, out) |c, *x| {
        x.* = c;
        const args = try a.alloc(calls.Named, c.args.len);
        for (c.args, args) |y, *z| z.* = .{ .name = y.name, .arg = try ownArg(a, y.arg) };
        x.args = args;
    }
    return out;
}

/// `longpf.window` of an encoder pass over `rows` rows, in slices when a stream writes beside it. Every rank.
pub fn window(f: *Forward, s: *State, long: *longpf.State, start: u64, cs: []const calls.Call, rows: u64) !void {
    if (!s.on()) return longpf.window(long, f.gpa, f.runner, f.kv, start, cs);
    var r: Rank = .{ .f = f, .s = s, .long = long, .start = start };
    defer r.deinit();
    return slices(&r, s, cs, rows);
}

/// The piece in slices on one rank, `r`: its device, its side of the plan link and its state (`Rank`; the tests bring their own).
pub fn slices(r: anytype, s: *State, cs: []const calls.Call, rows: u64) !void {
    if (s.in_turn) return error.PromptInsideTurn; // a writing round never reads a prompt
    const layers = layersOf(cs);
    const leads = r.leads();
    var n: usize = 1;
    if (leads) {
        if (s.lead != null) n = s.price.slices(rows, s.slice_ns, layers);
        try r.send(&.{ op_slices, @intCast(n) });
    } else {
        const msg = try r.next();
        if (msg.len != 2 or msg[0] != op_slices or msg[1] < 1 or msg[1] > layers) return error.BadPlan;
        n = @intCast(msg[1]);
    }
    if (n == 1) return r.issue(cs);
    try r.ready(cs); // the whole piece has its variants before its first slice runs
    s.stats.pieces += 1;
    var at: usize = 0; // the slice's first call
    var from: usize = 0; // and layer
    var k: usize = 1;
    var layer: usize = 0;
    var t0 = r.now();
    for (cs, 0..) |c, i| {
        if (c.begin != .layer) continue;
        layer += 1;
        if (k >= n or layer != cutLayer(layers, n, k)) continue;
        try r.issue(cs[at..i]);
        var slice_ns: u64 = 0;
        if (leads) {
            try r.drain(); // the slice's own time: the writers are owed for what the GPU did, not for the launches
            slice_ns = r.now() - t0;
            s.price.saw(slice_ns, rows, layer - from, layers);
            s.stats.slice_max_ns = @max(s.stats.slice_max_ns, slice_ns);
        }
        s.stats.cuts += 1;
        const more = try turn(r, s, slice_ns);
        t0 = r.now();
        at = i;
        from = layer;
        k = if (more) k + 1 else n;
    }
    if (leads and (s.stats.pieces == 1 or s.stats.pieces % 256 == 0)) r.say(s.stats);
    return r.issue(cs[at..]);
}

/// One cut: the writers' rounds on every rank, then the piece's state again; false: no further cut.
fn turn(r: anytype, s: *State, slice_ns: u64) !bool {
    const held = try r.leave();
    errdefer r.lend();
    s.in_turn = true;
    defer s.in_turn = false;
    var more = false;
    if (r.leads()) {
        const l = s.lead orelse return error.BadWindow;
        // an error here (the device or the link) sends no op_resume: rank 1 stays in the cut and refuses the next prompt
        // (PromptInsideTurn), so the server ends; no reply is written from a half-read piece
        more = try l.run(l.ctx, slice_ns);
        try r.send(&.{ op_resume, @intFromBool(more) });
    } else while (true) {
        const msg = try r.next();
        if (msg.len == 0) return error.BadPlan;
        if (msg[0] == op_resume) {
            if (msg.len != 2) return error.BadPlan;
            more = msg[1] == 1;
            break;
        }
        try r.op(msg);
    }
    try r.back(held);
    return more;
}

/// Engram batches of the piece wait through this many writing rounds before they are dropped unread.
const turn_patience: u8 = 200;

/// `slices`' rank over the forward.
const Rank = struct {
    f: *Forward,
    s: *State,
    long: *longpf.State,
    start: u64,
    /// a follower's messages (`next`), and what its operations keep between two of them
    buf: std.ArrayList(i64) = .empty,
    ops: follow.Kept = .{},
    /// the Engram reader's patience before this piece: a cut one lends it more
    patience: ?u8 = null,

    /// The forward as the piece holds it: a writing round leaves its own there.
    const Held = struct {
        ids: []const u32,
        vision: ?*anyopaque,
        glue: @FieldType(@import("run.zig").Runner, "glue"),
        rows: @FieldType(@import("run.zig").Runner, "rows"),
        phase: @import("layer_hash.zig").Phase,
        last_rows: u32,
        pending: @FieldType(fwd.Slot, "pending"),
    };

    fn deinit(r: *Rank) void {
        if (r.patience) |p| r.f.engram_rows.?.patience = p;
        r.ops.deinit(r.f.gpa);
        r.buf.deinit(r.f.gpa);
    }

    fn leads(r: *const Rank) bool {
        return r.f.comm.rank() == 0;
    }

    fn send(r: *Rank, ints: []const i64) !void {
        if (r.f.link) |l| try l.send(ints);
    }

    fn next(r: *Rank) ![]const i64 {
        return r.f.link.?.recvGrow(r.f.gpa, &r.buf);
    }

    fn op(r: *Rank, msg: []const i64) !void {
        if (r.f.runner.progress) |p| p.touch();
        return follow.one(r.f, msg, &r.ops);
    }

    fn now(_: *const Rank) u64 {
        return ph.nowNs();
    }

    fn drain(r: *Rank) !void {
        return r.f.runner.stream.synchronize();
    }

    fn issue(r: *Rank, cs: []const calls.Call) !void {
        return longpf.window(r.long, r.f.gpa, r.f.runner, r.f.kv, r.start, cs);
    }

    fn ready(r: *Rank, cs: []const calls.Call) !void {
        try r.f.runner.guard(cs);
        if (r.f.engram_rows) |x| {
            r.patience = x.patience;
            x.patience = @max(x.patience, turn_patience);
        }
    }

    fn say(_: *const Rank, st: Stats) void {
        std.log.scoped(.dsv41).info("layer turns: {d} pieces cut so far, {d} cuts, longest slice {d} ms", .{ st.pieces, st.cuts, st.slice_max_ns / std.time.ns_per_ms });
    }

    fn leave(r: *Rank) !Held {
        const f = r.f;
        if (f.multi != null) return error.BadWindow;
        const held: Held = .{ .ids = f.ids, .vision = f.vision, .glue = f.runner.glue, .rows = f.runner.rows, .phase = f.hash_phase, .last_rows = f.last_rows, .pending = f.slot.pending orelse return error.BadWindow };
        r.lend(); // the forward's own, for the writers
        f.quiet = false;
        f.vision = null;
        f.hash_phase = .decode;
        return held;
    }

    fn back(r: *Rank, h: Held) !void {
        const f = r.f;
        f.ids = h.ids;
        f.vision = h.vision;
        f.runner.glue = h.glue;
        f.runner.rows = h.rows;
        f.hash_phase = h.phase;
        f.last_rows = h.last_rows;
        f.gated = false; // the piece's Engram steps read their rows themselves, not at the gate the last round armed
        f.quiet = true;
        // the reading slot is current again with its window pending, or the piece would run on another chat's state
        const p = f.slot.pending orelse return error.TurnLostSlot;
        if (p.start != h.pending.?.start or p.n != h.pending.?.n) return error.TurnLostSlot;
        r.lend();
    }

    /// A 4,096-row segment's workspace buffers and the forward's own change places.
    fn lend(r: *Rank) void {
        if (r.s.lent) |l| l.swap(l.ctx);
    }
};
