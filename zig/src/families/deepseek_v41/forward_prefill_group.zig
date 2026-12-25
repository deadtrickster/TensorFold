//! TF_DSV41_PF_GROUP on the forward: a prompt's next segments as one group program, run once and committed once.

const std = @import("std");
const buffers = @import("buffers.zig");
const block = @import("block.zig");
const block_prefill = @import("block_prefill.zig");
const group = @import("block_prefill_group.zig");
const image_opts = @import("image_opts.zig");
const turns = @import("turns.zig");
const fwd = @import("forward.zig");
const Forward = fwd.Forward;
const pf = @import("forward_prefill.zig");
const pf_k4 = @import("forward_prefill_k4.zig");

const log = std.log.scoped(.dsv41);

pub const max_members = group.max_members;

/// The group in flight: each member's host side for the glue (Call.member).
pub const Flight = struct { members: [max_members]pf.Micro };

/// Consecutive segments of a prompt: all of `seg` rows but the last.
pub const Split = struct {
    rows: [max_members]i64,
    n: usize,

    pub fn of(self: *const Split) []const i64 {
        return self.rows[0..self.n];
    }

    pub fn total(self: *const Split) usize {
        var t: i64 = 0;
        for (self.of()) |x| t += x;
        return @intCast(t);
    }
};

/// The group the next of `left` rows make at segments of `seg` rows and at most `most` members; null: fewer than two.
pub fn split(seg: usize, most: u32, left: usize) ?Split {
    var g: Split = .{ .rows = @splat(0), .n = @min(most, max_members, left / seg) };
    for (g.rows[0..g.n]) |*x| x.* = @intCast(seg);
    const rest = left - g.n * seg;
    if (g.n < @min(most, max_members) and rest >= group.min_rows) {
        g.rows[g.n] = @intCast(rest);
        g.n += 1;
    }
    return if (g.n < 2) null else g;
}

/// `split` for this forward: null when the switch is off or the workspace was refused on a rank, and for a scored prompt
/// (forward_score.zig): its decoder passes run behind each segment. The members' bytes are the segments', so the scores are.
pub fn next(f: *const Forward, left: usize) ?Split {
    const st = pf.state(f);
    if (st.group < 2 or st.mode != .replay or !st.ws_ok or st.score != null) return null;
    return split(@intCast(f.opts.prefill_rows), st.group, left);
}

/// Whether a prompt call of `n` rows would run a group: the workspace is asked for only then.
pub fn wants(f: *const Forward, n: usize) bool {
    const st = pf.state(f);
    return st.group >= 2 and st.mode == .replay and st.score == null and split(@intCast(f.opts.prefill_rows), st.group, n) != null;
}

/// The rows a prompt read alone takes in one piece (the round planner's): a whole group's; 0 with the switch off.
pub fn aloneRows(f: *const Forward) u64 {
    const st = pf.state(f);
    return if (st.group < 2) 0 else @as(u64, st.group) * @as(u64, @intCast(f.opts.prefill_rows));
}

/// The workspace's part for groups: a full one at the first start and at the last it is emitted at.
pub fn plan(f: *Forward, wp: *buffers.Plan, layers: []const u32) !void {
    const st = pf.state(f);
    if (st.group < 2 or st.mode != .replay) return;
    const enc = try pf.encoderLayers(f, layers);
    var o = image_opts.planOptions(f);
    o.image_rows = 0;
    o.image_keep = false;
    const seg: usize = @intCast(f.opts.prefill_rows);
    const full = split(seg, st.group, st.group * seg) orelse return error.BadWindow;
    const last = try pf.lastStartWith(f, o, enc, @intCast(seg), .encoder) - @as(i64, @intCast((full.n - 1) * seg));
    for ([_]i64{ 0, @divFloor(@max(0, last), 2) * 2 }) |start| {
        var pa = std.heap.ArenaAllocator.init(f.gpa);
        defer pa.deinit();
        try wp.add(try group.emitGroup(pa.allocator(), f.cfg, f.widths, o, st.group_fp8, enc, full.of(), start));
    }
}

/// The forward's part for groups: the roles a member keeps under their plain names (block_prefill_group.memberRole), at a group's rows.
pub fn planPlain(f: *Forward, p: *buffers.Plan, layers: []const u32) !void {
    var ga = std.heap.ArenaAllocator.init(f.gpa);
    defer ga.deinit();
    var all: buffers.Plan = .{ .a = ga.allocator() };
    try plan(f, &all, layers);
    for (all.sizes.keys(), all.sizes.values()) |r, n| if (std.mem.indexOf(u8, r, pf_k4.K4.tag) == null) try p.hold(r, n);
}

/// The segments of `g` over `ids` as one program, committed once; false: not on the group's path, run them singly.
pub fn segments(f: *Forward, ids: []const u32, g: Split) !bool {
    const st = pf.state(f);
    std.debug.assert(ids.len == g.total());
    var sa = std.heap.ArenaAllocator.init(f.gpa);
    defer sa.deinit();
    const a = sa.allocator();
    const layers = try pf.encoderLayers(f, try f.backbone(a));
    const start = f.slot.pos;
    const n: u32 = @intCast(ids.len);
    const o = image_opts.segmentOptions(f, ids);
    if (!image_opts.textOnly(o)) return false;
    const cs = group.emitGroup(a, f.cfg, f.widths, o, st.group_fp8, layers, g.of(), @intCast(start)) catch |e| switch (e) {
        error.Unsupported => {
            // never silent: a run judged as grouped must have read in groups
            st.group_refused += 1;
            if (st.group_refused <= 4 or st.group_refused % 64 == 0) log.warn("prefill groups: refused {d} rows at position {d}, they run as single segments (refusal {d})", .{ n, start, st.group_refused });
            return false;
        },
        else => return e,
    };
    if (f.engram_rows) |x| x.patience = @intCast(st.group);
    try pf_k4.k4Acquire(f);
    try pf.reserve(f, start + n);
    var fl: Flight = .{ .members = undefined };
    // a member's Engram tail is the slot's after the members before it, as their commits would leave it
    var tail = f.slot;
    var at: usize = 0;
    for (g.of(), fl.members[0..g.n]) |r, *m| {
        const rows: usize = @intCast(r);
        m.* = .{ .ids = ids[at..][0..rows], .pending = .{ .start = start + at, .n = @intCast(rows) }, .tail = .{ .len = tail.tail_len } };
        @memcpy(m.tail.ids[0..tail.tail_len], tail.tail[0..tail.tail_len]);
        if (f.engram) |h| pf.tailOf(&tail, m.ids, h.max_ngram - 1);
        at += rows;
    }
    f.ids = fl.members[0].ids;
    f.slot.pending = fl.members[0].pending;
    errdefer f.slot.pending = null;
    st.flight = &fl;
    st.layers = layers;
    st.moe = 0;
    f.runner.glue = .{ .ctx = f, .run = @import("forward_prefill_glue.zig").glueFn };
    {
        defer st.flight = null;
        // TF_DSV41_LAYER_TURNS: beside a writing stream the group is cut between its layers; its roles are its own (Call.begin)
        try turns.window(f, &st.turns, &st.long, start, cs, n);
    }
    if (f.runner.prof) |pr| try pr.prefillRows(n, start, false);
    // the commit: every member's rows as one segment, the carries from the last member's last row
    f.ids = ids;
    f.slot.pending = .{ .start = start, .n = n };
    try @import("forward_prefill_finish.zig").commitRoles(f, @intCast(g.rows[g.n - 1]), 0, group.shared_tag, n);
    f.slot.ced.extend(start, ids);
    f.last_rows = 0;
    st.taps_at = start;
    st.taps_rows = 0;
    return true;
}
