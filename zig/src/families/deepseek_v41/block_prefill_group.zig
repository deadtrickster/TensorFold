//! TF_DSV41_PF_GROUP: consecutive prefill segments as one program whose routed experts run once a layer for all of them.
//!
//! A segment's experts read every expert's weights whatever its rows are, so G segments read them G times. Here each
//! member keeps its own 2,048-row attention, KV store, index and mHC (the calls it has alone, in the same order a layer),
//! and a layer's routed rows of all members go through one plan, one gate/up and one down. After BeastLlama's
//! TF_DS_MOE_GROUP (random-llama, Apache-2.0); the 8-bit experts it needs there are not needed here.
//!
//! A layer of the program: every member's attention part, site, router and rotation; the experts, once; every member's
//! combine. What a member leaves for its next part is private to it: its "w." roles. "L." and scratch roles are used
//! up inside a part, so the members share the forward's.
//!
//! A layer begins (`begin == .layer`) after every member's combine and before the first exchange. At that point nothing
//! that the rest of the program reads lies under a name of the forward's own, only in the workspace and the slot's state:
//! a program of other slots may run there.
const std = @import("std");
const calls = @import("block_calls.zig");
const block = @import("block.zig");
const config = @import("config.zig");
const gm2pf = @import("gm2pf.zig");
const prefill = @import("block_prefill.zig");
const emit = @import("block_prefill_emit.zig");
const moe = @import("block_prefill_moe.zig");
const Config = config.Config;
const E = block.Emitter;
const Arg = calls.Arg;

pub const max_members = 8;
/// The rows a group's last member has at least; a shorter rest of a prompt runs alone.
pub const min_rows: i64 = 256;

/// The workspace the group's own roles live in (forward_prefill_k4.zig: allocated for a long prompt, then released).
const space = "k4~";
pub const shared_tag = space ++ "gp~";
/// Rotated inputs, then the outputs over them; the activations between gate/up and down.
const panel_z = "s." ++ shared_tag ++ "ex.z";
const panel_xd = "s." ++ shared_tag ++ "ex.xg";
const panel_pick = "L." ++ shared_tag ++ "gm.pick";
const panel_wts = "L." ++ shared_tag ++ "gm.wts";

/// Where one member's routed rows lie among the group's.
pub const Rows = struct {
    /// rows of the whole group, and the member's first
    total: i64,
    first: i64,
    /// TF_DSV41_PF_MOE_FP8: rotated inputs of one byte with a scale a row (else FP16)
    fp8: bool,

    /// The routed experts' buffers for `n` of the group's rows from this member's first.
    pub fn io(r: Rows, e: *E, n: i64, topk: i64, D: i64, I: i64, y_dt: calls.Dt) !gm2pf.Io {
        const P = n * topk;
        const all = r.total * topk;
        const at = r.first * topk;
        const x_dt: calls.Dt = if (r.fp8) .i8 else .f16;
        const x_size: i64 = if (r.fp8) 1 else 2;
        const y_size: i64 = if (y_dt == .bf16) 2 else 4;
        const scales = std.mem.alignForward(i64, 2 * all * D, 256);
        return .{
            .pk = try e.view(.{ .buf = panel_pick }, .i32, &.{ n, topk }, &.{ topk, 1 }, at * 4),
            .w6 = try e.view(.{ .buf = panel_wts }, .f32, &.{ n, topk }, &.{ topk, 1 }, at * 4),
            .xg = try e.view(.{ .buf = panel_z }, x_dt, &.{ P, D }, &.{ D, 1 }, at * D * x_size),
            .xu = try e.view(.{ .buf = panel_z }, x_dt, &.{ P, D }, &.{ D, 1 }, (all + at) * D * x_size),
            .xd = try e.view(.{ .buf = panel_xd }, .f16, &.{ P, I }, &.{ I, 1 }, at * I * 2),
            .y = try e.view(.{ .buf = panel_z }, y_dt, &.{ P, D }, &.{ D, 1 }, at * D * y_size),
            .scales = if (r.fp8) .{
                try e.view(.{ .buf = panel_z }, .f32, &.{P}, &.{1}, scales + at * 4),
                try e.view(.{ .buf = panel_z }, .f32, &.{P}, &.{1}, scales + (all + at) * 4),
            } else null,
        };
    }
};

/// A MoE block's calls in a member's program: [0, experts) before the routed experts, [experts, end) its combine.
pub const Cut = struct { layer: u32, experts: usize, end: usize };

/// A segment emitted as a group's member (Emitter.member): block_prefill_moe leaves its routed experts out.
pub const Member = struct { rows: Rows, cuts: std.ArrayList(Cut) = .empty };

/// The private name of member `m`'s role `r`.
pub fn memberRole(a: std.mem.Allocator, r: []const u8, m: usize) ![]const u8 {
    if (std.mem.indexOfScalar(u8, r, '~') != null) return r;
    // the combine writes over the normed input it has just used up: nothing reads that again before the next site
    if (std.mem.eql(u8, r, "L.moe16")) return std.fmt.allocPrint(a, "w." ++ space ++ "g{d}~out", .{m});
    if (!std.mem.startsWith(u8, r, "w.")) return r;
    // used up at once: the embedding's exchange, a layer's streams for its checksum (TF_DSV41_LAYER_HASH)
    if (std.mem.eql(u8, r, "w.recv.moe") or std.mem.eql(u8, r, "w.trace")) return r;
    // a KV source's projection: `carry` copies a member's last row to the next, the commit the last member's
    if (isProjection(r)) return sharedRole(a, r);
    return std.fmt.allocPrint(a, "w." ++ space ++ "g{d}~{s}", .{ m, r[2..] });
}

fn isProjection(r: []const u8) bool {
    return std.mem.startsWith(u8, r, "w.L") and std.mem.endsWith(u8, r, ".proj");
}

fn sharedRole(a: std.mem.Allocator, r: []const u8) ![]const u8 {
    return if (std.mem.indexOfScalar(u8, r, '~') != null) r else emit.ownRole(a, r, shared_tag);
}

const Who = union(enum) { member: usize, all };

fn renamed(a: std.mem.Allocator, x: Arg, who: Who) !Arg {
    switch (x) {
        .t, .opaque_table => |t| {
            if (t.role != .buf) return x;
            var u = t;
            u.role = .{ .buf = switch (who) {
                .member => |m| try memberRole(a, t.role.buf, m),
                .all => try sharedRole(a, t.role.buf),
            } };
            return if (x == .t) .{ .t = u } else .{ .opaque_table = u };
        },
        .list => |l| {
            const out = try a.alloc(Arg, l.len);
            for (l, out) |y, *z| z.* = try renamed(a, y, who);
            return .{ .list = out };
        },
        else => return x,
    }
}

const Program = struct {
    a: std.mem.Allocator,
    out: std.ArrayList(calls.Call) = .empty,

    /// `begin`: the mark of the first call; the others have none.
    fn add(p: *Program, cs: []const calls.Call, who: Who, begin: calls.Begin) !void {
        for (cs, 0..) |c, i| {
            var x = c;
            x.begin = if (i == 0) begin else .none;
            const args = try p.a.alloc(calls.Named, c.args.len);
            for (c.args, args) |y, *z| z.* = .{ .name = y.name, .arg = try renamed(p.a, y.arg, who) };
            x.args = args;
            switch (who) {
                .member => |m| x.member = @intCast(m),
                .all => {},
            }
            try p.out.append(p.a, x);
        }
    }

    /// Layer `L`'s ratio-2 carry from member `m` of `n` rows to the next, as the member's commit would leave it.
    fn carry(p: *Program, cfg: *const Config, L: u32, m: usize, n: i64) !void {
        if (!cfg.isKvSource(L) or cfg.compressRatio(L) != 2) return;
        const row: i64 = 2 * @as(i64, cfg.head_dim);
        const shape = try p.a.dupe(i64, &.{ 1, row });
        const stride = try p.a.dupe(i64, &.{ row, 1 });
        const args = try p.a.alloc(calls.Named, 2);
        args[0] = .{ .arg = .{ .t = .{ .role = .{ .buf = try std.fmt.allocPrint(p.a, "w." ++ shared_tag ++ "L{d}.proj", .{L}) }, .dt = .f32, .shape = shape, .stride = stride, .offset = (n - 1) * row * 4 } } };
        args[1] = .{ .arg = .{ .t = .{ .role = .{ .buf = try std.fmt.allocPrint(p.a, "s.L{d}.carry", .{L}) }, .dt = .f32, .shape = shape, .stride = stride } } };
        try p.out.append(p.a, .{ .triton = false, .glue = true, .name = "glue.copy_rows", .args = args, .member = @intCast(m) });
    }
};

/// Whether options `o` can group at all: one stream, text, whole rows of the KV pool, x3gm v2's one plan a block.
pub fn supported(o: block.Options) bool {
    if (o.gm_v2 != .one or o.format == .release_fp8 or o.pf4k or o.pf_tbo or o.pf_overlap > 1) return false;
    if (o.image_rows != 0 or o.image_keep) return false;
    return if (o.pool) |p| !p.split else true;
}

/// Consecutive CED encoder segments of `rows` each from `start` as one program, a layer's routed experts once.
pub fn emitGroup(a: std.mem.Allocator, cfg: *const Config, w: *const block.Widths, o: block.Options, fp8: bool, layers: []const u32, rows: []const i64, start: i64) ![]calls.Call {
    if (rows.len < 2 or rows.len > max_members or !supported(o)) return error.Unsupported;
    var total: i64 = 0;
    for (rows, 0..) |n, m| {
        // a member's first row starts a ratio-2 pair: its compressed rows begin after the last member's
        if (n < min_rows or @mod(start + total, 2) != 0 or (m + 1 < rows.len and n != rows[0])) return error.Unsupported;
        total += n;
    }
    var programs: [max_members][]calls.Call = undefined;
    var members: [max_members]Member = undefined;
    var first: i64 = 0;
    for (rows, programs[0..rows.len], members[0..rows.len]) |n, *cs, *m| {
        m.* = .{ .rows = .{ .total = total, .first = first, .fp8 = fp8 } };
        cs.* = try emit.emitMember(a, cfg, w, o, layers, n, start + first, m);
        // one stream only: a call that leaves it would run beside another member's
        for (cs.*) |c| if (c.side or c.fork or c.join or c.mark != 0 or c.wait != 0 or c.defer_side or c.defer_join) return error.Unsupported;
        first += n;
    }
    // the encoder's last layer has its site and compressor alone: a cut for every layer before it
    const moes = layers.len - 1;
    for (members[0..rows.len]) |m| if (m.cuts.items.len != moes) return error.Unsupported;
    var p: Program = .{ .a = a };
    for (0..moes + 1) |k| {
        for (rows, programs[0..rows.len], members[0..rows.len], 0..) |n, cs, m, i| {
            const from = if (k == 0) 0 else m.cuts.items[k - 1].end;
            const to = if (k == moes) cs.len else m.cuts.items[k].experts;
            try p.add(cs[from..to], .{ .member = i }, if (i > 0) .none else if (k == 0) .window else .layer);
            // the last member's is the commit's
            if (i + 1 < rows.len) try p.carry(cfg, layers[k], i, n);
        }
        if (k == moes) break;
        try p.add(try experts(a, cfg, w, o, layers[k], members[0].rows, start), .all, .none);
        for (programs[0..rows.len], members[0..rows.len], 0..) |cs, m, i| {
            const c = m.cuts.items[k];
            if (c.layer != layers[k]) return error.Unsupported;
            try p.add(cs[c.experts..c.end], .{ .member = i }, .none);
        }
    }
    return if (o.pf_group_side) @import("block_prefill_group_side.zig").hide(a, p.out.items, rows, o.pf_group_side_engram) else p.out.items;
}

/// Layer `L`'s routed experts over every member's rows (`first`: member 0's rows, the group's first).
fn experts(a: std.mem.Allocator, cfg: *const Config, w: *const block.Widths, o: block.Options, L: u32, first: Rows, start: i64) ![]calls.Call {
    std.debug.assert(first.first == 0);
    var e: E = .{ .a = a, .cfg = cfg, .w = w, .o = o, .n = first.total, .start = start };
    const r = try moe.Routed.of(&e, L, first.total);
    const io = try first.io(&e, first.total, r.topk, r.D, r.I, r.y);
    try r.v2(&e, L, first.total * r.topk, io, try moe.ticketOf(&e, false));
    return e.out.items;
}
