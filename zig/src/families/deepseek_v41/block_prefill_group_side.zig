//! TF_DSV41_PF_GROUP_SIDE: a group's exchanges on the side stream, each behind another member's work.
//!
//! In a group's program (block_prefill_group.zig) a member sends its half and the card waits for the other rank's: eight
//! times a layer for four members, sixteen half-size ones with the split mixing (TF_DSV41_MHC_PF_SPLIT). Here the same
//! calls stand in another order: while one member's bytes travel another member computes. For four members and the split:
//!
//!   send 0, send 1 | A0, send 0, send 2 | A1, send 1, send 3 | B0 | A2 ... | D0 | D1 | D2 | D3 | the experts, as before
//!
//! A: a site, B: the attention, C: the experts' site, D: router and rotation. The order comes from a small model of one
//! card and one link (`Layer.emit`): an exchange goes out as soon as a buffer is free for it, and the card takes the part
//! that can start first. It reads the program alone, never a clock, so both ranks send in the same order.
//!
//! A part keeps to itself but for the buffers that travel; those have two copies each (`kinds`), so a second member's
//! bytes may be on their way while the first's are used. The group order is after BeastLlama's (random-llama, Apache-2.0).
//! The kernels, their inputs and each member's own order are untouched: same bytes.
//!
//! TF_DSV41_PF_GROUP_SIDE_ENGRAM: the Engram layers' two sending steps go the same way, the tables' halves and the wkv
//! projection's halves, each into one of two copies. The host reads every member's table rows ahead, in the members' order,
//! each into staging of its own (forward_engram.zig): with one staging for all it waits for the card and the card for it.
//!
//! The first exchange of a layer is not hidden: the layer begins before it, with nothing on its way, so that another
//! slot's program can run there. A step that sends on the main stream first waits for the side stream: one link, one order.
const std = @import("std");
const calls = @import("block_calls.zig");
const Call = calls.Call;

const eql = std.mem.eql;
const max_marks = @import("run.zig").Runner.max_marks;

/// The buffers that travel, and the two places each kind has.
const Kind = struct { roles: []const []const u8, copies: [2][]const u8 };
const kinds = [_]Kind{
    // both of a layer's receive buffers stand there anyway: whichever half it is, a member receives in either
    .{ .roles = &.{ "L.recv.attn", "L.recv.moe" }, .copies = .{ "L.recv.attn", "L.recv.moe" } },
    twice("L.part"),
    // TF_DSV41_MHC_PF_SPLIT: the peer's half of a partial, this rank's half of a site's output
    twice("L.mhc.swap"),
    twice("L.mhc.out_s"),
    // TF_DSV41_PF_ATTN_OWN: this rank's rows of the two projections, then every row
    twice("L.qn.own"),
    twice("L.kv.own"),
    twice("L.qn"),
    twice("L.kv"),
    // TF_DSV41_ROUTER_OWN: this rank's rows' picks and weights, then every row's
    twice("L.mhc.routes"),
    twice("L.pick"),
    twice("L.wts"),
    // TF_DSV41_PF_GROUP_SIDE_ENGRAM, the last `engram_kinds`: the tables' rows; the projection, its halves put together in place
    twice("L.engram.rows"),
    twice("L.engram.kv"),
};
const engram_kinds = 2;

/// `role` and a second one in the group's workspace.
fn twice(comptime role: []const u8) Kind {
    return .{ .roles = &.{role}, .copies = .{ role, "L.k4~x1~" ++ role[2..] } };
}

/// The time of a part of 2,048 rows in microseconds, for the order alone (round one's profile).
const cost = struct {
    const whole = 1080;
    const half = 590;
    const site = 600;
    const attention = 3600;
    const route = 1000;
    const rotate = 1300;
    const table = 1500;
    // TF_DSV41_PF_GROUP_SIDE_ENGRAM (arm P16, the calls' own times)
    const table_send = 1100;
    const wkv = 4300;
    const wkv_send = 3700;
};

/// What must run in the members' order: the host's tables and ids; the slot's rows, rings and carries.
const Order = packed struct { host: bool = false, state: bool = false };

const Item = struct {
    /// one call that sends, or a part of the main stream's
    cs: []const Call,
    sends: bool,
    time: u64 = 0,
    order: Order = .{},
    /// among parts that could start together the lowest goes first: what sends soon, the attention, what nobody waits for
    rank: u8 = 0,
};

/// One value in a travelling buffer: the items from its first writer to its last reader.
const Life = struct { kind: usize, from: usize, to: usize, copy: ?u1 = null };

const Member = struct {
    rows: u64,
    items: []Item,
    lives: []Life,
    at: usize = 0,
    /// its last exchange: number in the side stream's order, and when it arrives
    sent: u64 = 0,
    arrives: u64 = 0,
};

/// What an exchange does with its argument `i`: it sends it, or a value of its own lands there. `.neither`: the layer's number,
/// and the gathered projection, which stands where this rank's half was.
fn way(c: Call, i: usize) enum { goes, lands, neither } {
    if (isTable(c)) return if (i == 0) .lands else .neither; // what it sends is the host's
    if (isWkvGather(c)) return if (i == 0) .goes else if (i == 1) .lands else .neither;
    return if (i == 0 or (i == 4 and eql(u8, c.name, "glue.mhc_gather_out"))) .goes else .lands;
}

fn sends(c: Call, engram: bool) bool {
    if (calls.isExchange(c)) return true;
    if (engram and (isTable(c) or isWkvGather(c))) return true;
    for ([_][]const u8{ "glue.mhc_swap", "glue.mhc_gather_out", "glue.own_gather" }) |n| if (c.glue and eql(u8, c.name, n)) return true;
    return false;
}

/// This rank's heads' rows of an Engram table into its first argument, the peer's beside them.
fn isTable(c: Call) bool {
    return c.glue and eql(u8, c.name, "glue.engram_rows");
}

/// Both ranks' halves of the wkv projection together in the buffer this rank's half was written to.
fn isWkvGather(c: Call) bool {
    return c.glue and eql(u8, c.name, "glue.engram_wkv_gather");
}

/// Whether step `c` exchanges on the main stream itself (the tokens' embedding, the Engram tables' halves, the last rows,
/// and TF_DSV41_INDEX_TP_SHARD's gather of the selected keys inside a source layer's attention).
fn sendsItself(c: Call) bool {
    return inHostOrder(c) or (c.glue and eql(u8, c.name, "glue.select_gather"));
}

/// The steps the host's tables and ids pass through member by member.
fn inHostOrder(c: Call) bool {
    return c.glue and (eql(u8, c.name, "glue.embed") or eql(u8, c.name, "glue.mhc_sync_tail") or std.mem.startsWith(u8, c.name, "glue.engram_"));
}

fn isCarry(c: Call) bool {
    return c.glue and eql(u8, c.name, "glue.copy_rows");
}

fn touches(c: Call, role: []const u8) bool {
    for (c.args) |x| if (names(x.arg, role)) return true;
    return false;
}

fn names(x: calls.Arg, role: []const u8) bool {
    return switch (x) {
        .t, .opaque_table => |t| t.role == .buf and eql(u8, t.role.buf, role),
        .list => |l| for (l) |y| {
            if (names(y, role)) break true;
        } else false,
        else => false,
    };
}

/// Whether the part routes its own rows (its time then holds the rotation's, as the round-one profile had it).
fn routed(cs: []const Call) bool {
    for (cs) |c| if (std.mem.startsWith(u8, c.name, "tf_dsv41_router_gemv_v2.")) return true;
    return false;
}

fn part(cs: []const Call, last: bool, engram: bool) Item {
    var p: Item = .{ .cs = cs, .sends = false };
    for (cs) |c| {
        if (std.mem.startsWith(u8, c.name, "tf_dsv41_mhc_pf_v1.") or eql(u8, c.name, "_site")) p.time += cost.site;
        // TF_DSV41_ROUTER_OWN: half the rows, at the site; the last part then has the rotation alone
        if (std.mem.startsWith(u8, c.name, "tf_dsv41_router_gemv_v2.")) p.time += if (touches(c, "L.mhc.routes")) cost.route / 2 else cost.route;
        if (eql(u8, c.name, "tf_dsv41_x3gm_v1.rot") and !routed(cs)) p.time += cost.rotate;
        if (inHostOrder(c)) p.order.host = true;
        if (isTable(c)) p.time += cost.table;
        if (engram and std.mem.startsWith(u8, c.name, "tf_dsv41_plain_bf16.") and touches(c, "L.engram.kv")) p.time += cost.wkv;
        for ([_][]const u8{ "_kv_store", "_index_k", "_pool_norm", "glue.stage_in", "glue.stage_out", "glue.proj_carry", "glue.ced_stash", "glue.copy_rows" }) |n| {
            if (eql(u8, c.name, n)) p.order.state = true;
        }
    }
    if (p.order.state) p.time += cost.attention;
    p.rank = if (last) 3 else if (p.order.state) 2 else 1;
    return p;
}

/// One member's calls of a layer as items, and the lives of its travelling buffers.
fn member(a: std.mem.Allocator, all: []const Call, rows: i64, engram: bool) !Member {
    var cs = all;
    // the ratio-2 carry to the next member copies what the attention's part projected: it belongs behind it
    if (isCarry(all[all.len - 1])) {
        const c = all[all.len - 1];
        const from = c.args[0].arg.t.role.buf;
        var i = all.len - 1;
        while (i > 0 and !touches(all[i - 1], from)) i -= 1;
        if (i == 0) return error.Unsupported;
        const moved = try a.alloc(Call, all.len);
        @memcpy(moved[0..i], all[0..i]);
        moved[i] = c;
        @memcpy(moved[i + 1 ..], all[i .. all.len - 1]);
        cs = moved;
    }
    var items: std.ArrayList(Item) = .empty;
    var from: usize = 0;
    for (cs, 0..) |c, i| if (sends(c, engram)) {
        if (i > from) try items.append(a, part(cs[from..i], false, engram));
        // the tables' rows are read on the host as the call is issued: in the members' order
        try items.append(a, .{ .cs = cs[i .. i + 1], .sends = true, .order = .{ .host = isTable(c) } });
        from = i + 1;
    };
    if (from == cs.len) return error.Unsupported; // somebody reads the last exchange in this layer
    try items.append(a, part(cs[from..], true, engram));
    return .{ .rows = @intCast(rows), .items = items.items, .lives = try lives(a, items.items, engram) };
}

/// A travelling value begins at the exchange that receives it or the part before the exchange that sends it, and ends at
/// the last item that names its buffer before the next begins; a buffer one part uses up lives in that part.
fn lives(a: std.mem.Allocator, items: []const Item, engram: bool) ![]Life {
    var out: std.ArrayList(Life) = .empty;
    for (kinds[0..if (engram) kinds.len else kinds.len - engram_kinds], 0..) |k, ki| for (k.roles) |role| {
        const begins = try a.alloc(bool, items.len);
        @memset(begins, false);
        for (items, 0..) |x, i| if (x.sends) {
            var goes = false;
            for (x.cs[0].args, 0..) |y, k_arg| if (names(y.arg, role)) switch (way(x.cs[0], k_arg)) {
                .goes => goes = true,
                .lands => begins[i] = true,
                .neither => {},
            };
            if (goes) {
                var j = i;
                while (j > 0) {
                    j -= 1;
                    if (!items[j].sends and named(items[j], role)) break;
                } else return error.Unsupported; // sent, but written in another layer
                begins[j] = true;
            }
        };
        var live: ?usize = null;
        for (items, 0..) |x, i| {
            if (begins[i]) {
                live = out.items.len;
                try out.append(a, .{ .kind = ki, .from = i, .to = i });
            } else if (named(x, role)) {
                if (live) |l| out.items[l].to = i else try out.append(a, .{ .kind = ki, .from = i, .to = i });
            }
        }
    };
    return out.items;
}

fn named(x: Item, role: []const u8) bool {
    for (x.cs) |c| if (touches(c, role)) return true;
    return false;
}

const Layer = struct {
    a: std.mem.Allocator,
    out: *std.ArrayList(Call),
    members: []Member,
    /// who holds a copy: null nobody, else until when (`busy`: its end is not emitted yet)
    copies: [kinds.len][2]Copy = @splat(@splat(.{})),
    now: u64 = 0,
    link: u64 = 0,
    /// exchanges sent, and up to which the main stream has waited
    sent: u64 = 0,
    waited: u64 = 0,
    open: bool = false,
    engram: bool,

    const busy = std.math.maxInt(u64);
    /// `side`: the exchange that reads it last (0: the main stream does), which its next writer there waits for
    const Copy = struct { until: u64 = 0, side: u64 = 0 };

    /// A free copy for every life of `m` that begins at its next item, or false with nothing taken.
    fn take(l: *Layer, m: *Member) bool {
        const before = l.copies;
        for (m.lives) |*v| if (v.from == m.at) {
            v.copy = for (l.copies[v.kind], 0..) |c, i| {
                if (c.until <= l.now) break @intCast(i);
            } else {
                l.copies = before;
                return false;
            };
            l.copies[v.kind][v.copy.?].until = busy;
        };
        return true;
    }

    fn free(l: *Layer, m: *Member) bool {
        const before = l.copies;
        defer l.copies = before;
        return l.take(m);
    }

    /// The copies whose last reader is `m`'s item at `i`, done at `when`.
    fn give(l: *Layer, m: *const Member, i: usize, when: u64, side: u64) void {
        for (m.lives) |v| if (v.to == i) {
            l.copies[v.kind][v.copy.?] = .{ .until = when, .side = side };
        };
    }

    fn send(l: *Layer, m: *Member) !void {
        const x = m.items[m.at];
        const time: u64 = if (calls.isExchange(x.cs[0])) cost.whole else if (isTable(x.cs[0])) cost.table_send else if (isWkvGather(x.cs[0])) cost.wkv_send else cost.half;
        var c = try l.placed(m, x.cs[0]);
        c.fork = true;
        c.side = true;
        c.mark = @intCast(l.sent % max_marks + 1);
        l.sent += 1;
        l.open = true;
        l.link = @max(l.link, l.now) + time * m.rows / 2048;
        m.sent = l.sent;
        m.arrives = l.link;
        l.give(m, m.at, l.link, l.sent);
        m.at += 1;
        try l.out.append(l.a, c);
    }

    fn run(l: *Layer, m: *Member) !void {
        const x = m.items[m.at];
        // the exchange this part reads, and those that read what it writes over
        var need = m.sent;
        for (m.lives) |v| if (v.from == m.at) {
            need = @max(need, l.copies[v.kind][v.copy.?].side);
        };
        l.now = @max(l.now, m.arrives);
        for (x.cs, 0..) |c, i| {
            var y = try l.placed(m, c);
            if (l.open and sendsItself(c)) {
                y.join = true;
                l.open = false;
                l.waited = l.sent;
                l.now = @max(l.now, l.link);
            } else if (i == 0 and need > l.waited) {
                // a mark older than the last eight is written over: the oldest left stands for it
                l.waited = @max(need, l.sent -| (max_marks - 1));
                y.wait = @intCast((l.waited - 1) % max_marks + 1);
            }
            try l.out.append(l.a, y);
        }
        l.now += x.time * m.rows / 2048;
        l.give(m, m.at, l.now, 0);
        m.at += 1;
    }

    /// `c` with its travelling buffers in the copies member `m` holds at its next item.
    fn placed(l: *Layer, m: *const Member, c: Call) !Call {
        var x = c;
        const args = try l.a.dupe(calls.Named, c.args);
        for (args) |*y| y.arg = try l.moved(m, y.arg);
        x.args = args;
        return x;
    }

    fn moved(l: *Layer, m: *const Member, x: calls.Arg) !calls.Arg {
        switch (x) {
            .t, .opaque_table => |t| {
                if (t.role != .buf) return x;
                const k = for (kinds[0..if (l.engram) kinds.len else kinds.len - engram_kinds], 0..) |k, i| {
                    if (for (k.roles) |r| {
                        if (eql(u8, r, t.role.buf)) break true;
                    } else false) break i;
                } else return x;
                const v = for (m.lives) |v| {
                    if (v.kind == k and v.from <= m.at and m.at <= v.to and lifeOf(m, v, t.role.buf)) break v;
                } else return error.Unsupported;
                var u = t;
                u.role = .{ .buf = kinds[k].copies[v.copy.?] };
                return if (x == .t) .{ .t = u } else .{ .opaque_table = u };
            },
            .list => |xs| {
                const out = try l.a.alloc(calls.Arg, xs.len);
                for (xs, out) |y, *z| z.* = try l.moved(m, y);
                return .{ .list = out };
            },
            else => return x,
        }
    }

    /// A kind of two roles has lives of both: the one whose first item names `role`.
    fn lifeOf(m: *const Member, v: Life, role: []const u8) bool {
        return named(m.items[v.from], role);
    }

    /// Whether `m`'s next part may run as far as the members before it go.
    fn inOrder(l: *const Layer, i: usize) bool {
        const o = l.members[i].items[l.members[i].at].order;
        for (l.members[0..i]) |p| for (p.items[p.at..]) |x| if ((o.host and x.order.host) or (o.state and x.order.state)) return false;
        return true;
    }

    fn emit(l: *Layer) !void {
        while (true) {
            for (l.members, 0..) |*m, i| while (m.at < m.items.len and m.items[m.at].sends and l.inOrder(i) and l.take(m)) try l.send(m);
            var best: ?usize = null;
            var key: [2]u64 = undefined;
            var left = false;
            for (l.members, 0..) |*m, i| if (m.at < m.items.len) {
                left = true;
                if (m.items[m.at].sends or !l.inOrder(i) or !l.free(m)) continue;
                const k = [2]u64{ @max(l.now, m.arrives), m.items[m.at].rank };
                if (best == null or k[0] < key[0] or (k[0] == key[0] and k[1] < key[1])) {
                    best = i;
                    key = k;
                }
            };
            if (!left) break;
            if (best) |i| {
                const m = &l.members[i];
                std.debug.assert(l.take(m));
                try l.run(m);
                continue;
            }
            // every copy is held: on to the first that an exchange gives back
            var next: u64 = busy;
            for (l.copies) |k| for (k) |c| if (c.until > l.now) {
                next = @min(next, c.until);
            };
            if (next == busy) return error.Unsupported;
            l.now = next;
        }
        // the layer's last wait is for everything it sent: from there on nothing is on its way
        if (!l.open) return;
        if (l.waited != l.sent) return error.Unsupported;
        var i = l.out.items.len;
        while (i > 0) {
            i -= 1;
            const c = &l.out.items[i];
            if (c.wait > 0) {
                c.wait = 0;
                c.join = true;
                return;
            }
        }
        return error.Unsupported;
    }
};

/// The group's program `cs` of segments of `rows` with its exchanges hidden; `engram`: the Engram layers' two as well.
pub fn hide(a: std.mem.Allocator, cs: []const Call, rows: []const i64, engram: bool) ![]Call {
    var out: std.ArrayList(Call) = .empty;
    var at: usize = 0;
    while (at < cs.len) {
        const begin = cs[at].begin;
        var end = at + 1;
        while (end < cs.len and cs[end].begin == .none) end += 1;
        // each member's calls in turn, then the experts and the combines (they start over at member 0)
        const members = try a.alloc(Member, rows.len);
        var i = at;
        for (members, 0..) |*m, k| {
            const from = i;
            while (i < end and cs[i].member == k) i += 1;
            if (i == from) return error.Unsupported;
            m.* = try member(a, cs[from..i], rows[k], engram);
        }
        const first = out.items.len;
        var l: Layer = .{ .a = a, .out = &out, .members = members, .engram = engram };
        try l.emit();
        for (out.items[first..]) |*c| c.begin = .none;
        out.items[first].begin = begin;
        try out.appendSlice(a, cs[i..end]);
        at = end;
    }
    return out.items;
}
