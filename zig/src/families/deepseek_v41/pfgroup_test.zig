//! Host tests of TF_DSV41_PF_GROUP: the group's program leaves what its segments leave one after another.
const std = @import("std");
const testing = std.testing;
const block = @import("block.zig");
const buffers = @import("buffers.zig");
const calls = @import("block_calls.zig");
const bp = @import("block_prefill.zig");
const group = @import("block_prefill_group.zig");
const check = @import("calls_check.zig");
const ced = @import("ced.zig");
const fp = @import("forward_prefill.zig");
const fg = @import("forward_prefill_group.zig");
const pk = @import("serve_knobs.zig");
const Config = @import("config.zig").Config;

pub fn widths(a: std.mem.Allocator) !block.Widths {
    var w: block.Widths = .{};
    try check.parseDense(a, &w, @embedFile("fixtures/dense-k2.txt"));
    try check.parseExperts(a, &w, @embedFile("fixtures/expert-k2.txt"));
    // the routed experts' widths, as the loaded weights give them: 3 and 4 bits present
    for (0..40) |L| try w.gm.put(a, @intCast(L), .{ (1 << 6) | (1 << 8), (1 << 6) | (1 << 8) });
    // our weights keep Engram's projection as floats (the start's log: "L1.engram.wkv.plain"), the fixture's do not: only so does
    // TF_DSV41_ENGRAM_WKV_SHARD cut it in halves
    for ([_][]const u8{ "L1.engram.wkv", "L14.engram.wkv" }) |name| (w.dense.getPtr(name) orelse return error.TestUnexpectedResult).* = 0;
    return w;
}

/// CED's encoder: layers 0 .. 20 (20's site and compressor).
pub const enc = blk: {
    var x: [21]u32 = undefined;
    for (&x, 0..) |*l, i| l.* = i;
    break :blk x;
};

/// The live server's settings of 2026-12-24 as far as the emitter reads them: fused dense
/// projections, the paged KV pool, deferred coefficients, at a context where the index selection streams.
pub const served: block.Options = .{ .limit = limit, .rope_rows = limit + 2048, .gm_v2 = .one, .branches = true, .r1 = true, .mhc_defer = true, .coef_late = true, .mhc_proj_defer = 14, .mhc_proj_min_rows = 2, .router_group_rot = true, .x3ld_epi = true, .kv_norm_store = true, .index_bound = true, .engram_wkv_shard = true, .expert_topp = 0.85, .index_budget = 64 << 20, .taps = true, .mhc_site_rows = 512, .stream_rb = 2, .cuda_fuse_dec = true, .pfd = &pfd, .pool = .{ .comp_pages = pages + 1, .ik_pages = pages + 1, .pts = pages } };
const limit: i64 = 1 << 20;
const pages = @divExact(limit, block.Pool.page);
const pfd: @import("knob_types.zig").PfDense = .{};

// -- a machine that runs a program on values, not numbers -----------------------------------------------------------

/// What each call writes: argument places (`w`) and places it both reads and writes (`rw`); every other tensor is read.
/// `fresh_unless`: an `rw` place is written without being read unless it names the same buffer as this one.
/// `idle`: places that name the call's own output when they are switched off. Written down from the kernels' own headers.
/// `spare`: workspaces a call that rotates its own rows names and does not touch; `spare_from`: the arguments such a call has at least.
const Effect = struct { name: []const u8, w: []const usize = &.{}, rw: []const usize = &.{}, idle: []const usize = &.{}, fresh_unless: ?usize = null, spare: []const usize = &.{}, spare_from: usize = 0 };
const effects = [_]Effect{
    .{ .name = "glue.positions", .w = &.{ 0, 1, 2 } },
    .{ .name = "glue.embed", .w = &.{ 0, 1 } },
    .{ .name = "tf_dsv41_mhc_pf_v1.run", .w = &.{ 7, 8, 9 }, .rw = &.{1} },
    .{ .name = "_finish_k", .w = &.{ 3, 4, 5, 8 } },
    // XOUT holds the old streams only where it is X itself
    .{ .name = "_site", .rw = &.{2}, .fresh_unless = 0 },
    .{ .name = "tensorfold_exl3_linear_v4.rot_in", .w = &.{2} },
    .{ .name = "tensorfold_exl3_linear_v4.unpack", .w = &.{1} },
    .{ .name = "tf_dsv41_dense3_v1.unpack", .w = &.{1} },
    .{ .name = "_gemm", .w = &.{5} },
    // TF_DSV41_PF_DENSE=fused, and TF_DSV41_PF_DENSE_JOIN: two products of the same rows; SwiGLU inside w2
    .{ .name = "tf_dsv41_pfdense_v1.gemm", .w = &.{6}, .spare = &.{0}, .spare_from = 13 },
    .{ .name = "tf_dsv41_pfdense_v1.pair", .w = &.{ 6, 15 }, .spare = &.{1} },
    .{ .name = "tf_dsv41_pfdense_v1.swiglu_gemm", .w = &.{8}, .spare = &.{2} },
    // TF_DSV41_PF_DENSE_PLAIN: one or two products of the same rows on copies of the weights
    .{ .name = "tf_dsv41_pfplain_v1.gemm", .w = &.{3} },
    .{ .name = "tf_dsv41_pfplain_v1.pair", .w = &.{ 3, 6 } },
    .{ .name = "_rms2", .w = &.{ 3, 10 } },
    .{ .name = "_rope", .w = &.{3} },
    // the ring's rows outside [start - W + 1, end) are read by nobody: the window before the rows comes in here, the rows by _kv_store
    .{ .name = "glue.stage_in", .w = &.{ 0, 1 } },
    .{ .name = "glue.stage_out", .rw = &.{ 0, 1 } },
    .{ .name = "_kv_store", .rw = &.{ 4, 5 } },
    .{ .name = "_fused", .w = &.{17} },
    // TF_DSV41_ATTN_PF_CUDA, _RMS2_CUDA, _PF_X8: the attention, its two norms, the attention with its output in 8 bits and the products of it
    .{ .name = "tf_dsv41_attn_cuda_v1.pf", .w = &.{12} },
    .{ .name = "tf_dsv41_attn_cuda_v1.rms2", .w = &.{ 2, 6 } },
    .{ .name = "tf_dsv41_attn_cuda_v1.pf_x8", .w = &.{ 12, 17 } },
    .{ .name = "tf_dsv41_pfdense_v1.gemm_x8", .w = &.{6} },
    .{ .name = "glue.exchange", .w = &.{1} },
    .{ .name = "tf_dsv41_router_gemv_v2.route", .w = &.{ 3, 4, 5, 6 } },
    .{ .name = "tf_dsv41_router_gemv_v2.route_guard", .w = &.{ 3, 4, 5, 6 } },
    .{ .name = "glue.gm_picks", .w = &.{ 2, 3 } },
    .{ .name = "tf_dsv41_x3gm_v1.rot", .w = &.{ 5, 6, 11, 12 } },
    .{ .name = "glue.swiglu", .w = &.{2} },
    .{ .name = "tensorfold_exl3_experts_v1.combine_add", .w = &.{3} },
    .{ .name = "glue.engram_rows", .w = &.{0} },
    // TF_DSV41_ENGRAM_WKV_SHARD: this rank's half of the projection, then both halves in its place
    .{ .name = "tf_dsv41_plain_bf16.gemm", .w = &.{2} },
    .{ .name = "glue.engram_wkv_gather", .w = &.{ 1, 2 } },
    .{ .name = "tf_dsv41_glue_v1.engram_fuse_dec", .rw = &.{0} },
    .{ .name = "glue.proj", .w = &.{2} },
    .{ .name = "tf_dsv41_plain_bf16.gemm_f32", .w = &.{2} },
    .{ .name = "glue.proj_carry", .w = &.{2} },
    .{ .name = "glue.zeros", .w = &.{0} },
    .{ .name = "glue.trace" },
    .{ .name = "_pool_norm", .rw = &.{3} },
    .{ .name = "_index_k", .rw = &.{5} },
    // KEYS without GATHER is the scores' own buffer
    .{ .name = "_scores", .w = &.{4}, .idle = &.{6} },
    .{ .name = "_keys", .w = &.{2} },
    .{ .name = "glue.topk", .w = &.{1} },
    .{ .name = "glue.counts", .w = &.{1} },
    .{ .name = "glue.block_pos", .w = &.{0} },
    .{ .name = "_stream_rb2", .w = &.{6} },
    .{ .name = "glue.stream_merge", .w = &.{ 1, 3 } },
    .{ .name = "glue.copy_rows", .w = &.{1} },
    .{ .name = "glue.ced_stash", .rw = &.{ 5, 6, 7, 8, 9 } },
    // TF_DSV41_MHC_PF_FUSED / _SPLIT, TF_DSV41_PF_ATTN_OWN
    .{ .name = "tf_dsv41_mhc_pf_v1.fused", .w = &.{ 11, 12, 13, 14, 15 }, .rw = &.{1} },
    .{ .name = "tf_dsv41_mhc_pf_v1.post", .rw = &.{1} },
    .{ .name = "glue.mhc_swap", .w = &.{1} },
    // 5, 6: TF_DSV41_ROUTER_OWN, the picks and weights of both ranks' rows
    .{ .name = "glue.mhc_gather_out", .w = &.{ 1, 2, 5, 6 } },
    .{ .name = "glue.own_gather", .w = &.{ 1, 2 } },
    // TF_DSV41_INDEX_TP_SHARD: every rank's rows of a selection, the last rank's share padded
    .{ .name = "glue.select_gather", .w = &.{1} },
    .{ .name = "glue.mhc_sync_tail", .w = &.{ 4, 5 }, .rw = &.{ 0, 1, 2, 3 } },
};

const Span = struct { a: i64, b: i64, v: u64 };

/// One argument a call read: which call, which argument, under what name, and the value.
pub const Seen = struct { member: usize, name: []const u8, arg: usize, role: []const u8, v: u64 };

/// One segment as the machine sees it: where it starts and what a host step reads for it.
pub const Where = struct { start: i64, n: i64, member: usize = 0 };

pub const Machine = struct {
    a: std.mem.Allocator,
    /// a role's bytes as spans of values; bytes never written are the role's name itself
    mem: std.StringHashMapUnmanaged(std.ArrayList(Span)) = .empty,
    /// a KV source's rows and keys: (first position, value) of each store; a reader sees the stores before its own end
    stores: std.StringHashMapUnmanaged(std.ArrayList(Span)) = .empty,
    /// the picks a plan was made of
    planned: ?u64 = null,
    /// each member's last rotation: what its two scale tensors must hold when the experts read them (the 8-bit form)
    scales: [group.max_members]u64 = @splat(0),
    rounds: u64 = 0,
    rank: u32 = 0,
    /// the roles the writing programs use, where a test knows them (turns_roles_test.zig); null: every one that is not named apart
    used: ?*const std.StringArrayHashMapUnmanaged(void) = null,
    /// what every call but the routed experts' read, a member's in its order
    log: std.ArrayList(Seen) = .empty,

    fn source(r: []const u8) bool {
        for ([_][]const u8{ "s.kv.comp.L", "s.kv.ik.L" }) |p| if (std.mem.startsWith(u8, r, p)) return true;
        if (!std.mem.startsWith(u8, r, "s.L")) return false;
        for ([_][]const u8{ ".comp.v", ".comp.s", ".ik" }) |s| if (std.mem.endsWith(u8, r, s)) return true;
        return false;
    }

    /// The value of bytes [a, b) of role `r`, as the segment at `at` reads them.
    fn read(m: *Machine, r: []const u8, a: i64, b: i64, at: Where) u64 {
        return m.readIn(r, a, b, at, 1);
    }

    /// `grain`: what a place counts (2 for one-byte values that stand for two-byte ones)
    fn readIn(m: *Machine, r: []const u8, a: i64, b: i64, at: Where, grain: i64) u64 {
        var h = std.hash.Wyhash.init(1);
        if (source(r)) {
            if (m.stores.get(r)) |l| for (l.items) |s| if (s.a < at.start + at.n) h.update(std.mem.asBytes(&s.v));
            return h.final();
        }
        var from = a;
        if (m.mem.get(r)) |l| for (l.items) |s| {
            if (s.b <= from or s.a >= b) continue;
            if (s.a > from) hole(&h, (from - a) * grain, (s.a - a) * grain);
            h.update(std.mem.asBytes(&[_]i64{ (@max(s.a, a) - a) * grain, (@min(s.b, b) - a) * grain, (from - s.a) * grain }));
            h.update(std.mem.asBytes(&s.v));
            from = @min(s.b, b);
        };
        if (from < b) hole(&h, (from - a) * grain, (b - a) * grain);
        return h.final();
    }

    fn hole(h: *std.hash.Wyhash, a: i64, b: i64) void {
        h.update("never written");
        h.update(std.mem.asBytes(&[_]i64{ a, b }));
    }

    fn write(m: *Machine, r: []const u8, a: i64, b: i64, v: u64, at: Where) !void {
        if (source(r)) {
            const g = try m.stores.getOrPutValue(m.a, r, .empty);
            for (g.value_ptr.items) |*s| if (s.a == at.start) {
                s.v = v;
                return;
            };
            return g.value_ptr.append(m.a, .{ .a = at.start, .b = at.start + at.n, .v = v });
        }
        const g = try m.mem.getOrPutValue(m.a, r, .empty);
        var out: std.ArrayList(Span) = .empty;
        for (g.value_ptr.items) |s| {
            // what is left of an overwritten span keeps a value of its own place
            if (s.a < a) try out.append(m.a, .{ .a = s.a, .b = @min(s.b, a), .v = s.v });
            if (s.b > b) try out.append(m.a, .{ .a = @max(s.a, b), .b = s.b, .v = s.v });
        }
        try out.append(m.a, .{ .a = a, .b = b, .v = v });
        std.mem.sort(Span, out.items, {}, struct {
            fn less(_: void, x: Span, y: Span) bool {
                return x.a < y.a;
            }
        }.less);
        g.value_ptr.* = out;
    }

    /// The fused projection that rotates its own input (arguments 11 and 12): the rotated copy, argument 0, is not read.
    const rotates: Effect = .{ .name = "tf_dsv41_pfdense_v1.gemm", .w = &.{ 0, 6 } };

    fn effectOf(c: *const calls.Call) !Effect {
        if (c.args.len > 11 and std.mem.eql(u8, c.name, rotates.name)) return rotates;
        return effect(c.name);
    }

    fn effect(name: []const u8) !Effect {
        for (effects) |e| if (std.mem.eql(u8, e.name, name)) return e;
        std.debug.print("no effect written down for {s}\n", .{name});
        return error.UnknownCall;
    }

    fn carries(c: *const calls.Call) bool {
        return std.mem.eql(u8, c.name, "glue.copy_rows") and std.mem.endsWith(u8, c.args[1].arg.t.role.buf, ".carry");
    }

    fn same(x: calls.Tensor, y: calls.Tensor) bool {
        return x.offset == y.offset and std.mem.eql(u8, x.role.buf, y.role.buf);
    }

    fn has(l: []const usize, i: usize) bool {
        return std.mem.indexOfScalar(usize, l, i) != null;
    }

    /// Runs `c` for the segment at `at`; `parts`: the segments whose rows an expert call holds, in order.
    pub fn run(m: *Machine, c: *const calls.Call, at: Where, parts: []const Where) !void {
        if (std.mem.eql(u8, c.name, "glue.gm_ticket")) return;
        if (std.mem.eql(u8, c.name, "glue.gm_plan")) {
            const p = c.args[0].arg.t;
            m.planned = m.read(p.role.buf, p.offset, @intCast(buffers.extent(p)), at);
            return;
        }
        if (std.mem.eql(u8, c.name, "tf_dsv41_x3gm_v1.gateup2")) return m.experts(c, &.{ 0, 1 }, &.{ 22, 23 }, 14, parts);
        if (std.mem.eql(u8, c.name, "tf_dsv41_x3gm_v1.down2")) return m.experts(c, &.{0}, &.{}, 10, parts);
        const e = try effectOf(c);
        var h = std.hash.Wyhash.init(0);
        h.update(c.name);
        // what the host gives a step beside its arguments: the segment's ids and place
        if (c.glue) h.update(std.mem.asBytes(&[_]i64{ at.start, at.n }));
        for (c.args, 0..) |x, i| switch (x.arg) {
            .i => |v| h.update(std.mem.asBytes(&v)),
            .f => |v| h.update(std.mem.asBytes(&v)),
            .b => |v| h.update(std.mem.asBytes(&v)),
            .t => |t| if (!has(e.w, i) and !(has(e.spare, i) and c.args.len >= e.spare_from) and !(has(e.idle, i) and same(t, c.args[e.w[0]].arg.t)) and
                !(e.fresh_unless != null and has(e.rw, i) and !same(t, c.args[e.fresh_unless.?].arg.t))) switch (t.role) {
                .weight => |w| h.update(w),
                .buf => |r| if (buffers.extent(t) > 0) {
                    // halves that differ by a row travel padded to the larger: the receiver drops the padding
                    const pads = i == 0 and (std.mem.eql(u8, c.name, "glue.mhc_gather_out") or std.mem.eql(u8, c.name, "glue.own_gather"));
                    const row = t.stride[0] * @as(i64, @intCast(buffers.dtSize(t.dt)));
                    const upto = if (pads) @import("mhc_split.zig").Cut.of(at.n).rows(m.rank) * row else if (i == 0 and std.mem.eql(u8, c.name, "glue.select_gather")) blk: {
                        const share = @import("block_prefill_select.zig").Shard.of(at.n, 2, m.rank).?;
                        break :blk (share.hi - share.lo) * row;
                    } else @as(i64, @intCast(buffers.extent(t)));
                    // this rank's picks, then its weights, each padded to the larger half (block_prefill_moe.routeOwn)
                    const two = i == 4 and std.mem.eql(u8, c.name, "glue.mhc_gather_out");
                    const own = @import("mhc_split.zig").Cut.of(at.n).rows(m.rank) * t.shape[t.shape.len - 1] * 4;
                    const v = if (two) m.read(r, t.offset, own, at) ^ std.math.rotl(u64, m.read(r, t.offset + @divExact(upto, 2), own, at), 1) else m.read(r, t.offset, upto, at);
                    h.update(std.mem.asBytes(&v));
                    // a carry's copy stands at the commit in the one and in the layer in the other: the next member's read of it is compared
                    if (!carries(c)) try m.log.append(m.a, .{ .member = at.member, .name = c.name, .arg = i, .role = r, .v = v });
                },
                .empty => {},
            },
            else => {},
        };
        const v = h.final();
        if (std.mem.eql(u8, c.name, "tf_dsv41_x3gm_v1.rot") and c.member < group.max_members) m.scales[c.member] = v;
        for (c.args, 0..) |x, i| if (x.arg == .t and x.arg.t.role == .buf and (has(e.w, i) or has(e.rw, i)) and buffers.extent(x.arg.t) > 0) {
            const t = x.arg.t;
            try m.write(t.role.buf, t.offset, @intCast(buffers.extent(t)), std.hash.Wyhash.hash(i, std.mem.asBytes(&v)), at);
        };
    }

    /// An expert kernel: a pair's output is of its own inputs and its own pick, whatever pairs lie beside it. `scales`: the
    /// 8-bit inputs' scales (a segment alone has them in the inputs' buffer): each member's as its own rotation left them.
    fn experts(m: *Machine, c: *const calls.Call, in: []const usize, scales: []const usize, out: usize, parts: []const Where) !void {
        const pick = c.args[if (out == 14) 5 else 3].arg.t; // the plan's order: every pair of the call, once
        var rows: i64 = 0;
        for (parts) |p| rows += p.n;
        const topk = @divExact(pick.shape[0], rows);
        try testing.expectEqual(pick.shape[0], c.args[out].arg.t.shape[0]);
        var first: i64 = 0;
        for (parts, 0..) |p, k| {
            for (scales, 0..) |i, j| if (i < c.args.len) {
                const s = pairs(c.args[i].arg.t, first * topk, p.n * topk);
                var one: Machine = .{ .a = m.a };
                try one.write(s.role.buf, s.offset, @intCast(buffers.extent(s)), std.hash.Wyhash.hash(11 + j, std.mem.asBytes(&m.scales[k])), p);
                if (one.read(s.role.buf, s.offset, @intCast(buffers.extent(s)), p) != m.read(s.role.buf, s.offset, @intCast(buffers.extent(s)), p)) return error.WrongScales;
            };
            var h = std.hash.Wyhash.init(out);
            for (c.args) |x| if (x.arg == .t and x.arg.t.role == .weight) h.update(x.arg.t.role.weight);
            for (in) |i| if (i < c.args.len) {
                const s = pairs(c.args[i].arg.t, first * topk, p.n * topk);
                h.update(std.mem.asBytes(&m.readIn(s.role.buf, s.offset, @intCast(buffers.extent(s)), p, if (s.dt == .i8) 2 else 1)));
            };
            const o = pairs(c.args[out].arg.t, first * topk, p.n * topk);
            try m.write(o.role.buf, o.offset, @intCast(buffers.extent(o)), h.final(), p);
            first += p.n;
        }
    }

    fn pairs(t: calls.Tensor, first: i64, n: i64) calls.Tensor {
        var x = t;
        x.offset += first * t.stride[0] * @as(i64, @intCast(buffers.dtSize(t.dt)));
        x.shape = if (t.shape.len == 1) &.{0} else t.shape;
        return .{ .role = t.role, .dt = t.dt, .shape = shape2(t, n), .stride = t.stride, .offset = x.offset };
    }

    threadlocal var shapes: [2]i64 = undefined; // turns_sched_test.zig runs a machine a thread
    fn shape2(t: calls.Tensor, n: i64) []const i64 {
        shapes[0] = n;
        if (t.shape.len > 1) shapes[1] = t.shape[1];
        return shapes[0..t.shape.len];
    }

    fn scratch(r: []const u8) bool {
        for (bp.own_scratch) |p| if (std.mem.startsWith(u8, r, p)) return true;
        return false;
    }

    /// Other slots' writing rounds: they write over every role that is not this slot's state or the group's workspace.
    pub fn round(m: *Machine) !void {
        m.rounds += 1;
        var it = m.mem.iterator();
        while (it.next()) |x| {
            const r = x.key_ptr.*;
            if (std.mem.indexOfScalar(u8, r, '~') != null) continue;
            if (std.mem.startsWith(u8, r, "s.") and !scratch(r)) continue;
            if (m.used) |u| if (!u.contains(r)) continue;
            x.value_ptr.clearRetainingCapacity();
            try x.value_ptr.append(m.a, .{ .a = 0, .b = 1 << 40, .v = std.hash.Wyhash.hash(m.rounds, "another slot's") });
        }
    }

    /// The slot's state after `n` rows: every "s." role but scratch, KV and index rows with it.
    pub fn left(m: *Machine, end: i64) !u64 {
        var names: std.ArrayList([]const u8) = .empty;
        var it = m.mem.keyIterator();
        while (it.next()) |k| if (std.mem.startsWith(u8, k.*, "s.") and !scratch(k.*) and std.mem.indexOfScalar(u8, k.*, '~') == null) try names.append(m.a, k.*);
        var is = m.stores.keyIterator();
        while (is.next()) |k| try names.append(m.a, k.*);
        std.mem.sort([]const u8, names.items, {}, struct {
            fn less(_: void, x: []const u8, y: []const u8) bool {
                return std.mem.lessThan(u8, x, y);
            }
        }.less);
        var h = std.hash.Wyhash.init(7);
        for (names.items) |r| {
            h.update(r);
            h.update(std.mem.asBytes(&m.read(r, 0, 1 << 40, .{ .start = 0, .n = end })));
        }
        return h.final();
    }
};

/// The commit's part a next segment reads: the ratio-2 carries (forward_prefill_finish.commitRoles).
pub fn commit(m: *Machine, comptime pre: []const u8, at: Where) !void {
    const cfg: Config = .{};
    const row: i64 = 2 * 4 * @as(i64, cfg.head_dim);
    for (enc) |L| if (cfg.isKvSource(L) and cfg.compressRatio(L) == 2) {
        const shape = try m.a.dupe(i64, &.{ 1, @divExact(row, 4) });
        const args = try m.a.alloc(calls.Named, 2);
        args[0] = .{ .arg = .{ .t = .{ .role = .{ .buf = try std.fmt.allocPrint(m.a, pre ++ "L{d}.proj", .{L}) }, .dt = .f32, .shape = shape, .stride = &.{ @divExact(row, 4), 1 }, .offset = (at.n - 1) * row } } };
        args[1] = .{ .arg = .{ .t = .{ .role = .{ .buf = try std.fmt.allocPrint(m.a, "s.L{d}.carry", .{L}) }, .dt = .f32, .shape = shape, .stride = &.{ @divExact(row, 4), 1 } } } };
        try m.run(&.{ .triton = false, .glue = true, .name = "glue.copy_rows", .args = args }, at, &.{at});
    };
}

/// The group's program over `parts` and its commit; `writers`: other slots' writing rounds run wherever a layer begins.
fn runGroup(m: *Machine, cs: []const calls.Call, parts: []const Where, writers: bool) !void {
    var cuts: usize = 0;
    for (cs, 0..) |*c, i| {
        try testing.expectEqual(i == 0, c.begin == .window);
        if (c.begin == .layer) {
            cuts += 1;
            if (writers) try m.round();
        }
        try m.run(c, parts[c.member], parts);
    }
    try testing.expectEqual(enc.len - 1, cuts);
    if (writers) try m.round();
    try commit(m, "w." ++ group.shared_tag, parts[parts.len - 1]);
}

/// The segments one after another, each committed, as the forward runs them today.
pub fn runSingly(m: *Machine, cfg: *const Config, w: *const block.Widths, o: block.Options, parts: []const Where, writers: bool) !void {
    for (parts) |at| {
        for (try bp.emitReplay(m.a, cfg, w, o, &enc, at.n, at.start, .encoder)) |*c| try m.run(c, at, &.{at});
        try commit(m, "w.", at);
        if (writers) try m.round();
    }
}

pub fn placed(a: std.mem.Allocator, rows: []const i64, start: i64, member: usize) ![]Where {
    const out = try a.alloc(Where, rows.len);
    var at = start;
    for (rows, out, 0..) |n, *p, i| {
        p.* = .{ .start = at, .n = n, .member = member + i };
        at += n;
    }
    return out;
}

/// Every call of every member reads the values it reads when its segment runs alone; prints the first that does not.
pub fn sameReads(alone: []const Seen, grouped: []const Seen, members: usize, loud: bool) bool {
    for (0..members) |k| {
        var i: usize = 0;
        for (alone) |s| if (s.member == k) {
            while (i < grouped.len and grouped[i].member != k) i += 1;
            if (i == grouped.len) return loud and miss(k, s, null);
            const g = grouped[i];
            if (g.v != s.v or g.arg != s.arg or !std.mem.eql(u8, g.name, s.name)) return loud and miss(k, s, g);
            i += 1;
        };
        while (i < grouped.len) : (i += 1) if (grouped[i].member == k) return loud and miss(k, grouped[i], null);
    }
    return true;
}

fn miss(member: usize, s: Seen, g: ?Seen) bool {
    std.debug.print("member {d}: alone {s} argument {d} ({s})", .{ member, s.name, s.arg, s.role });
    if (g) |x| std.debug.print(", in the group {s} argument {d} ({s})\n", .{ x.name, x.arg, x.role }) else std.debug.print(": no such read in the other\n", .{});
    return false;
}

const Case = struct { rows: []const i64, start: i64, then: []const i64 = &.{} };
const cases = [_]Case{
    .{ .rows = &.{ 2048, 2048, 2048, 2048 }, .start = 0 },
    .{ .rows = &.{ 2048, 2048, 2048, 2048 }, .start = 900000 },
    .{ .rows = &.{ 2048, 2048, 2048, 300 }, .start = 40960 },
    .{ .rows = &.{ 2048, 256 }, .start = 128 },
    .{ .rows = &.{ 2048, 2048, 1337 }, .start = 6144 },
    // a chat that starts to write while the group runs: the rest of the prompt comes in 1,024-row pieces between its rounds
    .{ .rows = &.{ 2048, 2048, 2048, 2048 }, .start = 8192, .then = &.{ 1024, 1024, 1024, 777 } },
    // more than four members
    .{ .rows = &whole8, .start = 0 },
    .{ .rows = &whole8, .start = 900000 },
    .{ .rows = &.{ 2048, 2048, 2048, 2048, 2048, 2048, 2048, 300 }, .start = 40960 },
    .{ .rows = &.{ 2048, 2048, 2048, 2048, 1337 }, .start = 6144 },
    .{ .rows = whole8[0..6], .start = 8192, .then = &.{ 1024, 1024, 777 } },
};
/// As many members as a group can have; the plans and the wait checks are made for four, six and eight of them.
const whole8: [group.max_members]i64 = @splat(2048);
const sizes = [_]usize{ 4, 6, group.max_members };

/// Programs with one thing wrong: each must be told from the segments.
const Spoil = enum {
    /// a member's index selection under the first member's name
    shared_selection,
    /// members 0 and 1 share their mHC coefficients
    shared_coefficients,
    /// no carry from one member to the next
    no_carry,
    /// the last member's combine after the first member's next exchange and rotation
    late_combine,
    /// the experts' picks of member 1 left as the first member's
    wrong_picks,
    /// the layer begins after the first member's exchange (its received half lies under a forward's name)
    late_layer,
    /// the first member's streams under the forward's name
    bare_streams,

    /// Only a writer's rounds show it: the program alone is right.
    fn needsWriter(s: Spoil) bool {
        return s == .late_layer or s == .bare_streams;
    }
};

fn spoil(a: std.mem.Allocator, how: Spoil, cs: []calls.Call) ![]calls.Call {
    var out: std.ArrayList(calls.Call) = .empty;
    var changed: usize = 0;
    var held: ?calls.Call = null;
    for (cs, 0..) |c, i| {
        var x = c;
        switch (how) {
            .shared_selection => changed += try rename(a, &x, "w.k4~g1~sel", "w.k4~g0~sel"),
            .shared_coefficients => changed += try rename(a, &x, "w.k4~g1~c", "w.k4~g0~c"),
            .bare_streams => changed += try rename(a, &x, "w.k4~g0~x", "w.x"),
            .no_carry => if (Machine.carries(&c)) {
                changed += 1;
                continue;
            },
            .wrong_picks => if (std.mem.eql(u8, c.name, "glue.gm_picks") and c.member == 1) {
                changed += 1;
                continue;
            },
            .late_combine => {
                if (std.mem.eql(u8, c.name, "tensorfold_exl3_experts_v1.combine_add") and changed == 0 and nextLayer(cs[i + 1 ..])) {
                    held = c;
                    changed += 1;
                    continue;
                }
                if (held != null and std.mem.eql(u8, c.name, "glue.gm_ticket")) {
                    try out.append(a, held.?);
                    held = null;
                }
            },
            .late_layer => {
                if (c.begin == .layer) {
                    try testing.expectEqualStrings("glue.exchange", c.name);
                    x.begin = .none;
                    changed += 1;
                } else if (i > 0 and cs[i - 1].begin == .layer) x.begin = .layer;
            },
        }
        try out.append(a, x);
    }
    try testing.expect(changed > 0);
    return out.items;
}

fn nextLayer(cs: []const calls.Call) bool {
    return cs.len > 0 and cs[0].begin == .layer;
}

fn rename(a: std.mem.Allocator, c: *calls.Call, from: []const u8, to: []const u8) !usize {
    var n: usize = 0;
    const args = try a.dupe(calls.Named, c.args);
    for (args) |*x| if (x.arg == .t and x.arg.t.role == .buf and std.mem.startsWith(u8, x.arg.t.role.buf, from)) {
        x.arg.t.role = .{ .buf = try std.fmt.allocPrint(a, "{s}{s}", .{ to, x.arg.t.role.buf[from.len..] }) };
        n += 1;
    };
    c.args = args;
    return n;
}

fn sameAsSingly(o: block.Options, cse: Case, writers: bool, fp8: bool, how: ?Spoil) !bool {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var w = try widths(arena.allocator());
    if (o.pfd_plain != .off or o.pfd == &fused_dense) try fiveBits(&w);
    return sameAt(&w, o, cse, writers, fp8, how);
}

/// `sameAsSingly` for a pack whose projections have the widths `w`.
fn sameAt(w: *const block.Widths, o: block.Options, cse: Case, writers: bool, fp8: bool, how: ?Spoil) !bool {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    var one: Machine = .{ .a = a, .rank = o.rank };
    var all: Machine = .{ .a = a, .rank = o.rank };
    const parts = try placed(a, cse.rows, cse.start, 0);
    const end = parts[parts.len - 1].start + parts[parts.len - 1].n;
    const rest = try placed(a, cse.then, end, parts.len);
    try runSingly(&one, &cfg, w, o, parts, false);
    try runSingly(&one, &cfg, w, o, rest, false);
    const cs = try group.emitGroup(a, &cfg, w, o, fp8, &enc, cse.rows, cse.start);
    try runGroup(&all, if (how) |x| try spoil(a, x, cs) else cs, parts, writers);
    try runSingly(&all, &cfg, w, o, rest, writers);
    const stop = if (rest.len > 0) rest[rest.len - 1].start + rest[rest.len - 1].n else end;
    return sameReads(one.log.items, all.log.items, parts.len + rest.len, how == null) and try one.left(stop) == try all.left(stop);
}

test "TF_DSV41_PF_GROUP leaves every byte its segments leave one after another: exchanges, KV, index, carries, stash" {
    // TF_DSV41_GM_FP8_WIDE at 2,304: the segments alone take 64 members a pass, a group 128
    for (cases) |cse| for ([_]bool{ false, true }) |bf16_y| for ([_]bool{ false, true }) |fp8| for ([_]i64{ 0, 2304 }) |wide| {
        if (wide > 0 and !(fp8 and bf16_y)) continue;
        var o = served;
        o.pf_moe_bf16_y = bf16_y;
        o.gm_fp8_wide = wide;
        try testing.expect(try sameAsSingly(o, cse, false, fp8, null));
    };
}

test "TF_DSV41_PF_GROUP under TF_DSV41_LAYER_HASH_UPPER: the encoder's program is the served one call for call, the upper layers are read out" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    const w = try widths(a);
    const upper = [_]u32{ 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39 };
    for ([_]block.Options{ served, beside, halves(beside, 0, true, true), halves(beside, 1, true, true) }) |o| {
        var t = o;
        t.trace = true;
        t.trace_upper = true;
        for (cases) |cse| {
            const plain = try group.emitGroup(a, &cfg, &w, o, false, &enc, cse.rows, cse.start);
            const read = try group.emitGroup(a, &cfg, &w, t, false, &enc, cse.rows, cse.start);
            try testing.expectEqual(plain.len, read.len);
            for (plain, read) |x, y| try testing.expectEqualDeep(x, y);
        }
        for ([_]block.Options{ o, t }) |x| {
            var n: usize = 0;
            for (try @import("block_prefill.zig").emitReplay(a, &cfg, &w, x, &upper, 128, 8192, .decoder)) |c| n += @intFromBool(std.mem.eql(u8, c.name, "glue.trace"));
            try testing.expectEqual(if (x.trace) upper.len else 0, n);
        }
    }
}

test "TF_DSV41_PF_GROUP: a traced group reads out every layer of every member, the same streams under the member's own place" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    const w = try widths(a);
    var o = served;
    o.trace = true;
    const cse: Case = .{ .rows = &.{ 2048, 2048, 2048, 2048, 2048, 2048, 2048, 300 }, .start = 40960 };
    try testing.expect(try sameAsSingly(o, cse, true, false, null));
    var seen: [group.max_members][enc.len - 1]usize = @splat(@splat(0));
    for (try group.emitGroup(a, &cfg, &w, o, false, &enc, cse.rows, cse.start)) |c| if (std.mem.eql(u8, c.name, "glue.trace")) {
        try testing.expectEqual(cse.rows[c.member], c.args[0].arg.t.shape[0]);
        seen[c.member][@intCast(c.args[1].arg.i)] += 1;
    };
    for (seen) |m| for (m) |n| try testing.expectEqual(@as(usize, 1), n);
}

test "TF_DSV41_PF_GROUP beside a chat that starts to write: its rounds run at every layer, then between 1,024-row pieces" {
    for (cases) |cse| try testing.expect(try sameAsSingly(served, cse, true, false, null));
}

test "TF_DSV41_PF_GROUP: programs with one thing wrong are told from the segments" {
    const cse: Case = .{ .rows = &.{ 2048, 2048, 2048 }, .start = 8192 };
    for (std.enums.values(Spoil)) |how| {
        errdefer std.debug.print("spoiled: {t}\n", .{how});
        try testing.expect(!try sameAsSingly(served, cse, true, false, how));
        try testing.expectEqual(how.needsWriter(), try sameAsSingly(served, cse, false, false, how));
    }
}

pub const fused_dense: @import("knob_types.zig").PfDense = .{};

/// The served pack's projections: 5 bits each but the index's own.
fn fiveBits(w: *block.Widths) !void {
    var changed: usize = 0;
    var it = w.dense.iterator();
    while (it.next()) |d| if (std.mem.indexOf(u8, d.key_ptr.*, ".attn.w") != null or std.mem.indexOf(u8, d.key_ptr.*, ".shared.") != null) {
        d.value_ptr.* = 10;
        changed += 1;
    };
    try testing.expect(changed > 0);
}

test "TF_DSV41_PF_DENSE_PLAIN inside a group leaves every byte its segments leave, alone, split and beside a chat that writes" {
    for (cases) |cse| for ([_]@import("pfplain.zig").Setting{ .large, .all }) |setting| for ([_]block.Options{ served, beside, halves(served, 0, true, true), halves(beside, 1, true, true) }) |base| {
        var o = base;
        o.pfd_plain = setting;
        try testing.expect(try sameAsSingly(o, cse, true, true, null));
    };
}

test "TF_DSV41_PF_DENSE_PLAIN inside a group: every member's rows go through the copies, and one left out is told" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    var w = try widths(a);
    try fiveBits(&w);
    var o = served;
    o.pfd_plain = .all;
    const cse: Case = .{ .rows = &.{ 2048, 2048, 300 }, .start = 8192 };
    const parts = try placed(a, cse.rows, cse.start, 0);
    var one: Machine = .{ .a = a };
    try runSingly(&one, &cfg, &w, o, parts, false);
    const cs = try group.emitGroup(a, &cfg, &w, o, true, &enc, cse.rows, cse.start);
    // the encoder's 20 layers: wq_b, wo_a x 4, wo_b, w2 one by one; wq_a + wkv and w1 + w3 in pairs
    for ([_][]const u8{ "tf_dsv41_pfplain_v1.gemm", "tf_dsv41_pfplain_v1.pair" }, [_]usize{ 7 * 20, 2 * 20 }) |name, each| {
        var of: [3]usize = @splat(0);
        for (cs) |c| of[c.member] += @intFromBool(std.mem.eql(u8, c.name, name));
        try testing.expectEqual([3]usize{ each, each, each }, of);
        var kept: std.ArrayList(calls.Call) = .empty;
        var out: usize = 0;
        for (cs) |c| if (out == 0 and c.member == 1 and std.mem.eql(u8, c.name, name)) {
            out += 1;
        } else try kept.append(a, c);
        try testing.expectEqual(@as(usize, 1), out);
        for ([_][]const calls.Call{ cs, kept.items }, [_]bool{ true, false }) |program, right| {
            var all: Machine = .{ .a = a };
            try runGroup(&all, program, parts, false);
            try testing.expectEqual(right, sameReads(one.log.items, all.log.items, parts.len, right));
        }
    }
}

test "TF_DSV41_PF_DENSE_JOIN inside a group leaves every byte its segments leave, alone, split and beside a chat that writes" {
    for (cases) |cse| for ([_]bool{ false, true }) |join| for ([_]block.Options{ served, beside, halves(served, 0, true, true), halves(beside, 1, true, true) }) |base| {
        var o = base;
        o.pfd = &fused_dense;
        o.pfd_join = join;
        try testing.expect(try sameAsSingly(o, cse, true, true, null));
    };
}

test "TF_DSV41_PF_DENSE_JOIN inside a group: members of 1,024 rows and more are joined, and a joined call left out is told" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    var w = try widths(a);
    try fiveBits(&w);
    var o = served;
    o.pfd = &fused_dense;
    o.pfd_join = true;
    const cse: Case = .{ .rows = &.{ 2048, 2048, 300 }, .start = 8192 };
    const parts = try placed(a, cse.rows, cse.start, 0);
    var one: Machine = .{ .a = a };
    try runSingly(&one, &cfg, &w, o, parts, false);
    const cs = try group.emitGroup(a, &cfg, &w, o, true, &enc, cse.rows, cse.start);
    for ([_][]const u8{ "tf_dsv41_pfdense_v1.pair", "tf_dsv41_pfdense_v1.swiglu_gemm" }) |name| {
        var of: [3]usize = @splat(0);
        for (cs) |c| of[c.member] += @intFromBool(std.mem.eql(u8, c.name, name));
        try testing.expect(of[0] > 0 and of[1] == of[0] and of[2] == 0);
        // member 1's first call of the name left out: what reads its output finds the first member's
        var kept: std.ArrayList(calls.Call) = .empty;
        var out: usize = 0;
        for (cs) |c| if (out == 0 and c.member == 1 and std.mem.eql(u8, c.name, name)) {
            out += 1;
        } else try kept.append(a, c);
        try testing.expectEqual(@as(usize, 1), out);
        for ([_][]const calls.Call{ cs, kept.items }, [_]bool{ true, false }) |program, right| {
            var all: Machine = .{ .a = a };
            try runGroup(&all, program, parts, false);
            try testing.expectEqual(right, sameReads(one.log.items, all.log.items, parts.len, right));
        }
    }
}

test "TF_DSV41_PF_DENSE_PLAIN and _JOIN on together inside a group leave every byte the segments leave alone" {
    for (cases) |cse| for ([_]@import("pfplain.zig").Setting{ .large, .all }) |setting| for ([_]block.Options{ served, beside, halves(served, 0, true, true), halves(beside, 1, true, true) }) |base| {
        var o = base;
        o.pfd_plain = setting;
        o.pfd_join = true;
        try testing.expect(try sameAsSingly(o, cse, true, true, null));
    };
}

test "TF_DSV41_ATTN_PF_X8 inside a group leaves every byte its segments leave, alone, split and beside a chat that writes" {
    for (cases) |cse| for ([_]bool{ false, true }) |x8| for ([_]block.Options{ served, beside, halves(served, 0, true, true), halves(beside, 1, true, true) }) |base| {
        var o = base;
        o.pfd = &fused_dense;
        o.pfd_join = true;
        o.attn_pf_cuda = true;
        o.attn_rms2_cuda = true;
        o.attn_pf_x8 = x8;
        try testing.expect(try sameAsSingly(o, cse, true, true, null));
    };
}

test "TF_DSV41_ATTN_PF_X8 inside a group: every member of 128 rows and more takes it, and one left out is told" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    var w = try widths(a);
    try fiveBits(&w);
    var o = halves(beside, 1, true, true);
    o.pfd = &fused_dense;
    o.attn_pf_cuda = true;
    o.attn_pf_x8 = true;
    const cse: Case = .{ .rows = &.{ 2048, 2048, 300 }, .start = 8192 };
    const parts = try placed(a, cse.rows, cse.start, 0);
    var one: Machine = .{ .a = a, .rank = 1 };
    try runSingly(&one, &cfg, &w, o, parts, false);
    const cs = try group.emitGroup(a, &cfg, &w, o, true, &enc, cse.rows, cse.start);
    for ([_][]const u8{ "tf_dsv41_attn_cuda_v1.pf_x8", "tf_dsv41_pfdense_v1.gemm_x8" }, [_]usize{ 20, 80 }) |name, each| {
        var of: [3]usize = @splat(0);
        for (cs) |c| of[c.member] += @intFromBool(std.mem.eql(u8, c.name, name));
        try testing.expectEqual([3]usize{ each, each, each }, of);
        var kept: std.ArrayList(calls.Call) = .empty;
        var out: usize = 0;
        for (cs) |c| if (out == 0 and c.member == 1 and std.mem.eql(u8, c.name, name)) {
            out += 1;
        } else try kept.append(a, c);
        for ([_][]const calls.Call{ cs, kept.items }, [_]bool{ true, false }) |program, right| {
            var all: Machine = .{ .a = a, .rank = 1 };
            try runGroup(&all, program, parts, false);
            try testing.expectEqual(right, sameReads(one.log.items, all.log.items, parts.len, right));
        }
    }
}

test "TF_DSV41_PF_GROUP: a member with another's scales is told (8-bit inputs)" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    const w = try widths(a);
    const parts = try placed(a, &.{ 2048, 2048 }, 0, 0);
    const cs = try group.emitGroup(a, &cfg, &w, served, true, &enc, &.{ 2048, 2048 }, 0);
    var turned: usize = 0;
    for (cs) |*c| if (std.mem.eql(u8, c.name, "tf_dsv41_x3gm_v1.rot") and c.member == 1) {
        const args = try a.dupe(calls.Named, c.args);
        try testing.expect(args[11].arg.t.dt == .f32 and args[11].arg.t.offset == args[12].arg.t.offset - 2 * 2048 * 6 * 4);
        args[11].arg.t.offset -= 2048 * 6 * 4; // over the first member's
        c.args = args;
        turned += 1;
    };
    try testing.expectEqual(enc.len - 1, turned);
    var m: Machine = .{ .a = a };
    try testing.expectError(error.WrongScales, runGroup(&m, cs, parts, false));
}

test "TF_DSV41_PF_GROUP: how a prompt's rows are cut into members" {
    const Cut = struct { left: usize, most: u32, rows: []const i64 };
    for ([_]Cut{
        .{ .left = 97000, .most = 4, .rows = &.{ 2048, 2048, 2048, 2048 } },
        .{ .left = 97000, .most = 2, .rows = &.{ 2048, 2048 } },
        .{ .left = 8192, .most = 4, .rows = &.{ 2048, 2048, 2048, 2048 } },
        .{ .left = 8191, .most = 4, .rows = &.{ 2048, 2048, 2048, 2047 } },
        .{ .left = 6144 + 256, .most = 4, .rows = &.{ 2048, 2048, 2048, 256 } },
        .{ .left = 6144 + 255, .most = 4, .rows = &.{ 2048, 2048, 2048 } },
        .{ .left = 6144 + 256, .most = 3, .rows = &.{ 2048, 2048, 2048 } },
        .{ .left = 2048 + 256, .most = 4, .rows = &.{ 2048, 256 } },
        .{ .left = 2048 + 255, .most = 4, .rows = &.{} },
        .{ .left = 2048, .most = 4, .rows = &.{} },
        .{ .left = 300, .most = 4, .rows = &.{} },
        .{ .left = 97000, .most = 8, .rows = &whole8 },
        .{ .left = 97000, .most = 6, .rows = whole8[0..6] },
        .{ .left = 97000, .most = 9, .rows = &whole8 },
        .{ .left = 16383, .most = 8, .rows = &.{ 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2047 } },
        .{ .left = 14336 + 255, .most = 8, .rows = whole8[0..7] },
        .{ .left = 8192 + 256, .most = 8, .rows = &.{ 2048, 2048, 2048, 2048, 256 } },
    }) |c| {
        const g = fg.split(2048, c.most, c.left);
        try testing.expectEqualSlices(i64, c.rows, if (g) |*x| x.of() else &.{});
        if (g) |x| try testing.expect(x.total() <= c.left);
    }
}

test "TF_DSV41_PF_GROUP: every group stays in the workspace planned for the full one, its other roles in the forward's plan" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const cfg: Config = .{};
    var wa = std.heap.ArenaAllocator.init(testing.allocator);
    defer wa.deinit();
    const w = try widths(wa.allocator());
    for (sizes) |most| for ([_]bool{ false, true }) |fp8| {
        const last = (1 << 20) - @as(i64, @intCast(most)) * 2048 - 2; // the last even start a full group fits at
        _ = arena.reset(.retain_capacity);
        const a = arena.allocator();
        var o = served;
        o.pf_moe_bf16_y = fp8;
        var own: buffers.Plan = .{ .a = a };
        var forward: buffers.Plan = .{ .a = a };
        for ([_]i64{ 0, last }) |start| {
            try own.add(try group.emitGroup(a, &cfg, &w, o, fp8, &enc, whole8[0..most], start));
        }
        // the forward's own plan for its segments (forward_prefill.planPrograms, planReplay)
        for ([_]i64{ 0, (1 << 20) - 2048 }) |start| try forward.add(try bp.emitReplay(a, &cfg, &w, o, &enc, 2048, start, .encoder));
        try @import("index_scratch.zig").plan(&forward, 2048, o, &cfg, "");
        var bytes: u64 = 0;
        for (own.sizes.keys(), own.sizes.values()) |r, v| {
            if (std.mem.indexOf(u8, r, fp.K4.tag) != null) bytes += std.mem.alignForward(u64, v, 256) else if (v > forward.sizes.get(r) orelse 0) {
                std.debug.print("{s}: {d} bytes, the forward plans {d}\n", .{ r, v, forward.sizes.get(r) orelse 0 });
                return error.TestUnexpectedResult;
            }
        }
        // what the card gives while a long prompt is read: for four members 1.5 GiB for 16-bit inputs, 1.0 for 8-bit ones, and by the member
        try testing.expect(bytes >> 20 < @as(u64, if (fp8) 1100 else 1600) * most / 4);
        var tail: i64 = group.min_rows;
        while (tail <= 2048) : (tail += if (most == 4) 73 else 292) for (1..most) |whole| for ([_]i64{ 0, 65536, last }) |start| {
            var ta = std.heap.ArenaAllocator.init(testing.allocator);
            defer ta.deinit();
            var rows = whole8;
            rows[whole] = tail;
            var p: buffers.Plan = .{ .a = ta.allocator() };
            try p.add(try group.emitGroup(ta.allocator(), &cfg, &w, o, fp8, &enc, rows[0 .. whole + 1], start));
            for (p.sizes.keys(), p.sizes.values()) |r, v| {
                const room = (if (std.mem.indexOf(u8, r, fp.K4.tag) != null) own else forward).sizes.get(r) orelse 0;
                if (v > room) std.debug.print("{s}: {d} bytes at a last member of {d} rows, {d} planned\n", .{ r, v, tail, room });
                try testing.expect(v <= room);
            }
        };
    };
}

test "TF_DSV41_PF_GROUP: the read-ahead's batches are the members' own rows, each with the tokens before it" {
    var ids: [5000]u32 = undefined;
    for (&ids, 0..) |*x, i| x.* = @intCast(i);
    const first = 700; // the prompt's token the batch starts at; three tokens are kept before it
    for ([_]usize{ 2048, 1024, 2, 4300 }) |rows| for ([_]usize{ 0, 2, 3 }) |known| {
        var whole: fp.Next = .{ .ids = ids[first..], .before = undefined, .len = known };
        @memcpy(whole.before[0..known], ids[first - known .. first]);
        var parts: fp.Next.Parts = .{ .whole = &whole, .rows = rows, .keep = 3 };
        var at: usize = first;
        while (parts.next()) |p| {
            const n = @min(rows, ids.len - at);
            const before = @min(3, known + (at - first));
            try testing.expectEqualSlices(u32, ids[at..][0..n], p.ids);
            try testing.expectEqualSlices(u32, ids[at - before .. at], p.before[0..p.len]);
            at += n;
        }
        try testing.expectEqual(ids.len, at);
    };
}

/// The sliding layers' rings by single rows: which position each ring row holds, call by call.
const Rows = struct {
    a: std.mem.Allocator,
    held: std.StringHashMapUnmanaged([]i64) = .empty,

    fn ring(r: *Rows, x: calls.Arg, rows: i64) ![]i64 {
        const g = try r.held.getOrPut(r.a, x.t.role.buf);
        if (!g.found_existing) {
            g.value_ptr.* = try r.a.alloc(i64, 8192);
            @memset(g.value_ptr.*, -1);
        }
        return g.value_ptr.*[0..@intCast(rows)];
    }

    fn arg(c: *const calls.Call, name: []const u8) calls.Arg {
        for (c.args) |x| if (std.mem.eql(u8, x.name, name)) return x.arg;
        unreachable;
    }

    /// error.RowOverwritten: an attention would read a row that holds another position than the one it asks for.
    fn run(r: *Rows, c: *const calls.Call, at: Where) !void {
        if (std.mem.eql(u8, c.name, "glue.stage_in") or std.mem.eql(u8, c.name, "glue.stage_out")) {
            const n_dst = c.args[2].arg.i;
            const n_src = c.args[5].arg.i;
            const dst = try r.ring(c.args[0].arg, n_dst);
            const src = try r.ring(c.args[3].arg, n_src);
            var p = c.args[6].arg.i;
            while (p < c.args[7].arg.i) : (p += 1) dst[@intCast(@mod(p, n_dst))] = src[@intCast(@mod(p, n_src))];
        } else if (std.mem.eql(u8, c.name, "_kv_store") and arg(c, "RATIO").i == 0) {
            const n = arg(c, "RING").i;
            const v = try r.ring(arg(c, "V"), n);
            var p = at.start;
            while (p < at.start + at.n) : (p += 1) v[@intCast(@mod(p, n))] = p;
        } else if (std.mem.eql(u8, c.name, "_fused")) {
            const n = arg(c, "RING").i;
            const v = try r.ring(arg(c, "SV"), n);
            // the first row of each window and the row itself bound it; the rows between are the next rows' firsts
            var p = at.start;
            while (p < at.start + at.n) : (p += 1) for ([_]i64{ @max(0, p - arg(c, "WINDOW").i + 1), p }) |q| {
                if (v[@intCast(@mod(q, n))] != q) return error.RowOverwritten;
            };
        }
    }
};

fn ringRows(a: std.mem.Allocator, cs: []const calls.Call, parts: []const Where) !usize {
    const cfg: Config = .{};
    const W: i64 = cfg.window;
    var r: Rows = .{ .a = a };
    // what the prompt before the group left in each layer's ring of 2 x window rows: its last window
    for (enc[0 .. enc.len - 1]) |L| {
        const v = try r.ring(.{ .t = .{ .role = .{ .buf = try std.fmt.allocPrint(a, "s.L{d}.swa.v", .{L}) }, .dt = .u8, .shape = &.{}, .stride = &.{} } }, 2 * W);
        var p = @max(0, parts[0].start - W);
        while (p < parts[0].start) : (p += 1) v[@intCast(@mod(p, 2 * W))] = p;
    }
    var attended: usize = 0;
    for (cs) |*c| {
        try r.run(c, parts[c.member]);
        attended += @intFromBool(std.mem.eql(u8, c.name, "_fused"));
    }
    return attended;
}

test "TF_DSV41_PF_GROUP: no attention of a group finds its window overwritten in a sliding ring; a ring too small for a member is told" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    const w = try widths(a);
    for (cases) |cse| {
        const parts = try placed(a, cse.rows, cse.start, 0);
        const cs = try group.emitGroup(a, &cfg, &w, served, false, &enc, cse.rows, cse.start);
        try testing.expectEqual((enc.len - 1) * parts.len, try ringRows(a, cs, parts));
        // the staging ring at half its rows: a member's own rows run over its window
        const small = try a.dupe(calls.Call, cs);
        for (small) |*c| {
            const args = try a.dupe(calls.Named, c.args);
            for (args) |*x| if (std.mem.eql(u8, x.name, "RING") and x.arg.i > 256) {
                x.arg.i = 2048;
            };
            if (std.mem.eql(u8, c.name, "glue.stage_in")) args[2].arg.i = 2048;
            if (std.mem.eql(u8, c.name, "glue.stage_out")) args[5].arg.i = 2048;
            c.args = args;
        }
        // the first member starts a text at 0 without a window before it: the later ones have one
        try testing.expectError(error.RowOverwritten, ringRows(a, small, parts));
        // a member that does not hand its last window to the next
        var kept: std.ArrayList(calls.Call) = .empty;
        for (cs) |c| if (!(std.mem.eql(u8, c.name, "glue.stage_out") and c.member == 0)) try kept.append(a, c);
        try testing.expectError(error.RowOverwritten, ringRows(a, kept.items, parts));
    }
}

/// `served` with the exchanges on the side stream (block_prefill_group_side.zig), and with the split mixing's halves.
pub const beside: block.Options = blk: {
    var o = served;
    o.pf_group_side = true;
    break :blk o;
};
pub fn halves(o: block.Options, rank: u32, fused: bool, own: bool) block.Options {
    var x = o;
    x.world = 2;
    x.rank = rank;
    x.mhc_pf_split = true;
    x.mhc_pf_fused = fused;
    x.pf_attn_own = own;
    return x;
}
/// With TF_DSV41_ROUTER_OWN, and the greeting guard, whose routes read each row's position.
pub fn routed(o: block.Options) block.Options {
    var x = o;
    x.pf_router_own = true;
    x.non_bos_guard = true;
    return x;
}

/// As the Sparks read: the wkv projection by halves, and with `side` the Engram layers' exchanges on the side stream too.
pub fn engramHalves(rank: u32, split: bool, side: bool) block.Options {
    var x = if (split) halves(beside, rank, true, true) else beside;
    x.world = 2;
    x.rank = rank;
    x.engram_wkv_shard = true;
    x.pf_group_side_engram = side;
    return x;
}

test "TF_DSV41_PF_GROUP split and hidden: a group with a short last member writes past no buffer planned for the full one" {
    // nothing checks a buffer's end at run time (run.Runner.tensorAddr): a role larger here than planned writes over its neighbour
    var wa = std.heap.ArenaAllocator.init(testing.allocator);
    defer wa.deinit();
    const cfg: Config = .{};
    const w = try widths(wa.allocator());
    var seen: usize = 0;
    for (sizes) |most| for ([_]block.Options{ beside, halves(served, 0, true, true), halves(served, 1, true, true), halves(beside, 0, true, false), halves(beside, 0, true, true), halves(beside, 1, true, true), halves(beside, 1, false, true), routed(halves(served, 1, true, true)), routed(halves(beside, 0, true, true)), routed(halves(beside, 1, true, false)), engramHalves(0, true, true), engramHalves(1, true, true), engramHalves(0, false, true), routed(engramHalves(0, true, true)), routed(engramHalves(1, true, true)) }) |o| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const last = (1 << 20) - @as(i64, @intCast(most)) * 2048 - 2;
        // forward_prefill_group.plan, then forward_prefill.planPrograms and planReplay
        var own: buffers.Plan = .{ .a = a };
        for ([_]i64{ 0, last }) |start| try own.add(try group.emitGroup(a, &cfg, &w, o, false, &enc, whole8[0..most], start));
        // the forward's plan as the live server makes it, for pictures; the group's own as text (arm RH, 2026-12-24)
        const po = @import("image_opts.zig").planWith(o, true, true);
        var forward: buffers.Plan = .{ .a = a };
        for ([_]i64{ 0, (1 << 20) - 2048 }) |start| try forward.add(try bp.emitReplay(a, &cfg, &w, po, &enc, 2048, start, .encoder));
        for ((try bp.planUnsplit(a, &cfg, &w, po, &enc, 2048)).items) |cs| try forward.add(cs);
        try @import("index_scratch.zig").plan(&forward, 2048, po, &cfg, "");
        for ([_]i64{ 256, 257, 272, 511, 512, 513, 592, 800, 1088, 1248, 1504, 2047, 2048 }) |tail| for (1..most) |whole| for ([_]i64{ 0, 16384, last }) |start| {
            var ta = std.heap.ArenaAllocator.init(testing.allocator);
            defer ta.deinit();
            var rows = whole8;
            rows[whole] = tail;
            var p: buffers.Plan = .{ .a = ta.allocator() };
            try p.add(try group.emitGroup(ta.allocator(), &cfg, &w, o, false, &enc, rows[0 .. whole + 1], start));
            for (p.sizes.keys(), p.sizes.values()) |r, v| {
                const room = (if (std.mem.indexOf(u8, r, fp.K4.tag) != null) own else forward).sizes.get(r) orelse 0;
                if (v > room) std.debug.print("{s}: {d} bytes at {d} whole members and one of {d} rows from {d}, {d} planned (rank {d}, fused {}, own {}, side {})\n", .{ r, v, whole, tail, start, room, o.rank, o.mhc_pf_fused, o.pf_attn_own, o.pf_group_side });
                try testing.expect(v <= room);
                seen += 1;
            }
        };
    };
    try testing.expect(seen > 10000);
}

test "TF_DSV41_PF_GROUP with TF_DSV41_MHC_PF_SPLIT: the group leaves every byte its split segments leave" {
    for (cases) |cse| for ([_]u32{ 0, 1 }) |rank| for ([_]bool{ false, true }) |on| {
        try testing.expect(try sameAsSingly(halves(served, rank, on, on), cse, true, false, null));
    };
}

test "TF_DSV41_PF_GROUP_SIDE leaves every byte the segments leave one after another, alone and beside a chat that writes" {
    for (cases) |cse| {
        for ([_]bool{ false, true }) |fp8| for ([_]bool{ false, true }) |writers| {
            try testing.expect(try sameAsSingly(beside, cse, writers, fp8, null));
        };
        for ([_]u32{ 0, 1 }) |rank| for ([_]bool{ false, true }) |on| {
            try testing.expect(try sameAsSingly(halves(beside, rank, on, on), cse, true, false, null));
            try testing.expect(try sameAsSingly(routed(halves(beside, rank, on, on)), cse, true, on, null));
        };
    }
}

test "TF_DSV41_PF_GROUP_SIDE_ENGRAM leaves every byte the segments leave one after another, alone and beside a chat that writes" {
    for (cases) |cse| for ([_]u32{ 0, 1 }) |rank| for ([_]bool{ false, true }) |split| for ([_]bool{ false, true }) |writers| {
        try testing.expect(try sameAsSingly(engramHalves(rank, split, true), cse, writers, false, null));
    };
    // with the pieces of the next round on top: each rank routes its own rows, and the dense projections joined or in 8-bit copies
    for (cases) |cse| for ([_]u32{ 0, 1 }) |rank| for ([_]bool{ false, true }) |fp8| {
        var o = routed(engramHalves(rank, true, true));
        try testing.expect(try sameAsSingly(o, cse, true, fp8, null));
        o.index_tp_shard = true;
        o.stream_rb = 2;
        o.pfd = &fused_dense;
        o.pfd_join = true;
        try testing.expect(try sameAsSingly(o, cse, true, fp8, null));
        o.pfd_plain = .all;
        try testing.expect(try sameAsSingly(o, cse, true, fp8, null));
    };
}

test "TF_DSV41_PF_GROUP_SIDE_ENGRAM under TF_DSV41_LAYER_TURNS: at every cut nothing is on its way and no Engram buffer is read before it is written" {
    // the byte tests above run a writing round at every layer over every role; here the two streams: a round runs on the main one
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    const w = try widths(a);
    for (cases) |cse| for ([_]block.Options{ engramHalves(0, false, true), engramHalves(0, true, true), engramHalves(1, true, true), routed(engramHalves(0, true, true)), routed(engramHalves(1, true, true)) }) |base| for ([_]bool{ false, true }) |shard| {
        var o = base;
        o.index_tp_shard = shard;
        o.stream_rb = 2;
        const cs = try group.emitGroup(a, &cfg, &w, o, false, &enc, cse.rows, cse.start);
        try testing.expectEqual(@as(usize, 0), (try @import("branches.zig").shared(a, cs)).len);
        var left: usize = 0;
        var cut: usize = 0;
        var tables: usize = 0;
        for ([_]bool{ true, false }) |right| {
            const bad = try a.dupe(calls.Call, cs);
            if (!right) for (bad) |*c| if (c.join) {
                c.join = false; // no last wait: the test can tell
            };
            left = 0;
            cut = 0;
            tables = 0;
            var marks: [8]usize = @splat(0);
            var sent: usize = 0;
            var waited: usize = 0;
            for (bad) |c| {
                if (c.begin == .layer) {
                    cut += 1;
                    left += @intFromBool(sent > waited);
                }
                waited = @max(waited, if (c.join) sent else if (c.wait > 0) marks[c.wait - 1] else waited);
                if (c.side) {
                    tables += @intFromBool(std.mem.startsWith(u8, c.name, "glue.engram_"));
                    sent += 1;
                    marks[c.mark - 1] = sent;
                }
            }
            try testing.expectEqual(enc.len - 1, cut);
            try testing.expectEqual(4 * cse.rows.len, tables);
            try testing.expectEqual(right, left == 0);
        }
    };
}

test "TF_DSV41_PF_GROUP_SIDE_ENGRAM: the host reads the members' tables in their order, two exchanges a member and layer go out; a shared copy is told" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    const w = try widths(a);
    for (cases) |cse| for ([_]bool{ false, true }) |split| {
        const cs = try group.emitGroup(a, &cfg, &w, engramHalves(0, split, true), false, &enc, cse.rows, cse.start);
        const off = try group.emitGroup(a, &cfg, &w, engramHalves(0, split, false), false, &enc, cse.rows, cse.start);
        try testing.expectEqual(off.len, cs.len);
        var tables: usize = 0;
        var gathers: usize = 0;
        for (cs) |c| {
            if (std.mem.eql(u8, c.name, "glue.engram_rows")) {
                try testing.expect(c.side);
                // layer 1's members, then layer 14's
                try testing.expectEqual(tables % cse.rows.len, c.member);
                try testing.expectEqual(@as(i64, if (tables < cse.rows.len) 1 else 14), c.args[1].arg.i);
                tables += 1;
            }
            if (std.mem.eql(u8, c.name, "glue.engram_wkv_gather")) {
                try testing.expect(c.side);
                gathers += 1;
            }
        }
        try testing.expectEqual(2 * cse.rows.len, tables);
        try testing.expectEqual(2 * cse.rows.len, gathers);
        for (off) |c| if (std.mem.startsWith(u8, c.name, "glue.engram_")) try testing.expect(!c.side);
        const before = try hidden(a, off);
        const now = try hidden(a, cs);
        try testing.expectEqual(before[0] + 4 * cse.rows.len, now[0]);
        // each Engram layer's first table is bare, as every layer's first exchange; four equal members hide all their others, and
        // more of them do in the split form, the served one. Unsplit, up to one more a member (time, not bytes)
        const full = cse.rows.len >= 4 and cse.rows[cse.rows.len - 1] == cse.rows[0];
        errdefer std.debug.print("{d} members, split {}: {d} of {d} bare, {d} before\n", .{ cse.rows.len, split, now[1], now[0], before[1] });
        std.debug.print("Engram hidden: {d} members, split {}: {d} of {d} bare, {d} before\n", .{ cse.rows.len, split, now[1], now[0], before[1] });
        if (full) try testing.expect(now[1] <= before[1] + if (split or cse.rows.len <= 4) 2 else cse.rows.len);
        // both ranks in the same order
        const other = try group.emitGroup(a, &cfg, &w, engramHalves(1, split, true), false, &enc, cse.rows, cse.start);
        try testing.expectEqual(cs.len, other.len);
        for (cs, other) |x, y| {
            try testing.expectEqualStrings(x.name, y.name);
            try testing.expectEqual([4]u8{ x.member, @intFromBool(x.side), @intCast(x.mark), @intCast(x.wait) }, [4]u8{ y.member, @intFromBool(y.side), @intCast(y.mark), @intCast(y.wait) });
        }
        if (full) for ([_][2][]const u8{ .{ "L.k4~x1~engram.rows", "L.engram.rows" }, .{ "L.k4~x1~engram.kv", "L.engram.kv" } }) |x| {
            const bad = try a.dupe(calls.Call, cs);
            var n: usize = 0;
            for (bad) |*c| n += try rename(a, c, x[0], x[1]);
            try testing.expect(n > 0 and (try @import("branches.zig").shared(a, bad)).len > 0);
        };
    };
}

/// The program's exchanges and how many of them no kernel runs beside; fails on any buffer both streams touch at once.
fn hidden(a: std.mem.Allocator, cs: []const calls.Call) ![2]usize {
    for (try @import("branches.zig").shared(a, cs)) |r| {
        std.debug.print("both streams touch {s}\n", .{r});
        return error.TestUnexpectedResult;
    }
    // from the send to the wait: how many kernels run on the main stream meanwhile; a wait is for everything up to its mark
    var at_send: std.ArrayList(usize) = .empty;
    var marks: [8]usize = @splat(0);
    var waited: usize = 0;
    var kernels: usize = 0;
    var bare: usize = 0;
    for (cs) |c| {
        if (c.begin == .layer) try testing.expectEqual(at_send.items.len, waited);
        const upto = if (c.join) at_send.items.len else if (c.wait > 0) marks[c.wait - 1] else waited;
        while (waited < upto) : (waited += 1) bare += @intFromBool(kernels == at_send.items[waited]);
        if (c.side) {
            try at_send.append(a, kernels);
            marks[c.mark - 1] = at_send.items.len;
        } else kernels += @intFromBool(!c.glue);
    }
    try testing.expectEqual(at_send.items.len, waited);
    return .{ at_send.items.len, bare };
}

test "TF_DSV41_PF_GROUP_SIDE: no call touches what is on its way; both ranks send alike; in a full group all but a layer's first have work beside them" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    const w = try widths(a);
    for (cases) |cse| for ([_]block.Options{ beside, halves(beside, 0, true, false), halves(beside, 0, true, true), halves(beside, 0, false, false), routed(halves(beside, 0, true, true)), routed(halves(beside, 0, false, false)) }) |o| {
        const cs = try group.emitGroup(a, &cfg, &w, o, false, &enc, cse.rows, cse.start);
        var plain_o = o;
        plain_o.pf_group_side = false;
        const plain = try group.emitGroup(a, &cfg, &w, plain_o, false, &enc, cse.rows, cse.start);
        try testing.expectEqual(plain.len, cs.len);
        const h = try hidden(a, cs);
        var whole: usize = 0; // a member under 512 rows is not split
        for (cse.rows) |n| whole += if (o.mhc_pf_split and n >= 512) 0 else 1;
        const split = cse.rows.len - whole;
        // 20 layers send the attention's partial and 20 the experts'; a split member sends half of each and gathers the
        // sites' halves: 20 experts' sites and 20 attention's (layer 0's first site is whole)
        var want = 40 * whole + 80 * split;
        // TF_DSV41_PF_ATTN_OWN: two gathers in place of one on layers 1 to 19 but the sources 2, 8 and 14
        if (o.pf_attn_own) want += 16 * split;
        try testing.expectEqual(want, h[0]);
        // bare: each of 20 layers' first; in layer 0 the tokens' embeddings, which send on the main stream, cut in. That is all
        // for four equal members and more, the group a long prompt is read in. A smaller group, or one with a short last member, has
        // less work left when its last member sends: up to three a layer
        const full = cse.rows.len >= 4 and cse.rows[cse.rows.len - 1] == cse.rows[0];
        errdefer std.debug.print("{d} members: {d} exchanges, {d} bare\n", .{ cse.rows.len, h[0], h[1] });
        try testing.expect(h[1] >= 20 and h[1] <= @as(usize, if (full) 28 else 60));
        if (o.mhc_pf_split) {
            var p = o;
            p.rank = 1;
            const other = try group.emitGroup(a, &cfg, &w, p, false, &enc, cse.rows, cse.start);
            try testing.expectEqual(cs.len, other.len);
            for (cs, other) |x, y| {
                try testing.expectEqualStrings(x.name, y.name);
                try testing.expectEqual([4]u8{ x.member, @intFromBool(x.side), @intCast(x.mark), @intCast(x.wait) }, [4]u8{ y.member, @intFromBool(y.side), @intCast(y.mark), @intCast(y.wait) });
            }
        }
    };
}

test "TF_DSV41_PF_GROUP_SIDE: a wait left out and a buffer without its second copy are told" {
    const branches = @import("branches.zig");
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    const w = try widths(a);
    for (sizes) |most| for ([_]block.Options{ beside, halves(beside, 0, true, false) }) |o| {
        const good = try group.emitGroup(a, &cfg, &w, o, false, &enc, whole8[0..most], 8192);
        var waits: usize = 0;
        for (good, 0..) |c, i| if (c.wait > 0) {
            const cs = try a.dupe(calls.Call, good);
            cs[i].wait = 0;
            waits += 1;
            const found = branches.shared(a, cs) catch continue; // the program's marks no longer fit together
            if (found.len > 0) continue;
            // needless, and only there: a fifth member's part of layer 0 opens with its positions, and its embedding, the next
            // call, sends on the main stream and so waits for everything
            errdefer std.debug.print("{d} members, call {d} {s} without its wait, then {s}\n", .{ most, i, c.name, good[i + 1].name });
            try testing.expect(most > 4 and std.mem.eql(u8, c.name, "glue.positions"));
            try testing.expect(good[i + 1].join and std.mem.eql(u8, good[i + 1].name, "glue.embed") and good[i + 1].member == c.member);
        };
        // four members: both first sums, member 0's attention, the sums of members 2 and 3 at the least
        try testing.expect(waits >= 19 * 5);
        const cs = try a.dupe(calls.Call, good);
        var n: usize = 0;
        for (cs) |*c| n += try rename(a, c, if (o.mhc_pf_split) "L.k4~x1~mhc.swap" else "L.k4~x1~part", if (o.mhc_pf_split) "L.mhc.swap" else "L.part");
        try testing.expect(n > 0 and (try branches.shared(a, cs)).len > 0);
    };
}

test "TF_DSV41_PF_GROUP_SIDE beside TF_DSV41_INDEX_TP_SHARD: a step that sends on the main stream finds no exchange on its way (0202 inside 0409's groups)" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    const w = try widths(a);
    for ([_]block.Options{ beside, halves(beside, 0, true, true) }) |base_o| for ([_]bool{ false, true }) |shard| {
        var o = base_o;
        o.index_tp_shard = shard;
        o.stream_rb = 2;
        for (sizes) |most| {
            const cs = try group.emitGroup(a, &cfg, &w, o, false, &enc, whole8[0..most], 98304);
            // as `hidden` counts: a wait is for everything up to its mark, a join for everything
            var marks: [8]usize = @splat(0);
            var sent: usize = 0;
            var waited: usize = 0;
            var gathers: usize = 0;
            var beside_side: usize = 0;
            for (cs) |c| {
                waited = @max(waited, if (c.join) sent else if (c.wait > 0) marks[c.wait - 1] else waited);
                if (std.mem.eql(u8, c.name, "glue.select_gather")) {
                    gathers += 1;
                    if (sent > waited) beside_side += 1;
                }
                if (c.side) {
                    sent += 1;
                    marks[c.mark - 1] = sent;
                }
            }
            std.debug.print("0202 in 0409: {d} members, split {}, shard {}: {d} gathers, {d} while a side exchange may be on its way\n", .{ most, o.mhc_pf_split, shard, gathers, beside_side });
            try testing.expectEqual(shard, gathers > 0);
            try testing.expectEqual(@as(usize, 0), beside_side);
        }
    };
}

test "TF_DSV41_PF_GROUP: under the live server's settings no group is refused, at any start and last member" {
    const cfg: Config = .{};
    for ([_]bool{ false, true }) |fp8| for ([_]bool{ false, true }) |trace| for ([_]i64{ 0, 16, 2048, 8192, 40960, 131072, 500000, limit - group.max_members * 2048 }) |start| for ([_]i64{ 256, 257, 300, 511, 512, 513, 777, 1024, 1337, 2047, 2048 }) |tail| for (1..group.max_members) |whole| {
        errdefer std.debug.print("refused: start {d}, last member {d}, {d} members, 8-bit {}, traced {}\n", .{ start, tail, whole + 1, fp8, trace });
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const w = try widths(arena.allocator());
        var o = served;
        o.trace = trace;
        o.pf_moe_bf16_y = fp8;
        var rows: [group.max_members]i64 = @splat(2048);
        rows[whole] = tail;
        _ = try group.emitGroup(arena.allocator(), &cfg, &w, o, fp8, &enc, rows[0 .. whole + 1], start);
    };
}

/// Rows of a short last member at which the split, the few-row paths and the segments' own buckets change.
const short_tails = [_]i64{ 256, 511, 512, 513, 1024, 1025, 1800, 2047, 2048 };

/// What a full group of `most` members and the forward's own programs have room for under `o`.
fn roomOf(a: std.mem.Allocator, cfg: *const Config, w: *const block.Widths, o: block.Options, most: usize) ![2]buffers.Plan {
    const last = (1 << 20) - @as(i64, @intCast(most)) * 2048 - 2;
    var own: buffers.Plan = .{ .a = a };
    for ([_]i64{ 0, last }) |start| try own.add(try group.emitGroup(a, cfg, w, o, true, &enc, whole8[0..most], start));
    var forward: buffers.Plan = .{ .a = a };
    for ([_]i64{ 0, (1 << 20) - 2048 }) |start| try forward.add(try bp.emitReplay(a, cfg, w, o, &enc, 2048, start, .encoder));
    for ((try bp.planUnsplit(a, cfg, w, o, &enc, 2048)).items) |cs| try forward.add(cs);
    try @import("index_scratch.zig").plan(&forward, 2048, o, cfg, "");
    return .{ own, forward };
}

/// Every buffer of `cs` inside `room`.
fn fits(a: std.mem.Allocator, room: *const [2]buffers.Plan, cs: []const calls.Call) !void {
    var p: buffers.Plan = .{ .a = a };
    try p.add(cs);
    for (p.sizes.keys(), p.sizes.values()) |r, v| {
        const have = room[if (std.mem.indexOf(u8, r, fp.K4.tag) != null) 0 else 1].sizes.get(r) orelse 0;
        errdefer std.debug.print("{s}: {d} bytes, {d} planned\n", .{ r, v, have });
        try testing.expect(v <= have);
    }
}

/// Both ranks run the same calls on the same streams with the same marks.
fn ranksAlike(a: std.mem.Allocator, cfg: *const Config, w: *const block.Widths, o: block.Options, cs: []const calls.Call, cse: Case) !void {
    var p = o;
    p.rank = 1 - o.rank;
    const other = try group.emitGroup(a, cfg, w, p, true, &enc, cse.rows, cse.start);
    try testing.expectEqual(cs.len, other.len);
    for (cs, other) |x, y| {
        try testing.expectEqualStrings(x.name, y.name);
        try testing.expectEqual([4]u8{ x.member, @intFromBool(x.side), @intCast(x.mark), @intCast(x.wait) }, [4]u8{ y.member, @intFromBool(y.side), @intCast(y.mark), @intCast(y.wait) });
    }
}

test "TF_DSV41_PF_GROUP with ROUTER_OWN and DENSE_JOIN, and Engram's exchanges hidden or not: the bytes of its own segments, both ranks alike, no buffer past its plan" {
    // the segments run under the same switches: on against off is not compared here (joined calls are other launches)
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    var w = try widths(a);
    try fiveBits(&w);
    var pairs: usize = 0;
    var own_routes: usize = 0;
    for ([_]block.Options{ routed(halves(served, 0, true, true)), routed(engramHalves(0, true, false)), routed(engramHalves(1, true, false)), routed(engramHalves(0, true, true)), routed(engramHalves(1, true, true)) }) |base| {
        var o = base;
        o.pfd = &fused_dense;
        o.pfd_join = true;
        for (cases) |cse| {
            for ([_]bool{ false, true }) |fp8| try testing.expect(try sameAsSingly(o, cse, true, fp8, null));
            const cs = try group.emitGroup(a, &cfg, &w, o, true, &enc, cse.rows, cse.start);
            for (cs) |c| {
                pairs += @intFromBool(std.mem.eql(u8, c.name, "tf_dsv41_pfdense_v1.pair"));
                own_routes += @intFromBool(c.glue and std.mem.eql(u8, c.name, "glue.mhc_gather_out") and c.args.len == 7);
            }
            if (!o.pf_group_side) continue;
            var q = o;
            q.pfd_join = false;
            const apart = try hidden(a, try group.emitGroup(a, &cfg, &w, q, true, &enc, cse.rows, cse.start));
            try testing.expectEqual(apart[0], (try hidden(a, cs))[0]);
            try ranksAlike(a, &cfg, &w, o, cs, cse);
        }
        for (sizes) |most| {
            const room = try roomOf(a, &cfg, &w, o, most);
            for (short_tails) |tail| for (1..most) |whole| for ([_]i64{ 0, 16384, (1 << 20) - @as(i64, @intCast(most)) * 2048 - 2 }) |start| {
                var ta = std.heap.ArenaAllocator.init(testing.allocator);
                defer ta.deinit();
                var rows = whole8;
                rows[whole] = tail;
                try fits(ta.allocator(), &room, try group.emitGroup(ta.allocator(), &cfg, &w, o, true, &enc, rows[0 .. whole + 1], start));
            };
        }
    }
    try testing.expect(pairs > 0 and own_routes > 0);
}

/// Plus-Ten's projections (arms PT1, RAP): 4 bits in layers 0 to 18, 5 in layer 19's attention; the rest at 5 here.
pub fn plusTen(a: std.mem.Allocator) !block.Widths {
    var w = try widths(a);
    try fiveBits(&w);
    var four: usize = 0;
    var it = w.dense.iterator();
    while (it.next()) |d| if (d.value_ptr.* == 10) {
        const key = d.key_ptr.*;
        const L = try std.fmt.parseInt(u32, key[1..std.mem.indexOfScalar(u8, key, '.').?], 10);
        if (L > 18) continue;
        d.value_ptr.* = 8;
        four += 1;
    };
    try testing.expect(four > 0);
    return w;
}

test "TF_DSV41_PF_GROUP with every reading switch of round three together, on 4-bit and 5-bit projections: a group leaves what its segments leave, inside a plan made for pictures" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    const w = try plusTen(a);
    for ([_]u32{ 0, 1 }) |rank| {
        var o = routed(engramHalves(rank, true, true)); // ROUTER_OWN, GROUP_SIDE_ENGRAM
        o.pfd = &fused_dense;
        o.pfd_join = true;
        o.pf_moe_bf16_y = true;
        o.gm_gu2 = true;
        o.gm_fp8_wide = 4096;
        o.attn_pf_cuda = true;
        o.attn_rms2_cuda = true;
        o.attn_pf_x8 = true;
        const po = @import("image_opts.zig").planWith(o, true, true);
        // the group's own, planned as text, for four members and for the most; the forward's, for pictures
        var own: [2]buffers.Plan = .{ .{ .a = a }, .{ .a = a } };
        for (&own, [_]usize{ 4, group.max_members }) |*p, most| for ([_]i64{ 0, (1 << 20) - @as(i64, @intCast(most)) * 2048 - 2 }) |start| try p.add(try group.emitGroup(a, &cfg, &w, o, true, &enc, whole8[0..most], start));
        var forward: buffers.Plan = .{ .a = a };
        for ([_]i64{ 0, (1 << 20) - 2048 }) |start| try forward.add(try bp.emitReplay(a, &cfg, &w, po, &enc, 2048, start, .encoder));
        for ((try bp.planUnsplit(a, &cfg, &w, po, &enc, 2048)).items) |cs| try forward.add(cs);
        try @import("index_scratch.zig").plan(&forward, 2048, po, &cfg, "");
        for (cases) |cse| {
            for ([_]bool{ false, true }) |writers| try testing.expect(try sameAt(&w, o, cse, writers, true, null));
            const cs = try group.emitGroup(a, &cfg, &w, o, true, &enc, cse.rows, cse.start);
            try ranksAlike(a, &cfg, &w, o, cs, cse);
            try fits(a, &.{ own[if (cse.rows.len <= 4) 0 else 1], forward }, cs);
            // attention's four products of every encoder layer take its 8-bit output, at the width the layer has
            var at: [2]usize = @splat(0);
            for (cs) |c| if (std.mem.eql(u8, c.name, "tf_dsv41_pfdense_v1.gemm_x8")) switch (c.args[7].arg.i) {
                8 => at[0] += 1,
                10 => at[1] += 1,
                else => return error.TestUnexpectedResult,
            };
            try testing.expectEqual([2]usize{ 19 * 4 * cse.rows.len, 4 * cse.rows.len }, at);
        }
    }
}

test "TF_DSV41_PF_GROUP with GM_FP8_WIDE and GM_GU2, alone and with every reading switch: one plan of 128 members for gate / up and down from 4,096 rows on, no buffer past its plan" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    var w = try widths(a);
    try fiveBits(&w);
    var wides: usize = 0;
    var shorts: usize = 0;
    for ([_]block.Options{ halves(beside, 0, true, true), halves(beside, 1, true, true), routed(engramHalves(0, true, true)), routed(engramHalves(1, true, true)) }) |base| {
        var o = base;
        o.pfd = &fused_dense;
        o.pfd_join = o.pf_router_own;
        o.pf_moe_bf16_y = true;
        o.gm_gu2 = true;
        o.gm_fp8_wide = 4096;
        for (cases) |cse| {
            try testing.expect(try sameAsSingly(o, cse, true, true, null));
            const cs = try group.emitGroup(a, &cfg, &w, o, true, &enc, cse.rows, cse.start);
            _ = try hidden(a, cs);
            try ranksAlike(a, &cfg, &w, o, cs, cse);
        }
        for (sizes) |most| {
            const room = try roomOf(a, &cfg, &w, o, most);
            for (short_tails) |tail| for (1..most) |whole| {
                var rows = whole8;
                rows[whole] = tail;
                const cs = try group.emitGroup(a, &cfg, &w, o, true, &enc, rows[0 .. whole + 1], 16384);
                const on = @as(i64, @intCast(whole)) * 2048 + tail >= 4096;
                var seen: [3]usize = @splat(0);
                var order: ?calls.Tensor = null;
                for (cs) |c| {
                    if (c.glue and std.mem.eql(u8, c.name, "glue.gm_plan")) {
                        seen[0] += 1;
                        try testing.expectEqual(@as(i64, if (on) 128 else 64), c.args[8].arg.i);
                        order = c.args[1].arg.t;
                    } else if (std.mem.eql(u8, c.name, "tf_dsv41_x3gm_v1.gateup2")) {
                        seen[1] += 1;
                        try testing.expectEqual(@as(i64, if (on) 2 else 1), c.args[18].arg.i);
                        try testing.expectEqualDeep(order.?, c.args[5].arg.t);
                    } else if (std.mem.eql(u8, c.name, "tf_dsv41_x3gm_v1.down2")) {
                        seen[2] += 1;
                        try testing.expectEqual(@as(i64, if (on) 1 else 0), c.args[13].arg.i);
                        try testing.expectEqualDeep(order.?, c.args[3].arg.t);
                    }
                }
                try testing.expectEqual([3]usize{ 20, 20, 20 }, seen);
                if (on) wides += 1 else shorts += 1;
                try fits(a, &room, cs);
            };
        }
    }
    try testing.expect(wides > 0 and shorts > 0);
}
