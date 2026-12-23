//! A decode window's L2 prefetch (TF_DSV41_L2PF): each site's sources, the table rows, the side-stream launches.

const std = @import("std");
const block = @import("block.zig");
const buffers = @import("buffers.zig");
const config = @import("config.zig");
const Emitter = block.Emitter;
const L2Src = block.Emitter.L2Src;
const L2Site = block.Emitter.L2Site;

/// True when `block_attn.attention(L)` bypasses the indexer (`ix_wp`, `ix_wq_b`, scoring) via `iota_vis`.
pub fn skipIndexFor(e: *const Emitter, L: u32) bool {
    const md = e.cfg.mode(L);
    const indexer = md == .full or md == .reindex;
    if (!indexer or !e.o.short_idx_skip or e.o.front_stage) return false;
    const idx_ratio: i64 = if (md == .reindex) e.cfg.compressRatio(e.cfg.kvSource(L).?) else e.cfg.compressRatio(L);
    return idx_ratio > 0 and e.end() <= idx_ratio * @as(i64, e.cfg.index_topk);
}

/// l2pf._lin_tensors: every projection's suh and svh, then their trellis words; a float projection's matrix whole.
pub fn linSrcs(e: *Emitter, out: *std.ArrayList(L2Src), ws: []const []const u8, ks: []const i64, ns: []const i64) !void {
    const fl = @import("float_linear.zig");
    for (ws, ks, ns) |w, k, n| if (e.w.plain(w)) {
        const bytes: u64 = if (e.o.engram_wkv_fp8 and fl.isEngramWkv(w) and (k & 31) == 0)
            @intCast(fl.engramFp8Bytes(@intCast(n), @intCast(k)))
        else
            @intCast(2 * k * n);
        try out.append(e.a, .{ .kind = .weight, .name = try e.fmt("{s}.plain", .{w}), .bytes = bytes });
    } else try out.appendSlice(e.a, &.{
        .{ .kind = .weight, .name = try e.fmt("{s}.suh", .{w}), .bytes = @intCast(2 * k) },
        .{ .kind = .weight, .name = try e.fmt("{s}.svh", .{w}), .bytes = @intCast(2 * n) },
    });
    for (ws, ks, ns) |w, k, n| if (!e.w.plain(w)) try out.append(e.a, .{ .kind = .words, .name = w, .bytes = try e.trellisBytes(w, k, n) });
}

/// Site `site`'s sources: "o" and "f" of block `L`, "x" of the block before `L` (its table is "s.L<L>.pf.x").
pub fn l2pfSources(e: *Emitter, L: u32, site: L2Site) ![]const L2Src {
    var out: std.ArrayList(L2Src) = .empty;
    switch (site) {
        .o => {
            const D: i64 = e.cfg.hidden;
            const g = try e.rankGroups();
            const ki: i64 = @divExact(@as(i64, e.cfg.heads) * e.cfg.head_dim, @as(i64, e.cfg.o_groups));
            const ws = try e.a.alloc([]const u8, g);
            const ks = try e.a.alloc(i64, g);
            const ns = try e.a.alloc(i64, g);
            for (ws, ks, ns, 0..) |*w, *k, *n, i| {
                w.* = try e.fmt("L{d}.attn.wo_a.{d}", .{ L, i });
                k.* = ki;
                n.* = e.cfg.o_lora;
            }
            try e.linSrcs(&out, ws, ks, ns);
            try e.linSrcs(&out, &.{try e.fmt("L{d}.attn.wo_b", .{L})}, &.{@as(i64, g) * e.cfg.o_lora}, &.{D});
        },
        .f => {
            const D: i64 = e.cfg.hidden;
            const I: i64 = (try @import("partition.zig").expertShare(e.cfg, e.o.rank, e.o.world)).len;
            const ex = e.cfg.expertsOf(L);
            const sh = try e.fmt("L{d}.moe.shared.0.w1", .{L});
            const k2: u64 = try e.w.k2(sh);
            const shared: u64 = @as(u64, @intCast(@divExact(D, 16) * @divExact(I, 16))) * 8 * k2 * 2;
            const gate_bytes: u64 = @as(u64, ex.count) * @as(u64, @intCast(D)) * 2;
            const bias_bytes: u64 = @as(u64, ex.count) * 4;
            const tp_g = try e.fmt("s.L{d}.ex.tp_g", .{L});
            const tp_u = try e.fmt("s.L{d}.ex.tp_u", .{L});
            try out.append(e.a, .{ .kind = .weight, .name = try e.fmt("L{d}.moe.bias", .{L}), .bytes = bias_bytes });
            try out.append(e.a, .{ .kind = .weight, .name = try e.fmt("L{d}.moe.gate", .{L}), .bytes = gate_bytes });
            const kt: u64 = @intCast(@divExact(D, 16));
            const f_budget = e.o.siteBudget(.f);
            const rem: u64 = if (f_budget > gate_bytes) f_budget - gate_bytes else 0;
            const stripe_bytes: u64 = shared / 16;
            const head_bytes: u64 = @min(stripe_bytes, (rem / 32) / 16 * 16);
            if (e.o.l2pf_f2 and kt % 16 == 0 and shared % 16 == 0 and head_bytes >= 16) {
                // F2: K-major interleaved early stripe heads matching x3ld_epi GU (SK=4, W=4 -> 16 K-stripes)
                for (0..16) |si| {
                    const off: u64 = @as(u64, @intCast(si)) * stripe_bytes;
                    try out.append(e.a, .{ .kind = .expert, .name = tp_g, .index = ex.count, .offset = off, .bytes = head_bytes });
                    try out.append(e.a, .{ .kind = .expert, .name = tp_u, .index = ex.count, .offset = off, .bytes = head_bytes });
                }
            } else {
                try out.appendSlice(e.a, &.{
                    .{ .kind = .expert, .name = tp_g, .index = ex.count, .bytes = shared },
                    .{ .kind = .expert, .name = tp_u, .index = ex.count, .bytes = shared },
                });
            }
        },
        .x => {
            const xg = try e.xGroup(L);
            try e.linSrcs(&out, xg.ws, xg.ks, xg.ns);
            const qg = try e.qGroup(L);
            const reorder = blk: {
                const raw = std.c.getenv("TF_DSV41_L2PF_X_REORDER") orelse break :blk true;
                const s = std.mem.span(raw);
                if (s.len == 0) break :blk true;
                break :blk !(std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false") or std.mem.eql(u8, s, "off"));
            };
            if (reorder and qg.ws.len == 2) {
                // Indexer layers: warm ix_wq_b before wq_b so the critical-path side indexer finishes sooner.
                const ws = [_][]const u8{ qg.ws[1], qg.ws[0] };
                const ks = [_]i64{ qg.ks[1], qg.ks[0] };
                const ns = [_]i64{ qg.ns[1], qg.ns[0] };
                try e.linSrcs(&out, &ws, &ks, &ns);
            } else {
                try e.linSrcs(&out, qg.ws, qg.ks, qg.ns);
            }
        },
    }
    return out.items;
}

/// Site "x" for an indexer layer whose indexer is skipped at short context: xGroup + wq_b only (omits unused ix_wq_b).
pub fn l2pfSourcesNoIx(e: *Emitter, L: u32) ![]const L2Src {
    var out: std.ArrayList(L2Src) = .empty;
    const xg = try e.xGroup(L);
    try e.linSrcs(&out, xg.ws, xg.ks, xg.ns);
    const qg = try e.qGroup(L);
    if (qg.ws.len > 0) try e.linSrcs(&out, qg.ws[0..1], qg.ks[0..1], qg.ns[0..1]);
    return out.items;
}

/// Reads TF_DSV41_L2PF_SKIP_IX (default true; kept out of block.Options so persistent session identity stays stable).
pub fn skipIxEnabled() bool {
    const raw = std.c.getenv("TF_DSV41_L2PF_SKIP_IX") orelse return true;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t");
    if (s.len == 0) return true;
    return !(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off"));
}

/// Registers persistent "s.L<i>.pf.x.noix" table buffers in `p` so short-context decode programs can bind them.
pub fn addShortTables(p: *buffers.Plan, a: std.mem.Allocator, cfg: *const config.Config, w: *const block.Widths, o: block.Options, layers: []const u32) !void {
    if (o.format == .release_fp8 or !o.short_idx_skip or !skipIxEnabled() or o.front_stage) return;
    if ((o.l2pf_site_mask & 4) == 0) return;
    var e: Emitter = .{ .a = a, .cfg = cfg, .w = w, .o = o, .n = 1, .start = 0 };
    for (layers) |L| {
        const md = cfg.mode(L);
        if (md != .full and md != .reindex) continue;
        const rows = e.takeBudget(try e.srcSizes(try l2pfSourcesNoIx(&e, L)), o.siteBudget(.x));
        if (rows <= 0) continue;
        const role = try std.fmt.allocPrint(p.a, "s.L{d}.pf.x.noix", .{L});
        const bytes: u64 = @intCast(rows * 16);
        const g = try p.sizes.getOrPut(p.a, role);
        if (!g.found_existing) {
            g.value_ptr.* = bytes;
        } else {
            g.value_ptr.* = @max(g.value_ptr.*, bytes);
        }
    }
}

pub fn headSources(e: *Emitter) ![]const L2Src {
    var out: std.ArrayList(L2Src) = .empty;
    const D: i64 = e.cfg.hidden;
    const V: i64 = (try @import("partition.zig").share(e.cfg.vocab, e.o.rank, e.o.world)).len;
    try e.linSrcs(&out, &.{"head"}, &.{D}, &.{V});
    return out.items;
}

pub fn srcSizes(e: *Emitter, srcs: []const L2Src) ![]const u64 {
    const out = try e.a.alloc(u64, srcs.len);
    for (srcs, out) |x, *y| y.* = x.bytes;
    return out;
}

/// l2pf.take: spans of `sizes` in order within `budget`, the last one's head.
pub fn takeBudget(_: *const Emitter, sizes: []const u64, budget: u64) i64 {
    var left = budget;
    var rows: i64 = 0;
    for (sizes) |s| {
        if (left < 16) break;
        const n = @min(left, s) / 16 * 16;
        if (n == 0) continue;
        rows += 1;
        left -= n;
    }
    return rows;
}

/// l2pf.take: spans of `sizes` in order within the default budget, the last one's head.
pub fn take(e: *const Emitter, sizes: []const u64) i64 {
    return e.takeBudget(sizes, e.o.l2pf_budget);
}

/// Site "o" (after wq_b): wo_a's groups, then wo_b; l2pf segments.
pub fn prefetchO(e: *Emitter, L: u32) !void {
    if (e.o.format == .release_fp8) return; // no trellis words to prefetch: the release path runs without L2PF
    if ((e.o.l2pf_site_mask & 1) == 0) return;
    if (e.o.l2pf_o_no_ix and (e.cfg.mode(L) == .full or e.cfg.mode(L) == .reindex)) return;
    const sizes = try e.srcSizes(try e.l2pfSources(L, .o));
    const budget = e.o.siteBudget(.o);
    var total: u64 = 0;
    var left = budget;
    for (sizes) |s| {
        if (left < 16) break;
        const n = @min(left, s) / 16 * 16;
        total += n;
        left -= n;
    }
    const rows = e.takeBudget(sizes, budget);
    if (rows == 0 or total == 0) return;
    const pieces = std.math.divCeil(u64, total, @intCast(e.o.l2pf_chunk)) catch 1;
    const grid: i64 = @max(1, @min(e.o.sms, @as(i64, @intCast(std.math.divCeil(u64, pieces, 128) catch 1))));
    try e.ext("tf_dsv41_l2pf_v1.segments", &.{ .{ .opaque_table = (try e.buf("s.L{d}.pf.o", .{L}, .i64, &.{ rows, 2 })).t }, .{ .i = grid }, .{ .i = 128 }, .{ .i = e.o.l2pf_chunk }, .{ .b = true } });
}

pub fn paced(e: *Emitter, role: []const u8, rows: i64) !void {
    if (rows == 0) return;
    const ns: i64 = @max(1, @as(i64, @intFromFloat(@round(@as(f64, @floatFromInt(e.o.l2pf_chunk)) / e.o.l2pf_pace_gbps))));
    try e.ext("tf_dsv41_l2pace_v1.paced", &.{ .{ .opaque_table = (try e.buf("{s}", .{role}, .i64, &.{ rows, 2 })).t }, .{ .i = e.o.l2pf_pace_ctas }, .{ .i = e.o.l2pf_chunk }, .{ .i = ns }, .{ .i = e.o.l2pf_delay_ns } });
}

/// Site "f" (after the attention sublayer): the router's gate, then the shared expert's gate and up trellises.
pub fn prefetchF(e: *Emitter, L: u32) !void {
    if (e.o.format == .release_fp8) return;
    if ((e.o.l2pf_site_mask & 2) == 0) return;
    try e.paced(try e.fmt("s.L{d}.pf.f", .{L}), e.takeBudget(try e.srcSizes(try e.l2pfSources(L, .f)), e.o.siteBudget(.f)));
}

/// Site "x" for prefill: always includes ix_wq_b because prefill attention still executes the indexer projection.
pub fn prefetchX(e: *Emitter, nxt: u32) !void {
    if (e.o.format == .release_fp8) return;
    if ((e.o.l2pf_site_mask & 4) == 0) return;
    try e.paced(try e.fmt("s.L{d}.pf.x", .{nxt}), e.takeBudget(try e.srcSizes(try e.l2pfSources(nxt, .x)), e.o.siteBudget(.x)));
}

/// Site "x" for decode: omits unused ix_wq_b when decode attention skips the indexer at short context.
pub fn prefetchXDecode(e: *Emitter, nxt: u32) !void {
    if (e.o.format == .release_fp8) return;
    if ((e.o.l2pf_site_mask & 4) == 0) return;
    if (skipIxEnabled() and skipIndexFor(e, nxt)) {
        try e.paced(try e.fmt("s.L{d}.pf.x.noix", .{nxt}), e.takeBudget(try e.srcSizes(try l2pfSourcesNoIx(e, nxt)), e.o.siteBudget(.x)));
        return;
    }
    try e.paced(try e.fmt("s.L{d}.pf.x", .{nxt}), e.takeBudget(try e.srcSizes(try e.l2pfSources(nxt, .x)), e.o.siteBudget(.x)));
}

/// Head prefetch (after the last layer's MoE, before lm_head): head.suh, head.svh, head trellis words.
pub fn prefetchHead(e: *Emitter) !void {
    if (e.o.format == .release_fp8) return;
    if (e.o.l2pf_budget_head < 16) return;
    try e.paced("s.head.pf", e.takeBudget(try e.srcSizes(try e.headSources()), e.o.l2pf_budget_head));
}

/// DSpark-specific paced L2PF sites gated independently by `e.o.ds_l2pf_mask` (1=O, 2=F, 4=X, 8=HEAD).
pub fn dsPrefetchO(e: *Emitter, L: u32) !void {
    if (e.o.format == .release_fp8 or (e.o.ds_l2pf_mask & 1) == 0) return;
    try e.paced(try e.fmt("s.L{d}.pf.o", .{L}), e.takeBudget(try e.srcSizes(try e.l2pfSources(L, .o)), e.o.siteBudget(.o)));
}

pub fn dsPrefetchF(e: *Emitter, L: u32) !void {
    if (e.o.format == .release_fp8 or (e.o.ds_l2pf_mask & 2) == 0) return;
    try e.paced(try e.fmt("s.L{d}.pf.f", .{L}), e.takeBudget(try e.srcSizes(try e.l2pfSources(L, .f)), e.o.siteBudget(.f)));
}

pub fn dsPrefetchX(e: *Emitter, nxt: u32) !void {
    if (e.o.format == .release_fp8 or (e.o.ds_l2pf_mask & 4) == 0) return;
    try e.paced(try e.fmt("s.L{d}.pf.x", .{nxt}), e.takeBudget(try e.srcSizes(try e.l2pfSources(nxt, .x)), e.o.siteBudget(.x)));
}

pub fn dsPrefetchHead(e: *Emitter) !void {
    if (e.o.format == .release_fp8 or (e.o.ds_l2pf_mask & 8) == 0) return;
    try prefetchHead(e);
}
