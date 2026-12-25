//! A prefill segment's mHC sites: the coefficient sets, site / boundary pieces, `_finish_k`, the head.

const std = @import("std");
const calls = @import("block_calls.zig");
const moe = @import("block_moe.zig");
const ced = @import("ced.zig");
const mhc_split = @import("mhc_split.zig");
const prefill = @import("block_prefill.zig");
const E = prefill.E;
const Arg = calls.Arg;
const pf_rows = prefill.pf_rows;
const mhc_bm = prefill.mhc_bm;
const split_rows = prefill.split_rows;
const cdiv = prefill.cdiv;
const Seg = prefill.Seg;
const pieceAt = prefill.Seg.pieceAt;
const rowsOf = prefill.Seg.rowsOf;

// -- mHC -----------------------------------------------------------------------------------------------------

pub fn coefs(e: *E, set: u1) ![3]Arg {
    return .{
        try e.buf("w.c{d}.pre", .{set}, .f32, &.{ e.n, 4 }),
        try e.buf("w.c{d}.post", .{set}, .f32, &.{ e.n, 4 }),
        try e.buf("w.c{d}.comb", .{set}, .f32, &.{ e.n, 16 }),
    };
}

/// DSpark's tap (forward._layers): the new streams' mean at a boundary entering a target layer.
fn tapOf(e: *E, L: u32, which: []const u8, mode: moe.Mode) !?Arg {
    if (!e.o.taps or mode != .boundary or !std.mem.eql(u8, which, "hc_attn")) return null;
    const t = e.cfg.dspark_targets.items();
    const j = std.mem.indexOfScalar(u32, t, L) orelse return null;
    const D: i64 = e.cfg.hidden;
    return try e.view(.{ .buf = "w.taps" }, .bf16, &.{ e.n, D }, &.{ @as(i64, @intCast(t.len)) * D, 1 }, @as(i64, @intCast(j)) * D * 2);
}

/// The exchange a post reads: the attention's partials at the FFN site, the MoE's anywhere else (layer-scoped).
fn gathered(e: *E, which: []const u8) !Arg {
    const D: i64 = e.cfg.hidden;
    if (std.mem.eql(u8, which, "hc_ffn")) return e.buf("L.recv.attn", .{}, .bf16, &.{ e.o.world, e.n, D });
    return e.buf("L.recv.moe", .{}, .bf16, &.{ e.o.world, e.n, D });
}

pub fn fusedOk(e: *const E, m: i64) bool {
    return e.o.mhc_pf_fused and m >= pf_rows and e.cfg.hidden == 5120 and e.cfg.hc_mult == 4;
}

pub fn emitFused(
    e: *E,
    L: u32,
    which: []const u8,
    mode: moe.Mode,
    x: Arg,
    xout: Arg,
    g0: Arg,
    g1: Arg,
    prev: [3]Arg,
    next: [3]Arg,
    out: Arg,
    tap: ?Arg,
    m: i64,
) !void {
    const D: i64 = e.cfg.hidden;
    const hm: i64 = e.cfg.hc_mult;
    const post = mode == .boundary;
    const b0 = try e.empty(.bf16);
    const f0 = try e.empty(.f32);
    const fnw = try e.buf("s.L{d}.{s}.fn16", .{ L, which }, .bf16, &.{ 6 * hm, hm * D });
    const base = try e.weight("L{d}.{s}.base", .{ L, which }, .f32, &.{6 * hm});
    const scale = try e.weight("L{d}.{s}.scale", .{ L, which }, .f32, &.{3});
    const nw = try e.weight("L{d}.{s}", .{ L, if (std.mem.eql(u8, which, "hc_attn")) "attn_norm" else "ffn_norm" }, .f32, &.{D});
    try e.ext("tf_dsv41_mhc_pf_v1.fused", &.{
        x,                                    if (post) xout else b0,
        if (post) g0 else b0,                 if (post) g1 else b0,
        if (post) prev[1] else f0,            if (post) prev[2] else f0,
        if (mode != .site1) prev[0] else f0,  fnw,
        base,                                 scale,
        nw,                                   out,
        next[0],                              next[1],
        next[2],                              tap orelse b0,
        .{ .i = m },                          .{ .i = @backingInt(mode) },
        .{ .f = E.dec(e.cfg.eps) },           .{ .f = E.dec(e.cfg.hc_eps) },
        .{ .f = E.dec(e.cfg.hc_post_alpha) }, .{ .i = e.cfg.hc_sinkhorn_iters },
    });
}

pub fn mhcSwap(e: *E, part: Arg, cut: mhc_split.Cut, pack: bool) !void {
    const swap = try e.buf("L.mhc.swap", .{}, .bf16, &.{ 2, cut.big(), e.cfg.hidden });
    try e.glue("mhc_swap", &.{ part, swap, .{ .i = cut.h0 }, .{ .b = pack } });
}

/// Where a gather of both ranks' rows lands first when the halves differ by a row; even halves land in place.
pub fn landing(e: *E, cut: mhc_split.Cut) !Arg {
    return if (cut.even()) e.empty(.bf16) else e.buf("L.mhc.swap", .{}, .bf16, &.{ 2, cut.big(), e.cfg.hidden });
}

pub fn syncTail(e: *E, cut: mhc_split.Cut) !void {
    const D: i64 = e.cfg.hidden;
    const c = try coefs(e, e.coef);
    const tx = try e.buf("L.mhc.tail_x", .{}, .bf16, &.{ 2, ced.ring, 4 * D });
    const tc = try e.buf("L.mhc.tail_c", .{}, .f32, &.{ 2, ced.ring, 16 });
    try e.glue("mhc_sync_tail", &.{ try e.streams(), c[0], c[1], c[2], tx, tc, .{ .i = cut.h0 } });
}

fn splitPair(e: *E, which: []const u8, cut: mhc_split.Cut, lo: i64, m: i64) ![2]Arg {
    const D: i64 = e.cfg.hidden;
    const role: []const u8 = if (std.mem.eql(u8, which, "hc_ffn")) "L.part" else "L.moe16";
    const part_buf = try e.buf("{s}", .{role}, .bf16, &.{ cut.n, D });
    const swap = try e.buf("L.mhc.swap", .{}, .bf16, &.{ 2, cut.big(), D });
    const own_g = try rowsOf(e, part_buf, .bf16, lo, m, D);
    const peer_row = (1 - @as(i64, e.o.rank)) * cut.big();
    const peer_g = try e.view(swap.t.role, .bf16, &.{ m, D }, &.{ D, 1 }, peer_row * D * 2);
    return if (e.o.rank == 0) .{ own_g, peer_g } else .{ peer_g, own_g };
}

fn siteSharded(s: *Seg, L: u32, which: []const u8, mode: moe.Mode, cut: mhc_split.Cut) !void {
    const e = s.e;
    const n = e.n;
    const D: i64 = e.cfg.hidden;
    const mine = cut.mine(e.o.rank);
    const lo = mine[0];
    const m = mine[1] - lo;
    const post = mode == .boundary;
    const b0 = try e.empty(.bf16);
    const f0 = try e.empty(.f32);
    const x = try rowsOf(e, try e.streams(), .bf16, lo, m, 4 * D);
    const prev_all = try coefs(e, e.coef);
    const next_all = try coefs(e, 1 - e.coef);
    const pv: [3]Arg = .{ try rowsOf(e, prev_all[0], .f32, lo, m, 4), try rowsOf(e, prev_all[1], .f32, lo, m, 4), try rowsOf(e, prev_all[2], .f32, lo, m, 16) };
    const nx: [3]Arg = .{ try rowsOf(e, next_all[0], .f32, lo, m, 4), try rowsOf(e, next_all[1], .f32, lo, m, 4), try rowsOf(e, next_all[2], .f32, lo, m, 16) };
    const out_s_buf = try e.buf("L.mhc.out_s", .{}, .bf16, &.{ cut.big(), D });
    const out_s = try rowsOf(e, out_s_buf, .bf16, 0, m, D);
    const swap = try e.buf("L.mhc.swap", .{}, .bf16, &.{ 2, cut.big(), D });
    if (fusedOk(e, cut.h0)) {
        const gp = if (post) try splitPair(e, which, cut, lo, m) else [2]Arg{ b0, b0 };
        try emitFused(e, L, which, mode, x, x, gp[0], gp[1], pv, nx, out_s, null, m);
    } else {
        const fnw = try e.buf("s.L{d}.{s}.fn16", .{ L, which }, .bf16, &.{ 6 * @as(i64, e.cfg.hc_mult), 4 * D });
        const part = try e.buf("L.mhc.part", .{}, .f32, &.{ m, 4, 40, 32 });
        const c = try e.buf("L.mhc.c", .{}, .bf16, &.{ m, D });
        const nw = try e.weight("L{d}.{s}", .{ L, if (std.mem.eql(u8, which, "hc_attn")) "attn_norm" else "ffn_norm" }, .f32, &.{D});
        // TF_DSV41_MHC_SITE_ROWS as in `site`; the count comes from the larger half, so both ranks launch the same list
        var k: i64 = 1;
        if (post and e.o.mhc_site_rows > 0 and cut.big() > e.o.mhc_site_rows) k = cdiv(cut.big(), e.o.mhc_site_rows);
        if (cut.h0 < k * pf_rows) k = 1;
        defer e.n = n;
        var p: i64 = 0;
        while (p < k) : (p += 1) {
            const r = pieceAt(m, k, p);
            const q = r[1] - r[0];
            e.n = q;
            const xr = try rowsOf(e, x, .bf16, r[0], q, 4 * D);
            const pr = try e.view(part.t.role, .f32, &.{ q, 4, 40, 32 }, &.{ 4 * 40 * 32, 40 * 32, 32, 1 }, r[0] * 4 * 40 * 32 * 4);
            const cr = try rowsOf(e, c, .bf16, r[0], q, D);
            const gr = if (post) try e.view(swap.t.role, .bf16, &.{ 2, q, D }, &.{ cut.big() * D, D, 1 }, r[0] * D * 2) else b0;
            try e.ext("tf_dsv41_mhc_pf_v1.run", &.{
                xr,                                                        if (post) xr else b0,
                gr,                                                        if (post) try rowsOf(e, pv[1], .f32, r[0], q, 4) else f0,
                if (post) try rowsOf(e, pv[2], .f32, r[0], q, 16) else f0, if (mode != .site1) try rowsOf(e, pv[0], .f32, r[0], q, 4) else f0,
                fnw,                                                       pr,
                cr,                                                        b0,
                .{ .i = q },                                               .{ .i = @backingInt(mode) },
            });
            const nr: [3]Arg = .{ try rowsOf(e, nx[0], .f32, r[0], q, 4), try rowsOf(e, nx[1], .f32, r[0], q, 4), try rowsOf(e, nx[2], .f32, r[0], q, 16) };
            try finishInto(e, .{ L, which }, nr, nw, pr, cr, try rowsOf(e, out_s, .bf16, r[0], q, D));
        }
    }
    // TF_DSV41_PF_ATTN_OWN: the attention projects these rows where they are
    const own = std.mem.eql(u8, which, "hc_attn") and s.ownCut(L) != null;
    if (!own) {
        const moe_pf = @import("block_prefill_moe.zig");
        // TF_DSV41_ROUTER_OWN: the experts' site: this rank's rows are routed here, and the routes go with them
        const routes: ?[3]Arg = if (std.mem.eql(u8, which, "hc_ffn") and moe_pf.routesOwn(e)) try moe_pf.routeOwn(s, L, cut, out_s) else null;
        try e.glue("mhc_gather_out", &.{ out_s_buf, try e.buf("w.out", .{}, .bf16, &.{ n, D }), try landing(e, cut), .{ .i = cut.h0 } });
        if (routes) |r| try e.appendLast(&r);
    }
    e.coef = 1 - e.coef;
}

/// One mixing site of layer L (`which`: hc_attn / hc_ffn): site or boundary, then `_finish_k` (short: mhc_cuda).
pub fn site(s: *Seg, L: u32, which: []const u8, mode: moe.Mode) !void {
    const e = s.e;
    const pend = s.pend;
    s.pend = 0;
    // Short CUDA boundaries read all four old streams while separate CTAs write each new stream.
    if (s.short) return moe.mhc(e, L, which, mode);
    if (s.mhc_active) if (s.mhc_cut) |cut| return siteSharded(s, L, which, mode, cut);
    const n = e.n;
    if (pend > 1 and mode == .boundary and n >= pend * pf_rows and n > split_rows) return s.sitePieces(L, which, pend, true);
    // TF_DSV41_MHC_SITE_ROWS: the boundary in row pieces, each piece's inputs still in L2 for its `_finish_k`
    if (!fusedOk(e, e.kind()) and mode == .boundary and e.o.mhc_site_rows > 0 and e.kind() > e.o.mhc_site_rows) {
        const k = cdiv(n, e.o.mhc_site_rows);
        if (n >= k * pf_rows) return s.sitePieces(L, which, k, false);
    }
    const D: i64 = e.cfg.hidden;
    const post = mode == .boundary;
    const x = try e.streams();
    const prev = try coefs(e, e.coef);
    const next = try coefs(e, 1 - e.coef);
    const b0 = try e.empty(.bf16);
    const f0 = try e.empty(.f32);
    const tap = try tapOf(e, L, which, mode);
    if (fusedOk(e, e.kind())) {
        const out = try e.buf("w.out", .{}, .bf16, &.{ n, D });
        try emitFused(e, L, which, mode, x, x, if (post) try gathered(e, which) else b0, b0, prev, next, out, tap, n);
        e.coef = 1 - e.coef;
        return;
    }
    const fnw = try e.buf("s.L{d}.{s}.fn16", .{ L, which }, .bf16, &.{ 6 * @as(i64, e.cfg.hc_mult), 4 * D });
    const part = try e.buf("L.mhc.part", .{}, .f32, &.{ n, 4, 40, 32 });
    const c = try e.buf("L.mhc.c", .{}, .bf16, &.{ n, D });
    // the forward's second streams buffer (mhc.out_of_place): a boundary of at most 32 rows writes it
    const spare = post and n <= split_rows and s.part != .decoder;
    const xout = if (spare) try e.spare() else x;
    if (e.kind() >= pf_rows) {
        try e.ext("tf_dsv41_mhc_pf_v1.run", &.{
            x,                                        if (post) xout else b0,
            if (post) try gathered(e, which) else b0, if (post) prev[1] else f0,
            if (post) prev[2] else f0,                if (mode != .site1) prev[0] else f0,
            fnw,                                      part,
            c,                                        tap orelse b0,
            .{ .i = n },                              .{ .i = @backingInt(mode) },
        });
    } else try s.siteTriton(x, if (post) xout else null, if (post) try gathered(e, which) else null, prev, if (mode != .site1) prev[0] else null, fnw, part, c, tap, if (mode == .site1) 1 else 2, true);
    try s.finish(.{ L, which }, next, try e.weight("L{d}.{s}", .{ L, if (std.mem.eql(u8, which, "hc_attn")) "attn_norm" else "ffn_norm" }, .f32, &.{D}), part, c, 0);
    e.coef = 1 - e.coef;
    if (spare) e.cur = 1 - e.cur;
}

/// A boundary site over the last exchange's k row pieces; row-wise, so the same bits (`overlapped`: with marks).
pub fn sitePieces(s: *Seg, L: u32, which: []const u8, k: i64, overlapped: bool) !void {
    const e = s.e;
    const n = e.n;
    const D: i64 = e.cfg.hidden;
    const W: i64 = e.o.world;
    const x = try e.streams();
    const prev = try coefs(e, e.coef);
    const next = try coefs(e, 1 - e.coef);
    const b0 = try e.empty(.bf16);
    const use_fused = fusedOk(e, n);
    const fnw = if (use_fused) b0 else try e.buf("s.L{d}.{s}.fn16", .{ L, which }, .bf16, &.{ 6 * @as(i64, e.cfg.hc_mult), 4 * D });
    const part = if (use_fused) b0 else try e.buf("L.mhc.part", .{}, .f32, &.{ n, 4, 40, 32 });
    const c = if (use_fused) b0 else try e.buf("L.mhc.c", .{}, .bf16, &.{ n, D });
    const g = try gathered(e, which);
    const tap = try tapOf(e, L, which, .boundary);
    const nw = try e.weight("L{d}.{s}", .{ L, if (std.mem.eql(u8, which, "hc_attn")) "attn_norm" else "ffn_norm" }, .f32, &.{D});
    if (overlapped) e.br_join = false; // piece p waits for its own exchange piece; the last joins
    defer e.n = n;
    var p: i64 = 0;
    while (p < k) : (p += 1) {
        const r = pieceAt(n, k, p);
        const m = r[1] - r[0];
        e.n = m;
        if (overlapped) {
            if (p + 1 < k) e.br_wait = @intCast(p + 1) else e.br_join = true;
        }
        const xr = try rowsOf(e, x, .bf16, r[0], m, 4 * D);
        const nx: [3]Arg = .{ try rowsOf(e, next[0], .f32, r[0], m, 4), try rowsOf(e, next[1], .f32, r[0], m, 4), try rowsOf(e, next[2], .f32, r[0], m, 16) };
        const gr = try e.view(g.t.role, .bf16, &.{ W, m, D }, &.{ n * D, D, 1 }, r[0] * D * 2);
        const tr: ?Arg = if (tap) |t| try e.view(t.t.role, .bf16, &.{ m, D }, t.t.stride, t.t.offset + r[0] * t.t.stride[0] * 2) else null;
        if (use_fused) {
            const pv: [3]Arg = .{ try rowsOf(e, prev[0], .f32, r[0], m, 4), try rowsOf(e, prev[1], .f32, r[0], m, 4), try rowsOf(e, prev[2], .f32, r[0], m, 16) };
            const out_r = try rowsOf(e, try e.buf("w.out", .{}, .bf16, &.{ n, D }), .bf16, r[0], m, D);
            try emitFused(e, L, which, .boundary, xr, xr, gr, b0, pv, nx, out_r, tr, m);
            continue;
        }
        const pr = try e.view(part.t.role, .f32, &.{ m, 4, 40, 32 }, &.{ 4 * 40 * 32, 40 * 32, 32, 1 }, r[0] * 4 * 40 * 32 * 4);
        const cr = try rowsOf(e, c, .bf16, r[0], m, D);
        try e.ext("tf_dsv41_mhc_pf_v1.run", &.{
            xr,                                        xr,
            gr,                                        try rowsOf(e, prev[1], .f32, r[0], m, 4),
            try rowsOf(e, prev[2], .f32, r[0], m, 16), try rowsOf(e, prev[0], .f32, r[0], m, 4),
            fnw,                                       pr,
            cr,                                        tr orelse b0,
            .{ .i = m },                               .{ .i = @backingInt(moe.Mode.boundary) },
        });
        try s.finish(.{ L, which }, nx, nw, pr, cr, r[0]);
    }
    e.coef = 1 - e.coef;
}

/// mhc._launch's Triton `_site`: `xout` / `g` with the post, `pre` with collapse 2, `fnw` with the mix.
pub fn siteTriton(s: *Seg, x: Arg, xout: ?Arg, g: ?Arg, prev: [3]Arg, pre: ?Arg, fnw: ?Arg, part: Arg, c: Arg, tap: ?Arg, collapse: i64, mix: bool) !void {
    const e = s.e;
    const n = e.n;
    const D: i64 = e.cfg.hidden;
    const post = g != null;
    const bm: i64 = if (e.kind() >= pf_rows) mhc_bm else 16;
    // a program a stream for small mixing windows, never in place with a post
    const split = mix and n <= split_rows and !(post and std.mem.eql(u8, xout.?.t.role.buf, x.t.role.buf));
    try e.triton("_site", .{ cdiv(n, bm), 40, if (split) 4 else 1 }, &.{
        .{ .name = "X", .arg = x },                                                    .{ .name = "x_stride", .arg = .{ .i = 4 * D } },
        .{ .name = "XOUT", .arg = xout orelse x },                                     .{ .name = "G", .arg = g orelse x },
        .{ .name = "g_rank", .arg = .{ .i = if (post) g.?.t.stride[0] else 0 } },      .{ .name = "POST", .arg = if (post) prev[1] else x },
        .{ .name = "COMB", .arg = if (post) prev[2] else x },                          .{ .name = "PRE", .arg = pre orelse x },
        .{ .name = "FN", .arg = fnw orelse x },                                        .{ .name = "PART", .arg = part },
        .{ .name = "C", .arg = c },                                                    .{ .name = "TAP", .arg = tap orelse x },
        .{ .name = "tap_stride", .arg = .{ .i = if (tap) |t| t.t.stride[0] else 0 } }, .{ .name = "R", .arg = .{ .i = n } },
        .{ .name = "D", .arg = .{ .i = D } },                                          .{ .name = "NB", .arg = .{ .i = 40 } },
        .{ .name = "BM", .arg = .{ .i = bm } },                                        .{ .name = "BK", .arg = .{ .i = 16 } },
        .{ .name = "WORLD", .arg = .{ .i = if (post) e.o.world else 1 } },             .{ .name = "POST_ON", .arg = .{ .b = post } },
        .{ .name = "COLLAPSE", .arg = .{ .i = collapse } },                            .{ .name = "MIX", .arg = .{ .b = mix } },
        .{ .name = "TAP_ON", .arg = .{ .b = tap != null } },                           .{ .name = "SPLIT", .arg = .{ .b = split } },
    });
}

/// The partials' sums, the next coefficients and the normed input into "w.out" rows from `r0`.
pub fn finish(s: *Seg, hc: ?struct { u32, []const u8 }, next: [3]Arg, nw: Arg, part: Arg, c: Arg, r0: i64) !void {
    const e = s.e;
    const out = try rowsOf(e, try e.buf("w.out", .{}, .bf16, &.{ e.n, e.cfg.hidden }), .bf16, r0, e.n, e.cfg.hidden);
    return finishInto(e, hc, next, nw, part, c, out);
}

fn finishInto(e: *E, hc: ?struct { u32, []const u8 }, next: [3]Arg, nw: Arg, part: Arg, c: Arg, out: Arg) !void {
    const D: i64 = e.cfg.hidden;
    const coef = hc != null;
    const base = if (hc) |h| try e.weight("L{d}.{s}.base", .{ h[0], h[1] }, .f32, &.{6 * @as(i64, e.cfg.hc_mult)}) else part;
    const scale = if (hc) |h| try e.weight("L{d}.{s}.scale", .{ h[0], h[1] }, .f32, &.{3}) else part;
    try e.triton("_finish_k", .{ e.n, 1, 1 }, &.{
        .{ .name = "PART", .arg = part },                                                                     .{ .name = "BASE", .arg = base },
        .{ .name = "SCALE", .arg = scale },                                                                   .{ .name = "PRE", .arg = if (coef) next[0] else part },
        .{ .name = "POST", .arg = if (coef) next[1] else part },                                              .{ .name = "COMB", .arg = if (coef) next[2] else part },
        .{ .name = "C", .arg = c },                                                                           .{ .name = "NW", .arg = nw },
        .{ .name = "OUT", .arg = out },                                                                       .{ .name = "eps", .arg = .{ .f = E.dec(e.cfg.eps) } },
        .{ .name = "hc_eps", .arg = .{ .f = E.dec(e.cfg.hc_eps) } },                                          .{ .name = "post_alpha", .arg = .{ .f = E.dec(e.cfg.hc_post_alpha) } },
        .{ .name = "D", .arg = .{ .i = D } },                                                                 .{ .name = "NB", .arg = .{ .i = 40 } },
        .{ .name = "ITERS", .arg = .{ .i = e.cfg.hc_sinkhorn_iters } },                                       .{ .name = "COEF", .arg = .{ .b = coef } },
        .{ .name = "BLOCK", .arg = .{ .i = @intCast(std.math.gcd(@as(u64, 1024), @as(u64, @intCast(D)))) } }, .{ .name = "UNROLL", .arg = .{ .b = true } },
        .{ .name = "NORM_FIRST", .arg = .{ .b = true } },
    });
}

/// mhc.post_only: the last exchange's post into `xout` (the streams in place, or the trace's copy).
pub fn postOnly(s: *Seg, xout: Arg) !void {
    const e = s.e;
    s.pend = 0; // reads the whole gathered buffer: it joined (sendPiece)
    if (s.short) return moe.postOnly(e, xout);
    const prev = try coefs(e, e.coef);
    const x = try e.streams();
    if (s.mhc_active) if (s.mhc_cut) |cut| {
        const D: i64 = e.cfg.hidden;
        const mine = cut.mine(e.o.rank);
        const lo = mine[0];
        const m = mine[1] - lo;
        const xr = try rowsOf(e, x, .bf16, lo, m, 4 * D);
        const xo = try rowsOf(e, xout, .bf16, lo, m, 4 * D);
        const pv: [3]Arg = .{ try rowsOf(e, prev[0], .f32, lo, m, 4), try rowsOf(e, prev[1], .f32, lo, m, 4), try rowsOf(e, prev[2], .f32, lo, m, 16) };
        if (fusedOk(e, cut.h0)) {
            const gp = try splitPair(e, "", cut, lo, m);
            try e.ext("tf_dsv41_mhc_pf_v1.post", &.{ xr, xo, gp[0], gp[1], pv[1], pv[2], .{ .i = m } });
            return;
        }
        const swap = try e.buf("L.mhc.swap", .{}, .bf16, &.{ 2, cut.big(), D });
        const gv = try e.view(swap.t.role, .bf16, &.{ 2, m, D }, &.{ cut.big() * D, D, 1 }, 0);
        const n = e.n;
        e.n = m;
        defer e.n = n;
        return s.siteTriton(xr, xo, gv, pv, null, null, xr, xr, null, 0, false);
    };
    const g = try gathered(e, "");
    if (fusedOk(e, e.kind())) {
        try e.ext("tf_dsv41_mhc_pf_v1.post", &.{ x, xout, g, try e.empty(.bf16), prev[1], prev[2], .{ .i = e.n } });
        return;
    }
    try s.siteTriton(x, xout, g, prev, null, null, x, x, null, 0, false);
}

/// mhc.final: the last post, collapse 2, the final norm; then the head's columns over every row.
pub fn final(s: *Seg) !void {
    const e = s.e;
    s.pend = 0;
    if (s.short) return moe.finish(e); // mhc_cuda's final, then the same head
    const n = e.n;
    const D: i64 = e.cfg.hidden;
    const x = try e.streams();
    const prev = try coefs(e, e.coef);
    if (if (s.mhc_active) s.mhc_cut else null) |cut| {
        const mine = cut.mine(e.o.rank);
        const lo = mine[0];
        const m = mine[1] - lo;
        const xr = try rowsOf(e, x, .bf16, lo, m, 4 * D);
        const pv: [3]Arg = .{ try rowsOf(e, prev[0], .f32, lo, m, 4), try rowsOf(e, prev[1], .f32, lo, m, 4), try rowsOf(e, prev[2], .f32, lo, m, 16) };
        const swap = try e.buf("L.mhc.swap", .{}, .bf16, &.{ 2, cut.big(), D });
        const gv = try e.view(swap.t.role, .bf16, &.{ 2, m, D }, &.{ cut.big() * D, D, 1 }, 0);
        const part = try e.buf("L.mhc.part", .{}, .f32, &.{ m, 4, 40, 32 });
        const c = try e.buf("L.mhc.c", .{}, .bf16, &.{ m, D });
        const out_s_buf = try e.buf("L.mhc.out_s", .{}, .bf16, &.{ cut.big(), D });
        const out_s = try rowsOf(e, out_s_buf, .bf16, 0, m, D);
        {
            e.n = m;
            defer e.n = n;
            try s.siteTriton(xr, xr, gv, pv, pv[0], null, part, c, null, 2, false);
            try finishInto(e, null, pv, try e.weight("norm", .{}, .f32, &.{D}), part, c, out_s);
        }
        try e.glue("mhc_gather_out", &.{ out_s_buf, try e.buf("w.out", .{}, .bf16, &.{ n, D }), try landing(e, cut), .{ .i = cut.h0 } });
    } else {
        const part = try e.buf("L.mhc.part", .{}, .f32, &.{ n, 4, 40, 32 });
        const c = try e.buf("L.mhc.c", .{}, .bf16, &.{ n, D });
        try s.siteTriton(x, x, try gathered(e, ""), prev, prev[0], null, part, c, null, 2, false);
        try s.finish(null, prev, try e.weight("norm", .{}, .f32, &.{D}), part, c, 0);
    }
    // the head: the decode path's linear (prefill_mm.fast off), upstream's 128 rows a launch
    const V: i64 = (try @import("partition.zig").share(e.cfg.vocab, e.o.rank, e.o.world)).len;
    var a: i64 = 0;
    while (a < n) : (a += 128) {
        const m = @min(n - a, 128);
        e.n = m;
        defer e.n = n;
        try e.upstream("head", try e.view(.{ .buf = "w.out" }, .bf16, &.{ m, D }, &.{ D, 1 }, a * D * 2), D, V, try e.view(.{ .buf = "w.logits" }, .f32, &.{ m, V }, &.{ V, 1 }, a * V * 4));
    }
    if (e.o.format != .release_fp8) try e.glue("kit_logits", &.{try e.buf("w.logits", .{}, .f32, &.{ n, V })});
}
