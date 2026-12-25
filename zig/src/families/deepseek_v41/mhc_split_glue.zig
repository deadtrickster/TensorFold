//! Runtime glue steps for TF_DSV41_MHC_PF_SPLIT: mhc_swap, mhc_gather_out, mhc_sync_tail.

const std = @import("std");
const calls = @import("block_calls.zig");
const ced = @import("ced.zig");
const mhc_split = @import("mhc_split.zig");
const run = @import("run.zig");
const Forward = @import("forward.zig").Forward;
const pf_glue = @import("forward_prefill_glue.zig");

/// Whether this process has said that a segment was split (the switch alone does not: `mhc_split.engages` has conditions).
var told = false;

fn copy(r: *run.Runner, dst: u64, src: u64, bytes: usize) !void {
    if (bytes == 0) return;
    try r.d.check(r.d.api.cuMemcpyDtoDAsync_v2(dst, src, bytes, r.stream.handle), "cuMemcpyDtoDAsync");
}

/// glue.mhc_swap(part, recv, h0, pack_pair): allGather peer's half (big * D bf16); pack copies own slice if set.
pub fn swap(f: *Forward, r: *run.Runner, c: *const calls.Call) !void {
    const x = c.args;
    if (x.len < 4) return error.BadGlue;
    const part = x[0].arg.t;
    const recv = x[1].arg.t;
    const n: i64 = part.shape[0];
    const D: i64 = part.shape[1];
    const cut = try mhc_split.glueCut(f.comm.world(), n, x[2].arg.i);
    const pack = x[3].arg.b;
    const big = cut.big();
    if (D < 1 or part.stride[0] != D or pf_glue.numel(recv) < @as(usize, @intCast(2 * big * D))) return error.BadGlue;
    const rank = f.comm.rank();
    if (!told) {
        told = true;
        std.log.scoped(.dsv41).info("mhc: first split segment: {d} rows, this rank mixes {d} (TF_DSV41_MHC_PF_SPLIT)", .{ n, cut.rows(rank) });
    }
    const sp = cut.swapPlan(rank);
    const row_bytes: usize = @intCast(2 * D);
    const p_addr = try r.tensorAddr(part);
    const r_addr = try r.tensorAddr(recv);
    const send_addr = p_addr + @as(usize, @intCast(sp.send_row)) * row_bytes;
    try f.comm.allGather(send_addr, r_addr, @intCast(sp.count * D), .bf16, r.stream.handle);
    if (pack) {
        const dst = r_addr + @as(usize, rank) * @as(usize, @intCast(big)) * row_bytes;
        const src = p_addr + @as(usize, @intCast(sp.own_row)) * row_bytes;
        try copy(r, dst, src, @as(usize, @intCast(sp.own_rows)) * row_bytes);
    }
}

/// glue.mhc_gather_out(out_s, out, tmp, h0[, routes, pick, wts]): gathers normed output shards into `out [n, D]` (zero-copy when
/// even); TF_DSV41_ROUTER_OWN: then the rows' picks and weights, `routes` [2, big, slots] into `pick` and `wts` [n, slots].
pub fn gatherOut(f: *Forward, r: *run.Runner, c: *const calls.Call) !void {
    const x = c.args;
    if (x.len != 4 and x.len != 7) return error.BadGlue;
    const shard = x[0].arg.t;
    const out = x[1].arg.t;
    const tmp = x[2].arg.t;
    const n: i64 = out.shape[0];
    const D: i64 = out.shape[1];
    const cut = try mhc_split.glueCut(f.comm.world(), n, x[3].arg.i);
    const big = cut.big();
    if (D < 1 or out.stride[0] != D or shard.stride[0] != D) return error.BadGlue;
    if (pf_glue.numel(shard) < @as(usize, @intCast(big * D))) return error.BadGlue;
    if (!cut.even() and pf_glue.numel(tmp) < @as(usize, @intCast(2 * big * D))) return error.BadGlue;
    const s_addr = try r.tensorAddr(shard);
    const o_addr = try r.tensorAddr(out);
    const count: usize = @intCast(big * D);
    if (cut.even()) {
        try f.comm.allGather(s_addr, o_addr, count, .bf16, r.stream.handle);
        return if (x.len == 7) gatherRoutes(f, r, cut, x[4].arg.t, x[5].arg.t, x[6].arg.t, 0);
    }
    const t_addr = try r.tensorAddr(tmp);
    const row_bytes: usize = @intCast(2 * D);
    try f.comm.allGather(s_addr, t_addr, count, .bf16, r.stream.handle);
    const r0_bytes: usize = @intCast(cut.h0 * 2 * D);
    const r1_bytes: usize = @intCast((n - cut.h0) * 2 * D);
    try copy(r, o_addr, t_addr, r0_bytes);
    try copy(r, o_addr + r0_bytes, t_addr + @as(usize, @intCast(big)) * row_bytes, r1_bytes);
    // the landing buffer is free again: its two copies stand before these on the stream
    if (x.len == 7) try gatherRoutes(f, r, cut, x[4].arg.t, x[5].arg.t, x[6].arg.t, t_addr);
}

/// Both ranks' picks and weights, four bytes a value; uneven halves land at `tmp` first (`gatherOut`: 2 x big x D bf16 there).
fn gatherRoutes(f: *Forward, r: *run.Runner, cut: mhc_split.Cut, own: calls.Tensor, pick: calls.Tensor, wts: calls.Tensor, tmp: u64) !void {
    const slots: i64 = pick.shape[1];
    const count: usize = @intCast(cut.big() * slots);
    if (pf_glue.numel(own) != 2 * count or pick.shape[0] != cut.n or wts.shape[0] != cut.n or wts.shape[1] != slots) return error.BadGlue;
    if (pick.stride[0] != slots or wts.stride[0] != slots) return error.BadGlue;
    const row: usize = @intCast(4 * slots);
    const r0: usize = @as(usize, @intCast(cut.h0)) * row;
    const r1: usize = @as(usize, @intCast(cut.n - cut.h0)) * row;
    const from = try r.tensorAddr(own);
    for ([_]calls.Tensor{ pick, wts }, 0..) |to, i| {
        const src = from + i * count * 4;
        const dst = try r.tensorAddr(to);
        if (cut.even()) {
            try f.comm.allGather(src, dst, count, .i32, r.stream.handle);
            continue;
        }
        try f.comm.allGather(src, tmp, count, .i32, r.stream.handle);
        try copy(r, dst, tmp, r0);
        try copy(r, dst + r0, tmp + count * 4, r1);
    }
}

/// glue.own_gather(part, out, tmp, h0): TF_DSV41_PF_ATTN_OWN, both ranks' rows of one projection (bf16) into
/// `out [n, cols]`; an odd cut lands in `tmp` first, as `gatherOut`.
pub fn ownGather(f: *Forward, r: *run.Runner, c: *const calls.Call) !void {
    const x = c.args;
    if (x.len != 4) return error.BadGlue;
    const part = x[0].arg.t;
    const out = x[1].arg.t;
    const tmp = x[2].arg.t;
    const cols: i64 = out.shape[1];
    const cut = try mhc_split.glueCut(f.comm.world(), out.shape[0], x[3].arg.i);
    const big = cut.big();
    if (part.dt != .bf16 or out.dt != .bf16 or cols < 1 or out.stride[0] != cols or part.stride[0] != cols) return error.BadGlue;
    const count: usize = @intCast(big * cols);
    if (pf_glue.numel(part) != count or (!cut.even() and pf_glue.numel(tmp) < 2 * count)) return error.BadGlue;
    const p_addr = try r.tensorAddr(part);
    const o_addr = try r.tensorAddr(out);
    if (cut.even()) return f.comm.allGather(p_addr, o_addr, count, .bf16, r.stream.handle);
    const t_addr = try r.tensorAddr(tmp);
    const row: usize = @intCast(2 * cols);
    const r0: usize = @as(usize, @intCast(cut.h0)) * row;
    try f.comm.allGather(p_addr, t_addr, count, .bf16, r.stream.handle);
    try copy(r, o_addr, t_addr, r0);
    try copy(r, o_addr + r0, t_addr + 2 * count, @as(usize, @intCast(cut.n - cut.h0)) * row);
}

/// glue.mhc_sync_tail(x, c0, c1, c2, tmp_x, tmp_c, h0): copies rank 1's last ced.ring rows to rank 0.
pub fn syncTail(f: *Forward, r: *run.Runner, c: *const calls.Call) !void {
    const a = c.args;
    if (a.len < 7) return error.BadGlue;
    const x = a[0].arg.t;
    const n: i64 = x.shape[0];
    const D4: i64 = x.shape[1];
    _ = try mhc_split.glueCut(f.comm.world(), n, a[6].arg.i);
    const k: i64 = ced.ring;
    const off_rows: usize = @intCast(n - k);
    const rank = f.comm.rank();
    const s = r.stream.handle;
    const tx = try r.tensorAddr(a[4].arg.t);
    const tc = try r.tensorAddr(a[5].arg.t);
    if (pf_glue.numel(a[4].arg.t) < @as(usize, @intCast(2 * k * D4))) return error.BadGlue;
    if (pf_glue.numel(a[5].arg.t) < @as(usize, @intCast(2 * k * 16))) return error.BadGlue;
    {
        const row_b: usize = @intCast(D4 * 2);
        const bytes: usize = @intCast(k * D4 * 2);
        const xa = try r.tensorAddr(x) + off_rows * row_b;
        try f.comm.allGather(xa, tx, @intCast(k * D4), .bf16, s);
        if (rank == 0) try copy(r, xa, tx + bytes, bytes);
    }
    inline for (.{ .{ 1, 4 }, .{ 2, 4 }, .{ 3, 16 } }) |pair| {
        const t = a[pair[0]].arg.t;
        const cols: i64 = pair[1];
        const row_b: usize = @intCast(cols * 4);
        const bytes: usize = @intCast(k * cols * 4);
        const ta = try r.tensorAddr(t) + off_rows * row_b;
        try f.comm.allGather(ta, tc, @intCast(k * cols), .f32, s);
        if (rank == 0) try copy(r, ta, tc + bytes, bytes);
    }
}
