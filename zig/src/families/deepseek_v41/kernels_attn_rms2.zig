//! TF_DSV41_ATTN_RMS2_CUDA: the two norms before a prompt's attention on attn_rms2.cuh (image dsv41_attn), the bytes of
//! Triton's `_rms2`. The launch's shape follows jayleaton/deepseek-v41-tensorfold-spark patch 0131 (Copyright 2026 Jay Leaton,
//! Apache-2.0).

const std = @import("std");
const cuda = @import("cuda");
const ops = @import("kernels_ops.zig");

pub const name: [:0]const u8 = "TF_DSV41_ATTN_RMS2_CUDA";
pub const symbol: [:0]const u8 = "tf_dsv41_attn_rms2";
pub const NT: u32 = 128;
pub const rows_a_block: usize = NT / 32;
/// the widths the kernel is built for: q_lora, head_dim
pub const KA: i64 = 1280;
pub const KB: i64 = 512;

/// ABI mirror of dsv41_attn::Rms2Args in attn_rms2.cuh.
pub const Args = extern struct {
    xa: u64,
    wa: u64,
    oa: u64,
    xa_rs: i64,
    oa_rs: i64,
    xb: u64,
    wb: u64,
    ob: u64,
    xb_rs: i64,
    ob_rs: i64,
    inv_ka: f32,
    inv_kb: f32,
    eps: f32,
    n: c_int,
    ka: c_int = KA,
    kb: c_int = KB,
};

comptime {
    std.debug.assert(@sizeOf(Args) == 104 and @offsetOf(Args, "xb") == 40 and @offsetOf(Args, "inv_ka") == 80 and @offsetOf(Args, "n") == 92);
}

pub fn knob(raw: ?[]const u8) !bool {
    return @import("sys").environment.value(bool, name, raw, false);
}

pub fn validate(a: Args) error{Shape}!void {
    if (a.n < 1 or a.ka != KA or a.kb != KB) return error.Shape;
    if (a.xa_rs < KA or a.oa_rs < KA or a.xb_rs < KB or a.ob_rs < KB) return error.Shape;
    if (@rem(a.xa_rs, 4) != 0 or @rem(a.oa_rs, 4) != 0 or @rem(a.xb_rs, 4) != 0 or @rem(a.ob_rs, 4) != 0) return error.Shape;
    for ([_]u64{ a.xa, a.wa, a.oa, a.xb, a.wb, a.ob }) |p| if (p == 0 or p % 16 != 0) return error.Shape;
}

/// tf_dsv41_attn_cuda_v1.rms2(xa, wa, oa, inv_ka, xb, wb, ob, inv_kb, eps)
pub fn ext(o: ops.Ops, fun: ?cuda.Function, args: anytype, kwargs: anytype, comptime rp: type) !bool {
    const f = fun orelse return error.AttnRms2NotLoaded;
    const c: rp.Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "xa", "wa", "oa", "inv_ka", "xb", "wb", "ob", "inv_kb", "eps" } };
    const xa = try c.tensor(0);
    const wa = try c.tensor(1);
    const oa = try c.tensor(2);
    const xb = try c.tensor(4);
    const wb = try c.tensor(5);
    const ob = try c.tensor(6);
    if (xa.shape.len != 2) return error.WrongArgument;
    const n = xa.shape[0];
    inline for (.{ .{ xa, KA }, .{ oa, KA }, .{ xb, KB }, .{ ob, KB } }) |x|
        if (x[0].dtype != .bf16 or x[0].shape.len != 2 or x[0].shape[0] != n or x[0].shape[1] != x[1] or x[0].stride[1] != 1) return error.WrongArgument;
    inline for (.{ .{ wa, KA }, .{ wb, KB } }) |x|
        if (x[0].dtype != .f32 or x[0].shape.len != 1 or x[0].shape[0] != x[1] or x[0].stride[0] != 1) return error.WrongArgument;
    const a: Args = .{
        .xa = xa.ptr,
        .wa = wa.ptr,
        .oa = oa.ptr,
        .xa_rs = xa.stride[0],
        .oa_rs = oa.stride[0],
        .xb = xb.ptr,
        .wb = wb.ptr,
        .ob = ob.ptr,
        .xb_rs = xb.stride[0],
        .ob_rs = ob.stride[0],
        .inv_ka = @floatCast(try c.float(3)),
        .inv_kb = @floatCast(try c.float(7)),
        .eps = @floatCast(try c.float(8)),
        .n = @intCast(n),
    };
    try validate(a);
    var pack: cuda.Args = .{};
    pack.add(a);
    const rows: usize = @intCast(n);
    try o.go(f, .{ (rows + rows_a_block - 1) / rows_a_block, 2, 1 }, NT, 0, null, &pack);
    return true;
}

test "attn_rms2: switch and argument validation" {
    const t = std.testing;
    try t.expect(!try knob(null) and !try knob("0") and try knob("1"));
    const base: Args = .{ .xa = 0x100, .wa = 0x200, .oa = 0x300, .xa_rs = KA, .oa_rs = KA, .xb = 0x400, .wb = 0x500, .ob = 0x600, .xb_rs = KB, .ob_rs = KB, .inv_ka = 1.0 / 1280.0, .inv_kb = 1.0 / 512.0, .eps = 1e-20, .n = 8064 };
    try validate(base);
    var bad = base;
    bad.n = 0;
    try t.expectError(error.Shape, validate(bad));
    bad = base;
    bad.xa_rs = 1024;
    try t.expectError(error.Shape, validate(bad));
    bad = base;
    bad.wb = 0x508;
    try t.expectError(error.Shape, validate(bad));
    bad = base;
    bad.ka = 1024;
    try t.expectError(error.Shape, validate(bad));
}
