//! TF_DSV41_ATTN_PF_CUDA: a prompt's attention core on attn_pf.cuh (image dsv41_attn), the bytes of Triton's `_fused`.
//! After jayleaton/deepseek-v41-tensorfold-spark patch 0082 (Copyright 2026 Jay Leaton, Apache-2.0).

const std = @import("std");
const cuda = @import("cuda");
const ops = @import("kernels_ops.zig");
const fitShared = cuda.qlinear.block.experts.fitShared;

pub const name: [:0]const u8 = "TF_DSV41_ATTN_PF_CUDA";
pub const swa_symbol: [:0]const u8 = "tf_dsv41_attn_pf_swa";
pub const comp_symbol: [:0]const u8 = "tf_dsv41_attn_pf_comp";

pub const D: u32 = 512;
pub const WINDOW: u32 = 128;
pub const BMQ: u32 = 32;
pub const NT: u32 = 256;
/// chosen keys a row, at most (PF_MAXSEL: the block's list of physical rows)
pub const max_keys: i64 = 512;
pub const smem: u32 = 90240; // PF_SMEM of attn_pf.cuh (sm_121 allows 101,376 a block)

pub const Error = error{ Shape, Unsupported, AttnPfNotLoaded, SharedMemoryTooSmall };

/// ABI mirror of dsv41_attn::PfArgs in attn_pf.cuh.
pub const Args = extern struct {
    q: u64 = 0,
    cv: u64 = 0,
    csc: u64 = 0,
    cvs: i64 = 0,
    css: i64 = 0,
    tok: u64 = 0,
    ts: i64 = 0,
    cnt: u64 = 0,
    sv: u64 = 0,
    ssc: u64 = 0,
    svs: i64 = 0,
    sss: i64 = 0,
    lo: u64 = 0,
    pos: u64 = 0,
    pt: u64 = 0,
    sink: u64 = 0,
    cs: u64 = 0,
    csst: i64 = 0,
    out: u64 = 0,
    R: c_int = 0,
    H: c_int = 0,
    ring: c_int = 0,
    psh: c_int = 0,
    hg: c_int = 0,
    or_rows: c_int = 0,
};

comptime {
    std.debug.assert(@sizeOf(Args) == 176);
    std.debug.assert(@offsetOf(Args, "R") == 152 and @offsetOf(Args, "or_rows") == 172);
    std.debug.assert(smem <= 101376 and smem % 128 == 0);
}

pub fn knob(raw: ?[]const u8) !bool {
    return @import("sys").environment.value(bool, name, raw, false);
}

pub const Set = struct {
    swa: cuda.Function,
    comp: cuda.Function,

    pub fn resolve(m_attn: cuda.Module, optin: u32) !Set {
        const swa = try m_attn.function(swa_symbol);
        if (!try fitShared(swa, swa_symbol, smem, optin)) return error.SharedMemoryTooSmall;
        const comp = try m_attn.function(comp_symbol);
        if (!try fitShared(comp, comp_symbol, smem, optin)) return error.SharedMemoryTooSmall;
        return .{ .swa = swa, .comp = comp };
    }
};

pub fn validate(a: Args, comp: bool) Error!void {
    if (a.R < 1 or a.H < @as(c_int, @intCast(BMQ)) or @rem(a.H, @as(c_int, @intCast(BMQ))) != 0) return error.Shape;
    if (a.ring < @as(c_int, @intCast(WINDOW)) or (a.ring & (a.ring - 1)) != 0) return error.Shape;
    if (a.hg < 0 or (a.hg > 0 and (@rem(a.H, a.hg) != 0 or a.or_rows < a.R))) return error.Shape;
    if (a.q == 0 or a.sv == 0 or a.ssc == 0 or a.lo == 0 or a.pos == 0 or a.sink == 0 or a.cs == 0 or a.out == 0) return error.Shape;
    if ((a.q & 15) != 0 or (a.out & 15) != 0) return error.Shape;
    if ((a.sv & 7) != 0 or (a.ssc & 7) != 0 or (a.svs & 7) != 0 or (a.sss & 7) != 0) return error.Shape;
    if (comp) {
        if (a.cv == 0 or a.csc == 0 or a.tok == 0 or a.cnt == 0) return error.Shape;
        if ((a.cv & 7) != 0 or (a.csc & 7) != 0 or (a.cvs & 7) != 0 or (a.css & 7) != 0 or a.ts < 0 or a.ts > max_keys) return error.Shape;
        if (a.psh < 0 or a.psh >= 31 or (a.psh > 0 and a.pt == 0)) return error.Shape;
    }
}

pub fn launch(o: ops.Ops, set: ?Set, a: Args, comp: bool) !void {
    const s = set orelse return error.AttnPfNotLoaded;
    try validate(a, comp);
    var args: cuda.Args = .{};
    args.add(a);
    const R: usize = @intCast(a.R);
    const hb: usize = @intCast(@divTrunc(a.H, @as(c_int, @intCast(BMQ))));
    try o.go(if (comp) s.comp else s.swa, .{ R, hb, 1 }, NT, smem, null, &args);
}

/// TF_DSV41_ATTN_PF_X8: the same block, its output rotated and in 8 bits as wo_a's four groups take it: the bytes of four
/// tf_exl3_pfd_rot_quant_e4m3 launches on the output above. After jayleaton patch 0130 (Copyright 2026 Jay Leaton, Apache-2.0).
pub const x8 = struct {
    pub const name: [:0]const u8 = "TF_DSV41_ATTN_PF_X8";
    pub const swa_symbol: [:0]const u8 = "tf_dsv41_attn_pf_swa_x8";
    pub const comp_symbol: [:0]const u8 = "tf_dsv41_attn_pf_comp_x8";
    pub const groups: i64 = 4;
    pub const heads: i64 = 8; // a group's
    pub const min_rows: i64 = 128; // the 8-bit multiply's (kernels_ops.zig pfdGemmRotFp8)

    /// ABI mirror of dsv41_attn::PfX8.
    pub const Out = extern struct {
        x8: u64 = 0,
        xsc: u64 = 0,
        suh: [4]u64 = @splat(0),
    };
    comptime {
        std.debug.assert(@sizeOf(Out) == 48);
    }

    pub fn knob(raw: ?[]const u8) !bool {
        return @import("sys").environment.value(bool, x8.name, raw, false);
    }

    /// The products the 8-bit rows can go to: wo_a's shape, at the widths the 8-bit multiply is built for.
    pub fn takes(rows: i64, H: i64, n_groups: i64, k2: u32) bool {
        return rows >= min_rows and H == groups * heads and n_groups == groups and ops.pfd.fp8Slot(k2) != null;
    }

    pub const Set = struct {
        swa: cuda.Function,
        comp: cuda.Function,

        pub fn resolve(m_attn: cuda.Module, optin: u32) !x8.Set {
            const s: x8.Set = .{ .swa = try m_attn.function(x8.swa_symbol), .comp = try m_attn.function(x8.comp_symbol) };
            if (!try fitShared(s.swa, x8.swa_symbol, smem, optin) or !try fitShared(s.comp, x8.comp_symbol, smem, optin)) return error.SharedMemoryTooSmall;
            return s;
        }
    };

    /// `a.out` is the 8-bit rows' address too: the kernel does not read it, validate() holds it to the same alignment.
    pub fn launch(o: ops.Ops, set: ?x8.Set, a: Args, out: Out, comp: bool) !void {
        const s = set orelse return error.AttnPfNotLoaded;
        try validate(a, comp);
        if (a.H != groups * heads or a.hg != heads or a.out != out.x8 or out.xsc == 0 or (out.xsc & 3) != 0) return error.Shape;
        for (out.suh) |p| if (p == 0 or (p & 7) != 0) return error.Shape;
        var args: cuda.Args = .{};
        args.add(a);
        args.add(out);
        try o.go(if (comp) s.comp else s.swa, .{ @intCast(a.R), 1, 1 }, NT, smem, null, &args);
    }
};

test "attn_pf: ABI layout, SMEM bound, symbols, knob and argument validation" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 176), @sizeOf(Args));
    try t.expectEqual(@as(u32, 90240), smem);
    try t.expectEqualStrings("tf_dsv41_attn_pf_swa", swa_symbol);
    try t.expectEqualStrings("tf_dsv41_attn_pf_comp", comp_symbol);
    try t.expect(!try knob(null));
    try t.expect(!try knob("0"));
    try t.expect(try knob("1"));
    const base: Args = .{
        .q = 0x100,
        .cv = 0x200,
        .csc = 0x300,
        .cvs = 584,
        .css = 584,
        .tok = 0x400,
        .ts = 512,
        .cnt = 0x500,
        .sv = 0x600,
        .ssc = 0x700,
        .svs = 576,
        .sss = 8,
        .lo = 0x800,
        .pos = 0x900,
        .pt = 0xa00,
        .sink = 0xb00,
        .cs = 0xc00,
        .csst = 64,
        .out = 0xd00,
        .R = 8064,
        .H = 32,
        .ring = 8192,
        .psh = 8,
        .hg = 8,
        .or_rows = 8064,
    };
    try validate(base, true);
    var swa_ok = base;
    swa_ok.cv = 0;
    swa_ok.csc = 0;
    swa_ok.tok = 0;
    swa_ok.cnt = 0;
    swa_ok.pt = 0;
    swa_ok.psh = 0;
    try validate(swa_ok, false);
    var bad = base;
    bad.H = 24;
    try t.expectError(error.Shape, validate(bad, true));
    bad = base;
    bad.ring = 300;
    try t.expectError(error.Shape, validate(bad, false));
    bad = base;
    bad.cvs = 580;
    try t.expectError(error.Shape, validate(bad, true));
    bad = base;
    bad.ts = 640;
    try t.expectError(error.Shape, validate(bad, true));
    bad = base;
    bad.pt = 0;
    try t.expectError(error.Shape, validate(bad, true));
    bad = base;
    bad.or_rows = 8000;
    try t.expectError(error.Shape, validate(bad, true));
}
