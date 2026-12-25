//! DeepSeek-V4.1's other CUDA kernels (attention, top-k, mHC, router, prefill GEMM, glue): args and launches.

const std = @import("std");
const cuda = @import("cuda");
const shapes = @import("kernels_shapes.zig");
const glue_ops = @import("kernels_glue_ops.zig");
pub const Head2 = glue_ops.Head2;
pub const head2_k = glue_ops.head2_k;
pub const head2_word = glue_ops.head2_word;
pub const head2_slice = glue_ops.head2_slice;
pub const head2_row_shared = glue_ops.head2_row_shared;
const fitShared = @import("cuda").qlinear.block.experts.fitShared;

fn dim(x: usize) u32 {
    return @intCast(x);
}

pub const Error = shapes.Error;
pub const attn = shapes.attn;
pub const topk = shapes.topk;
pub const mhc = shapes.mhc;
pub const mhc_pf = shapes.mhc_pf;
pub const rg = shapes.rg;
pub const pfd = shapes.pfd;

// -- Loaded functions and launches ------------------------------------------------------------------------------

pub const BiasCount = @import("bias_count.zig").Count;

pub const Functions = struct {
    /// TF_DSV41_NON_BOS_GUARD: the router image that takes a position a row; null: off (kernels.zig)
    non_bos_guard: ?@import("kernels_non_bos_guard.zig").Set = null,
    /// TF_DSV41_PF_DENSE_PLAIN: a prompt's dense products on plain 8-bit copies; null: off (kernels.zig)
    pf_plain: ?@import("kernels_pfplain.zig").Set = null,
    /// TF_DSV41_BIAS32_COUNT: rank 0's second pick beside a prompt's router; null: off
    bias_count: ?*BiasCount = null,
    /// TF_DSV41_ATTN_WRITE, resolved only when set
    attn_wr: ?@import("kernels_attn_wr.zig").Set = null,
    /// TF_DSV41_ATTN_WRITE_FEW, resolved only when set
    attn_few: ?@import("kernels_attn_wr.zig").few.Set = null,
    attn: [8]cuda.Function,
    attn_split: [3][8]cuda.Function, // [P 1, P 2, P 4][instance]
    /// the partial-tile twins (heads not a multiple of 16); null in a fatbin built before them
    attn_part: ?@import("kernels_attn_part.zig").Set = null,
    topk: cuda.Function,
    /// topk_b.cu's row-bounded twin (tf_dsv41_topk_b_v1.topk)
    topk_b: cuda.Function,
    /// topk_b.cu's dense selection of any length (past topk.MAXEPT)
    topk_wide: cuda.Function,
    mhc: [2][mhc.instances.len]cuda.Function, // [tail][instance]
    mhc_coef: cuda.Function,
    mhc_proj_coef: cuda.Function,
    mhc_pf: [mhc_pf.instances.len]cuda.Function,
    mhc_pf_fused: ?@import("kernels_mhc_pf.zig").Set = null,
    gemv: [rg.rts.len][rg.wide.len]cuda.Function,
    narrow: [rg.rts.len][rg.narrow.len]cuda.Function,
    narrow_extra: [rg.narrow_extra.len]cuda.Function,
    /// 0112 (TF_DSV41_PF_ROUTER_TC): select top-K from cuBLASLt fp32 logits; null in older fatbins
    router_select_logits: ?cuda.Function = null,
    pf_router_tc: bool = false,
    /// TF_DSV41_PF_ROUTER_EXACT: tensor-core prompt logits, then the picks the reference chain makes (router_gemv.cu)
    router_wnorm: ?cuda.Function = null,
    router_exact: ?cuda.Function = null,
    router_wn: ?cuda.DeviceBuffer = null,
    /// TF_DSV41_ROUTER_WIDE: router_wide.cuh in place of gemv_kernel<16, 8, 2>, the same bytes; null: off (kernels.zig)
    router_wide: ?cuda.Function = null,
    /// TF_DSV41_ROUTER_ROUND: router_round.cuh in place of narrow_kernel for a round of 9 to 16 rows, the same bytes; null: off
    router_round: ?cuda.Function = null,
    pfd: [pfd.k2s.len][2][pfd.cfgs.len]?cuda.Function, // [k2][lanes][cfg]; K2 16 has no lanes kernels
    pfd_dequant: [pfd.k2s.len][2]?cuda.Function,
    /// TF_DSV41_PF_DENSE_JOIN: joined rotations and larger tiles, the same bytes; null: off (kernels.zig)
    pfd_join: ?@import("kernels_pfd_join.zig").Set = null,
    /// Native sm_121 FP8 Tensor Core (QMMA.16832) pfdense for K2=8,10,12 mul1; null in older fatbins
    pfd_quant_e4m3: ?cuda.Function = null,
    pfd_rot_quant_e4m3: ?cuda.Function = null,
    pfd_fp8: [pfd.fp8_k2s.len][2]?cuda.Function = @splat(.{ null, null }), // [pfd.fp8Slot(k2)][lanes]
    gate_copy: cuda.Function,
    paced: cuda.Function,
    segments: [2]cuda.Function, // bulk false / true
    topk_keys: cuda.Function,
    /// the release's fp32 logits: 48-bit keys (topk_keys.cu's topk_kernel_wide)
    topk_keys_wide: cuda.Function,
    swiglu: cuda.Function,
    add: cuda.Function,
    add_bf16: cuda.Function,
    kv_dense: cuda.Function,
    /// kvsplit's compact pack (TF_DSV41_KV_SPLIT_COMPACT); null in a fatbin built before it
    kv_pack: ?cuda.Function = null,
    /// kvsplit's dedup steps (TF_DSV41_KV_SPLIT_DEDUP: mark, flags, pack, tok); null in a fatbin built before them
    kv_dedup: ?[4]cuda.Function = null,
    kv_hist: ?[2]cuda.Function = null,
    kv_gather: cuda.Function,
    glue: [10]cuda.Function, // glue.syms order
    /// glue.cu's DSpark candidates (TF_DSV41_DRAFT_GRAPHS); null in a fatbin built before it (the host's candidates)
    ds_cands: ?cuda.Function = null,
    /// glue.cu's parallel 2-stage DSpark candidates (bit-identical to ds_cands)
    ds_cands_part: ?cuda.Function = null,
    ds_cands_part_anchor: ?cuda.Function = null,
    ds_markov_anchor_scores: ?cuda.Function = null,
    ds_markov_scores_full: ?cuda.Function = null,
    ds_markov_pack_fp8: ?cuda.Function = null,
    ds_markov_scores_full_fp8: ?cuda.Function = null,
    /// ds_head2.cuh (0311): the drafter's head in two steps; null in a fatbin built before it
    ds_head2_scan8: ?cuda.Function = null,
    ds_head2_scan16: ?cuda.Function = null,
    ds_head2_again: ?cuda.Function = null,
    ds_head2_turn: ?cuda.Function = null,
    ds_head2_pack: ?cuda.Function = null,
    vision_fill: ?cuda.Function = null,
    image_keep: ?cuda.Function = null,
    image_split: ?cuda.Function = null,
    image_merge: ?cuda.Function = null,
    ds_compact_final: ?cuda.Function = null,
    ds_cands_merge: ?cuda.Function = null,
    ds_cands_merge_markov: ?cuda.Function = null,
    /// glue.cu's device pick (TF_DSV41_GREEDY_GPU); null in a fatbin built before it (the pairs merged on the host)
    pick_pack: ?cuda.Function = null,
    pick_merge: ?cuda.Function = null,
    /// glue.cu's DSpark statics from the device pick (the speculative pass's device start); optional, as ds_cands
    ds_stage: ?cuda.Function = null,
    /// glue.cu's row-window accept and several-slot statics (the slot passes' device start); optional
    ds_accept_rows: ?cuda.Function = null,
    ds_stage_rows: ?cuda.Function = null,
    /// glue.cu's device keyed choice (vsample.choose; the sampled rounds' device start); optional
    vs_choose: ?cuda.Function = null,
    /// glue.cu's short-context exact visible-prefix selection (0050: TF_DSV41_SHORT_IDX_SKIP); optional
    iota_vis: ?cuda.Function = null,
    /// glue.cu's native sm_121 Engram _fuse_dec epilogue (0114b: TF_DSV41_CUDA_FUSE_DEC); optional
    engram_fuse_dec: ?cuda.Function = null,
    pfglue: [pfglue.syms.len]cuda.Function, // pfglue.syms order
    /// 0114a (TF_DSV41_ENGRAM_WKV_FP8): resolved post-catalog from m_rg (`router_gemv.cu` / `engram_fp8.cuh`)
    engram_fp8: ?EngramFp8 = null,

    /// `pf`: the four pfdense modules (K2 8, 10, 12, 16).
    pub fn resolve(m_attn: cuda.Module, m_topk: cuda.Module, m_mhc: cuda.Module, m_mhc_pf: cuda.Module, m_rg: cuda.Module, pf: [4]cuda.Module, m_gate: cuda.Module, m_pace: cuda.Module, m_l2pf: cuda.Module, m_keys: cuda.Module, m_pw: cuda.Module, m_kv: cuda.Module, m_glue: cuda.Module, m_pfglue: cuda.Module, m_topk_b: cuda.Module, optin: u32) !Functions {
        var f: Functions = undefined;
        f.non_bos_guard = null;
        f.pf_plain = null;
        f.bias_count = null;
        f.attn_wr = null;
        f.attn_few = null;
        inline for (0..8) |i| f.attn[i] = try m_attn.function(attn.symbol(if (i >= 4) 4 else 2, (i & 2) != 0, (i & 1) != 0));
        inline for (f.attn, 0..) |fun, i| {
            if (!try fitShared(fun, attn.symbol(if (i >= 4) 4 else 2, (i & 2) != 0, (i & 1) != 0), attn.SMEM, optin)) return error.SharedMemoryTooSmall;
        }
        inline for (.{ 1, 2, 4 }, 0..) |p, pi| inline for (0..8) |i| {
            const name = attn.splitSymbol(if (i >= 4) 4 else 2, (i & 2) != 0, (i & 1) != 0, p);
            f.attn_split[pi][i] = try m_attn.function(name);
            if (!try fitShared(f.attn_split[pi][i], name, attn.splitSmem(p), optin)) return error.SharedMemoryTooSmall;
        };
        f.attn_part = try @import("kernels_attn_part.zig").load(m_attn, optin);
        f.topk = try m_topk.function(topk.symbol);
        if (!try fitShared(f.topk, topk.symbol, topk.smem(topk.MAXEPT), optin)) return error.SharedMemoryTooSmall;
        f.topk_b = try m_topk_b.function(topk.symbol_b);
        f.topk_wide = try m_topk_b.function(topk.symbol_wide);
        if (!try fitShared(f.topk_b, topk.symbol_b, topk.smem(topk.MAXEPT), optin)) return error.SharedMemoryTooSmall;
        inline for (.{ false, true }, 0..) |tail, ti| inline for (0..mhc.instances.len) |i| {
            f.mhc[ti][i] = try m_mhc.function(mhc.symbol(i, tail));
        };
        f.mhc_coef = try m_mhc.function(mhc.coef_symbol);
        f.mhc_proj_coef = try m_mhc.function(mhc.proj_coef_symbol);
        inline for (0..mhc_pf.instances.len) |i| {
            f.mhc_pf[i] = try m_mhc_pf.function(mhc_pf.symbol(i));
            if (!try fitShared(f.mhc_pf[i], mhc_pf.symbol(i), mhc_pf.smem(mhc_pf.instances[i].fn32), optin)) return error.SharedMemoryTooSmall;
        }
        f.mhc_pf_fused = try @import("kernels_mhc_pf.zig").load(m_mhc_pf, optin);
        inline for (rg.rts, 0..) |rt, i| {
            inline for (rg.wide, 0..) |c, j| f.gemv[i][j] = try m_rg.function(rg.gemvSymbol(rt, c[0], c[1]));
            inline for (rg.narrow, 0..) |nw, j| f.narrow[i][j] = try m_rg.function(rg.narrowSymbol(rt, nw));
        }
        inline for (rg.narrow_extra, 0..) |p, i| {
            f.narrow_extra[i] = try m_rg.function(rg.narrowSymbol(p[0], p[1]));
        }
        f.router_select_logits = m_rg.function("tf_dsv41_router_select_logits") catch null;
        f.pf_router_tc = false;
        f.router_wnorm = m_rg.function("tf_dsv41_router_wnorm") catch null;
        f.router_exact = m_rg.function("tf_dsv41_router_exact_select") catch null;
        f.router_wn = null;
        f.router_wide = null;
        f.router_round = null;
        f.pfd_join = null;
        inline for (pfd.k2s, 0..) |k2, ki| inline for (.{ false, true }, 0..) |lanes, li| {
            inline for (0..pfd.cfgs.len) |c| {
                if (lanes and k2 == 16) {
                    f.pfd[ki][li][c] = null;
                } else {
                    const fun = try pf[ki].function(pfd.symbol(k2, lanes, c));
                    f.pfd[ki][li][c] = if (try fitShared(fun, pfd.symbol(k2, lanes, c), pfd.smem(c, k2), optin)) fun else null;
                }
            }
            f.pfd_dequant[ki][li] = if (lanes and k2 == 16) null else try pf[ki].function(pfd.dequantSymbol(k2, lanes));
        };
        f.pfd_quant_e4m3 = pf[1].function("tf_exl3_pfd_quant_e4m3") catch null;
        f.pfd_rot_quant_e4m3 = pf[1].function("tf_exl3_pfd_rot_quant_e4m3") catch null;
        inline for (pfd.fp8_k2s, 0..) |k2, idx| inline for (.{ "tf_exl3_pfd_fp8_k", "tf_exl3_pfd_fp8_lanes_k" }, 0..) |stem, li| {
            const sym = std.fmt.comptimePrint("{s}{d}", .{ stem, k2 });
            f.pfd_fp8[idx][li] = if (pf[idx].function(sym) catch null) |fun| (if (try fitShared(fun, sym, pfd.fp8Smem(k2), optin)) fun else null) else null;
        };
        f.gate_copy = try m_gate.function("_ZN17dsv41_engram_gate16gate_copy_kernelEPxiiPKhxPhxxi");
        f.paced = try m_pace.function("_ZN12dsv41_l2pace12paced_kernelEPKlijmm");
        f.segments = .{ try m_l2pf.function("_ZN6tfl2pf15segments_kernelILb0EEEvPKlij"), try m_l2pf.function("_ZN6tfl2pf15segments_kernelILb1EEEvPKlij") };
        f.topk_keys = try m_keys.function("_ZN15dsv41_topk_keys11topk_kernelEPKfxiiPfPx");
        f.topk_keys_wide = try m_keys.function("_ZN15dsv41_topk_keys16topk_kernel_wideEPKfxiiPfPx");
        f.swiglu = try m_pw.function("_ZN15dsv41_pointwise13swiglu_kernelEPKfxS1_xPfxif");
        f.add = try m_pw.function("_ZN15dsv41_pointwise10add_kernelEPfPKfx");
        f.add_bf16 = try m_pw.function("_ZN15dsv41_pointwise15add_bf16_kernelEPKfS1_P13__nv_bfloat16x");
        f.kv_dense = try m_kv.function("_ZN13dsv41_kvsplit12dense_kernelENS_9DenseArgsE");
        f.kv_gather = try m_kv.function("_ZN13dsv41_kvsplit13gather_kernelEPKhjPKjjPh");
        f.kv_pack = m_kv.function("_ZN13dsv41_kvsplit11pack_kernelENS_8PackArgsE") catch null;
        f.kv_dedup = kvsplit.dedupFns(m_kv) catch null;
        f.kv_hist = kvsplit.histFns(m_kv) catch null;
        inline for (glue.syms, 0..) |name, i| f.glue[i] = try m_glue.function(name);
        f.ds_cands = m_glue.function(glue.ds_cands_sym) catch null;
        f.ds_cands_part = m_glue.function("dsv41_ds_cands_part") catch null;
        f.ds_cands_part_anchor = m_glue.function("dsv41_ds_cands_part_anchor") catch null;
        f.ds_markov_anchor_scores = m_glue.function("dsv41_ds_markov_anchor_scores") catch null;
        f.ds_markov_scores_full = m_glue.function("dsv41_ds_markov_scores_full") catch null;
        f.ds_markov_pack_fp8 = m_glue.function("dsv41_ds_markov_pack_fp8") catch null;
        f.ds_markov_scores_full_fp8 = m_glue.function("dsv41_ds_markov_scores_full_fp8") catch null;
        f.ds_head2_scan8 = m_glue.function("dsv41_ds_head2_scan8") catch null;
        f.ds_head2_scan16 = m_glue.function("dsv41_ds_head2_scan16") catch null;
        if (f.ds_head2_scan16) |fun| try fun.allowDynamicShared(glue_ops.head2_row_shared * 16);
        f.ds_head2_again = m_glue.function("dsv41_ds_head2_again") catch null;
        f.ds_head2_turn = m_glue.function("dsv41_ds_head2_turn") catch null;
        f.ds_head2_pack = m_glue.function("dsv41_ds_head2_pack") catch null;
        f.vision_fill = m_glue.function("dsv41_vision_fill") catch null;
        f.image_keep = m_glue.function("dsv41_image_keep") catch null;
        f.image_split = m_glue.function("dsv41_image_split") catch null;
        f.image_merge = m_glue.function("dsv41_image_merge") catch null;
        f.ds_compact_final = m_glue.function("dsv41_ds_compact_final") catch null;
        f.ds_cands_merge = m_glue.function("dsv41_ds_cands_merge") catch null;
        f.ds_cands_merge_markov = m_glue.function("dsv41_ds_cands_merge_markov") catch null;
        f.pick_pack = m_glue.function(glue.pick_pack_sym) catch null;
        f.pick_merge = m_glue.function(glue.pick_merge_sym) catch null;
        f.ds_stage = m_glue.function(glue.ds_stage_sym) catch null;
        f.ds_accept_rows = m_glue.function(glue.ds_accept_rows_sym) catch null;
        f.ds_stage_rows = m_glue.function(glue.ds_stage_rows_sym) catch null;
        f.iota_vis = m_glue.function("dsv41_iota_vis") catch null;
        f.engram_fuse_dec = m_glue.function("dsv41_engram_fuse_dec") catch null;
        f.vs_choose = m_glue.function(glue.vs_choose_sym) catch null;
        inline for (pfglue.syms, 0..) |name, i| f.pfglue[i] = try m_pfglue.function(name);
        f.engram_fp8 = null;
        return f;
    }

    pub fn resolveEngramFp8(f: *Functions, m_rg: cuda.Module, optin: u32) !void {
        const quant_w = m_rg.function("tf_dsv41_engram_quant_fp8") catch return;
        const quant_x = m_rg.function("tf_dsv41_engram_quant_x_fp8") catch return;
        const r1 = m_rg.function("tf_dsv41_engram_fp8_decode_r1") catch return;
        const r2 = m_rg.function("tf_dsv41_engram_fp8_decode_r2") catch return;
        const r3 = m_rg.function("tf_dsv41_engram_fp8_decode_r3") catch return;
        const r4 = m_rg.function("tf_dsv41_engram_fp8_decode_r4") catch return;
        const r6 = m_rg.function("tf_dsv41_engram_fp8_decode_r6") catch return;
        const r8 = m_rg.function("tf_dsv41_engram_fp8_decode_r8") catch return;
        const r16 = m_rg.function("tf_dsv41_engram_fp8_decode_r16") catch return;
        const mid_raw = m_rg.function("tf_dsv41_engram_fp8_qmma_mid") catch return;
        const mid = if (try fitShared(mid_raw, "tf_dsv41_engram_fp8_qmma_mid", 36864, optin)) mid_raw else return;
        var big: ?cuda.Function = null;
        if (m_rg.function("tf_dsv41_engram_fp8_qmma_big") catch null) |big_raw| {
            if (try fitShared(big_raw, "tf_dsv41_engram_fp8_qmma_big", 49152, optin)) big = big_raw;
        }
        f.engram_fp8 = .{
            .quant_w = quant_w,
            .quant_x = quant_x,
            .decode_r1 = r1,
            .decode_r2 = r2,
            .decode_r3 = r3,
            .decode_r4 = r4,
            .decode_r6 = r6,
            .decode_r8 = r8,
            .decode_r16 = r16,
            .qmma_mid = mid,
            .qmma_big = big,
        };
    }
};

pub const EngramFp8 = struct {
    quant_w: cuda.Function,
    quant_x: cuda.Function,
    decode_r1: cuda.Function,
    decode_r2: cuda.Function,
    decode_r3: cuda.Function,
    decode_r4: cuda.Function,
    decode_r6: cuda.Function,
    decode_r8: cuda.Function,
    decode_r16: cuda.Function,
    qmma_mid: cuda.Function,
    qmma_big: ?cuda.Function = null,
};

pub const EngramDecodeArgs = extern struct {
    x: u64,
    w_fp8: u64,
    w_scale: u64,
    y: u64,
    r: i32,
    n: i32,
    k: i32,
    _pad: i32 = 0,
    x_rs: i64,
    y_rs: i64,
};

pub const EngramQmmaArgs = extern struct {
    x_fp8: u64,
    x_scale: u64,
    w_fp8: u64,
    w_scale: u64,
    y: u64,
    m: i32,
    n: i32,
    k: i32,
    _pad: i32 = 0,
    y_rs: i64,
};

comptime {
    std.debug.assert(@sizeOf(EngramDecodeArgs) == 64);
    std.debug.assert(@sizeOf(EngramQmmaArgs) == 64);
}

/// kvsplit.cu: split KV's exchange copies (kv/split.zig's DenseArgs, the same layout; HostKernels the reference).
pub const kvsplit = struct {
    pub const DenseArgs = extern struct {
        sel: u64,
        rows: u32,
        k: u32,
        table: u64,
        pts: u32,
        rslot: u64,
        psh: u32,
        base: u64,
        row_bytes: u32,
        world: u32,
        send: u64,
        tok: u64,
    };

    /// kv/split.zig's PackArgs (DenseArgs' fields at the same offsets, rank in psh's padding, lens after tok).
    pub const PackArgs = extern struct {
        sel: u64,
        rows: u32,
        k: u32,
        table: u64,
        pts: u32,
        rslot: u64,
        psh: u32,
        rank: u32,
        base: u64,
        row_bytes: u32,
        world: u32,
        send: u64,
        tok: u64,
        lens: u64,
    };

    /// kv/split.zig's DedupArgs: PackArgs, then the map and the scratch.
    pub const DedupArgs = extern struct {
        p: PackArgs,
        map: u64,
        first: u64,
        place: u64,
        bcnt: u64,
    };

    const dedup_syms = [4][:0]const u8{
        "_ZN13dsv41_kvsplit17dedup_mark_kernelENS_9DedupArgsE",
        "_ZN13dsv41_kvsplit18dedup_flags_kernelENS_9DedupArgsE",
        "_ZN13dsv41_kvsplit17dedup_pack_kernelENS_9DedupArgsE",
        "_ZN13dsv41_kvsplit16dedup_tok_kernelENS_9DedupArgsE",
    };

    fn dedupFns(m: cuda.Module) ![4]cuda.Function {
        var out: [4]cuda.Function = undefined;
        for (dedup_syms, &out) |name, *f| f.* = try m.function(name);
        return out;
    }

    /// kv/split.zig's HistArgs (the history union's gather and tokens).
    pub const HistArgs = extern struct {
        sel: u64,
        rows: u32,
        k: u32,
        table: u64,
        pages: u32,
        psh: u32,
        rank: u32,
        world: u32,
        m: u32,
        row_bytes: u32,
        base: u64,
        send: u64,
        tok: u64,
    };

    const hist_syms = [2][:0]const u8{ "_ZN13dsv41_kvsplit18hist_gather_kernelENS_8HistArgsE", "_ZN13dsv41_kvsplit15hist_tok_kernelENS_8HistArgsE" };

    fn histFns(m: cuda.Module) ![2]cuda.Function {
        return .{ try m.function(hist_syms[0]), try m.function(hist_syms[1]) };
    }

    comptime {
        std.debug.assert(@sizeOf(DedupArgs) == 120 and @offsetOf(DedupArgs, "map") == 88 and @offsetOf(DedupArgs, "bcnt") == 112);
        std.debug.assert(@sizeOf(HistArgs) == 72 and @offsetOf(HistArgs, "m") == 40 and @offsetOf(HistArgs, "base") == 48);
        std.debug.assert(@sizeOf(DenseArgs) == 80 and @offsetOf(DenseArgs, "rslot") == 32 and @offsetOf(DenseArgs, "send") == 64);
        std.debug.assert(@sizeOf(PackArgs) == 88 and @offsetOf(PackArgs, "rank") == 44 and @offsetOf(PackArgs, "lens") == 80);
    }

    fn grid(words: u64) usize {
        return @intCast(@max(1, @min((words + 255) / 256, 4096)));
    }
};

/// glue.cu: the window's torch glue, torch's arithmetic bit for bit.
pub const glue = struct {
    pub const syms = [_][:0]const u8{
        "_ZN10dsv41_glue17embed_send_kernelEPKxiPKtxiiPt",
        "_ZN10dsv41_glue16embed_sum_kernelEPKtiiiPt",
        "_ZN10dsv41_glue16cast_bf16_kernelEPKfPtx",
        "_ZN10dsv41_glue18kit_weights_kernelEPKfPfx",
        "_ZN10dsv41_glue17kit_logits_kernelEPfx",
        "_ZN10dsv41_glue16positions_kernelEiiPiPxS0_",
        "_ZN10dsv41_glue18gather_cols_kernelEPKtiiiPt",
        "_ZN10dsv41_glue12carry_kernelEPKtxPKiiiPf",
        "_ZN10dsv41_glue20positions_dev_kernelEPKiiPiPxS2_",
        "_ZN10dsv41_glue16widen_f32_kernelEPKtPfx",
    };
    pub const Kind = enum(u4) { embed_send, embed_sum, cast_bf16, kit_weights, kit_logits, positions, gather_cols, carry, positions_dev, widen_f32 };
    /// DSpark's candidates (optional: resolved apart, so an older fatbin still loads)
    pub const ds_cands_sym: [:0]const u8 = "_ZN10dsv41_glue15ds_cands_kernelEPKfxiiiPf";
    /// the most candidates a rank (the kernel's shared sort)
    pub const ds_cands_max = 128;
    /// DSpark's statics from the device pick (optional, as ds_cands)
    pub const ds_stage_sym: [:0]const u8 = "_ZN10dsv41_glue15ds_stage_kernelEPKxiPxPiiiixiiiiiii";
    pub const ds_accept_rows_sym: [:0]const u8 = "_ZN10dsv41_glue21ds_accept_rows_kernelEPKxS1_S1_iPx";
    pub const ds_stage_rows_sym: [:0]const u8 = "_ZN10dsv41_glue20ds_stage_rows_kernelEPKxS1_iPxPiiiiiiiiiii";
    pub const vs_choose_sym: [:0]const u8 = "_ZN10dsv41_glue16vs_choose_kernelEPKfiiiiyxidddPx";
    /// the candidates vs_choose merges at most (W k)
    pub const vs_max = 2048;
    /// the device pick (optional, as ds_cands)
    pub const pick_pack_sym: [:0]const u8 = "_ZN10dsv41_glue16pick_pack_kernelEPKfPKxixPd";
    pub const pick_merge_sym: [:0]const u8 = "_ZN10dsv41_glue17pick_merge_kernelEPKdiiPKxxPx";
    /// the most rows pick_merge takes (one block)
    pub const pick_max_rows = 1024;

    pub fn grid(n: u64) usize {
        return @intCast(@max(1, @min((n + 255) / 256, 4096)));
    }
};

/// prefill_glue.cu: the prefill segment's torch glue (block_prefill.zig's glue steps), torch's integers and casts.
pub const pfglue = struct {
    pub const syms = [_][:0]const u8{
        "_ZN12dsv41_pfglue20top_positions_kernelEPKxxiiPi",
        "_ZN12dsv41_pfglue16cand_keys_kernelEPKixiiiPi",
        "_ZN12dsv41_pfglue13counts_kernelEPKiiPKxiiPi",
        "_ZN12dsv41_pfglue15gm_picks_kernelEPKiPKfiiiPiPf",
        "_ZN12dsv41_pfglue17width_mask_kernelEPKixS1_iiPi",
        "_ZN12dsv41_pfglue19f64_bf16_f32_kernelEPKdPfx",
        "_ZN12dsv41_pfglue16widen_cat_kernelEPKtS1_iiPf",
        "_ZN12dsv41_pfglue16ring_copy_kernelEPKhiPhixxx",
    };
    pub const Kind = enum(u3) { top_positions, cand_keys, counts, gm_picks, width_mask, f64_bf16_f32, widen_cat, ring_copy };
    /// index.top_positions' largest `count` (TOPK 512, TOPK_BLOCKS 2,048)
    pub const max_count = 2048;
};

/// topk_keys.cu: pick.top's bounds (C columns a row within pick.COLS, k within the shared sort).
pub const topk_keys = struct {
    pub const max_cols = 1 << 16;
    pub const max_k = 1024;
};

pub const PfdFp8Scratch = struct {
    pub const max_streams = 8;
    pub const min_alloc_bytes: usize = 16 * 1024 * 1024;

    pub const Slot = struct {
        used: bool = false,
        handle: cuda.abi.Stream = null,
        buf: ?cuda.DeviceBuffer = null,
        cap: usize = 0,
    };

    pub const Selection = struct {
        index: usize,
        evicted: bool,
    };

    slots: [max_streams]Slot = @splat(.{}),
    evict_next: usize = 0,
    busy: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

    pub fn create() !*PfdFp8Scratch {
        const sc = try std.heap.page_allocator.create(PfdFp8Scratch);
        sc.* = .{};
        return sc;
    }

    pub fn deinit(sc: *PfdFp8Scratch) void {
        sc.releaseAll();
        std.heap.page_allocator.destroy(sc);
    }

    pub fn releaseAll(sc: *PfdFp8Scratch) void {
        sc.lock();
        defer sc.unlock();
        for (&sc.slots) |*slot| {
            if (slot.buf) |*b| b.free();
            slot.* = .{};
        }
        sc.evict_next = 0;
    }

    fn lock(sc: *PfdFp8Scratch) void {
        while (sc.busy.cmpxchgWeak(false, true, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
    }

    fn unlock(sc: *PfdFp8Scratch) void {
        sc.busy.store(false, .release);
    }

    pub fn selectSlot(table: anytype, evict_cursor: *usize, handle: cuda.abi.Stream) Selection {
        std.debug.assert(table.len > 0);
        var free_idx: ?usize = null;
        for (table, 0..) |slot, i| {
            if (slot.used) {
                if (slot.handle == handle) return .{ .index = i, .evicted = false };
            } else if (free_idx == null) {
                free_idx = i;
            }
        }
        if (free_idx) |i| return .{ .index = i, .evicted = false };
        const idx = evict_cursor.* % table.len;
        evict_cursor.* = (idx + 1) % table.len;
        return .{ .index = idx, .evicted = true };
    }

    pub fn enabled() bool {
        const v = std.c.getenv("TF_DSV41_PF_DENSE_FP8") orelse return true;
        return !std.mem.eql(u8, std.mem.span(v), "0");
    }

    pub const Lease = struct {
        sc: *PfdFp8Scratch,
        ptr: u64,

        pub fn release(l: Lease) void {
            l.sc.unlock();
        }
    };

    /// Acquire the scratch buffer for `s` and keep the lock held until `release()`
    /// so concurrent callers cannot grow/evict the allocation or interleave quant+GEMM
    /// on the same stream before both kernels are enqueued.
    pub fn acquire(sc: *PfdFp8Scratch, s: cuda.Stream, need: usize) !Lease {
        sc.lock();
        errdefer sc.unlock();
        const ptr = try ensureCore(cuda.DeviceBuffer, &sc.slots, &sc.evict_next, s.handle, need, CudaOps{ .s = s });
        return .{ .sc = sc, .ptr = ptr };
    }

    fn ensureCore(
        comptime Buf: type,
        table: anytype,
        evict_cursor: *usize,
        handle: cuda.abi.Stream,
        need: usize,
        ops: anytype,
    ) !u64 {
        var next_cursor = evict_cursor.*;
        const sel = selectSlot(table, &next_cursor, handle);
        const slot = &table[sel.index];
        if (sel.evicted) {
            try ops.syncDevice();
            evict_cursor.* = next_cursor;
        }
        if (slot.buf) |*b| {
            if (!sel.evicted and slot.cap >= need) {
                slot.used = true;
                slot.handle = handle;
                return ops.ptrOf(b.*);
            }
            if (!sel.evicted) try ops.syncStream();
            ops.freeBuf(b);
            slot.buf = null;
            slot.cap = 0;
            if (sel.evicted) {
                slot.used = false;
                slot.handle = null;
            }
        }
        const alloc_bytes = @max(need, min_alloc_bytes);
        const b: Buf = ops.allocBuf(alloc_bytes) catch |err| {
            slot.* = .{};
            return err;
        };
        slot.* = .{
            .used = true,
            .handle = handle,
            .buf = b,
            .cap = alloc_bytes,
        };
        return ops.ptrOf(b);
    }

    const CudaOps = struct {
        s: cuda.Stream,
        fn syncDevice(self: CudaOps) !void {
            try self.s.d.synchronize();
        }
        fn syncStream(self: CudaOps) !void {
            try self.s.synchronize();
        }
        fn allocBuf(self: CudaOps, bytes: usize) !cuda.DeviceBuffer {
            return cuda.DeviceBuffer.alloc(self.s.d, bytes);
        }
        fn freeBuf(_: CudaOps, b: *cuda.DeviceBuffer) void {
            b.free();
        }
        fn ptrOf(_: CudaOps, b: cuda.DeviceBuffer) u64 {
            return b.ptr;
        }
    };
};

pub const Ops = struct {
    f: *const Functions,
    s: cuda.Stream,
    pfd_scratch: ?*PfdFp8Scratch = null,
    plain_blas: ?*@import("plain_blas.zig").PlainBlas = null,

    pub fn go(o: Ops, f: cuda.Function, grid: [3]usize, block: usize, shared: u32, cluster: ?cuda.Dim3, a: *cuda.Args) !void {
        try cuda.launch.launch(f, .{ .grid = .{ .x = dim(grid[0]), .y = dim(grid[1]), .z = dim(grid[2]) }, .block = .{ .x = dim(block) }, .shared = shared, .cluster = cluster }, o.s, a);
    }

    /// dsv41_attn_run_cuda: `rows` slots table given, `has_hi` window ends given, `kw` Triton k width, `split` R1 CTAs.
    pub fn attention(o: Ops, a: attn.Args, kw: u32, rows: bool, has_hi: bool, split: u32) !void {
        const i = try attn.instance(a, kw, rows, has_hi);
        if (a.qrope != 0 and split == 0) return error.Unsupported; // "q's RoPE folds into the split kernel only"
        if (o.f.attn_few) |s| if (@import("kernels_attn_wr.zig").few.takes(a, kw, has_hi, split)) return s.launch(o, a, rows);
        if (o.f.attn_wr) |s| if (@import("kernels_attn_wr.zig").takes(a, kw, has_hi, split)) return s.launch(o, a, rows);
        var args: cuda.Args = .{};
        args.add(a);
        const hb: usize = @intCast(attn.tiles(a.H)); // a 24-head share: a partial last tile, scratch over scratchHeads(H)
        const R: usize = @intCast(a.R);
        const set: @import("kernels_attn_part.zig").Set = if (@rem(a.H, attn.BMQ) == 0) .{ .one = o.f.attn, .split = o.f.attn_split } else o.f.attn_part orelse return error.Unsupported;
        switch (split) {
            0 => try o.go(set.one[i], .{ attn.NCH, hb, R }, attn.NT, attn.SMEM, null, &args),
            1 => try o.go(set.split[0][i], .{ attn.NCH, hb, R }, attn.NT, attn.splitSmem(1), null, &args),
            2 => try o.go(set.split[1][i], .{ attn.NCH * 2, hb, R }, attn.NT, attn.splitSmem(2), .{ .x = 2 }, &args),
            4 => try o.go(set.split[2][i], .{ attn.NCH * 4, hb, R }, attn.NT, attn.splitSmem(4), .{ .x = 4 }, &args),
            else => return error.Unsupported,
        }
    }

    /// dsv41_topk_run_cuda: `jobs` 1-2 selections, R rows, CL CTAs a cluster, ept entries a thread.
    pub fn topK(o: Ops, a: topk.Args, jobs: usize, R: usize, CL: usize, ept: usize) !void {
        return o.topKOf(o.f.topk, a, jobs, R, CL, ept);
    }

    /// topk_b.cu (TF_DSV41_INDEX_BOUND): topK's launch of the row-bounded twin (the same args and bytes).
    /// A dense selection past MAXEPT runs `topk_wide`, a launch of its own; a second job (its candidate blocks) follows.
    pub fn topKB(o: Ops, a: topk.Args, jobs: usize, R: usize, CL: usize, ept: usize) !void {
        const first: usize = @intCast(@max(a.job[0].ept, 0));
        if (first <= topk.MAXEPT) return o.topKOf(o.f.topk_b, a, jobs, R, CL, ept);
        if (a.job[0].mode != 0 or R < 1 or jobs < 1 or jobs > 2 or CL < 1 or CL > topk.MAXCL) return error.Shape;
        var args: cuda.Args = .{};
        args.add(a);
        try o.go(o.f.topk_wide, .{ CL, R, 1 }, topk.NT, 0, .{ .x = dim(CL) }, &args);
        if (jobs == 1) return;
        var b = a;
        b.job[0] = a.job[1];
        return o.topKOf(o.f.topk_b, b, 1, R, CL, @intCast(@max(b.job[0].ept, 0)));
    }

    fn topKOf(o: Ops, f: cuda.Function, a: topk.Args, jobs: usize, R: usize, CL: usize, ept: usize) !void {
        if (R < 1 or jobs < 1 or jobs > 2 or CL < 1 or CL > topk.MAXCL or ept < 1 or ept > topk.MAXEPT) return error.Shape;
        var args: cuda.Args = .{};
        args.add(a);
        try o.go(f, .{ CL, R, jobs }, topk.NT, topk.smem(ept), .{ .x = dim(CL) }, &args);
    }

    /// dsv41_mhc_run_cuda (`fn32`: fn is fp32); `a.spin` >= 0 R1's parallel tail, `a.defer` 1 leaves coefs to mhcCoef.
    pub fn mhcBoundary(o: Ops, a: mhc.Args, mode: u32, fn32: bool) !void {
        const i = try mhc.instance(a, mode, fn32);
        var b = a;
        if (b.spin < 0) b.@"defer" = 0; // as the binding: defer only with the tail
        var args: cuda.Args = .{};
        args.add(b);
        const dyn_smem: u32 = if (mode == 3 and b.spin >= 0) 0 else @intCast(@as(u32, @intCast(a.R)) * mhc.ROWB);
        try o.go(o.f.mhc[@intFromBool(b.spin >= 0)][i], .{ mhc.NB, if (mhc.instances[i].all4) 1 else 4, 1 }, mhc.NT, dyn_smem, null, &args);
    }

    /// dsv41_mhc_coef_cuda (R1): the next site's coefficients of a deferred boundary, a CTA a row.
    pub fn mhcCoef(o: Ops, a: mhc.Args) !void {
        if (a.R < 1 or a.R > mhc.COEF_ROWS) return error.Shape;
        var args: cuda.Args = .{};
        args.add(a);
        try o.go(o.f.mhc_coef, .{ @intCast(a.R), 1, 1 }, mhc.NT, 0, null, &args);
    }

    /// 0059: fused deferred mHC projection (kinds 0..24) + bounded-tail parallel coef_item on w.mhc.proj_cnt.
    pub fn mhcProjCoef(o: Ops, a: mhc.Args) !void {
        if (a.R < 1 or a.R > mhc.MAXR) return error.Shape;
        var args: cuda.Args = .{};
        args.add(a);
        try o.go(o.f.mhc_proj_coef, .{ mhc.NB, 4, 1 }, mhc.NT, 0, null, &args);
    }

    /// dsv41_mhc_pf_run_cuda: `tap` = a tap buffer is given.
    pub fn mhcSite(o: Ops, a: mhc_pf.Args, mode: u32, fn32: bool, tap: bool) !void {
        const i = try mhc_pf.instance(a, mode, fn32, tap);
        var args: cuda.Args = .{};
        args.add(a);
        const R: usize = @intCast(a.R);
        try o.go(o.f.mhc_pf[i], .{ mhc_pf.NB, (R + mhc_pf.BM - 1) / mhc_pf.BM, 1 }, mhc_pf.NT, mhc_pf.smem(mhc_pf.instances[i].fn32), null, &args);
    }

    /// dsv41_rg_route_cuda: (rt, nw, ew) a wide instance, or ew 0 the narrow kernel (default carveout).
    pub fn route(o: Ops, a: rg.Args, rt: u32, nw: u32, ew: u32, lg_len: usize, cnt_len: usize) !void {
        try rg.check(a, rt, nw, ew, lg_len, cnt_len);
        if (a.R == 0) return;
        const E: usize = @intCast(a.E);
        const R: usize = @intCast(a.R);
        if (o.f.router_wn != null and a.select != 0 and R >= 64 and a.group == 0 and a.xs >= rg.D) if (o.plain_blas) |pb| {
            // the logits on the tensor cores, |w_e| for the bound, then the reference chain for every expert it cannot rule out
            try pb.runF32(o.s, a.x, a.w, a.lg, R, E, rg.D, @intCast(a.xs), E);
            const wn = o.f.router_wn.?.ptr;
            var nargs: cuda.Args = .{};
            nargs.add(a.w);
            nargs.add(wn);
            nargs.add(@as(c_int, @intCast(E)));
            try o.go(o.f.router_wnorm.?, .{ (E + 7) / 8, 1, 1 }, 256, 0, null, &nargs);
            var sargs: cuda.Args = .{};
            sargs.add(a);
            sargs.add(wn);
            sargs.add(@as(u64, 0));
            return o.go(o.f.router_exact.?, .{ (R + 7) / 8, 1, 1 }, 256, 0, null, &sargs);
        };
        if (o.f.pf_router_tc and R >= 64 and a.group == 0 and a.xs >= rg.D) {
            if (o.plain_blas) |pb| {
                if (a.select == 0 or o.f.router_select_logits != null) {
                    try pb.runF32(o.s, a.x, a.w, a.lg, R, E, rg.D, @intCast(a.xs), E);
                    if (a.select != 0) {
                        var sel_args: cuda.Args = .{};
                        sel_args.add(a);
                        try o.go(o.f.router_select_logits.?, .{ (R + 7) / 8, 1, 1 }, 256, 0, null, &sel_args);
                    }
                    return;
                }
            }
        }
        var args: cuda.Args = .{};
        args.add(a);
        if (o.f.router_round) |round| if (rg.roundTakes(a, ew)) {
            return o.go(round, .{ (E + rg.round_experts - 1) / rg.round_experts, 1, 1 }, rg.round_threads, 0, null, &args);
        };
        if (ew == 0) {
            for (rg.narrow_extra, 0..) |p, ei| {
                if (p[0] == rt and p[1] == nw) {
                    return o.go(o.f.narrow_extra[ei], .{ (E + nw - 1) / nw, (R + rt - 1) / rt, 1 }, nw * 32, 0, null, &args);
                }
            }
            const ri = std.mem.indexOfScalar(u32, &rg.rts, rt).?;
            const ni = std.mem.indexOfScalar(u32, &rg.narrow, nw).?;
            return o.go(o.f.narrow[ri][ni], .{ (E + nw - 1) / nw, (R + rt - 1) / rt, 1 }, nw * 32, 0, null, &args);
        }
        if (o.f.router_wide) |wide| if (rt == rg.wide_rows and nw == 8 and ew == 2) {
            return o.go(wide, .{ (E + rg.wide_experts - 1) / rg.wide_experts, (R + rt - 1) / rt, 1 }, rg.wide_threads, 0, null, &args);
        };
        const ri = std.mem.indexOfScalar(u32, &rg.rts, rt).?;
        var wi: usize = 0;
        for (rg.wide, 0..) |c, j| if (c[0] == nw and c[1] == ew) {
            wi = j;
        };
        try o.go(o.f.gemv[ri][wi], .{ (E + nw * ew - 1) / (nw * ew), (R + rt - 1) / rt, 1 }, nw * 32, 0, null, &args);
    }

    /// The 8-bit multiply of rows already rotated and scaled (`x8`, `xsc`) at K2 8, 10 or 12: today's 128-row kernel, or with
    /// TF_DSV41_PF_DENSE_JOIN the tile measured faster for this product.
    pub fn pfdFp8(o: Ops, a: pfd.Args, x8: u64, xsc: u64, k2: u32, lanes: bool) !void {
        var a8 = a;
        a8.xh = x8;
        if (try @import("kernels_pfd_join.zig").multiply(o, a8, xsc, k2, lanes)) return;
        const ffn = o.f.pfd_fp8[pfd.fp8Slot(k2) orelse return error.Unsupported][@intFromBool(lanes)] orelse return error.Unsupported;
        const M: usize = @intCast(a.M);
        const N: usize = @intCast(a.N);
        var fargs: cuda.Args = .{};
        fargs.add(a8);
        fargs.add(xsc);
        try o.go(ffn, .{ ((M + 127) / 128) * (N >> 7), 1, 1 }, 256, pfd.fp8Smem(k2), null, &fargs);
    }

    /// Fused rot_in + quant_e4m3 + FP8 pfdense GEMM (returns true if executed on FP8 fast path, false if caller should fall back to rot_in + pfdGemm).
    pub fn pfdGemmRotFp8(o: Ops, a: pfd.Args, x_ptr: u64, x_dtype: c_int, suh_ptr: u64, k2: u32, lanes: bool, cfg: usize, words: usize) !bool {
        try pfd.check(a, k2, lanes, cfg, words);
        const M: usize = @intCast(a.M);
        const K: usize = @intCast(a.K);
        const N: usize = @intCast(a.N);
        if (PfdFp8Scratch.enabled() and M >= 128 and (K & 127) == 0 and K <= 16384 and (N & 127) == 0) if (pfd.fp8Slot(k2)) |fp8_idx| {
            if (o.pfd_scratch) |sc| if (o.f.pfd_rot_quant_e4m3) |rqfn| if (o.f.pfd_fp8[fp8_idx][@intFromBool(lanes)] != null) {
                const x8_bytes = (M * K + 255) & ~@as(usize, 255);
                const xsc_bytes = M * @sizeOf(f32);
                const lease = try sc.acquire(o.s, x8_bytes + xsc_bytes);
                defer lease.release();
                const x8_ptr = lease.ptr;
                const xsc_ptr = lease.ptr + x8_bytes;
                var qargs: cuda.Args = .{};
                qargs.add(x_ptr);
                qargs.add(x_dtype);
                qargs.add(suh_ptr);
                qargs.add(x8_ptr);
                qargs.add(xsc_ptr);
                qargs.add(a.M);
                qargs.add(a.K);
                try o.go(rqfn, .{ M, 1, 1 }, 256, @intCast(K * 2), null, &qargs);
                try o.pfdFp8(a, x8_ptr, xsc_ptr, k2, lanes);
                return true;
            };
        };
        return false;
    }

    /// pfdense.cpp gemm: out [M, N] = xh [M, K] (rotated, fp16) through the trellis decoded in the kernel.
    pub fn pfdGemm(o: Ops, a: pfd.Args, k2: u32, lanes: bool, cfg: usize, words: usize) !void {
        try pfd.check(a, k2, lanes, cfg, words);
        const M: usize = @intCast(a.M);
        const K: usize = @intCast(a.K);
        const N: usize = @intCast(a.N);
        if (PfdFp8Scratch.enabled() and M >= 128 and (K & 63) == 0 and (N & 127) == 0) if (pfd.fp8Slot(k2)) |fp8_idx| {
            if (o.pfd_scratch) |sc| if (o.f.pfd_quant_e4m3) |qfn| if (o.f.pfd_fp8[fp8_idx][@intFromBool(lanes)]) |ffn| {
                const x8_bytes = (M * K + 255) & ~@as(usize, 255);
                const xsc_bytes = M * @sizeOf(f32);
                const lease = try sc.acquire(o.s, x8_bytes + xsc_bytes);
                defer lease.release();
                const x8_ptr = lease.ptr;
                const xsc_ptr = lease.ptr + x8_bytes;
                var qargs: cuda.Args = .{};
                qargs.add(a.xh);
                qargs.add(x8_ptr);
                qargs.add(xsc_ptr);
                qargs.add(a.M);
                qargs.add(a.K);
                try o.go(qfn, .{ M, 1, 1 }, 256, 0, null, &qargs);
                var a8 = a;
                a8.xh = x8_ptr;
                var fargs: cuda.Args = .{};
                fargs.add(a8);
                fargs.add(xsc_ptr);
                try o.go(ffn, .{ ((M + 127) / 128) * (N >> 7), 1, 1 }, 256, pfd.fp8Smem(k2), null, &fargs);
                return;
            };
        };
        return o.pfdGemm16(a, k2, lanes, cfg, words);
    }

    /// `pfdGemm` in 16 bits at any row count.
    pub fn pfdGemm16(o: Ops, a: pfd.Args, k2: u32, lanes: bool, cfg: usize, words: usize) !void {
        try pfd.check(a, k2, lanes, cfg, words);
        const M: usize = @intCast(a.M);
        const N: usize = @intCast(a.N);
        const ki = std.mem.indexOfScalar(u32, &pfd.k2s, k2).?;
        const f = o.f.pfd[ki][@intFromBool(lanes)][cfg] orelse return error.Unsupported;
        const bm = pfd.cfgs[cfg][0];
        var args: cuda.Args = .{};
        args.add(a);
        try o.go(f, .{ ((M + bm - 1) / bm) * (N >> 7), 1, 1 }, pfd.threads(cfg), pfd.smem(cfg, k2), null, &args);
    }

    /// pfdense.cpp dequant: W_q [K, N] fp16 through the kernel's decode (tests).
    pub fn pfdDequant(o: Ops, T: u64, stride_k: i64, stride_nb: i64, out: u64, K: usize, N: usize, k2: u32, lanes: bool) !void {
        const ki = std.mem.indexOfScalar(u32, &pfd.k2s, k2) orelse return error.Unsupported;
        const f = o.f.pfd_dequant[ki][@intFromBool(lanes)] orelse return error.Unsupported;
        var args: cuda.Args = .{};
        args.add(T);
        args.add(stride_k);
        args.add(stride_nb);
        args.add(out);
        args.add(@as(c_int, @intCast(N)));
        try o.go(f, .{ K / 32, N / 128, 1 }, 128, 0, null, &args);
    }

    /// dsv41_engram_gate_copy: wait (bounded) for the host's ready word, then copy the selected buffer.
    pub fn engramGate(o: Ops, ctl: u64, ready: c_int, err_slot: c_int, base: u64, stride: i64, dst: u64, nbytes: i64, timeout_ns: i64, vec: bool) !void {
        const units: i64 = if (vec) (nbytes + 15) >> 4 else nbytes;
        const blocks: usize = @intCast(std.math.clamp(@divTrunc(units + 255, 256), 1, 64));
        var args: cuda.Args = .{};
        args.add(ctl);
        args.add(ready);
        args.add(err_slot);
        args.add(base);
        args.add(stride);
        args.add(dst);
        args.add(nbytes);
        args.add(timeout_ns);
        args.add(@as(c_int, @intFromBool(vec)));
        try o.go(o.f.gate_copy, .{ blocks, 1, 1 }, 256, 0, null, &args);
    }

    /// dsv41_l2pace launch_paced: (address, bytes) table prefetched to L2 at a paced rate on `ctas` warps.
    pub fn l2Paced(o: Ops, table: u64, n: usize, ctas: usize, chunk: u32, ns_per_piece: u64, delay_ns: u64) !void {
        var args: cuda.Args = .{};
        args.add(table);
        args.add(@as(c_int, @intCast(n)));
        args.add(chunk);
        args.add(ns_per_piece);
        args.add(delay_ns);
        try o.go(o.f.paced, .{ ctas, 1, 1 }, 32, 0, null, &args);
    }

    /// pick.top (topk_keys.cu): each row's best k, value desc then column asc; `wide`: fp32 bits, else bf16-valued.
    pub fn topKeys(o: Ops, lg: u64, ld: usize, rows: usize, C: usize, k: usize, vals: u64, cols: u64, wide: bool) !void {
        if (rows < 1 or C < 1 or C > topk_keys.max_cols or k < 1 or k > @min(C, topk_keys.max_k)) return error.Shape;
        var args: cuda.Args = .{};
        args.add(lg);
        args.add(@as(i64, @intCast(ld)));
        args.add(@as(c_int, @intCast(C)));
        args.add(@as(c_int, @intCast(k)));
        args.add(vals);
        args.add(cols);
        try o.go(if (wide) o.f.topk_keys_wide else o.f.topk_keys, .{ rows, 1, 1 }, 1024, 0, null, &args);
    }

    /// The shared expert's pointwise part: act = silu(min(g, limit)) * clamp(u, +-limit) (fp32, strides in elements).
    pub fn swiglu(o: Ops, g: u64, ldg: usize, u: u64, ldu: usize, act: u64, lda: usize, rows: usize, n: usize, limit: f32) !void {
        var args: cuda.Args = .{};
        args.add(g);
        args.add(@as(i64, @intCast(ldg)));
        args.add(u);
        args.add(@as(i64, @intCast(ldu)));
        args.add(act);
        args.add(@as(i64, @intCast(lda)));
        args.add(@as(c_int, @intCast(n)));
        args.add(limit);
        try o.go(o.f.swiglu, .{ @min((n + 255) / 256, 64), rows, 1 }, 256, 0, null, &args);
    }

    /// out += b over n fp32 elements (prefill_moe.forward: the routed partial plus the shared expert's).
    pub fn addInto(o: Ops, out: u64, b: u64, n: usize) !void {
        var args: cuda.Args = .{};
        args.add(out);
        args.add(b);
        args.add(@as(i64, @intCast(n)));
        try o.go(o.f.add, .{ @min((n + 255) / 256, 4096), 1, 1 }, 256, 0, null, &args);
    }

    /// y = bf16_rn(a + b) over n elements (torch.add(out, shared, out=bf16): TF_DSV41_PF_COPIES).
    pub fn addBf16(o: Ops, a: u64, b: u64, y: u64, n: usize) !void {
        var args: cuda.Args = .{};
        args.add(a);
        args.add(b);
        args.add(y);
        args.add(@as(i64, @intCast(n)));
        try o.go(o.f.add_bf16, .{ @min((n + 255) / 256, 4096), 1, 1 }, 256, 0, null, &args);
    }

    /// kvsplit dense: a split family's selected rows packed for the all-gather (`a` @bitCast from kv/split.zig).
    pub fn kvDense(o: Ops, a: kvsplit.DenseArgs) !void {
        if (a.row_bytes == 0 or a.row_bytes % 8 != 0 or a.k == 0 or a.world == 0 or a.psh > 30) return error.Shape;
        const words = @as(u64, a.rows) * a.k * (a.row_bytes / 8);
        if (words == 0) return;
        var args: cuda.Args = .{};
        args.add(a);
        try o.go(o.f.kv_dense, .{ kvsplit.grid(words), 1, 1 }, 256, 0, null, &args);
    }

    /// kvsplit pack (compact): this rank's owned selected rows first, lens[W] each owner's bytes; block 256.
    pub fn kvPack(o: Ops, a: kvsplit.PackArgs) !void {
        const f = o.f.kv_pack orelse return error.Unsupported;
        if (a.row_bytes == 0 or a.row_bytes % 8 != 0 or a.k == 0 or a.world == 0 or a.world > 8 or a.psh > 30) return error.Shape;
        const n = @as(u64, a.rows) * a.k;
        if (n == 0) return;
        var args: cuda.Args = .{};
        args.add(a);
        try o.go(f, .{ @intCast((n + 255) / 256), 1, 1 }, 256, 0, null, &args);
    }

    /// kvsplit dedup: the pack over each slot's unique rows (mark, flags, pack, tok: four launches of 256 threads).
    pub fn kvDedup(o: Ops, d: kvsplit.DedupArgs) !void {
        const fs = o.f.kv_dedup orelse return error.Unsupported;
        const a = d.p;
        if (a.row_bytes == 0 or a.row_bytes % 8 != 0 or a.k == 0 or a.world == 0 or a.world > 8 or a.psh > 30) return error.Shape;
        const n = @as(u64, a.rows) * a.k;
        if (n == 0) return;
        const blocks: usize = @intCast((n + 255) / 256);
        for (fs, [4]usize{ kvsplit.grid(n), blocks, blocks, kvsplit.grid(n) }) |f, g| {
            var args: cuda.Args = .{};
            args.add(d);
            try o.go(f, .{ g, 1, 1 }, 256, 0, null, &args);
        }
    }

    /// kvsplit hist_gather + hist_tok: the history union's M rows of this rank and the selection's tokens.
    pub fn kvHistory(o: Ops, a: kvsplit.HistArgs) !void {
        const fs = o.f.kv_hist orelse return error.Unsupported;
        if (a.row_bytes == 0 or a.row_bytes % 8 != 0 or a.k == 0 or a.world == 0 or a.world > 8 or a.psh > 30) return error.Shape;
        const words = @as(u64, a.m) * (a.row_bytes / 8);
        const n = @as(u64, a.rows) * a.k;
        for (fs, [2]u64{ words, n }) |f, w| {
            if (w == 0) continue;
            var args: cuda.Args = .{};
            args.add(a);
            try o.go(f, .{ kvsplit.grid(w), 1, 1 }, 256, 0, null, &args);
        }
    }

    /// kvsplit gather: send[i] = base row phys[i] (uint32 [n]).
    pub fn kvGather(o: Ops, base: u64, row_bytes: u32, phys: u64, n: u32, send: u64) !void {
        if (row_bytes == 0 or row_bytes % 8 != 0) return error.Shape;
        const words = @as(u64, n) * (row_bytes / 8);
        if (words == 0) return;
        var args: cuda.Args = .{};
        args.add(base);
        args.add(row_bytes);
        args.add(phys);
        args.add(n);
        args.add(send);
        try o.go(o.f.kv_gather, .{ kvsplit.grid(words), 1, 1 }, 256, 0, null, &args);
    }

    pub const glueGo = glue_ops.glueGo;
    pub const embedSend = glue_ops.embedSend;
    pub const embedSum = glue_ops.embedSum;
    pub const castBf16 = glue_ops.castBf16;
    pub const kitWeights = glue_ops.kitWeights;
    pub const kitLogits = glue_ops.kitLogits;
    pub const positions = glue_ops.positions;
    pub const dsCandidates = glue_ops.dsCandidates;
    pub const dsCandidatesFast = glue_ops.dsCandidatesFast;
    pub const dsCandidatesFastMarkov = glue_ops.dsCandidatesFastMarkov;
    pub const dsMarkovScoresFull = glue_ops.dsMarkovScoresFull;
    pub const dsMarkovPackFp8 = glue_ops.dsMarkovPackFp8;
    pub const dsMarkovScoresFullFp8 = glue_ops.dsMarkovScoresFullFp8;
    pub const dsHead2Slice = glue_ops.dsHead2Slice;
    pub const dsHead2Scan = glue_ops.dsHead2Scan;
    pub const dsHead2Again = glue_ops.dsHead2Again;
    pub const visionFill = glue_ops.visionFill;
    pub const imageKeep = glue_ops.imageKeep;
    pub const imageSplit = glue_ops.imageSplit;
    pub const imageMerge = glue_ops.imageMerge;
    pub const dsStage = glue_ops.dsStage;
    pub const dsAcceptRows = glue_ops.dsAcceptRows;
    pub const dsStageRows = glue_ops.dsStageRows;
    pub const vsChoose = glue_ops.vsChoose;
    pub const widenF32 = glue_ops.widenF32;
    pub const pfGo = glue_ops.pfGo;
    pub const topPositions = glue_ops.topPositions;
    pub const candKeys = glue_ops.candKeys;
    pub const visibleCounts = glue_ops.visibleCounts;
    pub const gmPicks = glue_ops.gmPicks;
    pub const widthMask = glue_ops.widthMask;
    pub const f64Bf16F32 = glue_ops.f64Bf16F32;
    pub const widenCat = glue_ops.widenCat;
    pub const ringCopy = glue_ops.ringCopy;
    pub const positionsDev = glue_ops.positionsDev;
    pub const gatherCols = glue_ops.gatherCols;
    pub const pickPack = glue_ops.pickPack;
    pub const pickMerge = glue_ops.pickMerge;
    pub const carry = glue_ops.carry;
    pub const iotaVis = glue_ops.iotaVis;
    pub const engramFuseDec = glue_ops.engramFuseDec;
    pub const dsCompactFinal = glue_ops.dsCompactFinal;

    /// tfl2pf launch_segments: (address, bytes) table prefetched to L2 (bulk: cp.async.bulk.prefetch).
    pub fn l2Segments(o: Ops, table: u64, n: usize, grid: usize, threads: usize, chunk: u32, bulk: bool) !void {
        if (threads == 0 or threads > 256) return error.Unsupported;
        var args: cuda.Args = .{};
        args.add(table);
        args.add(@as(c_int, @intCast(n)));
        args.add(chunk);
        try o.go(o.f.segments[@intFromBool(bulk)], .{ grid, 1, 1 }, threads, 0, null, &args);
    }

    /// 0114a (TF_DSV41_ENGRAM_WKV_FP8): R<=16 streaming FP8 decode or R>16 dynamic-X FP8 QMMA.16832 GEMM.
    pub fn engramFp8Gemm(o: Ops, plain_blas: ?*@import("plain_blas.zig").PlainBlas, x: u64, w_packed: u64, out: u64, m: usize, n: usize, k: usize, x_rs: usize, y_rs: usize) !void {
        if (m == 0 or n == 0 or k == 0) return;
        if ((k & 31) != 0) return error.Unsupported;
        const ef = &(o.f.engram_fp8 orelse return error.Unsupported);
        const w_fp8 = w_packed;
        const w_scale = w_packed + std.mem.alignForward(usize, n * k, 256);
        if (m <= 16) {
            const fun: cuda.Function = switch (m) {
                1 => ef.decode_r1,
                2 => ef.decode_r2,
                3 => ef.decode_r3,
                4 => ef.decode_r4,
                5, 6 => ef.decode_r6,
                7, 8 => ef.decode_r8,
                else => ef.decode_r16,
            };
            const bn_cta: usize = if (m <= 6) 16 else 8;
            const da: EngramDecodeArgs = .{
                .x = x,
                .w_fp8 = w_fp8,
                .w_scale = w_scale,
                .y = out,
                .r = @intCast(m),
                .n = @intCast(n),
                .k = @intCast(k),
                .x_rs = @intCast(x_rs),
                .y_rs = @intCast(y_rs),
            };
            var args: cuda.Args = .{};
            args.add(da);
            try o.go(fun, .{ (n + bn_cta - 1) / bn_cta, 1, 1 }, 128, 0, null, &args);
            return;
        }
        const x8_bytes = std.mem.alignForward(usize, m * k, 256);
        const need = x8_bytes + m * @sizeOf(f32);
        var lease: ?PfdFp8Scratch.Lease = null;
        defer if (lease) |l| l.release();
        const scratch_ptr: u64 = blk: {
            if (plain_blas) |pb| {
                if (need <= @import("plain_blas.zig").PlainBlas.workspace_bytes) {
                    if (pb.workspaceFor(o.s)) |ws| break :blk ws.ptr else |_| {}
                }
            }
            const sc = o.pfd_scratch orelse return error.Unsupported;
            const l = try sc.acquire(o.s, need);
            lease = l;
            break :blk l.ptr;
        };
        const x8_ptr = scratch_ptr;
        const xsc_ptr = scratch_ptr + x8_bytes;
        var qargs: cuda.Args = .{};
        qargs.add(x);
        qargs.add(@as(i64, @intCast(x_rs)));
        qargs.add(x8_ptr);
        qargs.add(xsc_ptr);
        qargs.add(@as(c_int, @intCast(m)));
        qargs.add(@as(c_int, @intCast(k)));
        try o.go(ef.quant_x, .{ m, 1, 1 }, 256, 0, null, &qargs);

        const use_big = (m > 128 and ef.qmma_big != null);
        const qfn = if (use_big) ef.qmma_big.? else ef.qmma_mid;
        const bm: usize = if (use_big) 128 else 64;
        const smem_b: u32 = if (use_big) 49152 else 36864;
        const qa: EngramQmmaArgs = .{
            .x_fp8 = x8_ptr,
            .x_scale = xsc_ptr,
            .w_fp8 = w_fp8,
            .w_scale = w_scale,
            .y = out,
            .m = @intCast(m),
            .n = @intCast(n),
            .k = @intCast(k),
            .y_rs = @intCast(y_rs),
        };
        var fargs: cuda.Args = .{};
        fargs.add(qa);
        try o.go(qfn, .{ ((m + bm - 1) / bm) * ((n + 127) / 128), 1, 1 }, 256, smem_b, null, &fargs);
    }
};

test "router round: only a fused round of 9 to 16 rows over the backbone's experts leaves narrow_kernel" {
    const round: rg.Args = .{ .R = 9, .E = 384, .K = 6, .slots = 7, .select = 1, .group = 1, .GE = 385 };
    var a = round;
    a.R = 1;
    while (a.R <= 20) : (a.R += 1) {
        try std.testing.expectEqual(a.R >= 9 and a.R <= 16, rg.roundTakes(a, 0));
        try std.testing.expect(!rg.roundTakes(a, 2)); // a prompt's launch
    }
    a = round;
    a.group = 0; // a.lg stays the logits there
    try std.testing.expect(!rg.roundTakes(a, 0));
    a = round;
    a.select = 0;
    try std.testing.expect(!rg.roundTakes(a, 0));
    a = round;
    a.E = 128; // the draft's
    try std.testing.expect(!rg.roundTakes(a, 0));
}

test "pfdense shared memory and heuristic as the reference" {
    // cfg 0 (128, 2, 4, 2, 3) at K2 10: 3 x (128 x 32 x 2 + 2 x 8 x 40 x 4) + 2 x 8192 = 3 x 10752 + 16384
    try std.testing.expectEqual(@as(u32, 3 * 10752 + 16384), pfd.smem(0, 10));
    try std.testing.expectEqual(@as(u32, 256), pfd.threads(0));
    // a 2,048-row [5120 -> 1024] call on 48 SMs: 16 x 8 = 128 CTAs of BM 128
    const h = pfd.heuristic(5120, 1024, 10, 2048, 48);
    try std.testing.expectEqual(@as(usize, 8), h[1]);
}

test "mhc instances follow dispatch" {
    var a: mhc.Args = .{ .R = 3 };
    try std.testing.expectEqual(@as(usize, 6), try mhc.instance(a, 3, true));
    try std.testing.expectEqual(@as(usize, 3), try mhc.instance(a, 1, true));
    a.R = 17;
    try std.testing.expectError(error.Shape, mhc.instance(a, 0, false));
    const p: mhc_pf.Args = .{ .R = 40 };
    try std.testing.expectEqual(@as(usize, 5), try mhc_pf.instance(p, 1, true, false));
    try std.testing.expectError(error.Shape, mhc_pf.instance(p, 1, false, true));
    try std.testing.expectEqual(@as(u32, 47872), mhc_pf.smem(false));
}

test "PfdFp8Scratch isolates streams, grows with sync, handles alloc failure, evicts and tears down" {
    const FakeBuf = struct { ptr: u64, bytes: usize };
    const FakeSlot = struct {
        used: bool = false,
        handle: cuda.abi.Stream = null,
        buf: ?FakeBuf = null,
        cap: usize = 0,
    };
    const FakeOps = struct {
        next_ptr: u64 = 0x10000,
        allocs: usize = 0,
        frees: usize = 0,
        live: usize = 0,
        stream_syncs: usize = 0,
        device_syncs: usize = 0,
        fail_alloc: bool = false,
        fail_device_sync: bool = false,

        fn syncDevice(self: *@This()) !void {
            if (self.fail_device_sync) return error.DeviceSyncFailed;
            self.device_syncs += 1;
        }
        fn syncStream(self: *@This()) !void {
            self.stream_syncs += 1;
        }
        fn allocBuf(self: *@This(), bytes: usize) !FakeBuf {
            if (self.fail_alloc) return error.OutOfMemory;
            self.allocs += 1;
            self.live += 1;
            const p = self.next_ptr;
            self.next_ptr += 0x10000;
            return .{ .ptr = p, .bytes = bytes };
        }
        fn freeBuf(self: *@This(), _: *FakeBuf) void {
            self.frees += 1;
            self.live -= 1;
        }
        fn ptrOf(_: *@This(), b: FakeBuf) u64 {
            return b.ptr;
        }
    };

    var table: [2]FakeSlot = .{ .{}, .{} };
    var cursor: usize = 0;
    var ops: FakeOps = .{};

    const s_side: cuda.abi.Stream = @ptrFromInt(0x2000);
    const s_extra: cuda.abi.Stream = @ptrFromInt(0x3000);

    // Distinct streams (including default null stream) get distinct buffers without sync.
    const p0 = try PfdFp8Scratch.ensureCore(FakeBuf, &table, &cursor, null, 1024, &ops);
    const p1 = try PfdFp8Scratch.ensureCore(FakeBuf, &table, &cursor, s_side, 1024, &ops);
    try std.testing.expect(p0 != p1);
    try std.testing.expectEqual(@as(usize, 2), ops.live);
    try std.testing.expectEqual(@as(usize, 0), ops.stream_syncs);
    try std.testing.expectEqual(@as(usize, 0), ops.device_syncs);

    // Reusing the same stream within capacity does not reallocate or sync.
    try std.testing.expectEqual(p0, try PfdFp8Scratch.ensureCore(FakeBuf, &table, &cursor, null, 4096, &ops));
    try std.testing.expectEqual(@as(usize, 2), ops.allocs);

    // Growth syncs the stream before freeing and allocates a new larger buffer.
    const big = PfdFp8Scratch.min_alloc_bytes + 4096;
    const p0_grown = try PfdFp8Scratch.ensureCore(FakeBuf, &table, &cursor, null, big, &ops);
    try std.testing.expect(p0_grown != p0);
    try std.testing.expectEqual(@as(usize, 1), ops.stream_syncs);
    try std.testing.expectEqual(@as(usize, 1), ops.frees);
    try std.testing.expectEqual(@as(usize, 2), ops.live);

    // Failed eviction sync does not disturb slot ownership or evict cursor.
    ops.fail_device_sync = true;
    try std.testing.expectError(error.DeviceSyncFailed, PfdFp8Scratch.ensureCore(FakeBuf, &table, &cursor, s_extra, 1024, &ops));
    try std.testing.expectEqual(@as(usize, 0), cursor);
    try std.testing.expectEqual(@as(usize, 2), ops.live);
    ops.fail_device_sync = false;

    // Eviction syncs the device, frees the evicted slot, and installs the new stream.
    const p2 = try PfdFp8Scratch.ensureCore(FakeBuf, &table, &cursor, s_extra, 1024, &ops);
    try std.testing.expect(p2 != p0_grown and p2 != p1);
    try std.testing.expectEqual(@as(usize, 1), ops.device_syncs);
    try std.testing.expectEqual(@as(usize, 2), ops.frees);
    try std.testing.expectEqual(@as(usize, 2), ops.live);
    try std.testing.expectEqual(@as(usize, 1), cursor);

    // Failed allocation during growth leaves the slot cleanly empty (no stale buffer or ownership).
    ops.fail_alloc = true;
    try std.testing.expectError(error.OutOfMemory, PfdFp8Scratch.ensureCore(FakeBuf, &table, &cursor, s_extra, big, &ops));
    try std.testing.expect(!table[0].used and table[0].buf == null);
    try std.testing.expectEqual(@as(usize, 1), ops.live);
    ops.fail_alloc = false;

    // Teardown releases all remaining buffers; reopening with the same stream handle allocates fresh storage.
    for (&table) |*slot| {
        if (slot.buf) |*b| ops.freeBuf(b);
        slot.* = .{};
    }
    try std.testing.expectEqual(@as(usize, 0), ops.live);
    const p_reopen = try PfdFp8Scratch.ensureCore(FakeBuf, &table, &cursor, s_side, 1024, &ops);
    try std.testing.expect(p_reopen != p1);
    try std.testing.expectEqual(@as(usize, 1), ops.live);
}
