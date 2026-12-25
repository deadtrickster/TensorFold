//! The served engine knobs onto a forward before its buffer plan (serve_knobs.zig reads them).
const std = @import("std");
const pf = @import("forward_prefill.zig");
const dk = @import("dsv41_kernels");
const pk = @import("serve_knobs.zig");
const Forward = @import("forward.zig").Forward;
const env = pk.env;
const gmGu2 = pk.gmGu2;
const attnPfCuda = pk.attnPfCuda;
const attnRms2Cuda = pk.attnRms2Cuda;
const attnWrite = pk.attnWrite;
const attnWriteFew = pk.attnWriteFew;
const indexBound = pk.indexBound;
const shortIdxSkip = pk.shortIdxSkip;
const indexBudget = pk.indexBudget;
const kvNormStore = pk.kvNormStore;
const layerTurns = pk.layerTurns;
const mhcPfRows = pk.mhcPfRows;
const gmFp8Wide = pk.gmFp8Wide;
const mhcSiteRows = pk.mhcSiteRows;
const mhcPfFused = pk.mhcPfFused;
const mhcPfSplit = pk.mhcPfSplit;
const pf4k = pk.pf4k;
const pf4k_rows = pk.pf4k_rows;
const pfDense = pk.pfDense;
const pfOverlap = pk.pfOverlap;
const pfOverlapSite = pk.pfOverlapSite;
const pfTbo = pk.pfTbo;
const pfTboGmSms = pk.pfTboGmSms;
const prefetchAhead = pk.prefetchAhead;
const prefetchLate = pk.prefetchLate;
const prefillMode = pk.prefillMode;
const prefillRows = pk.prefillRows;
const routerGroupRot = pk.routerGroupRot;
const streamRb = pk.streamRb;
const x3ldEpi = pk.x3ldEpi;
const cudaFuseDec = pk.cudaFuseDec;

/// The knobs onto a forward before its buffer plan, on every rank; R1 is read where the forward is made (`r1`).
pub fn apply(f: *Forward, a: std.mem.Allocator, io: std.Io, rank: u32) !void {
    if (!@import("cuda_stage.zig").isStaged(f)) {
        const vision = try @import("image_opts.zig").fromEnv();
        f.images = vision.images;
        f.image_bias = vision.bias;
    }
    try @import("layer_hash_forward.zig").attach(f, io, env("TF_DSV41_LAYER_HASH"), rank);
    f.opts.trace_upper = try pk.layerHashUpper(&env);
    if (f.opts.trace_upper) std.log.scoped(.dsv41).info("layer hashes: a prompt's encoder passes run as served, only the upper layers are read out (TF_DSV41_LAYER_HASH_UPPER)", .{});
    f.opts.kv_norm_store = try kvNormStore(&env);
    f.opts.router_group_rot = try routerGroupRot(&env);
    f.opts.x3ld_epi = try x3ldEpi(&env);
    f.opts.cuda_fuse_dec = try cudaFuseDec(&env);
    // GB10 L2PF knobs: propagate default & per-site budgets, pacing, delay, site mask, late engram .x, and F2 stripes
    if (env("TF_DSV41_L2PF_MB")) |v| {
        const mb = try @import("sys").environment.value(f64, "TF_DSV41_L2PF_MB", v, 12.0);
        if (mb > 0.0) f.opts.l2pf_budget = (@as(u64, @intFromFloat(@round(mb * 1024.0 * 1024.0))) / 16) * 16;
    }
    if (env("TF_DSV41_L2PF_O_MB")) |v| {
        const mb = try @import("sys").environment.value(f64, "TF_DSV41_L2PF_O_MB", v, 0.0);
        if (mb > 0.0) f.opts.l2pf_budget_o = (@as(u64, @intFromFloat(@round(mb * 1024.0 * 1024.0))) / 16) * 16;
    }
    if (env("TF_DSV41_L2PF_F_MB")) |v| {
        const mb = try @import("sys").environment.value(f64, "TF_DSV41_L2PF_F_MB", v, 0.0);
        if (mb > 0.0) f.opts.l2pf_budget_f = (@as(u64, @intFromFloat(@round(mb * 1024.0 * 1024.0))) / 16) * 16;
    }
    if (env("TF_DSV41_L2PF_X_MB")) |v| {
        const mb = try @import("sys").environment.value(f64, "TF_DSV41_L2PF_X_MB", v, 0.0);
        if (mb > 0.0) f.opts.l2pf_budget_x = (@as(u64, @intFromFloat(@round(mb * 1024.0 * 1024.0))) / 16) * 16;
    }
    if (env("TF_DSV41_L2PF_HEAD_MB")) |v| {
        const mb = try @import("sys").environment.value(f64, "TF_DSV41_L2PF_HEAD_MB", v, 0.0);
        if (mb > 0.0) f.opts.l2pf_budget_head = (@as(u64, @intFromFloat(@round(mb * 1024.0 * 1024.0))) / 16) * 16;
    }
    if (env("TF_DSV41_L2PF_DELAY_US")) |v| {
        const us = try @import("sys").environment.value(f64, "TF_DSV41_L2PF_DELAY_US", v, 0.0);
        if (us >= 0.0) f.opts.l2pf_delay_ns = @intFromFloat(@round(us * 1000.0));
    }
    if (env("TF_DSV41_L2PF_PACE_GBPS")) |v| {
        const gbps = try @import("sys").environment.value(f64, "TF_DSV41_L2PF_PACE_GBPS", v, 150.0);
        if (gbps > 0.0) f.opts.l2pf_pace_gbps = gbps;
    }
    f.opts.l2pf_site_mask = @intCast(try @import("sys").environment.read(u32, "TF_DSV41_L2PF_SITE_MASK", 7));
    f.opts.ds_l2pf_mask = @intCast(try @import("sys").environment.read(u32, "TF_DSV41_DS_L2PF_MASK", 8));
    f.opts.ds_expert_topp = try @import("sys").environment.read(?f64, "TF_DSV41_DS_EXPERT_TOPP", null);
    f.opts.ds_expert_topp_mode = @intCast(try @import("sys").environment.read(u32, "TF_DSV41_DS_EXPERT_TOPP_MODE", 1));
    f.opts.l2pf_o_no_ix = try @import("sys").environment.read(bool, "TF_DSV41_L2PF_O_NO_IX", false);
    f.opts.l2pf_f2 = try @import("sys").environment.read(bool, "TF_DSV41_L2PF_F2", false);
    f.opts.l2pf_engram_late = try @import("sys").environment.read(bool, "TF_DSV41_L2PF_ENGRAM_LATE", true);
    f.opts.pfd = try pfDense(a, io, &env);
    f.opts.pfd_plain = try pk.pfDensePlain(&env);
    if (f.opts.pfd_plain != .off and f.opts.pfd == null) {
        std.log.scoped(.dsv41).err("TF_DSV41_PF_DENSE_PLAIN needs TF_DSV41_PF_DENSE=fused", .{});
        return error.BadKnob;
    }
    // TF_DSV41_PF_4K: the forward's own options keep 2,048-row segments; 4,096-row ones use the prefill workspace
    const big = try pf4k(&env);
    if (try prefillRows(&env)) |r| if (!big) {
        f.opts.prefill_rows = r;
    };
    if (try indexBudget(&env)) |b| f.opts.index_budget = b;
    pf.state(f).ahead = try prefetchAhead(&env);
    pf.state(f).late = try prefetchLate(&env);
    if (pf.state(f).late and !pf.state(f).ahead) {
        std.log.scoped(.dsv41).err("TF_DSV41_PREFETCH_LATE=1 needs TF_DSV41_PREFETCH_AHEAD=1", .{});
        return error.BadKnob;
    }
    f.opts.gm_v2 = try @import("gm2pf.zig").mode(&env);
    if (try dk.exl3.gmAhead() and !(try dk.exl3.gmV3() and f.opts.gm_v2 != .off)) {
        std.log.scoped(.dsv41).err("TF_DSV41_GM_AHEAD=1 needs TF_DSV41_GM_V3=1 and TF_DSV41_GM_V2=1 (or split)", .{});
        return error.BadKnob;
    }
    if (try dk.exl3.gmFp8Ahead() and f.runner.kernels.exl3.gm_fp8 == null) {
        std.log.scoped(.dsv41).err("TF_DSV41_GM_FP8_AHEAD=1 needs TF_DSV41_PF_MOE_FP8=1 and its kernels", .{});
        return error.BadKnob;
    }
    if (try @import("sys").environment.read(bool, "TF_DSV41_PF_MOE_BF16_Y", false)) {
        if (f.runner.kernels.exl3.gm_fp8 != null and f.runner.kernels.pfd_fp8_scratch != null) {
            f.opts.pf_moe_bf16_y = true;
            if (rank == 0) std.log.scoped(.dsv41).info("x3gm fp8: BF16 routed down output + combine_add_bf16 enabled (TF_DSV41_PF_MOE_BF16_Y=1)", .{});
        } else if (rank == 0) {
            std.log.scoped(.dsv41).warn("x3gm fp8: TF_DSV41_PF_MOE_BF16_Y=1 requires TF_DSV41_PF_MOE_FP8=1; staying on FP32 y", .{});
        }
    }
    f.opts.mhc_pf_rows = try mhcPfRows(&env);
    pf.state(f).mode = try prefillMode(&env);
    pf.state(f).k4 = big;
    pf.state(f).scores = try @import("sys").environment.read(bool, "TF_DSV41_PROMPT_LOGPROBS", false);
    if (pf.state(f).scores and (pf.state(f).mode != .replay or big or try pfTbo(&env))) {
        std.log.scoped(.dsv41).err("TF_DSV41_PROMPT_LOGPROBS=1 needs TF_DSV41_PREFILL=replay, without TF_DSV41_PF_4K and TF_DSV41_PF_TBO", .{});
        return error.BadKnob;
    }
    pf.state(f).score_write = try @import("sys").environment.read(u32, "TF_DSV41_PROMPT_LOGPROBS_WRITE", 0);
    if (pf.state(f).score_write > 0 and !pf.state(f).scores) {
        std.log.scoped(.dsv41).err("TF_DSV41_PROMPT_LOGPROBS_WRITE needs TF_DSV41_PROMPT_LOGPROBS=1", .{});
        return error.BadKnob;
    }
    // 4K needs x3gm v2 (v1's 4K tuning is not emitted) and replay (the workspace is released at the CED finish)
    if (big and (f.opts.gm_v2 == .off or pf.state(f).mode != .replay)) {
        std.log.scoped(.dsv41).err("TF_DSV41_PF_4K=1 needs TF_DSV41_GM_V2=1 (or split) and TF_DSV41_PREFILL=replay", .{});
        return error.BadKnob;
    }
    f.opts.pf_tbo = try pfTbo(&env);
    const st = pf.state(f);
    st.group = try pk.pfGroup(&env);
    if (st.group > 0) st.group_fp8 = f.runner.kernels.exl3.gm_fp8 != null;
    // a group is CED encoder segments of the forward's own rows on one stream, x3gm v2's one plan a layer
    if (st.group > 0 and (st.mode != .replay or f.opts.gm_v2 != .one or big or f.opts.pf_tbo or try pfOverlap(&env) > 0 or f.opts.world > 2)) {
        std.log.scoped(.dsv41).err("TF_DSV41_PF_GROUP={d} needs TF_DSV41_PREFILL=replay and TF_DSV41_GM_V2=1, at most two ranks, and TF_DSV41_PF_4K, _PF_TBO and _PF_OVERLAP off", .{st.group});
        return error.BadKnob;
    }
    f.opts.stream_rb = try streamRb(&env);
    f.opts.attn_pf_cuda = try attnPfCuda(&env);
    f.opts.attn_rms2_cuda = try attnRms2Cuda(&env);
    f.opts.pfd_join = try pk.pfDenseJoin(&env);
    if (f.opts.pfd_join) {
        if (f.opts.pfd == null) {
            std.log.scoped(.dsv41).err("TF_DSV41_PF_DENSE_JOIN=1 needs TF_DSV41_PF_DENSE=fused", .{});
            return error.BadKnob;
        }
        std.log.scoped(.dsv41).info("dense: a prompt's projections share rotations and take larger tiles, the same bytes (TF_DSV41_PF_DENSE_JOIN)", .{});
    }
    f.opts.attn_pf_x8 = try pk.attnPfX8(&env);
    if (f.opts.attn_pf_x8) {
        if (!f.opts.attn_pf_cuda or f.opts.pfd == null) {
            std.log.scoped(.dsv41).err("TF_DSV41_ATTN_PF_X8=1 needs TF_DSV41_ATTN_PF_CUDA=1 and TF_DSV41_PF_DENSE=fused", .{});
            return error.BadKnob;
        }
        std.log.scoped(.dsv41).info("attn: a prompt's attention leaves wo_a's input rotated and in 8 bits (TF_DSV41_ATTN_PF_X8)", .{});
    }
    if (f.opts.attn_rms2_cuda) std.log.scoped(.dsv41).info("attn: a prompt's norms on attn_rms2.cuh (TF_DSV41_ATTN_RMS2_CUDA)", .{});
    if (try attnWrite(&env)) std.log.scoped(.dsv41).info("attn: a written round's attention on attn_wr.cuh (TF_DSV41_ATTN_WRITE)", .{});
    if (try attnWriteFew(&env)) std.log.scoped(.dsv41).info("attn: a written round of 1 to 4 rows on attn_wh.cuh (TF_DSV41_ATTN_WRITE_FEW)", .{});
    if (f.opts.attn_pf_cuda) std.log.scoped(.dsv41).info("attn: a prompt's attention on attn_pf.cuh (TF_DSV41_ATTN_PF_CUDA)", .{});
    f.opts.index_bound = try indexBound(&env);
    f.opts.index_tp_shard = f.opts.world > 1 and try pk.indexTpShard(&env);
    f.opts.short_idx_skip = try shortIdxSkip(&env);
    // TF_DSV41_BRANCHES: the side stream exists before any capture
    if (f.branches == null) f.branches = try @import("branches.zig").install(f.gpa, f, rank);
    if (try pk.searchFirst(&env)) {
        if (!f.opts.branches) {
            std.log.scoped(.dsv41).err("TF_DSV41_SEARCH_FIRST=1 needs TF_DSV41_BRANCHES=1 (the side stream its keys go to)", .{});
            return error.BadKnob;
        }
        f.opts.search_first = true;
        if (rank == 0) std.log.scoped(.dsv41).info("branches: new search keys first on the side stream, the query on main (TF_DSV41_SEARCH_FIRST=1)", .{});
    }
    // TF_DSV41_PF_OVERLAP: the pieces' exchanges go on the branches' side stream (one peer: TP=2)
    f.opts.pf_overlap = try pfOverlap(&env);
    f.opts.pf_overlap_site = try pfOverlapSite(&env);
    f.opts.pf_group_side = try pk.pfGroupSide(&env);
    if (f.opts.pf_group_side and (st.group == 0 or !f.opts.branches or f.opts.world != 2)) {
        std.log.scoped(.dsv41).err("TF_DSV41_PF_GROUP_SIDE=1 needs TF_DSV41_PF_GROUP=2..8, TF_DSV41_BRANCHES=1 (its side stream) and two ranks", .{});
        return error.BadKnob;
    }
    f.opts.pf_group_side_engram = try pk.pfGroupSideEngram(&env);
    if (f.opts.pf_group_side_engram and !f.opts.pf_group_side) {
        std.log.scoped(.dsv41).err("TF_DSV41_PF_GROUP_SIDE_ENGRAM=1 needs TF_DSV41_PF_GROUP_SIDE=1", .{});
        return error.BadKnob;
    }
    f.opts.gm_gu2 = try gmGu2(&env);
    f.opts.mhc_site_rows = try mhcSiteRows(&env);
    f.opts.mhc_pf_fused = try mhcPfFused(&env);
    if (f.opts.mhc_pf_fused) std.log.scoped(.dsv41).info("mhc: fused single-pass prefill site+finish and CUDA post-only (TF_DSV41_MHC_PF_FUSED)", .{});
    f.opts.mhc_pf_split = try mhcPfSplit(&env);
    if (f.opts.mhc_pf_split) std.log.scoped(.dsv41).info("mhc: row-sharded TP=2 prefill state (TF_DSV41_MHC_PF_SPLIT)", .{});
    f.opts.pf_attn_own = try @import("serve_knobs.zig").pfAttnOwn(&env);
    if (f.opts.pf_attn_own and !f.opts.mhc_pf_split) {
        std.log.scoped(.dsv41).err("TF_DSV41_PF_ATTN_OWN=1 needs TF_DSV41_MHC_PF_SPLIT=1 (the rows it keeps apart)", .{});
        return error.BadKnob;
    }
    if (f.opts.pf_attn_own) std.log.scoped(.dsv41).info("attn: a split segment projects its own rows and gathers the results (TF_DSV41_PF_ATTN_OWN)", .{});
    f.opts.pf_router_own = try @import("serve_knobs.zig").pfRouterOwn(&env);
    if (f.opts.pf_router_own and (!f.opts.mhc_pf_split or try @import("sys").environment.read(bool, "TF_DSV41_PF_ROUTER_TC", false))) {
        std.log.scoped(.dsv41).err("TF_DSV41_ROUTER_OWN=1 needs TF_DSV41_MHC_PF_SPLIT=1 (the rows it routes) and TF_DSV41_PF_ROUTER_TC=0 (a library's product, not shown to give a row the same bytes in a smaller launch)", .{});
        return error.BadKnob;
    }
    if (f.opts.pf_router_own and try @import("serve_knobs.zig").pf4k(&env)) {
        std.log.scoped(.dsv41).err("TF_DSV41_ROUTER_OWN=1 does not run with TF_DSV41_PF_4K=1 (its workspace does not hold the routes of a 4,096-row segment)", .{});
        return error.BadKnob;
    }
    if (f.opts.pf_router_own) std.log.scoped(.dsv41).info("router: a split segment routes its own rows, the picks travel with the experts' input (TF_DSV41_ROUTER_OWN)", .{});
    if (f.opts.mhc_site_rows > 0) std.log.scoped(.dsv41).info("mhc: prefill boundary sites in pieces of about {d} rows", .{f.opts.mhc_site_rows});
    if (f.opts.gm_gu2 and f.opts.gm_v2 != .one) {
        std.log.scoped(.dsv41).err("TF_DSV41_GM_GU2=1 needs TF_DSV41_GM_V2=1 (x3gm v2's one plan a block)", .{});
        return error.BadKnob;
    }
    if (f.opts.gm_gu2) std.log.scoped(.dsv41).info("x3gm: gate / up at 128-member passes (GU2) in 4,096-row segments", .{});
    f.opts.gm_fp8_wide = try gmFp8Wide(&env);
    if (f.opts.gm_fp8_wide > 0) {
        if (f.opts.gm_v2 != .one or !f.opts.pf_moe_bf16_y) {
            std.log.scoped(.dsv41).err("TF_DSV41_GM_FP8_WIDE needs TF_DSV41_GM_V2=1, TF_DSV41_PF_MOE_FP8=1 and TF_DSV41_PF_MOE_BF16_Y=1", .{});
            return error.BadKnob;
        }
        std.log.scoped(.dsv41).info("x3gm fp8: gate / up and down at 128 members a pass from {d} rows on, down {d} blocks a processor (TF_DSV41_GM_FP8_WIDE)", .{ f.opts.gm_fp8_wide, f.runner.kernels.exl3.gm_fp8.?.dn128_bf16.per_sm });
    }
    if (f.opts.pf_overlap_site and f.opts.pf_overlap < 2) {
        std.log.scoped(.dsv41).err("TF_DSV41_PF_OVERLAP_SITE=1 needs TF_DSV41_PF_OVERLAP=2..8 (the pieces it overlaps)", .{});
        return error.BadKnob;
    }
    // TF_DSV41_LAYER_TURNS: before the buffer plan, which gives a piece's roles names of their own
    pf.state(f).turns.slice_ns = @as(u64, try layerTurns(&env)) * std.time.ns_per_ms;
    if (pf.state(f).turns.on()) {
        if (pf.state(f).mode != .replay or !try @import("sys").environment.read(bool, "TF_DSV41_PREFILL_PIECES", false) or f.opts.pf_overlap_site or f.opts.pf_tbo or try @import("sys").environment.read(bool, "TF_DSV41_KV_SPLIT", false) or
            // several prompts in one run are not cut; a role shared with the forward has its size checked under the forward's name
            try @import("sys").environment.read(bool, "TF_DSV41_PIECE_RUNS", false) or try pf.keepsShared(f))
        {
            std.log.scoped(.dsv41).err("TF_DSV41_LAYER_TURNS needs TF_DSV41_PREFILL=replay and TF_DSV41_PREFILL_PIECES=1, and none of TF_DSV41_PF_TBO, TF_DSV41_PF_OVERLAP_SITE, TF_DSV41_KV_SPLIT, TF_DSV41_PIECE_RUNS and TF_DSV41_PF_4K with TF_DSV41_PF_WS_SHARE", .{});
            return error.BadKnob;
        }
        if (rank == 0) std.log.scoped(.dsv41).info("layer turns: a prompt piece beside a writing stream is cut between layers every {d} ms", .{pf.state(f).turns.slice_ns / std.time.ns_per_ms});
    }
    // TF_DSV41_SHORT_JOIN: before the buffer plan too, which holds its runs
    if (try pk.shortJoin(&env)) {
        const sys = @import("sys").environment;
        const slots = try sys.read(u32, "TF_DSV41_SLOTS", 1);
        if (pf.state(f).mode != .replay or !try sys.read(bool, "TF_DSV41_PREFILL_PIECES", false) or slots < 2 or f.opts.pf_overlap > 0 or f.opts.pf_tbo or f.opts.format != .exl3 or
            try sys.read(bool, "TF_DSV41_KV_SPLIT", false) or try pf4k(&env) or try sys.read(bool, "TF_DSV41_PIECE_RUNS", false) or try sys.read(bool, "TF_DSV41_REPLAY_RUNS", false) or
            try sys.read(bool, "TF_DSV41_PF_ROUTER_TC", false)) // a library's product: its kernel follows the launch's rows
        {
            std.log.scoped(.dsv41).err("TF_DSV41_SHORT_JOIN=1 needs TF_DSV41_PREFILL=replay, TF_DSV41_PREFILL_PIECES=1, two slots or more and an EXL3 pack, and none of TF_DSV41_PIECE_RUNS, TF_DSV41_REPLAY_RUNS, TF_DSV41_PF_ROUTER_TC, TF_DSV41_PF_4K, TF_DSV41_PF_TBO, TF_DSV41_PF_OVERLAP and TF_DSV41_KV_SPLIT", .{});
            return error.BadKnob;
        }
        f.opts.short_join = @min(slots, @import("short_join.zig").most);
        std.log.scoped(.dsv41).info("short prompts: up to {d} chats' pieces of {d} to {d} rows in one program, each row by the kernels it gets alone (TF_DSV41_SHORT_JOIN)", .{ f.opts.short_join, @import("short_join.zig").min_rows, @import("short_join.zig").max_rows });
    }
    // TF_DSV41_PF_TBO: the second micro-batch on the side stream, CED's encoder segments only; x3gm's grid capped
    if (f.opts.pf_tbo) {
        if (!f.opts.branches or pf.state(f).mode != .replay) {
            std.log.scoped(.dsv41).err("TF_DSV41_PF_TBO=1 needs TF_DSV41_BRANCHES=1 (its side stream) and TF_DSV41_PREFILL=replay", .{});
            return error.BadKnob;
        }
        dk.exl3.gm_sms_cap = try pfTboGmSms(&env);
    }
    if (f.opts.pf_overlap > 0 and (!f.opts.branches or f.opts.world != 2)) {
        std.log.scoped(.dsv41).err("TF_DSV41_PF_OVERLAP={d} needs TF_DSV41_BRANCHES=1 (its side stream) and TP=2 (world {d})", .{ f.opts.pf_overlap, f.opts.world });
        return error.BadKnob;
    }
    if (pf.state(f).mode == .replay) {
        const ced = @import("ced.zig");
        const d = ced.decoderStart(f.cfg) catch |e| {
            std.log.scoped(.dsv41).err("TF_DSV41_PREFILL=replay: no decoder layer in this model ({t}: the first ratio-1 layer must be a kv source and no later layer Engram's)", .{e});
            return e;
        };
        if (std.mem.indexOfScalar(u32, try f.backbone(a), d) == null) {
            std.log.scoped(.dsv41).err("TF_DSV41_PREFILL=replay: the forward's layers do not reach the decoder's first ({d})", .{d});
            return error.BadKnob;
        }
    }
    if (rank != 0) return;
    const log = std.log.scoped(.dsv41);
    log.info("KV norm/store fusion: {s}", .{if (f.opts.kv_norm_store) "on" else "off"});
    log.info("router grouping/rotation fusion: {s}", .{if (f.opts.router_group_rot) "on" else "off"});
    log.info("Engram CUDA fuse_dec: {s}", .{if (f.opts.cuda_fuse_dec) "on" else "off"});
    if (f.opts.index_tp_shard) log.info("index TP shard: a long prompt's streamed top-k over {d} ranks (TF_DSV41_INDEX_TP_SHARD)", .{f.opts.world});
    if (f.opts.index_bound) log.info("index bound: decode index scores stop at each row's own keys (_scores_b)", .{});
    if (f.opts.short_idx_skip) log.info("short-context indexer skip: visible-prefix iota_vis when end <= ratio * index_topk (TF_DSV41_SHORT_IDX_SKIP)", .{});
    if (f.opts.x3ld_epi) log.info("x3ld epilogues: gateup_epilogue / down_combine fused into the decode expert streamer (TF_DSV41_X3LD_EPI)", .{});
    if (f.opts.stream_rb == 1) log.info("stream top-k: _stream_pf (the next tile's key loads issued ahead)", .{});
    if (f.opts.stream_rb > 1) log.info("stream top-k: {d} rows a program (_stream_rb{d})", .{ f.opts.stream_rb, f.opts.stream_rb });
    if (f.opts.pf_tbo) log.info("prefill tbo: encoder segments two at a time on two streams, x3gm on at most {d} SMs (0: all){s}", .{ dk.exl3.gm_sms_cap, if (f.opts.pf_overlap > 0) "; TF_DSV41_PF_OVERLAP is off under it" else "" });
    if (pf.state(f).group > 0) log.info("prefill groups: a prompt read alone runs up to {d} segments of {d} rows together, the routed experts once a layer for all ({s} inputs)", .{ pf.state(f).group, f.opts.prefill_rows, if (pf.state(f).group_fp8) "8-bit" else "16-bit" });
    if (f.opts.pf_group_side) log.info("prefill groups: the exchanges on the side stream, each behind another segment's work", .{});
    if (f.opts.pf_group_side_engram) log.info("prefill groups: Engram's exchanges on the side stream too, each segment's table rows staged apart", .{});
    if (f.opts.pf_overlap > 0) log.info("prefill overlap: a segment's exchanges in {d} row pieces on the side stream{s}", .{ f.opts.pf_overlap, if (f.opts.pf_overlap_site) ", every piece; the next mixing site in the same pieces, each after its own" else "" });
    log.info("serve knobs: pf_dense {s}, prefill rows {d}{s}, index budget {d} MiB, R1 {s}, prefetch ahead {s}, x3gm v2 {t}, prefill {t}, mhc pfdec {d}", .{ if (f.opts.pfd != null) "fused" else "off", if (big) pf4k_rows else @as(u32, @intCast(f.opts.prefill_rows)), if (big) " (4K: one x3gm block a segment, in the prefill's own workspace)" else "", f.opts.index_budget >> 20, if (f.opts.r1) "on" else "off", if (pf.state(f).late) "on, behind the launches" else if (pf.state(f).ahead) "on" else "off", f.opts.gm_v2, pf.state(f).mode, f.opts.mhc_pf_rows });
}
