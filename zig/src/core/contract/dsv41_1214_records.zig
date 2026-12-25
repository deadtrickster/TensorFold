//! Additional 1214 launches in the Spark recipe. The SM 121 measurements
//! apply only to CUDA 13.3 (V13.3.73). Keep other compilers pending.
//! Reproduce from the five recipe fatbins with cubin.images, release and
//! kernels. On SM 121 that reader removes the 1 KiB driver reservation.
//! dsv41_attn.fatbin  0d7220ef77df88cb740912a8fbe9f148af81e9f9a1479e92080c4e8e5691948d
//! dsv41_glue.fatbin  c8f6ae2240f9cb43c798158986fb48d330c31e6ab37b7edd72c285b9ae352a07
//! dsv41_pfdense_k10.fatbin  d872e2d65710368bef5f6cfbd60c6de205cb0c0a45939fc1faa2edc14c7810f6
//! dsv41_pfdense_k12.fatbin  a6194e2ebeeec8477fd9696feb7102582dfb680365ab26a6e3a64dedcb844a55
//! dsv41_sampling.fatbin  339beceeeef4b73d0a6f3ec89fc58ee2024fa5d1ca55e0c350307a1f22de1789
const registry = @import("registry.zig");
const limits = @import("limits.zig");

const Entry = struct { launch: limits.CudaLaunch, measured: limits.Usage };

fn entry(comptime image: []const u8, comptime symbol: []const u8, threads: u32, dynamic: u32, cluster: u32, opt_in: bool, regs: u32, static: u32, bound: u32) Entry {
    return .{
        .launch = .{ .name = image ++ " " ++ symbol, .image = image, .symbol = symbol, .threads = threads, .dynamic = dynamic, .cluster = cluster, .opt_in = opt_in, .min_sm = 121 },
        .measured = .{ .regs = regs, .static = static, .bound = bound },
    };
}

// Launch geometry from the wrappers, then registers, static bytes and the compiled thread bound.
const entries = [_]Entry{
    entry("dsv41_attn", "_ZN10dsv41_attn12split_kernelILi2ELb0ELb0ELi2EEEvNS_4ArgsE", 256, 82432, 2, true, 126, 0, 256),
    entry("dsv41_attn", "_ZN10dsv41_attn12split_kernelILi2ELb0ELb1ELi2EEEvNS_4ArgsE", 256, 82432, 2, true, 126, 0, 256),
    entry("dsv41_attn", "_ZN10dsv41_attn12split_kernelILi2ELb1ELb0ELi2EEEvNS_4ArgsE", 256, 82432, 2, true, 126, 0, 256),
    entry("dsv41_attn", "_ZN10dsv41_attn12split_kernelILi2ELb1ELb1ELi2EEEvNS_4ArgsE", 256, 82432, 2, true, 126, 0, 256),
    entry("dsv41_attn", "_ZN10dsv41_attn12split_kernelILi4ELb0ELb0ELi2EEEvNS_4ArgsE", 256, 82432, 2, true, 126, 0, 256),
    entry("dsv41_attn", "_ZN10dsv41_attn12split_kernelILi4ELb0ELb1ELi2EEEvNS_4ArgsE", 256, 82432, 2, true, 126, 0, 256),
    entry("dsv41_attn", "_ZN10dsv41_attn12split_kernelILi4ELb1ELb0ELi2EEEvNS_4ArgsE", 256, 82432, 2, true, 126, 0, 256),
    entry("dsv41_attn", "_ZN10dsv41_attn12split_kernelILi4ELb1ELb1ELi2EEEvNS_4ArgsE", 256, 82432, 2, true, 126, 0, 256),
    entry("dsv41_attn", "_ZN10dsv41_attn12split_kernelILi2ELb0ELb0ELi18EEEvNS_4ArgsE", 256, 82432, 2, true, 144, 0, 256),
    entry("dsv41_attn", "_ZN10dsv41_attn12split_kernelILi2ELb0ELb1ELi18EEEvNS_4ArgsE", 256, 82432, 2, true, 144, 0, 256),
    entry("dsv41_attn", "_ZN10dsv41_attn12split_kernelILi2ELb1ELb0ELi18EEEvNS_4ArgsE", 256, 82432, 2, true, 144, 0, 256),
    entry("dsv41_attn", "_ZN10dsv41_attn12split_kernelILi2ELb1ELb1ELi18EEEvNS_4ArgsE", 256, 82432, 2, true, 144, 0, 256),
    entry("dsv41_attn", "_ZN10dsv41_attn12split_kernelILi4ELb0ELb0ELi18EEEvNS_4ArgsE", 256, 82432, 2, true, 144, 0, 256),
    entry("dsv41_attn", "_ZN10dsv41_attn12split_kernelILi4ELb0ELb1ELi18EEEvNS_4ArgsE", 256, 82432, 2, true, 144, 0, 256),
    entry("dsv41_attn", "_ZN10dsv41_attn12split_kernelILi4ELb1ELb0ELi18EEEvNS_4ArgsE", 256, 82432, 2, true, 148, 0, 256),
    entry("dsv41_attn", "_ZN10dsv41_attn12split_kernelILi4ELb1ELb1ELi18EEEvNS_4ArgsE", 256, 82432, 2, true, 148, 0, 256),
    entry("dsv41_glue", "dsv41_ds_cands_part", 256, 0, 1, false, 36, 1052, 256),
    entry("dsv41_glue", "dsv41_ds_cands_part_anchor", 256, 0, 1, false, 38, 1052, 256),
    entry("dsv41_glue", "dsv41_ds_markov_anchor_scores", 256, 0, 1, false, 42, 16448, 256),
    entry("dsv41_glue", "dsv41_ds_markov_scores_full", 256, 0, 1, false, 35, 4112, 256),
    entry("dsv41_glue", "dsv41_ds_markov_pack_fp8", 256, 0, 1, false, 23, 0, 256),
    entry("dsv41_glue", "dsv41_ds_markov_scores_full_fp8", 256, 0, 1, false, 33, 4112, 256),
    entry("dsv41_glue", "dsv41_vision_fill", 256, 0, 1, false, 40, 0, 256),
    entry("dsv41_glue", "dsv41_image_keep", 256, 0, 1, false, 12, 0, 256),
    entry("dsv41_glue", "dsv41_image_split", 256, 0, 1, false, 40, 0, 256),
    entry("dsv41_glue", "dsv41_image_merge", 256, 0, 1, false, 40, 0, 256),
    entry("dsv41_glue", "dsv41_ds_compact_final", 256, 0, 1, false, 40, 0, 256),
    entry("dsv41_glue", "dsv41_ds_head2_scan8", 256, 46080, 1, false, 64, 0, 256),
    entry("dsv41_glue", "dsv41_ds_head2_scan16", 256, 92160, 1, true, 80, 0, 256),
    entry("dsv41_glue", "dsv41_ds_head2_again", 256, 0, 1, false, 37, 64, 256),
    entry("dsv41_glue", "dsv41_ds_head2_turn", 128, 0, 1, false, 25, 0, 128),
    entry("dsv41_glue", "dsv41_ds_head2_pack", 256, 0, 1, false, 40, 0, 256),
    entry("dsv41_glue", "dsv41_ds_cands_merge", 512, 0, 1, false, 20, 16384, 512),
    entry("dsv41_glue", "dsv41_ds_cands_merge_markov", 512, 0, 1, false, 40, 18432, 512),
    entry("dsv41_glue", "dsv41_iota_vis", 256, 0, 1, false, 20, 0, 256),
    entry("dsv41_glue", "dsv41_engram_fuse_dec", 128, 0, 1, false, 65, 22544, 128),
    entry("dsv41_pfdense_k10", "tf_exl3_pfd_quant_e4m3", 256, 0, 1, false, 32, 128, 256),
    entry("dsv41_pfdense_k10", "tf_exl3_pfd_rot_quant_e4m3", 256, 32768, 1, false, 32, 128, 256),
    entry("dsv41_pfdense_k10", "tf_exl3_pfd_fp8_k10", 256, 43008, 1, true, 126, 0, 256),
    entry("dsv41_pfdense_k10", "tf_exl3_pfd_fp8_lanes_k10", 256, 43008, 1, true, 126, 0, 256),
    // TF_DSV41_PF_DENSE_JOIN: read from this tree's image, whose four kernels above read as they stand here
    entry("dsv41_pfdense_k10", "tf_dsv41_pfd_rot_quant2_e4m3", 256, 0, 1, false, 42, 128, 256),
    entry("dsv41_pfdense_k10", "tf_dsv41_pfd_swiglu_rot_quant_e4m3", 256, 10240, 1, false, 34, 128, 256),
    entry("dsv41_pfdense_k10", "tf_dsv41_pfd_fp8_128_lanes_k10", 256, 43008, 1, true, 125, 0, 256),
    entry("dsv41_pfdense_k10", "tf_dsv41_pfd_fp8_256_lanes_k10", 512, 80896, 1, true, 126, 0, 512),
    // the same at 4 bits: read from this tree's image
    entry("dsv41_pfdense_k8", "tf_exl3_pfd_fp8_k8", 256, 40960, 1, true, 124, 0, 256),
    entry("dsv41_pfdense_k8", "tf_exl3_pfd_fp8_lanes_k8", 256, 40960, 1, true, 128, 0, 256),
    entry("dsv41_pfdense_k8", "tf_dsv41_pfd_fp8_128_lanes_k8", 256, 40960, 1, true, 124, 0, 256),
    entry("dsv41_pfdense_k8", "tf_dsv41_pfd_fp8_256_lanes_k8", 512, 77824, 1, true, 122, 0, 512),
    entry("dsv41_pfdense_k12", "tf_exl3_pfd_fp8_k12", 256, 45056, 1, true, 128, 0, 256),
    entry("dsv41_pfdense_k12", "tf_exl3_pfd_fp8_lanes_k12", 256, 45056, 1, true, 126, 0, 256),
    // the router's kernels between the first widths, and the cut behind TF_DSV41_PF_ROUTER_TC's own multiply: read from this tree's image
    entry("dsv41_router_gemv", "_ZN8dsv41_rg13narrow_kernelILi3ELi4EEEvNS_4ArgsE", 128, 0, 1, false, 80, 5376, 128),
    entry("dsv41_router_gemv", "_ZN8dsv41_rg13narrow_kernelILi5ELi8EEEvNS_4ArgsE", 256, 0, 1, false, 80, 10368, 256),
    entry("dsv41_router_gemv", "_ZN8dsv41_rg13narrow_kernelILi6ELi8EEEvNS_4ArgsE", 256, 0, 1, false, 80, 12416, 256),
    entry("dsv41_router_gemv", "tf_dsv41_router_select_logits", 256, 0, 1, false, 76, 0, 256),
    entry("dsv41_router_gemv", "tf_dsv41_router_wnorm", 256, 0, 1, false, 15, 0, 256),
    entry("dsv41_router_gemv", "tf_dsv41_router_exact_select", 256, 0, 1, false, 80, 0, 256),
    entry("dsv41_topk_b", "_ZN10dsv41_topk16topk_wide_kernelENS_4ArgsE", 512, 0, 8, false, 64, 3232, 512),
    entry("dsv41_sampling", "dsv41_sampling_max_fin", 32, 0, 1, false, 40, 0, 32),
    entry("dsv41_sampling", "dsv41_sampling_max_merge", 32, 0, 1, false, 48, 0, 32),
    entry("dsv41_sampling", "dsv41_sampling_gumbel_chunk", 256, 0, 1, false, 52, 160, 256),
    entry("dsv41_sampling", "dsv41_sampling_gumbel_fin", 32, 0, 1, false, 26, 0, 32),
    entry("dsv41_sampling", "dsv41_sampling_gumbel_merge", 32, 0, 1, false, 39, 0, 32),
    entry("dsv41_sampling", "dsv41_sampling_nucleus_choose", 256, 0, 1, false, 62, 32888, 256),
    entry("dsv41_sampling", "dsv41_draft_chain", 128, 0, 1, false, 56, 5296, 128),
    entry("dsv41_sampling", "dsv41_draft_chain_search", 256, 0, 1, false, 64, 12440, 256),
    entry("dsv41_sampling", "dsv41_ds_gumbel_top2_chunk", 256, 0, 1, false, 60, 320, 256),
    entry("dsv41_sampling", "dsv41_ds_gumbel_top2_fin", 32, 0, 1, false, 41, 0, 32),
    entry("dsv41_sampling", "dsv41_ds_gumbel_top2_merge", 32, 0, 1, false, 38, 0, 32),
    entry("dsv41_sampling", "dsv41_ds_conf_finalize", 256, 0, 1, false, 35, 32, 256),
    entry("dsv41_sampling", "dsv41_ds_nuc64_chunk", 256, 0, 1, false, 74, 1516, 256),
    entry("dsv41_sampling", "dsv41_ds_nuc64_fin", 512, 0, 1, false, 40, 16384, 512),
    entry("dsv41_sampling", "dsv41_ds_nuc64_merge_v2", 128, 0, 1, false, 51, 2296, 128),
    entry("dsv41_sampling", "dsv41_sampling_nuc_top_part", 256, 0, 1, false, 36, 1052, 256),
    entry("dsv41_sampling", "dsv41_sampling_nuc_top_merge", 512, 0, 1, false, 22, 8192, 512),
    entry("dsv41_sampling", "dsv41_sampling_stats_sum_fast", 256, 0, 1, false, 31, 64, 256),
    entry("dsv41_sampling", "dsv41_sampling_stats_fin_pack", 32, 0, 1, false, 40, 0, 32),
    entry("dsv41_sampling", "dsv41_sampling_nucleus_choose_packed", 256, 0, 1, false, 76, 32904, 256),
    entry("dsv41_sampling", "dsv41_sampling_nuc_top_part_bf16", 256, 0, 1, false, 37, 1044, 256),
    entry("dsv41_sampling", "dsv41_sampling_nuc_top_merge_bf16", 512, 0, 1, false, 18, 4096, 512),
    entry("dsv41_sampling", "dsv41_sampling_top3_chunk", 256, 0, 1, false, 94, 480, 256),
    entry("dsv41_sampling", "dsv41_sampling_top3_fin", 32, 0, 1, false, 57, 0, 32),
    entry("dsv41_sampling", "dsv41_sampling_top3_merge", 32, 0, 1, false, 58, 0, 32),
    entry("dsv41_sampling", "dsv41_sampling_top3_mass_chunk", 256, 0, 1, false, 58, 256, 256),
    entry("dsv41_sampling", "dsv41_sampling_top3_mass_fin", 32, 0, 1, false, 46, 0, 32),
    entry("dsv41_sampling", "dsv41_sampling_top3_certify", 32, 0, 1, false, 80, 0, 32),
    entry("dsv41_sampling", "dsv41_sampling_emc_stats_max", 256, 0, 1, false, 39, 32, 256),
    entry("dsv41_sampling", "dsv41_sampling_emc_stats_sum", 256, 0, 1, false, 38, 64, 256),
    entry("dsv41_sampling", "dsv41_sampling_emc_stats_fin", 32, 0, 1, false, 42, 0, 32),
    entry("dsv41_sampling", "dsv41_sampling_emc_gumbel_chunk", 256, 0, 1, false, 48, 1696, 256),
    entry("dsv41_sampling", "dsv41_sampling_emc_nucleus_choose_packed", 256, 0, 1, false, 76, 34456, 256),
    entry("dsv41_x3ld_epi", "dsv41_x3ld_epi_guf_2_2_10", 128, 0, 1, false, 168, 32848, 128),
    entry("dsv41_x3ld_epi", "dsv41_x3ld_epi_guf_2_2_12", 128, 0, 1, false, 168, 32848, 128),
    entry("dsv41_x3ld_epi", "dsv41_x3ld_epi_guf_2_8_8", 128, 0, 1, false, 150, 32848, 128),
    entry("dsv41_x3ld_epi", "dsv41_x3ld_epi_guw_1_2_10", 128, 0, 1, false, 168, 32848, 128),
    entry("dsv41_x3ld_epi", "dsv41_x3ld_epi_guw_1_2_12", 128, 0, 1, false, 168, 32848, 128),
    entry("dsv41_x3ld_epi", "dsv41_x3ld_epi_guw_1_8_8", 128, 0, 1, false, 136, 32848, 128),
    entry("dsv41_x3ld_epi", "dsv41_x3ld_epi_guw_2_2_10", 128, 0, 1, false, 166, 32848, 128),
    entry("dsv41_x3ld_epi", "dsv41_x3ld_epi_guw_2_2_12", 128, 0, 1, false, 167, 32848, 128),
    entry("dsv41_x3ld_epi", "dsv41_x3ld_epi_guw_2_8_8", 128, 0, 1, false, 150, 32848, 128),
};

pub const records = blk: {
    var out: [entries.len]registry.CudaRecord = undefined;
    for (entries, &out) |e, *r| r.* = .{ .launch = e.launch, .usage = registry.none };
    break :blk out;
};

pub const cuda_133 = blk: {
    var out: [entries.len]registry.Override = undefined;
    for (entries, &out) |e, *o| {
        o.* = .{ .name = e.launch.name, .usage = registry.none };
        for (limits.sms, &o.usage) |target, *u| {
            if (target.sm == 121) u.* = e.measured;
        }
    }
    break :blk out;
};
