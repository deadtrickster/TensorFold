//! TF_DSV41_PF_DENSE_PLAIN: which weights have a plain 8-bit copy. The loader (pfplain_load.zig) and the emitter (block_prefill.zig) both
//! ask here, so a prompt never names a copy that was not made.

const std = @import("std");
const dk = @import("dsv41_kernels");
const Config = @import("config.zig").Config;

pub const Setting = dk.pfplain.Setting;

/// One product of a layer.
pub const Product = struct { name: []const u8, large: bool };

/// Without the index's own query (6 bits, two layers) and the projections the pack keeps as floats.
pub const products = [_]Product{
    .{ .name = "attn.wq_b", .large = true },
    .{ .name = "attn.wo_a", .large = true }, // a matrix a group: ".0" and on
    .{ .name = "attn.wo_b", .large = true },
    .{ .name = "attn.wq_a", .large = false },
    .{ .name = "attn.wkv", .large = false },
    .{ .name = "moe.shared.0.w1", .large = false },
    .{ .name = "moe.shared.0.w2", .large = false },
    .{ .name = "moe.shared.0.w3", .large = false },
};

/// Whether weight `w` ("L<layer>.<product>") at `k2` half bits has a copy: a prompt's lower layers, whose rows are all read; the upper
/// ones read the last rows alone.
pub fn held(setting: Setting, cfg: *const Config, w: []const u8, k2: u32) bool {
    if (setting == .off or (k2 != 10 and k2 != 12) or w.len < 2 or w[0] != 'L') return false;
    const dot = std.mem.indexOfScalar(u8, w, '.') orelse return false;
    const layer = std.fmt.parseInt(u32, w[1..dot], 10) catch return false;
    if (layer >= (@import("ced.zig").decoderStart(cfg) catch return false)) return false;
    var rest = w[dot + 1 ..];
    if (std.mem.startsWith(u8, rest, "attn.wo_a.")) rest = "attn.wo_a";
    for (products) |p| if (std.mem.eql(u8, rest, p.name)) return p.large or setting == .all;
    return false;
}

test "pfplain.held: the lower layers' products by setting, widths of 5 and 6 bits" {
    const t = std.testing;
    const cfg: Config = .{};
    const d = try @import("ced.zig").decoderStart(&cfg);
    try t.expectEqual(@as(u32, 20), d);
    for ([_][]const u8{ "L0.attn.wq_b", "L19.attn.wo_a.0", "L7.attn.wo_a.3", "L3.attn.wo_b" }) |w| {
        try t.expect(!held(.off, &cfg, w, 10));
        try t.expect(held(.large, &cfg, w, 10) and held(.all, &cfg, w, 10) and held(.all, &cfg, w, 12));
        try t.expect(!held(.all, &cfg, w, 8) and !held(.all, &cfg, w, 16) and !held(.all, &cfg, w, 0));
    }
    for ([_][]const u8{ "L0.attn.wq_a", "L19.attn.wkv", "L4.moe.shared.0.w1", "L4.moe.shared.0.w2", "L4.moe.shared.0.w3" }) |w|
        try t.expect(!held(.large, &cfg, w, 10) and held(.all, &cfg, w, 10));
    for ([_][]const u8{ "L20.attn.wq_b", "L39.attn.wo_b", "L2.attn.ix_wq_b", "L2.attn.comp_wkv", "L1.engram.wkv", "dspark.0.attn.wq_b", "Lx.attn.wq_b", "L3" }) |w|
        try t.expect(!held(.all, &cfg, w, 10));
}
