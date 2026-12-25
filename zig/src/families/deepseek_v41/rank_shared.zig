//! The switches of round two that change what a rank exchanges or which launches it runs. Set on one rank alone, the pair would
//! exchange the wrong things or wait for ever, so every rank's are compared at the bootstrap (fabric/tp/config.zig, `family_settings`)
//! and both refuse to start when they differ. A new switch of that kind belongs in `names`.
const std = @import("std");

pub const Get = *const fn ([]const u8) ?[]const u8;

/// `on`: whether it is set at all must be alike, its value is rank 0's own business.
const Name = struct { name: [:0]const u8, compare: enum { value, on } = .value };

pub const names = [_]Name{
    .{ .name = "TF_DSV41_INDEX_TP_SHARD" },
    .{ .name = "TF_DSV41_SESSION_DISK_THREAD" },
    .{ .name = "TF_DSV41_PF_GROUP" },
    .{ .name = "TF_DSV41_PF_GROUP_SIDE" },
    .{ .name = "TF_DSV41_PF_GROUP_SIDE_ENGRAM" },
    // a prompt's end asks the other rank whether both keep the workspace: with it on one rank alone that one waits for ever
    .{ .name = "TF_DSV41_PF_WS_KEEP" },
    .{ .name = "TF_DSV41_MHC_PF_SPLIT" },
    .{ .name = "TF_DSV41_MHC_PF_FUSED" },
    .{ .name = "TF_DSV41_PF_ATTN_OWN" },
    .{ .name = "TF_DSV41_ROUTER_OWN" },
    .{ .name = "TF_DSV41_SHORT_JOIN" },
    // the length of a slice is read on rank 0 alone (turns.zig)
    .{ .name = "TF_DSV41_LAYER_TURNS", .compare = .on },
    .{ .name = "TF_DSV41_ROUTER_WIDE" },
    .{ .name = "TF_DSV41_LAYER_HASH_UPPER" },
    .{ .name = "TF_DSV41_ROUTER_ROUND" },
    // the ranks' guesses are merged word by word: both halves of the head read alike
    .{ .name = "TF_DSV41_DS_HEAD2" },
    // the ranks pick the experts each by itself: one guarded alone would send its halves of other experts
    .{ .name = "TF_DSV41_NON_BOS_GUARD" },
    .{ .name = "TF_DSV41_BIAS32" },
    .{ .name = "TF_DSV41_ATTN_PF_CUDA" },
    .{ .name = "TF_DSV41_ATTN_PF_X8" },
    .{ .name = "TF_DSV41_IX_WP_KERNEL" },
    .{ .name = "TF_DSV41_SEARCH_FIRST" },
    .{ .name = "TF_DSV41_ATTN_RMS2_CUDA" },
    .{ .name = "TF_DSV41_ATTN_WRITE" },
    .{ .name = "TF_DSV41_ATTN_WRITE_FEW" },
    .{ .name = "TF_DSV41_GM_FP8_AHEAD" },
    .{ .name = "TF_DSV41_GM_FP8_WIDE" },
    // the recipe's 8-bit reading: one rank with it would hand the other sums of another rounding
    .{ .name = "TF_DSV41_PF_MOE_FP8" },
    .{ .name = "TF_DSV41_PF_MOE_BF16_Y" },
    .{ .name = "TF_DSV41_PF_ROUTER_TC" },
    .{ .name = "TF_DSV41_PF_DENSE_FP8" },
    .{ .name = "TF_DSV41_PF_DENSE_PLAIN" },
    .{ .name = "TF_DSV41_PF_DENSE_JOIN" },
};

/// The set ones as "NAME=value ", in this file's order; empty when all are unset or 0 (the digest as without them).
pub fn settings(a: std.mem.Allocator, get: Get) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    for (names) |n| {
        const v = std.mem.trim(u8, get(n.name) orelse continue, " \t\r\n");
        if (v.len == 0 or std.mem.eql(u8, v, "0")) continue;
        try out.print(a, "{s}={s} ", .{ n.name, if (n.compare == .on) "on" else v });
    }
    return out.items;
}

const Fake = struct {
    var pairs: []const [2][]const u8 = &.{};
    fn get(name: []const u8) ?[]const u8 {
        for (pairs) |p| if (std.mem.eql(u8, p[0], name)) return p[1];
        return null;
    }
};

/// The switches of round two that change what a rank exchanges or launches, written out apart from `names`: a name missing there fails here.
const wanted = [_]struct { [:0]const u8, []const u8 }{
    .{ "TF_DSV41_INDEX_TP_SHARD", "1" },
    .{ "TF_DSV41_SESSION_DISK_THREAD", "1" },
    .{ "TF_DSV41_PF_GROUP", "4" },
    .{ "TF_DSV41_PF_GROUP_SIDE", "1" },
    .{ "TF_DSV41_PF_GROUP_SIDE_ENGRAM", "1" },
    .{ "TF_DSV41_PF_WS_KEEP", "1" },
    .{ "TF_DSV41_SHORT_JOIN", "1" },
    .{ "TF_DSV41_MHC_PF_SPLIT", "1" },
    .{ "TF_DSV41_MHC_PF_FUSED", "1" },
    .{ "TF_DSV41_PF_ATTN_OWN", "1" },
    .{ "TF_DSV41_ROUTER_OWN", "1" },
    .{ "TF_DSV41_LAYER_TURNS", "250" },
    .{ "TF_DSV41_ROUTER_WIDE", "1" },
    .{ "TF_DSV41_LAYER_HASH_UPPER", "1" },
    .{ "TF_DSV41_ROUTER_ROUND", "1" },
    .{ "TF_DSV41_DS_HEAD2", "1" },
    .{ "TF_DSV41_NON_BOS_GUARD", "1" },
    .{ "TF_DSV41_BIAS32", "/cache/bias32-1214.f32" },
    .{ "TF_DSV41_ATTN_PF_CUDA", "1" },
    .{ "TF_DSV41_ATTN_PF_X8", "1" },
    .{ "TF_DSV41_IX_WP_KERNEL", "1" },
    .{ "TF_DSV41_SEARCH_FIRST", "1" },
    .{ "TF_DSV41_ATTN_RMS2_CUDA", "1" },
    .{ "TF_DSV41_ATTN_WRITE", "1" },
    .{ "TF_DSV41_ATTN_WRITE_FEW", "1" },
    .{ "TF_DSV41_PF_MOE_FP8", "1" },
    .{ "TF_DSV41_PF_MOE_BF16_Y", "1" },
    .{ "TF_DSV41_PF_ROUTER_TC", "1" },
    .{ "TF_DSV41_PF_DENSE_FP8", "1" },
    .{ "TF_DSV41_PF_DENSE_PLAIN", "2" },
    .{ "TF_DSV41_PF_DENSE_JOIN", "1" },
    .{ "TF_DSV41_GM_FP8_AHEAD", "1" },
    .{ "TF_DSV41_GM_FP8_WIDE", "4096" },
};

fn started(a: std.mem.Allocator, ours: []const [2][]const u8, theirs: []const [2][]const u8) !bool {
    const tp = @import("tp");
    defer Fake.pairs = &.{};
    Fake.pairs = ours;
    const zero: tp.Config = .{ .family_settings = try settings(a, &Fake.get) };
    Fake.pairs = theirs;
    const one: tp.Config = .{ .family_settings = try settings(a, &Fake.get) };
    const r = try tp.bootstrap.agreeDigests(zero, one);
    if (r[0] == null and r[1] == null) return true;
    // both refuse, neither waits for the other
    try std.testing.expectEqual(@as(?anyerror, error.Mismatch), r[0]);
    try std.testing.expectEqual(@as(?anyerror, error.Mismatch), r[1]);
    return false;
}

test "rank-shared switches: set on one rank alone, either one, both refuse to start; alike or off they start" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var missed: usize = 0;
    for (wanted) |w| {
        const on = [2][]const u8{ w[0], w[1] };
        for ([_]bool{ try started(a, &.{on}, &.{}), try started(a, &.{}, &.{on}) }) |ran| if (ran) {
            std.debug.print("{s}={s} on one rank alone was not refused\n", .{ w[0], w[1] });
            missed += 1;
        };
        try t.expect(try started(a, &.{on}, &.{on}));
        for ([_][]const u8{ "", " ", "0" }) |off| try t.expect(try started(a, &.{.{ w[0], off }}, &.{}));
    }
    try t.expectEqual(@as(usize, 0), missed);
    // another value is another program, but for the slices rank 0 alone cuts
    try t.expect(!try started(a, &.{.{ "TF_DSV41_PF_GROUP", "4" }}, &.{.{ "TF_DSV41_PF_GROUP", "2" }}));
    try t.expect(try started(a, &.{.{ "TF_DSV41_LAYER_TURNS", "250" }}, &.{.{ "TF_DSV41_LAYER_TURNS", "400" }}));
}

test "rank-shared switches: none set leaves the bootstrap digest as it was" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const Config = @import("tp").Config;
    const text = try settings(arena.allocator(), &Fake.get);
    try t.expectEqualStrings("", text);
    try t.expectEqualSlices(u8, &(Config{}).digest(), &(Config{ .family_settings = text }).digest());
}
