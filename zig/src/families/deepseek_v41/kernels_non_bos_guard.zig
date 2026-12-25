//! TF_DSV41_NON_BOS_GUARD's router image (router_guard.cu) and its launch: Ops.route's choice of kernel, a position a row.
//! Ported from ashhart/TensorFold bff83f21cb (Apache-2.0); ours: narrow_extra's row tiles and 0221's wide kernel.
const std = @import("std");
const cuda = @import("cuda");
const rg = @import("kernels_shapes.zig").rg;

pub const Args = extern struct { base: rg.Args, positions: u64 };
comptime {
    std.debug.assert(@offsetOf(Args, "positions") == 168 and @sizeOf(Args) == 176);
}

pub const Set = struct {
    mod: cuda.Module,
    gemv: [rg.rts.len][rg.wide.len]cuda.Function,
    narrow: [rg.rts.len][rg.narrow.len]cuda.Function,
    narrow_extra: [rg.narrow_extra.len]cuda.Function,
    wide: cuda.Function,
    round: cuda.Function,

    pub fn load(d: *const cuda.Driver, image: []const u8) !Set {
        if (image.len == 0) return error.DsNonBosGuardKernelNotBuilt;
        var m = try cuda.Module.load(d, image);
        errdefer m.unload();
        var result: Set = .{ .mod = m, .gemv = undefined, .narrow = undefined, .narrow_extra = undefined, .wide = try m.function(rg.wide_symbol), .round = try m.function(rg.round_symbol) };
        inline for (rg.rts, 0..) |rt, i| {
            inline for (rg.wide, 0..) |c, j| result.gemv[i][j] = try m.function(rg.gemvSymbol(rt, c[0], c[1]));
            inline for (rg.narrow, 0..) |nw, j| result.narrow[i][j] = try m.function(rg.narrowSymbol(rt, nw));
        }
        inline for (rg.narrow_extra, 0..) |c, i| result.narrow_extra[i] = try m.function(rg.narrowSymbol(c[0], c[1]));
        return result;
    }
};

pub fn launch(o: anytype, base: rg.Args, positions: u64, rt: u32, nw: u32, ew: u32, lg_len: usize, cnt_len: usize) !void {
    try rg.check(base, rt, nw, ew, lg_len, cnt_len);
    if (positions == 0 or base.E != 384) return error.InvalidDsNonBosRoute;
    if (base.R == 0) return;
    const set = o.f.non_bos_guard orelse return error.DsNonBosGuardKernelNotBuilt;
    var args: cuda.Args = .{};
    args.add(Args{ .base = base, .positions = positions });
    const E: usize = @intCast(base.E);
    const R: usize = @intCast(base.R);
    if (o.f.router_round != null and rg.roundTakes(base, ew))
        return o.go(set.round, .{ (E + rg.round_experts - 1) / rg.round_experts, 1, 1 }, rg.round_threads, 0, null, &args);
    if (ew == 0) {
        const grid = .{ (E + nw - 1) / nw, (R + rt - 1) / rt, 1 };
        for (rg.narrow_extra, set.narrow_extra) |c, f| if (c[0] == rt and c[1] == nw) return o.go(f, grid, nw * 32, 0, null, &args);
        const ri = std.mem.indexOfScalar(u32, &rg.rts, rt) orelse return error.InvalidDsNonBosRoute;
        const ni = std.mem.indexOfScalar(u32, &rg.narrow, nw) orelse return error.InvalidDsNonBosRoute;
        return o.go(set.narrow[ri][ni], grid, nw * 32, 0, null, &args);
    }
    if (o.f.router_wide != null and rt == rg.wide_rows and nw == 8 and ew == 2)
        return o.go(set.wide, .{ (E + rg.wide_experts - 1) / rg.wide_experts, (R + rt - 1) / rt, 1 }, rg.wide_threads, 0, null, &args);
    const ri = std.mem.indexOfScalar(u32, &rg.rts, rt) orelse return error.InvalidDsNonBosRoute;
    for (rg.wide, 0..) |c, j| if (c[0] == nw and c[1] == ew) {
        return o.go(set.gemv[ri][j], .{ (E + nw * ew - 1) / (nw * ew), (R + rt - 1) / rt, 1 }, nw * 32, 0, null, &args);
    };
    return error.InvalidDsNonBosRoute;
}
