//! TF_DSV41_MHC_PF_SPLIT: row-sharded TP=2 prefill mHC state (h0 = n / 2, monotonic big = (n + 1) / 2).

const std = @import("std");
const ced = @import("ced.zig");

pub const name: [:0]const u8 = "TF_DSV41_MHC_PF_SPLIT";
pub const attn_own_name: [:0]const u8 = "TF_DSV41_PF_ATTN_OWN";

/// Minimum segment rows to engage: both halves are at least 256 (>= pf_rows and >= ced.ring).
pub const min_rows: i64 = 512;

comptime {
    std.debug.assert(@divFloor(min_rows, 2) >= 256 and @divFloor(min_rows, 2) >= ced.ring);
}

pub const Get = *const fn ([]const u8) ?[]const u8;

pub fn enabled(get: Get) !bool {
    return @import("sys").environment.value(bool, "TF_DSV41_MHC_PF_SPLIT", get("TF_DSV41_MHC_PF_SPLIT"), false);
}

pub fn attnOwn(get: Get) !bool {
    return @import("sys").environment.value(bool, "TF_DSV41_PF_ATTN_OWN", get("TF_DSV41_PF_ATTN_OWN"), false);
}

pub fn routerOwn(get: Get) !bool {
    return @import("sys").environment.value(bool, "TF_DSV41_ROUTER_OWN", get("TF_DSV41_ROUTER_OWN"), false);
}

/// Folds the two switches into the TP bootstrap family digest; returns `base` unchanged when both are off.
pub fn combineAgreement(base: ?[32]u8, get: Get) ?[32]u8 {
    return foldFlag(foldFlag(base, name, get("TF_DSV41_MHC_PF_SPLIT")), attn_own_name, get("TF_DSV41_PF_ATTN_OWN"));
}

fn foldFlag(base: ?[32]u8, flag: []const u8, value: ?[]const u8) ?[32]u8 {
    const raw = std.mem.trim(u8, value orelse return base, " \t");
    if (raw.len == 0 or std.mem.eql(u8, raw, "0")) return base;
    const tag: []const u8 = if (std.mem.eql(u8, raw, "1")) "1" else "invalid";
    var out: [32]u8 = undefined;
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    if (base) |b| h.update(&b) else h.update(&[_]u8{0});
    h.update(flag);
    h.update("=");
    h.update(tag);
    h.final(&out);
    return out;
}

pub const Cut = struct {
    n: i64,
    h0: i64,

    pub fn of(n: i64) Cut {
        return .{ .n = n, .h0 = @divFloor(n, 2) };
    }

    pub fn valid(c: Cut) bool {
        return c.h0 > 0 and c.h0 <= c.n - c.h0;
    }

    pub fn mine(c: Cut, rank: u32) [2]i64 {
        return if (rank == 0) .{ 0, c.h0 } else .{ c.h0, c.n };
    }

    pub fn rows(c: Cut, rank: u32) i64 {
        const r = c.mine(rank);
        return r[1] - r[0];
    }

    pub fn big(c: Cut) i64 {
        return c.n - c.h0;
    }

    pub fn even(c: Cut) bool {
        return c.h0 == c.n - c.h0;
    }

    /// Half-row partial swap: after allGather into recv[2, big, D], the peer's slice starts at row 0 of recv[1 - rank].
    pub const SwapPlan = struct {
        send_row: i64,
        count: i64,
        own_row: i64,
        own_rows: i64,
        peer_rank: u32,
    };

    pub fn swapPlan(c: Cut, rank: u32) SwapPlan {
        const b = c.big();
        if (rank == 0) {
            return .{ .send_row = c.n - b, .count = b, .own_row = 0, .own_rows = c.h0, .peer_rank = 1 };
        }
        return .{ .send_row = 0, .count = b, .own_row = c.h0, .own_rows = c.n - c.h0, .peer_rank = 0 };
    }
};

pub fn engages(
    on: bool,
    world: u32,
    encoder_or_whole: bool,
    multi: bool,
    short: bool,
    n: i64,
    pf_overlap: i64,
    pf_tbo: bool,
    trace: bool,
    front_stage: bool,
    has_taps: bool,
    hidden: u32,
    hc_mult: u32,
) bool {
    if (!on or world != 2 or !encoder_or_whole or multi or short or n < min_rows) return false;
    if (pf_overlap >= 2 or pf_tbo or trace or front_stage or has_taps) return false;
    if (hidden % 8 != 0 or hc_mult != 4) return false;
    return Cut.of(n).valid();
}

pub fn hasTargetTap(layers: []const u32, targets: []const u32, taps: bool) bool {
    if (!taps) return false;
    for (layers) |L| if (std.mem.indexOfScalar(u32, targets, L) != null) return true;
    return false;
}

pub fn glueCut(world: usize, n: i64, h0: i64) error{BadGlue}!Cut {
    const c: Cut = .{ .n = n, .h0 = h0 };
    if (world != 2 or !c.valid() or n < min_rows or c.big() < ced.ring) return error.BadGlue;
    return c;
}
