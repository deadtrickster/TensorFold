//! TF_DSV41_NON_BOS_GUARD: DeepSeek-V4.1-Flash-1214's begin-of-text experts, kept to the begin-of-text token.
//! In the published weights 22 experts of layers 15 to 37 carry position 0's very large activations. A row of a short
//! prompt can be routed into them and the reply then breaks ("Hello! How can" + junk). Their bias is -10000 for every
//! row but position 0's, so only that row can pick them.
//! Ported from ashhart/TensorFold bff83f21cb (Apache-2.0; its issue #10967); the list is sgl-project/sglang#58929's.
const std = @import("std");

pub const layers = 40;
pub const experts = 384;
pub const Pair = struct { layer: u32, expert: u32 };
// The 22 expert indices supplied with the 1214 short-prompt stability specification.
pub const spine = [_]Pair{
    .{ .layer = 15, .expert = 355 }, .{ .layer = 16, .expert = 3 },   .{ .layer = 18, .expert = 147 },
    .{ .layer = 20, .expert = 180 }, .{ .layer = 21, .expert = 320 }, .{ .layer = 22, .expert = 121 },
    .{ .layer = 23, .expert = 268 }, .{ .layer = 24, .expert = 339 }, .{ .layer = 25, .expert = 244 },
    .{ .layer = 26, .expert = 170 }, .{ .layer = 27, .expert = 223 }, .{ .layer = 28, .expert = 7 },
    .{ .layer = 29, .expert = 18 },  .{ .layer = 29, .expert = 243 }, .{ .layer = 30, .expert = 50 },
    .{ .layer = 31, .expert = 370 }, .{ .layer = 33, .expert = 332 }, .{ .layer = 34, .expert = 344 },
    .{ .layer = 35, .expert = 282 }, .{ .layer = 35, .expert = 316 }, .{ .layer = 35, .expert = 364 },
    .{ .layer = 37, .expert = 290 },
};

/// The two forms DeepSeek-V4.1-Flash-1214's router rows are published in. Row n is expert n in both, and rounding the second
/// to 16-bit floats gives the first in every number (read byte for byte, all 40 layers, 2026-12-24).
pub const Rows = enum {
    /// rounded to 16-bit floats: Mia-AiLab's EXL3 v3 packs
    rounded,
    /// DeepSeek's own bytes: its release, and packs that kept them (Plus-Ten)
    published,

    pub fn words(r: Rows) []const u8 {
        return switch (r) {
            .rounded => "DeepSeek's rows rounded to 16-bit floats",
            .published => "DeepSeek's published rows",
        };
    }
};

/// Each guarded layer's gate rows (bf16, 384 x 5,120, as the engine holds them): the first half of their SHA-256 in either form.
/// The experts above are no property the weights show at rest, so they are bound to the weights they were found on.
pub const gates = [_]struct { layer: u32, rounded: u128, published: u128 }{
    .{ .layer = 15, .rounded = 0x621e40caa3b54d7208ec139a939a99e9, .published = 0x1797c19afa3953b49513308c5a611278 },
    .{ .layer = 16, .rounded = 0xbc39630320630eb4e0da94a696b65fdc, .published = 0xc638227fb13fc4a1fca3d75712e8d9be },
    .{ .layer = 18, .rounded = 0x19f6731c21dc4b63434de96069141e47, .published = 0x6b2d3d0f29752e455cc0dcc0cc645d39 },
    .{ .layer = 20, .rounded = 0x8e1164e734acf80a44b8930c20d058d3, .published = 0x87fefa0056ab93c668d04e408eec54ac },
    .{ .layer = 21, .rounded = 0x10527ac74d0f1901a4bd7d38557bd250, .published = 0x9e5d9bf2f5b89c4b804fe13b4099b848 },
    .{ .layer = 22, .rounded = 0xa24b3ea1b2132dc2a28afd21b79f9d38, .published = 0x06b5fb0f735d994a52df7ca074ad9597 },
    .{ .layer = 23, .rounded = 0x13966c0a9500aeeacf6ce2f984e9bd44, .published = 0x0aff3dc7a88a36a93ddd3978597c52a6 },
    .{ .layer = 24, .rounded = 0xdf254263abc03a728775575f783b9aba, .published = 0xeebb459b4dbcdf1aa5bdf8b62c611be8 },
    .{ .layer = 25, .rounded = 0xa0821c7dbc10af6a9a9f8ff702097a3f, .published = 0xf95e07e1d5d05d952fe2d019a7b49202 },
    .{ .layer = 26, .rounded = 0xa3d61d570dcfd67d284d8a3527d84c16, .published = 0x3e44db1df7b1dd4f0383cc07f0b389bd },
    .{ .layer = 27, .rounded = 0x5461fff1cefabe8791d3bbd0d9ebd903, .published = 0x2b83cad5abb8c87105d0ae1d569ebbb4 },
    .{ .layer = 28, .rounded = 0x2208ac96d1d471d788085527f306efbc, .published = 0x5ae53b0bcc6e51365a0f3bccc4c78526 },
    .{ .layer = 29, .rounded = 0xf4341dbeae49b8b29fd3ea6c3866c69b, .published = 0xdf6ee72cb7355429eea69f870d54d56c },
    .{ .layer = 30, .rounded = 0xbe2491f83d47a774db1f904c43d3c075, .published = 0xbe6e63d3a6df116f86a8e3c2dcbb4e5c },
    .{ .layer = 31, .rounded = 0xd0b5fb5fd6c7e1e77633e58d13d746cb, .published = 0x9020dc2ba34637a99292883c1a088f60 },
    .{ .layer = 33, .rounded = 0xe2376ae51bb756d03c746f5feb995d01, .published = 0x7b960bea1f8f22720261c81b7e76e891 },
    .{ .layer = 34, .rounded = 0xb942d96683f73c7e1057fcd4f419ba9d, .published = 0x7f95ed049cdd05da2c6ddd069c6b701b },
    .{ .layer = 35, .rounded = 0x3cd9d42a1e41cef02abc4fd1da1ab8bf, .published = 0xfdfb4479b6d9ecb2f940ed5c4551e56c },
    .{ .layer = 37, .rounded = 0x2f2db91b704c96fefbbfae09e65360e6, .published = 0x0c12234f630674ae681a95cf4f6e8ade },
};

/// Which form `sum` is guarded layer `layer`'s rows in; null: neither.
pub fn rowsOf(layer: u32, sum: u128) ?Rows {
    for (gates) |g| if (g.layer == layer) return if (sum == g.rounded) .rounded else if (sum == g.published) .published else null;
    return null;
}

/// The guarded layers whose gate rows a start has read so far. One pack holds one form, so all of them must.
pub const Checked = union(enum) {
    none,
    some: struct { rows: Rows, layers: std.StaticBitSet(layers) },

    /// Layer `layer`'s rows have the sum `sum`: refused when it is neither form's, or not the form of the layers before it.
    pub fn see(c: *Checked, layer: u32, sum: u128) error{NonBosGuardOtherWeights}!void {
        const rows = rowsOf(layer, sum) orelse return error.NonBosGuardOtherWeights;
        switch (c.*) {
            .none => {
                c.* = .{ .some = .{ .rows = rows, .layers = .empty } };
                c.some.layers.set(layer);
            },
            .some => |*s| {
                if (s.rows != rows) return error.NonBosGuardOtherWeights;
                s.layers.set(layer);
            },
        }
    }

    /// The form of a start that has read every guarded layer; null before that.
    pub fn all(c: Checked) ?Rows {
        return switch (c) {
            .none => null,
            .some => |s| if (s.layers.count() == gates.len) s.rows else null,
        };
    }
};

pub fn parse(raw: ?[]const u8) !bool {
    const text = raw orelse return false;
    if (text.len == 0 or std.mem.eql(u8, text, "0")) return false;
    if (std.mem.eql(u8, text, "1")) return true;
    return error.InvalidDsNonBosGuard;
}

pub fn geometry(on: bool, layer_count: u32, expert_count: u32) !void {
    if (on and (layer_count != layers or expert_count != experts)) return error.DsNonBosGuardRequires1214Geometry;
}

pub fn masked(layer: u32, expert: u32) bool {
    for (spine) |pair| if (pair.layer == layer and pair.expert == expert) return true;
    return false;
}

pub fn affected(layer: u32) bool {
    for (spine) |pair| if (pair.layer == layer) return true;
    return false;
}

/// A caller-owned copy; checkpoint storage is never written, including its NaNs and signed zeros.
pub fn copy(layer: u32, original: []const f32, out: []f32) !void {
    if (original.len != experts or out.len != experts) return error.InvalidDsNonBosBiasWidth;
    @memcpy(out, original);
    for (spine) |pair| if (pair.layer == layer) {
        out[pair.expert] = -10000.0;
    };
}

pub fn useMasked(on: bool, layer: u32, position: u64) bool {
    return on and position != 0 and affected(layer);
}

test {
    _ = @import("non_bos_guard_test.zig");
}
