//! TF_DSV41_PF_DENSE_PLAIN's copies (pfplain.zig), made on the card from the 5-bit weights once those are up; the weights own their
//! memory. Nothing is written to a drive. It runs before the dense forms are laid over their trellis and before the KV pool is sized.

const std = @import("std");
const cuda = @import("cuda");
const dk = @import("dsv41_kernels");
const pfplain = @import("pfplain.zig");
const Config = @import("config.zig").Config;
const load = @import("cuda_weights.zig");

const log = std.log.scoped(.dsv41);

/// A weight to copy and where the copy lies in the one buffer.
pub const Item = struct {
    name: []const u8,
    k: usize,
    n: usize,
    k2: u32,
    at: usize,

    /// The 8-bit values, then a scale a column.
    pub fn scales(x: Item) usize {
        return x.at + x.k * x.n;
    }
};

pub const Plan = struct { items: []const Item, bytes: usize, largest: usize };

/// Every weight `pfplain.held` names, layer by layer. A layer without one of its products, or with one of another width, is an error,
/// said in `why`.
pub fn plan(a: std.mem.Allocator, setting: pfplain.Setting, cfg: *const Config, weights: *const load.Weights, why: *[]const u8) !Plan {
    var items: std.ArrayList(Item) = .empty;
    var out: Plan = .{ .items = &.{}, .bytes = 0, .largest = 0 };
    for (0..try @import("ced.zig").decoderStart(cfg)) |L| for (pfplain.products) |p| {
        if (!p.large and setting != .all) continue;
        const parts = std.mem.eql(u8, p.name, "attn.wo_a");
        var g: usize = 0;
        while (true) : (g += 1) {
            const name = if (parts) try std.fmt.allocPrint(a, "L{d}.{s}.{d}", .{ L, p.name, g }) else try std.fmt.allocPrint(a, "L{d}.{s}", .{ L, p.name });
            const t = weights.get(try std.fmt.allocPrint(a, "{s}.trellis", .{name})) orelse {
                if (parts and g > 0) break;
                why.* = try std.fmt.allocPrint(a, "{s} has no EXL3 weight to copy", .{name});
                return error.PfDensePlainNoWeight;
            };
            const x: Item = .{ .name = name, .k = t.shape[0] * 16, .n = t.shape[1] * 16, .k2 = @intCast(t.shape[2] / 8), .at = out.bytes };
            if (t.rank != 3 or x.k % 128 != 0 or x.n % 128 != 0 or t.len != x.k * x.n / 16 * x.k2 or !pfplain.held(setting, cfg, name, x.k2)) {
                why.* = try std.fmt.allocPrint(a, "{s} is {d} x {d} at {d} half bits, which the copies do not take", .{ name, x.k, x.n, x.k2 });
                return error.PfDensePlainWeight;
            }
            try items.append(a, x);
            out.bytes = std.mem.alignForward(usize, x.scales() + x.n * @sizeOf(f32), 256);
            out.largest = @max(out.largest, x.k * x.n);
            if (!parts) break;
        }
    };
    out.items = items.items;
    return out;
}

pub fn install(d: *const cuda.Driver, k: *const dk.Kernels, weights: *load.Weights, cfg: *const Config, setting: pfplain.Setting, gpa: std.mem.Allocator, rank: u32) !void {
    if (setting == .off) return;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var why: []const u8 = "no reason";
    const p = plan(a, setting, cfg, weights, &why) catch |e| {
        log.err("TF_DSV41_PF_DENSE_PLAIN: {s}", .{why});
        return e;
    };
    try weights.bufs.ensureUnusedCapacity(weights.gpa, 1);
    try weights.map.ensureUnusedCapacity(weights.gpa, @intCast(2 * p.items.len));
    const buf = try cuda.DeviceBuffer.alloc(d, p.bytes);
    weights.bufs.appendAssumeCapacity(buf);
    weights.bytes += buf.len;
    {
        // the decoded matrix (fp16) and the rotated one (fp32), one product at a time; back before the KV pool is sized
        var tmp = try cuda.DeviceBuffer.allocVia(d, p.largest * 6, null);
        defer tmp.free();
        const o = k.others(.borrowed(d, null));
        for (p.items) |x| {
            var key: [96]u8 = undefined;
            const suh = weights.get(try std.fmt.bufPrint(&key, "{s}.suh", .{x.name})) orelse return error.PfDensePlainNoWeight;
            const svh = weights.get(try std.fmt.bufPrint(&key, "{s}.svh", .{x.name})) orelse return error.PfDensePlainNoWeight;
            if (suh.kind != .f16 or svh.kind != .f16 or suh.len != 2 * x.k or svh.len != 2 * x.n) return error.PfDensePlainWeight;
            const trellis = weights.get(try std.fmt.bufPrint(&key, "{s}.trellis", .{x.name})).?;
            try dk.pfplain.make(o, .{ .trellis = trellis.ptr, .suh = suh.ptr, .svh = svh.ptr, .k = x.k, .n = x.n, .k2 = x.k2, .wq = tmp.ptr, .w = tmp.ptr + p.largest * 2, .w8 = buf.ptr + x.at, .cs = buf.ptr + x.scales() });
        }
        try d.synchronize();
    }
    for (p.items) |x| {
        const w8 = try std.fmt.allocPrint(weights.gpa, "{s}.p8", .{x.name});
        weights.map.putAssumeCapacityNoClobber(w8, .{ .ptr = buf.ptr + x.at, .len = x.k * x.n, .kind = .u8, .sha256 = @splat(0), .shape = .{ x.n / 128, x.k / 16, 2048, 1 }, .rank = 3 });
        const cs = try std.fmt.allocPrint(weights.gpa, "{s}.p8cs", .{x.name});
        weights.map.putAssumeCapacityNoClobber(cs, .{ .ptr = buf.ptr + x.scales(), .len = x.n * @sizeOf(f32), .kind = .f32, .sha256 = @splat(0), .shape = .{ x.n, 1, 1, 1 }, .rank = 1 });
    }
    // every rank says it: a run counts only if both have their copies
    log.info("dense copies: rank {d}: {d} matrices also in plain 8 bits for reading, +{d} MiB, made at this start (TF_DSV41_PF_DENSE_PLAIN={d}; replies change)", .{ rank, p.items.len, p.bytes >> 20, @backingInt(setting) });
}

test "pfplain_load.plan: the served pack's copies, 1.09 and 1.60 GiB a Spark; a missing weight or another width stops the start" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    var w: load.Weights = .{ .gpa = a };
    // rank 0's shapes of the served pack: the width of each product, 5 bits
    const shapes = [_]struct { []const u8, usize, usize }{
        .{ "attn.wq_a", 5120, 1280 },       .{ "attn.wkv", 5120, 512 },     .{ "attn.wq_b", 1280, 16384 }, .{ "attn.wo_a.0", 4096, 1024 },     .{ "attn.wo_a.1", 4096, 1024 },
        .{ "attn.wo_a.2", 4096, 1024 },     .{ "attn.wo_a.3", 4096, 1024 }, .{ "attn.wo_b", 4096, 5120 },  .{ "moe.shared.0.w1", 5120, 1152 }, .{ "moe.shared.0.w3", 5120, 1152 },
        .{ "moe.shared.0.w2", 1152, 5120 },
    };
    for (0..cfg.layers) |L| for (shapes) |s|
        try w.map.put(a, try std.fmt.allocPrint(a, "L{d}.{s}.trellis", .{ L, s[0] }), .{ .ptr = 256, .len = s[1] * s[2] / 16 * 10, .kind = .i16, .sha256 = @splat(0), .shape = .{ s[1] / 16, s[2] / 16, 80, 1 }, .rank = 3 });
    var why: []const u8 = "";
    const large = try plan(a, .large, &cfg, &w, &why);
    const all = try plan(a, .all, &cfg, &w, &why);
    try t.expectEqual(@as(usize, 20 * 6), large.items.len);
    try t.expectEqual(@as(usize, 20 * 11), all.items.len);
    // 58,720,256 and 85,590,016 values a layer, 4 bytes a column: 25,600 and 34,816 columns, each a multiple of 256 bytes
    try t.expectEqual(@as(usize, 20 * (58_720_256 + 4 * 25_600)), large.bytes);
    try t.expectEqual(@as(usize, 20 * (85_590_016 + 4 * 34_816)), all.bytes);
    try t.expectEqual(@as(usize, 1280 * 16384), all.largest);
    // no two copies share a byte
    var end: usize = 0;
    for (all.items) |x| {
        try t.expect(x.at >= end and x.at % 256 == 0);
        end = x.scales() + 4 * x.n;
    }
    w.map.getPtr("L4.attn.wo_b.trellis").?.shape[2] = 64;
    try t.expectError(error.PfDensePlainWeight, plan(a, .large, &cfg, &w, &why));
    try t.expectEqualStrings("L4.attn.wo_b is 4096 x 5120 at 8 half bits, which the copies do not take", why);
    _ = w.map.remove("L4.attn.wo_b.trellis");
    try t.expectError(error.PfDensePlainNoWeight, plan(a, .large, &cfg, &w, &why));
    try t.expectEqualStrings("L4.attn.wo_b has no EXL3 weight to copy", why);
}
