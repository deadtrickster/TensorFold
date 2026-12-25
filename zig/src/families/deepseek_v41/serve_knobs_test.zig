//! Host tests of the served knobs' readers, and the fused dense prefill (TF_DSV41_PF_DENSE=fused) on the real emitter.
const std = @import("std");
const testing = std.testing;
const calls = @import("block_calls.zig");
const block = @import("block.zig");
const bp = @import("block_prefill.zig");
const check = @import("calls_check.zig");
const pk = @import("serve_knobs.zig");
const knob_types = @import("knob_types.zig");
const pfplain = @import("pfplain.zig");
const Config = @import("config.zig").Config;

// CED replay's programs on the same emitter (TF_DSV41_PREFILL=replay)
test {
    _ = @import("ced_test.zig");
    _ = @import("index_shard_test.zig");
    _ = @import("ds_head2_test.zig");
    _ = @import("multi_test.zig");
    _ = @import("short_join.zig");
    _ = @import("short_join_test.zig");
    _ = @import("pf4k_test.zig");
    _ = @import("pfovl_test.zig");
    _ = @import("pftbo_test.zig");
    _ = @import("streamrb_test.zig");
    _ = @import("pfplain.zig");
}

const Fake = struct {
    var pairs: []const [2][]const u8 = &.{};
    fn get(name: []const u8) ?[]const u8 {
        for (pairs) |p| if (std.mem.eql(u8, p[0], name)) return p[1];
        return null;
    }
};

test "router grouping/rotation fusion is explicitly opt-in" {
    Fake.pairs = &.{};
    try testing.expect(!(try pk.routerGroupRot(&Fake.get)));
    for ([_][]const u8{ "0", "", " " }) |value| {
        Fake.pairs = &.{.{ "TF_DSV41_ROUTER_GROUP_ROT", value }};
        try testing.expect(!(try pk.routerGroupRot(&Fake.get)));
    }
    for ([_][]const u8{ "false", "yes", "2" }) |value| {
        Fake.pairs = &.{.{ "TF_DSV41_ROUTER_GROUP_ROT", value }};
        try testing.expectError(error.InvalidEnvironment, pk.routerGroupRot(&Fake.get));
    }
    Fake.pairs = &.{.{ "TF_DSV41_ROUTER_GROUP_ROT", " 1 " }};
    try testing.expect((try pk.routerGroupRot(&Fake.get)));
    Fake.pairs = &.{};
}

test "pfdense.pick: the override, the table (its small config at few rows), the heuristic; stages must divide K" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const entries = try knob_types.PfDense.parseTable(arena.allocator(),
        \\{"4096,1024": {"cfg": 1, "group": 4, "small": 3, "small_rows": 512}, "1024, 7168": {"cfg": 7}}
    );
    const p: knob_types.PfDense = .{ .entries = entries };
    try testing.expectEqual([2]u32{ 1, 4 }, p.pick(4096, 1024, 10, 2048));
    try testing.expectEqual([2]u32{ 3, 4 }, p.pick(4096, 1024, 10, 512));
    try testing.expectEqual([2]u32{ 7, 8 }, p.pick(1024, 7168, 8, 2048));
    // not in the table: pfdense.heuristic on 48 SMs (BM 128 cfg 5 at K2=10 whenever >= 1 wave; BM 64/32 below)
    try testing.expectEqual([2]u32{ 5, 8 }, p.pick(4096, 4096, 10, 2048));
    try testing.expectEqual([2]u32{ 5, 8 }, (knob_types.PfDense{}).pick(4096, 1024, 10, 2048));
    try testing.expectEqual([2]u32{ 4, 8 }, (knob_types.PfDense{}).pick(4096, 1024, 10, 512));
    try testing.expectEqual([2]u32{ 6, 8 }, (knob_types.PfDense{}).pick(4096, 512, 10, 256));
    const o: knob_types.PfDense = .{ .entries = entries, .override = .{ 5, 2 } };
    try testing.expectEqual([2]u32{ 5, 2 }, o.pick(4096, 1024, 10, 2048));
    try testing.expectError(error.BadTable, knob_types.PfDense.parseTable(arena.allocator(), "{\"4096\": {\"cfg\": 1}}"));
    try testing.expectError(error.BadTable, knob_types.PfDense.parseTable(arena.allocator(), "{\"4096,128\": {\"group\": 1}}"));
    try testing.expect(knob_types.PfDense.eligible(4096, 1024, 16, false));
    try testing.expect(!knob_types.PfDense.eligible(4096, 1024, 16, true)); // dense3 never repacks 16-bit words
    try testing.expect(!knob_types.PfDense.eligible(4096, 1024, 6, false));
    try testing.expect(!knob_types.PfDense.eligible(4160, 1024, 8, false));
}

test "serve knob readers: PF_DENSE modes, prefill rows, prefetch ahead, prefill mode" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    Fake.pairs = &.{};
    try testing.expect(try pk.pfDense(aa, testing.io, &Fake.get) == null);
    try testing.expectEqual(@as(?u32, null), try pk.prefillRows(&Fake.get));
    try testing.expect(!(try pk.prefetchAhead(&Fake.get)) and !(try pk.prefetchLate(&Fake.get)));
    try testing.expectEqual(pk.PrefillMode.full, try pk.prefillMode(&Fake.get));
    Fake.pairs = &.{ .{ "TF_DSV41_PF_DENSE", "off" }, .{ "TF_DSV41_PREFILL_CHUNK", "2048" }, .{ "TF_DSV41_PREFILL_ROWS", "1024" }, .{ "TF_DSV41_PREFETCH_AHEAD", "1" }, .{ "TF_DSV41_PREFILL", "replay" } };
    try testing.expect(try pk.pfDense(aa, testing.io, &Fake.get) == null);
    try testing.expectEqual(@as(?u32, 1024), try pk.prefillRows(&Fake.get));
    try testing.expect((try pk.prefetchAhead(&Fake.get)) and !(try pk.prefetchLate(&Fake.get)));
    Fake.pairs = &.{.{ "TF_DSV41_PREFETCH_LATE", "1" }};
    try testing.expect(try pk.prefetchLate(&Fake.get));
    Fake.pairs = &.{.{ "TF_DSV41_PREFILL", "replay" }};
    try testing.expectEqual(pk.PrefillMode.replay, try pk.prefillMode(&Fake.get));
    Fake.pairs = &.{ .{ "TF_DSV41_PF_DENSE", "fused" }, .{ "TF_DSV41_PF_DENSE_CFG", "3,16" } };
    const p = (try pk.pfDense(aa, testing.io, &Fake.get)).?;
    try testing.expectEqual(@as(?[2]u32, .{ 3, 16 }), p.override);
    Fake.pairs = &.{.{ "TF_DSV41_PF_DENSE", "tiles" }};
    try testing.expectError(error.InvalidEnvironment, pk.pfDense(aa, testing.io, &Fake.get));
    Fake.pairs = &.{.{ "TF_DSV41_PREFILL_ROWS", "1000" }};
    try testing.expectError(error.InvalidEnvironment, pk.prefillRows(&Fake.get));
    // the served table file through the reader
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "pfdense-table.json", .data = "{\"4096,1024\": {\"cfg\": 2, \"group\": 8}}" });
    const path = try tmp.dir.realPathFileAlloc(testing.io, "pfdense-table.json", aa);
    Fake.pairs = &.{ .{ "TF_DSV41_PF_DENSE", "fused" }, .{ "TF_DSV41_PF_DENSE_TABLE", path } };
    const t = (try pk.pfDense(aa, testing.io, &Fake.get)).?;
    try testing.expectEqual([2]u32{ 2, 8 }, t.pick(4096, 1024, 10, 2048));
    Fake.pairs = &.{};
}

test "TF_DSV41_PROMPT_TAIL: Python's server splits a prompt at its last token, Forward.prompt does not" {
    Fake.pairs = &.{};
    defer Fake.pairs = &.{};
    try testing.expectEqual(pk.PromptTail.verify, try pk.promptTail(&Fake.get));
    Fake.pairs = &.{.{ "TF_DSV41_PROMPT_TAIL", "prefill" }};
    try testing.expectEqual(pk.PromptTail.prefill, try pk.promptTail(&Fake.get));
    Fake.pairs = &.{.{ "TF_DSV41_PROMPT_TAIL", "decode" }};
    try testing.expectError(error.InvalidEnvironment, pk.promptTail(&Fake.get));
    // pieces prefill [0, n - 1), the finals make prompt[-1] the pending row (a 1-token prompt: no piece)
    for ([_]usize{ 1, 2, 45, 2048, 2049, 4097 }) |n| {
        const v = pk.promptSplit(n, .verify);
        try testing.expectEqual(n - 1, v.prefill);
        try testing.expectEqual(@as(usize, 1), v.window);
        const p = pk.promptSplit(n, .prefill);
        try testing.expectEqual(n, p.prefill);
        try testing.expectEqual(@as(usize, 0), p.window);
    }
}

fn widths(a: std.mem.Allocator) !block.Widths {
    var w: block.Widths = .{};
    try check.parseDense(a, &w, @embedFile("fixtures/dense-k2.txt"));
    try check.parseExperts(a, &w, @embedFile("fixtures/expert-k2.txt"));
    // x3gm's K2s present (gate_forward.widths reads them from the pack): two widths a layer
    for (0..40) |L| try w.gm.put(a, @intCast(L), .{ (1 << 3) | (1 << 4), (1 << 3) | (1 << 4) });
    return w;
}

fn isDense(c: calls.Call) bool {
    const n = c.name;
    return std.mem.eql(u8, n, "_gemm") or std.mem.eql(u8, n, "tensorfold_exl3_linear_v4.rot_in") or
        std.mem.eql(u8, n, "tensorfold_exl3_linear_v4.unpack") or std.mem.eql(u8, n, "tf_dsv41_dense3_v1.unpack") or
        std.mem.eql(u8, n, "tf_dsv41_pfdense_v1.gemm");
}

fn tensor(x: calls.Arg) calls.Tensor {
    return x.t;
}

fn roleName(t: calls.Tensor) []const u8 {
    return switch (t.role) {
        .buf => |b| b,
        .weight => |w| w,
        .empty => "",
    };
}

test "TF_DSV41_PF_DENSE=fused on the prefill emitter: one fused GEMM a projection, the same reads and writes" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const cfg: Config = .{};
    var w = try widths(aa);
    const layers = [_]u32{ 1, 2, 3 };
    const pfd: knob_types.PfDense = .{};
    for ([_]i64{ 2048, 300, 12 }) |n| {
        const off = try bp.emitPrefill(aa, &cfg, &w, .{}, &layers, n, 0, true);
        const on = try bp.emitPrefill(aa, &cfg, &w, .{ .pfd = &pfd }, &layers, n, 0, true);
        // every call that is not a dense projection's: the same, in the same order
        var i: usize = 0;
        var j: usize = 0;
        var gemms: usize = 0;
        var fused: usize = 0;
        var left: usize = 0; // ineligible widths keep the unpack + `_gemm`
        while (true) {
            while (i < off.len and isDense(off[i])) : (i += 1) {
                if (std.mem.eql(u8, off[i].name, "_gemm")) gemms += 1;
            }
            while (j < on.len and isDense(on[j])) : (j += 1) {
                if (std.mem.eql(u8, on[j].name, "tf_dsv41_pfdense_v1.gemm")) fused += 1;
                if (std.mem.eql(u8, on[j].name, "_gemm")) left += 1;
            }
            if (i == off.len or j == on.len) break;
            try testing.expectEqualStrings(off[i].name, on[j].name);
            try testing.expectEqual(off[i].args.len, on[j].args.len);
            i += 1;
            j += 1;
        }
        try testing.expectEqual(off.len, i);
        try testing.expectEqual(on.len, j);
        try testing.expect(fused > 0 and left < gemms);
        // each fused GEMM: rot_in's workspace, the unpack's words, the strides, svh, the whole output, the pick
        var eight: usize = 0;
        for (on, 0..) |c, k| {
            if (!std.mem.eql(u8, c.name, "tf_dsv41_pfdense_v1.gemm")) continue;
            const prev = on[k - 1];
            const xh = tensor(c.args[0].arg);
            try testing.expectEqualStrings("s.pf.xh", roleName(xh));
            // 4, 5 and 6 bits from 128 rows: the call rotates the rows itself, in 8 bits; else rot_in comes before it
            const width = c.args[7].arg.i;
            if (n >= 128 and (width == 8 or width == 10 or width == 12)) {
                try testing.expectEqual(@as(usize, 13), c.args.len);
                try testing.expect(!std.mem.eql(u8, "tensorfold_exl3_linear_v4.rot_in", prev.name));
                try testing.expectEqualSlices(i64, xh.shape, tensor(c.args[11].arg).shape);
                try testing.expect(std.mem.endsWith(u8, roleName(tensor(c.args[12].arg)), ".suh"));
                eight += 1;
            } else {
                try testing.expectEqual(@as(usize, 11), c.args.len);
                try testing.expectEqualStrings("tensorfold_exl3_linear_v4.rot_in", prev.name);
                try testing.expectEqualStrings("s.pf.xh", roleName(tensor(prev.args[2].arg)));
            }
            const words = tensor(c.args[1].arg);
            const out = tensor(c.args[6].arg);
            const k2: u32 = @intCast(c.args[7].arg.i);
            const K: usize = @intCast(xh.shape[1]);
            const N: usize = @intCast(out.shape[1]);
            try testing.expectEqual(xh.shape[0], n);
            try testing.expectEqual(out.shape[0], n);
            try testing.expectEqual(@as(i64, 1), out.stride[1]);
            try testing.expect(c.args[5].arg == .none);
            const lanes = c.args[8].arg.b;
            try testing.expect(knob_types.PfDense.eligible(@intCast(K), @intCast(N), k2, lanes));
            const name = roleName(words);
            try testing.expect(std.mem.endsWith(u8, name, if (lanes) ".lanes" else if (words.shape.len == 3) ".trellis" else if (N == 128) ".trellis" else ".T"));
            // the words cover the whole layer: K / 16 k steps of every 128-column block
            const tw: i64 = 4 * @as(i64, k2);
            var numel: i64 = 1;
            for (words.shape) |d| numel *= d;
            try testing.expectEqual(@as(i64, @intCast(K / 16 * N / 128)) * 8 * tw, numel);
            const pick = pfd.pick(K, N, k2, @intCast(n));
            try testing.expectEqual(@as(i64, pick[0]), c.args[9].arg.i);
            try testing.expectEqual(@as(i64, pick[1]), c.args[10].arg.i);
        }
        try testing.expectEqual(n >= 128, eight > 0);
        // the W_q workspace is gone: no role reads or writes "s.pf.w"
        for (on) |c| for (c.args) |x| if (x.arg == .t) try testing.expect(!std.mem.eql(u8, roleName(x.arg.t), "s.pf.w"));
    }
}

test "TF_DSV41_PF_DENSE_PLAIN on the prefill emitter: the copies take exactly the products they are of, every other call as before" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const cfg: Config = .{};
    var w = try widths(aa);
    try fiveBits(&w);
    const pfd: knob_types.PfDense = .{};
    // 1 and 2 have an index query of their own, 20 on are the upper layers
    const layers = [_]u32{ 1, 2, 3, 19, 20, 21 };
    // products that leave a layer's list: wq_b, four wo_a, wo_b; and wq_a, wkv, w1, w2, w3
    for ([_]pfplain.Setting{ .off, .large, .all }, [_]usize{ 0, 6, 11 }) |setting, a_layer| for ([_]i64{ 2048, 300, 128, 127, 12 }) |n| {
        const off = try bp.emitPrefill(aa, &cfg, &w, .{ .pfd = &pfd }, &layers, n, 0, true);
        const on = try bp.emitPrefill(aa, &cfg, &w, .{ .pfd = &pfd, .pfd_plain = setting }, &layers, n, 0, true);
        var i: usize = 0;
        var copies: usize = 0;
        for (on) |c| {
            const pair = std.mem.eql(u8, c.name, "tf_dsv41_pfplain_v1.pair");
            if (!pair and !std.mem.eql(u8, c.name, "tf_dsv41_pfplain_v1.gemm")) {
                try testing.expectEqualDeep(off[i], c);
                i += 1;
                continue;
            }
            for (0..if (pair) 2 else 1) |j| {
                const g = off[i];
                i += 1;
                copies += 1;
                try testing.expectEqualStrings("tf_dsv41_pfdense_v1.gemm", g.name);
                try testing.expectEqualDeep(g.args[11].arg, c.args[0].arg); // the rows, not rotated
                try testing.expectEqualDeep(g.args[6].arg, c.args[3 + 3 * j].arg); // where they go
                // the copy is of the matrix whose rotation (suh) the other call names
                const suh = roleName(tensor(g.args[12].arg));
                const name = suh[0 .. suh.len - ".suh".len];
                const w8 = tensor(c.args[1 + 3 * j].arg);
                const cs = tensor(c.args[2 + 3 * j].arg);
                try testing.expectEqualStrings(try std.fmt.allocPrint(aa, "{s}.p8", .{name}), roleName(w8));
                try testing.expectEqualStrings(try std.fmt.allocPrint(aa, "{s}.p8cs", .{name}), roleName(cs));
                const k = tensor(g.args[11].arg).shape[1];
                const cols = tensor(g.args[6].arg).shape[1];
                try testing.expectEqualSlices(i64, &.{ @divExact(cols, 128), @divExact(k, 16), 2048 }, w8.shape);
                try testing.expectEqualSlices(i64, &.{cols}, cs.shape);
                try testing.expect(pfplain.held(setting, &cfg, name, 10));
            }
        }
        try testing.expectEqual(off.len, i);
        try testing.expectEqual(if (n >= 128) 4 * a_layer else 0, copies);
    };
    // without the fused path there is nothing to take the place of (the start refuses it)
    for (try bp.emitPrefill(aa, &cfg, &w, .{ .pfd_plain = .all }, &layers, 2048, 0, true)) |c| try testing.expect(std.mem.indexOf(u8, c.name, "pfplain") == null);
}

/// The served pack's projections: 5 bits each but the index's own.
fn fiveBits(w: *block.Widths) !void {
    var changed: usize = 0;
    var it = w.dense.iterator();
    while (it.next()) |d| if (std.mem.indexOf(u8, d.key_ptr.*, ".attn.w") != null or std.mem.indexOf(u8, d.key_ptr.*, ".shared.") != null) {
        d.value_ptr.* = 10;
        changed += 1;
    };
    try testing.expect(changed > 0);
}

test "TF_DSV41_PF_DENSE_JOIN on the prefill emitter: the joined calls carry exactly the calls they replace, short pieces keep today's" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const cfg: Config = .{};
    var w = try widths(aa);
    const layers = [_]u32{ 1, 2, 3 };
    const pfd: knob_types.PfDense = .{};
    // 5 bits each but the index's own; 4 bits each; 4 bits with one 5-bit product in each pair (attention's, the shared experts')
    for ([_][2]u32{ .{ 10, 10 }, .{ 8, 8 }, .{ 8, 10 } }) |bits| for ([_]i64{ 2048, 1024, 1023, 12 }) |n| {
        var it = w.dense.iterator();
        while (it.next()) |d| if (std.mem.indexOf(u8, d.key_ptr.*, ".attn.w") != null or std.mem.indexOf(u8, d.key_ptr.*, ".shared.") != null) {
            d.value_ptr.* = if (std.mem.endsWith(u8, d.key_ptr.*, ".wkv") or std.mem.endsWith(u8, d.key_ptr.*, ".w3")) bits[1] else bits[0];
        };
        const off = try bp.emitPrefill(aa, &cfg, &w, .{ .pfd = &pfd }, &layers, n, 0, true);
        const on = try bp.emitPrefill(aa, &cfg, &w, .{ .pfd = &pfd, .pfd_join = true }, &layers, n, 0, true);
        var i: usize = 0;
        var pairs: usize = 0;
        var swiglus: usize = 0;
        for (on) |c| {
            const at = c.args;
            if (std.mem.eql(u8, c.name, "tf_dsv41_pfdense_v1.pair")) {
                pairs += 1;
                for (0..2) |j| {
                    const g = off[i];
                    try testing.expectEqualStrings("tf_dsv41_pfdense_v1.gemm", g.name);
                    try sameProduct(g, at[2 + 9 * j ..][0..9]);
                    try testing.expectEqualDeep(g.args[0].arg, at[1].arg); // rot_in's workspace
                    try testing.expectEqualDeep(g.args[11].arg, at[0].arg); // the rows both are of
                    i += 1;
                }
            } else if (std.mem.eql(u8, c.name, "tf_dsv41_pfdense_v1.swiglu_gemm")) {
                swiglus += 1;
                try testing.expectEqualStrings("glue.swiglu", off[i].name);
                for (off[i].args, at[0..4]) |a, b| try testing.expectEqualDeep(a.arg, b.arg);
                try testing.expectEqualDeep(off[i + 1].args[11].arg, at[2].arg); // w2 is of SwiGLU's result
                try sameProduct(off[i + 1], at[4..][0..9]);
                i += 2;
            } else {
                try testing.expectEqualDeep(off[i], c);
                i += 1;
            }
        }
        try testing.expectEqual(off.len, i);
        const joined: usize = if (n >= 1024) layers.len else 0;
        try testing.expectEqual(2 * joined, pairs);
        try testing.expectEqual(joined, swiglus);
    };
}

test "a 4-bit pack's dense projections: read in 8 bits as the 5-bit ones, from 128 rows, in the same calls but for the width" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const cfg: Config = .{};
    const pfd: knob_types.PfDense = .{ .override = .{ 5, 8 } }; // the 16-bit kernel's shape, which the 8-bit one does not read, held equal
    for ([_]i64{ 2048, 128, 127 }) |n| {
        var cs: [2][]const calls.Call = undefined;
        for (&cs, [_]u32{ 10, 8 }) |*out, k2| {
            var w = try widths(aa);
            try fiveBits(&w);
            var it = w.dense.iterator();
            while (it.next()) |d| if (d.value_ptr.* == 10) {
                d.value_ptr.* = k2;
            };
            out.* = try bp.emitPrefill(aa, &cfg, &w, .{ .pfd = &pfd }, &.{ 1, 2, 3 }, n, 0, true);
        }
        try testing.expectEqual(cs[0].len, cs[1].len);
        var four: usize = 0;
        for (cs[0], cs[1]) |five, c| {
            try testing.expectEqualStrings(five.name, c.name);
            if (!std.mem.eql(u8, c.name, "tf_dsv41_pfdense_v1.gemm") or c.args[7].arg.i != 8) continue;
            try testing.expectEqual(@as(usize, if (n >= 128) 13 else 11), c.args.len); // 13: the rows and their signs go in, no rot_in before
            try testing.expectEqual(five.args.len, c.args.len);
            const words = tensor(c.args[1].arg).shape;
            try testing.expectEqual(@as(i64, 32), words[words.len - 1]); // a tile of 256 values x 4 bits
            four += 1;
        }
        try testing.expect(four > 0);
    }
}

/// `p` (words, strides, svh, out, lanes, cfg, group, suh) names what the fused GEMM `g` names.
fn sameProduct(g: calls.Call, p: *const [9]calls.Named) !void {
    for ([9]usize{ 1, 2, 3, 4, 6, 8, 9, 10, 12 }, p) |from, x| try testing.expectEqualDeep(g.args[from].arg, x.arg);
    // the joined call has no width of its own: its words' last extent is a tile's, 256 values of K2 / 2 bits
    const words = tensor(p[0].arg).shape;
    try testing.expectEqual(4 * g.args[7].arg.i, words[words.len - 1]);
}

/// The dense products of a program in order, whichever call does them: "<weight> into <role>", a "+" where it is the plain copy's; SwiGLU by name.
fn productsOf(a: std.mem.Allocator, cs: []const calls.Call, marks: bool) ![]const []const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    const add = struct {
        fn add(al: std.mem.Allocator, list: *std.ArrayList([]const u8), w: calls.Named, y: calls.Named, copy: bool) !void {
            const name = roleName(tensor(w.arg));
            const cut = std.mem.lastIndexOfScalar(u8, name, '.').?;
            try list.append(al, try std.fmt.allocPrint(al, "{s}{s} into {s}+{d}", .{ if (copy) "+" else "", name[0..cut], roleName(tensor(y.arg)), tensor(y.arg).offset }));
        }
    }.add;
    for (cs) |c| {
        if (std.mem.eql(u8, c.name, "tf_dsv41_pfdense_v1.gemm")) {
            if (c.args.len < 13) return error.NotFiveBits;
            try add(a, &out, c.args[12], c.args[6], false);
        } else if (std.mem.eql(u8, c.name, "tf_dsv41_pfdense_v1.pair")) {
            for ([_]usize{ 2, 11 }) |i| try add(a, &out, c.args[i + 8], c.args[i + 4], false);
        } else if (std.mem.eql(u8, c.name, "tf_dsv41_pfdense_v1.swiglu_gemm")) {
            try out.append(a, "swiglu");
            try add(a, &out, c.args[12], c.args[8], false);
        } else if (std.mem.eql(u8, c.name, "glue.swiglu")) {
            try out.append(a, "swiglu");
        } else if (std.mem.eql(u8, c.name, "tf_dsv41_pfplain_v1.gemm") or std.mem.eql(u8, c.name, "tf_dsv41_pfplain_v1.pair")) {
            for (0..(c.args.len - 1) / 3) |j| try add(a, &out, c.args[1 + 3 * j], c.args[3 + 3 * j], marks);
        }
    }
    return out.items;
}

test "TF_DSV41_PF_DENSE_PLAIN and _JOIN on together: every product once and in place, on its copy where it has one, joined only where it has none" {
    const cfg: Config = .{};
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    var w = try widths(aa);
    // every product of the layers in 5 bits, the index's own too, so that each has a rotation to be known by
    var it = w.dense.iterator();
    while (it.next()) |d| if (std.mem.indexOf(u8, d.key_ptr.*, ".attn.") != null or std.mem.indexOf(u8, d.key_ptr.*, ".shared.") != null) {
        d.value_ptr.* = 10;
    };
    const pfd: knob_types.PfDense = .{};
    const layers = [_]u32{ 3, 19, 20, 21 };
    for ([_]pfplain.Setting{ .off, .large, .all }) |setting| for ([_]i64{ 2048, 1024, 300 }) |n| {
        const off = try bp.emitPrefill(aa, &cfg, &w, .{ .pfd = &pfd }, &layers, n, 0, true);
        const plain = try bp.emitPrefill(aa, &cfg, &w, .{ .pfd = &pfd, .pfd_plain = setting }, &layers, n, 0, true);
        const on = try bp.emitPrefill(aa, &cfg, &w, .{ .pfd = &pfd, .pfd_plain = setting, .pfd_join = true }, &layers, n, 0, true);
        try testing.expectEqualDeep(try productsOf(aa, off, false), try productsOf(aa, on, false));
        // the same products on copies as without the join
        try testing.expectEqualDeep(try productsOf(aa, plain, true), try productsOf(aa, on, true));
        var pairs: usize = 0;
        var swiglus: usize = 0;
        for (on) |c| {
            pairs += @intFromBool(std.mem.eql(u8, c.name, "tf_dsv41_pfdense_v1.pair"));
            swiglus += @intFromBool(std.mem.eql(u8, c.name, "tf_dsv41_pfdense_v1.swiglu_gemm"));
        }
        // with every product of layers 3 and 19 on a copy, only 20 and 21 have something left to join
        const joined: usize = if (n < 1024) 0 else if (setting == .all) 2 else 4;
        try testing.expectEqual(2 * joined, pairs);
        try testing.expectEqual(joined, swiglus);
    };
}

test "the stream top-k's resident scratch for the boot check: none under the threshold, stream_topk.BUDGET at 1M" {
    const cfg: Config = .{};
    // 4,096 positions: no layer sees 4,096 compressed keys
    try testing.expectEqual(@as(u64, 0), pk.streamScratch(&cfg, 4096, 2048));
    // 1M context: a 2,048-row segment streams 1,024 rows a launch (= BUDGET, 256 MiB); 512 rows fit whole (128 MiB)
    try testing.expectEqual(@as(u64, 256 << 20), pk.streamScratch(&cfg, 1 << 20, 2048));
    try testing.expectEqual(@as(u64, 128 << 20), pk.streamScratch(&cfg, 1 << 20, 512));
    // the emitter's own L.ix.stream at the limit's last segment is the same size
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    var w = try widths(aa);
    const layers = [_]u32{ 0, 1, 2, 3 };
    const cs = try bp.emitPrefill(aa, &cfg, &w, .{ .limit = 1 << 20, .rope_rows = (1 << 20) + 2048 }, &layers, 2048, (1 << 20) - 2048, false);
    var most: u64 = 0;
    for (cs) |c| for (c.args) |x| if (x.arg == .t and x.arg.t.role == .buf and std.mem.eql(u8, x.arg.t.role.buf, "L.ix.stream")) {
        var n: u64 = 8;
        for (x.arg.t.shape) |d| n *= @intCast(d);
        most = @max(most, n);
    };
    try testing.expectEqual(pk.streamScratch(&cfg, 1 << 20, 2048), most);
}

test "KV producer norm/store fusion is separately opt-in" {
    Fake.pairs = &.{};
    try testing.expect(!(try pk.kvNormStore(&Fake.get)));
    for ([_][]const u8{ "0", "", " " }) |value| {
        Fake.pairs = &.{.{ "TF_DSV41_KV_NORM_STORE", value }};
        try testing.expect(!(try pk.kvNormStore(&Fake.get)));
    }
    for ([_][]const u8{ "false", "yes", "2" }) |value| {
        Fake.pairs = &.{.{ "TF_DSV41_KV_NORM_STORE", value }};
        try testing.expectError(error.InvalidEnvironment, pk.kvNormStore(&Fake.get));
    }
    Fake.pairs = &.{.{ "TF_DSV41_ROUTER_GROUP_ROT", "1" }};
    try testing.expect(!(try pk.kvNormStore(&Fake.get)));
    Fake.pairs = &.{.{ "TF_DSV41_KV_NORM_STORE", " 1 " }};
    try testing.expect((try pk.kvNormStore(&Fake.get)));
    try testing.expect(!(try pk.routerGroupRot(&Fake.get)));
    Fake.pairs = &.{};
}

test "float linear projections are opt-in" {
    Fake.pairs = &.{};
    try testing.expect(!(try pk.floatLinear(&Fake.get)));
    for ([_][]const u8{ "0", "", " " }) |value| {
        Fake.pairs = &.{.{ "TF_DSV41_FLOAT_LINEAR", value }};
        try testing.expect(!(try pk.floatLinear(&Fake.get)));
    }
    for ([_][]const u8{ "false", "yes", "2" }) |value| {
        Fake.pairs = &.{.{ "TF_DSV41_FLOAT_LINEAR", value }};
        try testing.expectError(error.InvalidEnvironment, pk.floatLinear(&Fake.get));
    }
    Fake.pairs = &.{.{ "TF_DSV41_FLOAT_LINEAR", " 1 " }};
    try testing.expect((try pk.floatLinear(&Fake.get)));
    Fake.pairs = &.{};
}
