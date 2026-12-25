//! Host tests for opt-in prefill mHC fused site+finish (TF_DSV41_MHC_PF_FUSED) and CUDA post-only.
const std = @import("std");
const testing = std.testing;
const calls = @import("block_calls.zig");
const block = @import("block.zig");
const bp = @import("block_prefill.zig");
const buffers = @import("buffers.zig");
const check = @import("calls_check.zig");
const pk = @import("serve_knobs.zig");
const mhc_split = @import("mhc_split.zig");
const Config = @import("config.zig").Config;

test {
    _ = @import("dsv41_kernels").mhc_pf_fused;
}

const Fake = struct {
    var pairs: []const [2][]const u8 = &.{};
    fn get(name: []const u8) ?[]const u8 {
        for (pairs) |p| if (std.mem.eql(u8, p[0], name)) return p[1];
        return null;
    }
};

fn widths(a: std.mem.Allocator) !block.Widths {
    var w: block.Widths = .{};
    try check.parseDense(a, &w, @embedFile("fixtures/dense-k2.txt"));
    try check.parseExperts(a, &w, @embedFile("fixtures/expert-k2.txt"));
    return w;
}

fn count(cs: []const calls.Call, name: []const u8) usize {
    var n: usize = 0;
    for (cs) |c| if (std.mem.eql(u8, c.name, name)) {
        n += 1;
    };
    return n;
}

test "TF_DSV41_MHC_PF_FUSED: flag parser defaults off and rejects invalid values" {
    defer Fake.pairs = &.{};
    Fake.pairs = &.{};
    try testing.expect(!try pk.mhcPfFused(&Fake.get));
    Fake.pairs = &.{.{ "TF_DSV41_MHC_PF_FUSED", "0" }};
    try testing.expect(!try pk.mhcPfFused(&Fake.get));
    Fake.pairs = &.{.{ "TF_DSV41_MHC_PF_FUSED", "1" }};
    try testing.expect(try pk.mhcPfFused(&Fake.get));
    for ([_][]const u8{ "2", "on", "true", "-1" }) |raw| {
        Fake.pairs = &.{.{ "TF_DSV41_MHC_PF_FUSED", raw }};
        try testing.expectError(error.InvalidEnvironment, pk.mhcPfFused(&Fake.get));
    }
}

test "TF_DSV41_MHC_PF_FUSED: replaces mhc_pf.run + _finish_k and postOnly _site without allocating part/c" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    const w = try widths(a);
    const layers = [_]u32{ 0, 1, 2 }; // layer 1 is Engram (postOnly + site2)
    var base: block.Options = .{ .limit = 8192, .rope_rows = 8192 + 2048, .prefill_rows = 2048, .world = 2, .rank = 0, .gm_v2 = .one };
    const off = try bp.emitReplay(a, &cfg, &w, base, &layers, 512, 0, .encoder);
    base.mhc_pf_fused = true;
    const on = try bp.emitReplay(a, &cfg, &w, base, &layers, 512, 0, .encoder);

    // Layer 0 (site1 + ffn boundary), layer 1 (postOnly + site2 + ffn boundary), layer 2 (attn boundary -> encoderEnd)
    try testing.expectEqual(@as(usize, 5), count(off, "tf_dsv41_mhc_pf_v1.run"));
    try testing.expectEqual(@as(usize, 5), count(off, "_finish_k"));
    try testing.expectEqual(@as(usize, 1), count(off, "_site"));
    try testing.expectEqual(@as(usize, 0), count(on, "tf_dsv41_mhc_pf_v1.run"));
    try testing.expectEqual(@as(usize, 0), count(on, "_finish_k"));
    try testing.expectEqual(@as(usize, 0), count(on, "_site"));
    try testing.expectEqual(@as(usize, 5), count(on, "tf_dsv41_mhc_pf_v1.fused"));
    try testing.expectEqual(@as(usize, 1), count(on, "tf_dsv41_mhc_pf_v1.post"));

    var plan: buffers.Plan = .{ .a = a };
    try plan.add(on);
    try testing.expect(plan.sizes.get("L.mhc.part") == null);
    try testing.expect(plan.sizes.get("L.mhc.c") == null);

    // Below pf_rows (256), falls back to legacy Triton path.
    const small = try bp.emitReplay(a, &cfg, &w, base, &layers, 128, 0, .encoder);
    try testing.expectEqual(@as(usize, 0), count(small, "tf_dsv41_mhc_pf_v1.fused"));
    try testing.expectEqual(@as(usize, 0), count(small, "tf_dsv41_mhc_pf_v1.post"));
    try testing.expectEqual(@as(usize, 5), count(small, "_finish_k"));

    // Overlap site pieces emit fused per piece when mhc_pf_fused is on.
    var ov = base;
    ov.branches = true;
    ov.pf_overlap = 2;
    ov.pf_overlap_site = true;
    const ov_calls = try bp.emitReplay(a, &cfg, &w, ov, &layers, 512, 0, .encoder);
    try testing.expectEqual(@as(usize, 0), count(ov_calls, "tf_dsv41_mhc_pf_v1.run"));
    try testing.expectEqual(@as(usize, 0), count(ov_calls, "_finish_k"));
    try testing.expectEqual(@as(usize, 8), count(ov_calls, "tf_dsv41_mhc_pf_v1.fused")); // 2 non-post + 3 boundaries * 2
}

test "mhc_split: Cut monotonicity, swapPlan, agreement digest and engages gating" {
    defer Fake.pairs = &.{};
    var prev_big: i64 = 0;
    for ([_]i64{ 512, 513, 514, 1023, 2048, 4716, 4717, 8063, 8064 }) |n| {
        const c = mhc_split.Cut.of(n);
        try testing.expect(c.valid());
        try testing.expectEqual(n, c.rows(0) + c.rows(1));
        try testing.expect(c.big() >= prev_big);
        prev_big = c.big();
        const s0 = c.swapPlan(0);
        const s1 = c.swapPlan(1);
        try testing.expectEqual(s0.count, s1.count);
        try testing.expectEqual(c.big(), s0.count);
        try testing.expectEqual(s0.send_row, s1.own_row); // rank 0 sends rank 1's exact slice
        try testing.expect(s1.send_row == 0 and s1.count >= s0.own_rows); // rank 1 sends [0, h0) at row 0
    }
    try testing.expect(mhc_split.Cut.of(8064).big() == mhc_split.Cut.of(8063).big());
    try testing.expect(mhc_split.Cut.of(4716).even());
    try testing.expect(!mhc_split.Cut.of(4717).even());

    const base: [32]u8 = @splat(0x5a);
    Fake.pairs = &.{};
    try testing.expect(mhc_split.combineAgreement(null, &Fake.get) == null);
    try testing.expectEqualSlices(u8, &base, &mhc_split.combineAgreement(base, &Fake.get).?);
    Fake.pairs = &.{.{ "TF_DSV41_MHC_PF_SPLIT", "0" }};
    try testing.expectEqualSlices(u8, &base, &mhc_split.combineAgreement(base, &Fake.get).?);
    Fake.pairs = &.{.{ "TF_DSV41_MHC_PF_SPLIT", "1" }};
    const d1 = mhc_split.combineAgreement(base, &Fake.get).?;
    const d1_nil = mhc_split.combineAgreement(null, &Fake.get).?;
    try testing.expect(!std.mem.eql(u8, &base, &d1));
    try testing.expect(!std.mem.eql(u8, &d1, &d1_nil));
    Fake.pairs = &.{.{ "TF_DSV41_MHC_PF_SPLIT", "bad" }};
    const dbad = mhc_split.combineAgreement(base, &Fake.get).?;
    try testing.expect(!std.mem.eql(u8, &d1, &dbad));

    try testing.expect(mhc_split.engages(true, 2, true, false, false, 512, 0, false, false, false, false, 5120, 4));
    try testing.expect(!mhc_split.engages(false, 2, true, false, false, 512, 0, false, false, false, false, 5120, 4));
    try testing.expect(!mhc_split.engages(true, 1, true, false, false, 512, 0, false, false, false, false, 5120, 4));
    try testing.expect(!mhc_split.engages(true, 4, true, false, false, 512, 0, false, false, false, false, 5120, 4));
    try testing.expect(!mhc_split.engages(true, 2, true, false, false, 511, 0, false, false, false, false, 5120, 4));
    try testing.expect(!mhc_split.engages(true, 2, false, false, false, 512, 0, false, false, false, false, 5120, 4));
    try testing.expect(!mhc_split.engages(true, 2, true, true, false, 512, 0, false, false, false, false, 5120, 4));
    try testing.expect(!mhc_split.engages(true, 2, true, false, false, 512, 2, false, false, false, false, 5120, 4));
    try testing.expect(!mhc_split.engages(true, 2, true, false, false, 512, 0, true, false, false, false, 5120, 4));
    try testing.expect(!mhc_split.engages(true, 2, true, false, false, 512, 0, false, false, false, true, 5120, 4));
}

fn findCall(cs: []const calls.Call, name: []const u8) ?usize {
    for (cs, 0..) |c, i| if (std.mem.eql(u8, c.name, name)) return i;
    return null;
}

test "TF_DSV41_MHC_PF_SPLIT: both-rank emission parity, zero-copy g0/g1 order, tail sync and plan coverage" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    const w = try widths(a);
    const layers = [_]u32{ 0, 1, 2 }; // layer 1 is Engram, layer 2 is kv source -> encoderEnd
    for ([_]bool{ false, true }) |fused| {
        for ([_]i64{ 512, 513 }) |n| {
            const o0: block.Options = .{
                .limit = 8192,
                .rope_rows = 8192 + 2048,
                .prefill_rows = 2048,
                .world = 2,
                .rank = 0,
                .gm_v2 = .one,
                .mhc_pf_fused = fused,
                .mhc_pf_split = true,
            };
            var o1 = o0;
            o1.rank = 1;
            const c0 = try bp.emitReplay(a, &cfg, &w, o0, &layers, n, 0, .encoder);
            const c1 = try bp.emitReplay(a, &cfg, &w, o1, &layers, n, 0, .encoder);
            // 0 full exchanges; 4 half-row swaps (L0 attn/moe, L1 attn/moe), 4 gather_out, 1 sync_tail
            try testing.expectEqual(@as(usize, 0), count(c0, "glue.exchange"));
            try testing.expectEqual(@as(usize, 4), count(c0, "glue.mhc_swap"));
            try testing.expectEqual(@as(usize, 4), count(c1, "glue.mhc_swap"));
            try testing.expectEqual(@as(usize, 4), count(c0, "glue.mhc_gather_out"));
            try testing.expectEqual(@as(usize, 4), count(c1, "glue.mhc_gather_out"));
            try testing.expectEqual(@as(usize, 1), count(c0, "glue.mhc_sync_tail"));
            try testing.expectEqual(@as(usize, 1), count(c1, "glue.mhc_sync_tail"));
            try testing.expect(findCall(c0, "glue.mhc_sync_tail").? < findCall(c0, "glue.ced_stash").?);
            // Engram _fuse_dec grid matches each rank's half
            const cut = mhc_split.Cut.of(n);
            const f0 = c0[findCall(c0, "_fuse_dec").?];
            const f1 = c1[findCall(c1, "_fuse_dec").?];
            try testing.expectEqual(cut.rows(0), f0.grid[0]);
            try testing.expectEqual(cut.rows(1), f1.grid[0]);
            // pack_pair is false when fused, true when non-fused
            const sw0 = c0[findCall(c0, "glue.mhc_swap").?];
            try testing.expectEqual(!fused, sw0.args[3].arg.b);
            if (fused) {
                // First fused call is replicated site1 (n rows); second is sharded boundary (cut.rows rows)
                var seen: usize = 0;
                for (c0, 0..) |c, idx| if (std.mem.eql(u8, c.name, "tf_dsv41_mhc_pf_v1.fused")) {
                    seen += 1;
                    if (seen == 1) try testing.expectEqual(n, c.args[16].arg.i);
                    if (seen == 2) {
                        const peer = c1[idx];
                        try testing.expectEqual(cut.rows(0), c.args[16].arg.i);
                        try testing.expectEqual(cut.rows(1), peer.args[16].arg.i);
                        // Rank 0: g0=L.part (own), g1=L.mhc.swap (peer); rank 1: g0=L.mhc.swap (peer), g1=L.part (own)
                        try testing.expectEqualStrings("L.part", c.args[2].arg.t.role.buf);
                        try testing.expectEqualStrings("L.mhc.swap", c.args[3].arg.t.role.buf);
                        try testing.expectEqualStrings("L.mhc.swap", peer.args[2].arg.t.role.buf);
                        try testing.expectEqualStrings("L.part", peer.args[3].arg.t.role.buf);
                        try testing.expectEqual(@as(i64, cut.big() * 5120 * 2), c.args[3].arg.t.offset);
                        try testing.expectEqual(@as(i64, 0), peer.args[2].arg.t.offset);
                    }
                };
            }
        }
    }
    // Whole-mode final() with head=true and split packs the last MoE swap and gathers w.out.
    const whole_o: block.Options = .{
        .limit = 8192,
        .rope_rows = 8192 + 2048,
        .prefill_rows = 2048,
        .world = 2,
        .rank = 0,
        .gm_v2 = .one,
        .mhc_pf_fused = true,
        .mhc_pf_split = true,
    };
    const w0 = try bp.emitPrefill(a, &cfg, &w, whole_o, &[_]u32{ 0, 1 }, 513, 0, true);
    try testing.expectEqual(@as(usize, 4), count(w0, "glue.mhc_swap"));
    try testing.expectEqual(@as(usize, 4), count(w0, "glue.mhc_gather_out")); // 3 sharded sites + final
    try testing.expectEqual(@as(usize, 0), count(w0, "glue.mhc_sync_tail"));
    var last_sw: usize = 0;
    for (w0, 0..) |c, i| if (std.mem.eql(u8, c.name, "glue.mhc_swap")) {
        last_sw = i;
    };
    try testing.expect(w0[last_sw].args[3].arg.b); // packed for Triton final()
    // Plan at 4096 + 511 + 255 covers every role needed by 4095, 513, 511, 255.
    var plan_o = whole_o;
    plan_o.prefill_rows = 4096;
    plan_o.pf4k = true;
    var plan: buffers.Plan = .{ .a = a };
    for ([_]i64{ 4096, 511, 255 }) |sz| {
        try plan.add(try bp.emitReplay(a, &cfg, &w, plan_o, &layers, sz, 0, .encoder));
    }
    for ([_]i64{ 4095, 513, 512, 511, 255 }) |sz| {
        var need: buffers.Plan = .{ .a = a };
        try need.add(try bp.emitReplay(a, &cfg, &w, plan_o, &layers, sz, 0, .encoder));
        for (need.sizes.keys(), need.sizes.values()) |k, v| {
            const have = plan.sizes.get(k) orelse 0;
            try testing.expect(have >= v);
        }
    }
}

test "TF_DSV41_MHC_PF_SPLIT: from the first half exchange to the tail's, no call reads the other rank's rows" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    const w = try widths(a);
    const layers = [_]u32{ 0, 1, 2 }; // layer 1 is Engram: its fusion reads the streams between two sites
    for ([_]bool{ false, true }) |fuse_cuda| for ([_]bool{ false, true }) |fused| for ([_]u32{ 0, 1 }) |rank| for ([_]i64{ 512, 2047, 2048 }) |n| {
        const o: block.Options = .{
            .limit = 8192,
            .rope_rows = 8192 + 2048,
            .prefill_rows = 2048,
            .world = 2,
            .rank = rank,
            .gm_v2 = .one,
            .image_keep = true,
            .cuda_fuse_dec = fuse_cuda,
            .mhc_pf_fused = fused,
            .mhc_pf_split = true,
        };
        const cs = try bp.emitReplay(a, &cfg, &w, o, &layers, n, 0, .encoder);
        const mine = mhc_split.Cut.of(n).mine(rank);
        var active = false;
        var seen: usize = 0;
        var fusions: usize = 0;
        for (cs) |c| {
            if (std.mem.eql(u8, c.name, "glue.mhc_sync_tail")) {
                active = false;
                continue;
            }
            if (active) for (c.args) |x| {
                if (x.arg != .t or x.arg.t.role != .buf) continue;
                const t = x.arg.t;
                const r = t.role.buf;
                if (!std.mem.startsWith(u8, r, "w.x") and !std.mem.startsWith(u8, r, "w.c0.") and !std.mem.startsWith(u8, r, "w.c1.") and !std.mem.eql(u8, r, "w.engram.keep")) continue;
                if (std.mem.eql(u8, c.name, "glue.image_keep")) continue; // writes the mask, every row's
                const row = t.stride[0] * bp.size(t.dt);
                try testing.expectEqual(mine[0] * row, t.offset);
                try testing.expectEqual(mine[1] - mine[0], t.shape[0]);
                seen += 1;
            };
            if (std.mem.eql(u8, c.name, if (fuse_cuda) "tf_dsv41_glue_v1.engram_fuse_dec" else "_fuse_dec")) {
                try testing.expect(active);
                fusions += 1;
                for (c.args) |x| if (x.arg == .t and x.arg.t.role == .buf and std.mem.eql(u8, x.arg.t.role.buf, "L.engram.kv")) {
                    try testing.expectEqual(mine[0] * x.arg.t.stride[0] * 2, x.arg.t.offset);
                    try testing.expectEqual(mine[1] - mine[0], x.arg.t.shape[0]);
                };
            }
            if (std.mem.eql(u8, c.name, "glue.mhc_swap")) active = true;
        }
        try testing.expect(seen >= 4 * 4);
        try testing.expectEqual(@as(usize, 1), fusions);
        try testing.expect(!active);
    };
}

test "TF_DSV41_MHC_PF_SPLIT with TF_DSV41_MHC_SITE_ROWS: a half in row pieces, every row once and where the whole half has it" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    const w = try widths(a);
    const layers = [_]u32{ 0, 1, 2 };
    // rows of the piece, and into how many pieces of about 512 each half goes: ceil(larger half / 512)
    for ([_][2]i64{ .{ 1024, 1 }, .{ 1025, 2 }, .{ 2047, 2 }, .{ 2048, 2 } }) |c| for ([_]u32{ 0, 1 }) |rank| {
        const n = c[0];
        const k: usize = @intCast(c[1]);
        var o: block.Options = .{ .limit = 8192, .rope_rows = 8192 + 2048, .prefill_rows = 2048, .world = 2, .rank = rank, .gm_v2 = .one, .image_keep = true, .mhc_pf_split = true };
        const whole = try bp.emitReplay(a, &cfg, &w, o, &layers, n, 0, .encoder);
        o.mhc_site_rows = 512;
        const cut = try bp.emitReplay(a, &cfg, &w, o, &layers, n, 0, .encoder);
        const m = mhc_split.Cut.of(n).rows(rank);
        var at: usize = 0;
        var i: usize = 0;
        var in_pieces: usize = 0;
        var active = false;
        while (i < whole.len) {
            const x = whole[i];
            active = (active or std.mem.eql(u8, x.name, "glue.mhc_swap")) and !std.mem.eql(u8, x.name, "glue.mhc_sync_tail");
            // a mixed half: the site's kernel and its finish; layer 0's first site is whole and stands before the first exchange
            if (!active or !std.mem.eql(u8, x.name, "tf_dsv41_mhc_pf_v1.run")) {
                // the first site is no boundary: one piece either way
                try testing.expectEqualStrings(x.name, cut[at].name);
                at += 1;
                i += 1;
                continue;
            }
            try testing.expectEqualStrings("_finish_k", whole[i + 1].name);
            // the site behind Engram's rows has no post before it (site2): as in a whole segment it stays one piece
            const boundary = x.args[x.args.len - 1].arg.i == @backingInt(@import("block_moe.zig").Mode.boundary);
            var row: i64 = 0;
            for (0..if (boundary) k else 1) |_| {
                var q: i64 = 0;
                for (cut[at].args, x.args) |y, z| if (z.arg == .i and z.arg.i == m) {
                    q = y.arg.i;
                };
                try testing.expect(q >= 256);
                for (0..2) |j| {
                    try testing.expectEqualStrings(whole[i + j].name, cut[at + j].name);
                    for (cut[at + j].args, whole[i + j].args) |y, z| {
                        if (z.arg != .t) continue;
                        const u = z.arg.t;
                        const v = y.arg.t;
                        try testing.expectEqualDeep(u.role, v.role);
                        try testing.expectEqualSlices(i64, u.stride, v.stride);
                        const dim = std.mem.indexOfScalar(i64, u.shape, m) orelse {
                            try testing.expectEqualDeep(u, v); // a weight
                            continue;
                        };
                        try testing.expectEqual(q, v.shape[dim]);
                        try testing.expectEqual(u.offset + row * u.stride[dim] * bp.size(u.dt), v.offset);
                    }
                }
                row += q;
                at += 2;
            }
            try testing.expectEqual(m, row);
            in_pieces += @intFromBool(boundary);
            i += 2;
        }
        try testing.expectEqual(cut.len, at);
        // layer 0's experts' site, layer 1's, layer 2's attention's, where the encoder ends
        try testing.expectEqual(@as(usize, 3), in_pieces);
    };
}

fn reads(c: calls.Call, role: []const u8) bool {
    for (c.args) |x| if (x.arg == .t and x.arg.t.role == .buf and std.mem.eql(u8, x.arg.t.role.buf, role)) return true;
    return false;
}

test "TF_DSV41_PF_ATTN_OWN: own rows projected where the site left them, the results gathered, the sources untouched" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    const w = try widths(a);
    // 1 Engram; 2 a KV and index source; 3 reads the index it left; 20 the encoder's last, whose input CED stashes
    const layers = [_]u32{ 0, 1, 2, 3, 20 };
    for ([_]i64{ 512, 513, 2048 }) |n| {
        var sizes: [2]std.ArrayList(i64) = @splat(.empty);
        for ([_]u32{ 0, 1 }) |rank| {
            var o: block.Options = .{ .limit = 8192, .rope_rows = 8192 + 2048, .prefill_rows = 2048, .world = 2, .rank = rank, .gm_v2 = .one, .mhc_pf_fused = true, .mhc_pf_split = true };
            const off = try bp.emitReplay(a, &cfg, &w, o, &layers, n, 0, .encoder);
            o.pf_attn_own = true;
            const on = try bp.emitReplay(a, &cfg, &w, o, &layers, n, 0, .encoder);
            const m = mhc_split.Cut.of(n).rows(rank);
            // layers 1 and 3 change: each gathers the query latents and the keys in place of its 5,120-wide input
            try testing.expectEqual(count(off, "glue.mhc_gather_out") - 2, count(on, "glue.mhc_gather_out"));
            try testing.expectEqual(@as(usize, 0), count(off, "glue.own_gather"));
            try testing.expectEqual(@as(usize, 4), count(on, "glue.own_gather"));
            try testing.expectEqual(off.len + 2, on.len);
            // "w.out" is read only while it holds every row of the site before: a split site without its gather leaves it stale
            var stale = false;
            var grids: std.ArrayList(i64) = .empty;
            for (on, 0..) |c, i| {
                if (std.mem.eql(u8, c.name, "tf_dsv41_mhc_pf_v1.fused")) {
                    const split = c.args[16].arg.i != n;
                    stale = split and !std.mem.eql(u8, on[i + 1].name, "glue.mhc_gather_out");
                } else if (stale) try testing.expect(!reads(c, "w.out"));
                if (std.mem.eql(u8, c.name, "_rms2")) try grids.append(a, c.grid[0]);
                if (std.mem.eql(u8, c.name, "glue.own_gather")) try sizes[rank].appendSlice(a, c.args[0].arg.t.shape);
            }
            try testing.expectEqualSlices(i64, &.{ n, m, n, m }, grids.items); // layer 20 ends before its norms
            // the same launches by name around the gathers: no other kernel takes the smaller row count
            var x: usize = 0;
            for (off) |c| {
                if (std.mem.eql(u8, c.name, "glue.mhc_gather_out")) continue;
                while (std.mem.eql(u8, on[x].name, "glue.mhc_gather_out") or std.mem.eql(u8, on[x].name, "glue.own_gather")) x += 1;
                try testing.expectEqualStrings(c.name, on[x].name);
                x += 1;
            }
            // what the rest of a layer reads is the same call
            for ([_][]const u8{ "_kv_store", "_rope" }) |name| try testing.expectEqualDeep(off[findCall(off, name).?], on[findCall(on, name).?]);
        }
        try testing.expectEqualSlices(i64, sizes[0].items, sizes[1].items); // both ranks send alike
    }
    // under the split's rows the switch changes nothing, and the server's plan holds every role between its sizes
    var o: block.Options = .{ .limit = 8192, .rope_rows = 8192 + 2048, .prefill_rows = 2048, .world = 2, .rank = 1, .gm_v2 = .one, .mhc_pf_fused = true, .mhc_pf_split = true };
    const off = try bp.emitReplay(a, &cfg, &w, o, &layers, 511, 0, .encoder);
    o.pf_attn_own = true;
    try testing.expectEqualDeep(off, try bp.emitReplay(a, &cfg, &w, o, &layers, 511, 0, .encoder));
    var plan: buffers.Plan = .{ .a = a };
    for ([_]i64{ 2048, 511, 255 }) |sz| try plan.add(try bp.emitReplay(a, &cfg, &w, o, &layers, sz, 0, .encoder));
    for ([_]i64{ 2047, 513, 512 }) |sz| {
        var need: buffers.Plan = .{ .a = a };
        try need.add(try bp.emitReplay(a, &cfg, &w, o, &layers, sz, 0, .encoder));
        for (need.sizes.keys(), need.sizes.values()) |k, v| try testing.expect((plan.sizes.get(k) orelse 0) >= v);
    }
}

test "TF_DSV41_ROUTER_OWN: each rank routes its half where the site left it, at its own positions; the rest of a segment is the same" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    const w = try widths(a);
    const layers = [_]u32{ 0, 1, 2, 3, 20 };
    const guard = @import("cuda_non_bos_guard.zig");
    for ([_]i64{ 512, 513, 1151, 2047, 2048 }) |n| for ([_]bool{ false, true }) |guarded| {
        var sizes: [2]std.ArrayList(i64) = @splat(.empty);
        for ([_]u32{ 0, 1 }) |rank| {
            var o: block.Options = .{ .limit = 8192, .rope_rows = 8192 + 2048, .prefill_rows = 2048, .world = 2, .rank = rank, .gm_v2 = .one, .mhc_pf_fused = true, .mhc_pf_split = true, .pf_attn_own = true, .r1 = true, .non_bos_guard = guarded };
            const off = try bp.emitReplay(a, &cfg, &w, o, &layers, n, 0, .encoder);
            o.pf_router_own = true;
            const on = try bp.emitReplay(a, &cfg, &w, o, &layers, n, 0, .encoder);
            try testing.expectEqual(off.len, on.len);
            const cut = mhc_split.Cut.of(n);
            const lo = cut.mine(rank)[0];
            const m = cut.rows(rank);
            var routes: usize = 0;
            var i: usize = 0;
            while (i < off.len) : (i += 1) {
                // off: gather, route; on: route, gather
                if (!std.mem.startsWith(u8, on[i].name, "tf_dsv41_router_gemv_v2.")) {
                    try testing.expectEqualDeep(off[i], on[i]);
                    continue;
                }
                const r = on[i];
                const was = off[i + 1];
                const g = on[i + 1];
                try testing.expectEqualStrings(was.name, r.name);
                try testing.expectEqualStrings("glue.mhc_gather_out", off[i].name);
                try testing.expectEqualStrings("glue.mhc_gather_out", g.name);
                try testing.expectEqualDeep(off[i].args, g.args[0..4]);
                // the input is what the gather sends of it, the routes' home is what it takes along, and they land where the router wrote
                try testing.expectEqualStrings(g.args[0].arg.t.role.buf, r.args[0].arg.t.role.buf);
                try testing.expectEqualSlices(i64, &.{ m, cfg.hidden }, r.args[0].arg.t.shape);
                for ([_]usize{ 3, 4 }) |k| {
                    try testing.expectEqualStrings(g.args[4].arg.t.role.buf, r.args[k].arg.t.role.buf);
                    try testing.expectEqualDeep(was.args[k].arg, g.args[k + 2].arg);
                    try testing.expectEqual(m, r.args[k].arg.t.shape[0]);
                }
                const slots = was.args[8].arg.i;
                try testing.expectEqual(@as(i64, 0), r.args[3].arg.t.offset);
                try testing.expectEqual(cut.big() * slots * 4, r.args[4].arg.t.offset);
                // gate, bias and every setting of the launch as before
                for ([_]usize{ 1, 2 }) |k| try testing.expectEqualDeep(was.args[k], r.args[k]);
                for (7..20) |k| try testing.expectEqualDeep(was.args[k], r.args[k]);
                if (std.mem.endsWith(u8, r.name, ".route_guard")) {
                    const p = r.args[guard.position_arg].arg.t;
                    try testing.expectEqualStrings(was.args[guard.position_arg].arg.t.role.buf, p.role.buf);
                    try testing.expectEqual(lo * 8, p.offset);
                    try testing.expectEqual(m, p.shape[0]);
                }
                try sizes[rank].appendSlice(a, g.args[4].arg.t.shape);
                routes += 1;
                i += 1;
            }
            try testing.expectEqual(layers.len - 1, routes);
            try testing.expectEqual(if (guarded) count(off, "tf_dsv41_router_gemv_v2.route_guard") else 0, count(on, "tf_dsv41_router_gemv_v2.route_guard"));
        }
        try testing.expectEqualSlices(i64, sizes[0].items, sizes[1].items); // both ranks send alike
    };
    // rows that are not split, and a prompt with pictures (two biases): nothing changes
    var o: block.Options = .{ .limit = 8192, .rope_rows = 8192 + 2048, .prefill_rows = 2048, .world = 2, .rank = 1, .gm_v2 = .one, .mhc_pf_fused = true, .mhc_pf_split = true };
    for ([_][2]i64{ .{ 511, 0 }, .{ 2048, 700 } }) |c| {
        o.image_rows = c[1];
        o.pf_router_own = false;
        const off = try bp.emitReplay(a, &cfg, &w, o, &layers, c[0], 0, .encoder);
        o.pf_router_own = true;
        try testing.expectEqualDeep(off, try bp.emitReplay(a, &cfg, &w, o, &layers, c[0], 0, .encoder));
    }
}

/// Two ranks' memories of one layout, host bytes standing for device memory: a gather reads the peer's at the same place.
const Pair = struct {
    const Collective = @import("tp").collective.Collective;
    const cuda = @import("cuda");
    var mem: [2][]align(16) u8 = undefined;
    ranks: [2]u32 = .{ 0, 1 },
    vt: Collective.VTable = undefined,

    fn rankOf(p: *anyopaque) u32 {
        return @as(*const u32, @ptrCast(@alignCast(p))).*;
    }
    fn worldOf(_: *anyopaque) u32 {
        return 2;
    }
    fn inside(at: u64, bytes: usize, rank: usize) ![]u8 {
        const o = at -% @intFromPtr(mem[rank].ptr);
        if (o > mem[rank].len or bytes > mem[rank].len - o) return error.Invalid;
        return mem[rank][@intCast(o)..][0..bytes];
    }
    fn gather(p: *anyopaque, send: u64, recv: u64, n: usize, t: @import("tp").collective.DType, _: cuda.abi.Stream) @import("tp").collective.Error!void {
        const me = rankOf(p);
        const bytes = n * t.size();
        for (0..2) |r| {
            const src = inside(send - @intFromPtr(mem[me].ptr) + @intFromPtr(mem[r].ptr), bytes, r) catch return error.Invalid;
            @memmove(inside(recv + r * bytes, bytes, me) catch return error.Invalid, src);
        }
    }
    fn copy(dst: cuda.abi.DevicePtr, src: cuda.abi.DevicePtr, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        for (0..2) |r| if (inside(dst, n, r)) |to| {
            @memmove(to, inside(src, n, r) catch return 1);
            return 0;
        } else |_| {};
        return 1;
    }
};

test "TF_DSV41_ROUTER_OWN: the gather leaves every row's input, picks and weights at its place on both ranks, and nothing past them" {
    const run = @import("run.zig");
    const glue = @import("mhc_split_glue.zig");
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const D: i64 = 40; // wide enough that a landing buffer of inputs holds the routes, as 5,120 is
    const S: i64 = 7;
    for ([_]i64{ 512, 513, 1151 }) |n| {
        const cut = mhc_split.Cut.of(n);
        const big = cut.big();
        const names = [_][]const u8{ "out_s", "out", "tmp", "routes", "pick", "wts" };
        const sizes = [_]i64{ big * D * 2, n * D * 2, 2 * big * D * 2, 2 * big * S * 4, n * S * 4, n * S * 4 };
        var at: [names.len]usize = undefined;
        var end: usize = 0;
        for (sizes, &at) |z, *o| {
            o.* = end;
            end = std.mem.alignForward(usize, end + @as(usize, @intCast(z)) + 64, 16); // 64 bytes nobody may write behind each
        }
        for (&Pair.mem) |*m| {
            m.* = try a.alignedAlloc(u8, .@"16", end);
            @memset(m.*, 0xAA);
        }
        const input = struct {
            fn at_(row: i64, col: i64) u16 {
                return @truncate(@as(u64, @intCast(row * 211 + col)));
            }
        }.at_;
        // what each rank's site and router leave: its own rows, from the front of its buffers
        for (0..2) |r| {
            const m = Pair.mem[r];
            const lo = cut.mine(@intCast(r))[0];
            for (0..@intCast(cut.rows(@intCast(r)))) |i| {
                const row = lo + @as(i64, @intCast(i));
                for (0..D) |c| std.mem.writeInt(u16, m[at[0] + (i * D + c) * 2 ..][0..2], input(row, @intCast(c)), .little);
                for (0..S) |c| {
                    std.mem.writeInt(i32, m[at[3] + (i * S + c) * 4 ..][0..4], @intCast(row * 8 + @as(i64, @intCast(c))), .little);
                    std.mem.writeInt(i32, m[at[3] + (@as(usize, @intCast(big * S)) + i * S + c) * 4 ..][0..4], @intCast(-(row * 8 + @as(i64, @intCast(c))) - 1), .little);
                }
            }
        }
        var d = @import("load_mock.zig").init();
        d.api.cuMemcpyDtoDAsync_v2 = Pair.copy;
        var p: Pair = .{};
        p.vt.rank = Pair.rankOf;
        p.vt.world = Pair.worldOf;
        p.vt.all_gather = Pair.gather;
        const t = struct {
            fn of(name: []const u8, dt: calls.Dt, shape: []const i64, stride: []const i64) calls.Named {
                return .{ .arg = .{ .t = .{ .role = .{ .buf = name }, .dt = dt, .shape = shape, .stride = stride } } };
            }
        }.of;
        const args = [_]calls.Named{
            t("out_s", .bf16, &.{ big, D }, &.{ D, 1 }),
            t("out", .bf16, &.{ n, D }, &.{ D, 1 }),
            if (cut.even()) .{ .arg = .{ .t = .{ .role = .empty, .dt = .bf16, .shape = &.{0}, .stride = &.{1} } } } else t("tmp", .bf16, &.{ 2, big, D }, &.{ big * D, D, 1 }),
            .{ .arg = .{ .i = cut.h0 } },
            t("routes", .i32, &.{ 2, big, S }, &.{ big * S, S, 1 }),
            t("pick", .i32, &.{ n, S }, &.{ S, 1 }),
            t("wts", .f32, &.{ n, S }, &.{ S, 1 }),
        };
        for (0..2) |r| {
            var rn: run.Runner = .{ .gpa = a, .d = &d, .stream = .{ .d = &d, .handle = null }, .kernels = undefined, .triton = undefined, .weights = undefined };
            for (names, at) |name, o| try rn.addrs.put(a, name, @intFromPtr(Pair.mem[r].ptr) + o);
            var f: @import("forward.zig").Forward = undefined;
            f.comm = .{ .ptr = &p.ranks[r], .vtable = &p.vt };
            try glue.gatherOut(&f, &rn, &.{ .triton = false, .glue = true, .name = "glue.mhc_gather_out", .args = &args });
        }
        for (Pair.mem) |m| {
            for (0..@intCast(n)) |row| {
                for (0..D) |c| try testing.expectEqual(input(@intCast(row), @intCast(c)), std.mem.readInt(u16, m[at[1] + (row * D + c) * 2 ..][0..2], .little));
                for (0..S) |c| {
                    const v: i32 = @intCast(row * 8 + c);
                    try testing.expectEqual(v, std.mem.readInt(i32, m[at[4] + (row * S + c) * 4 ..][0..4], .little));
                    try testing.expectEqual(-v - 1, std.mem.readInt(i32, m[at[5] + (row * S + c) * 4 ..][0..4], .little));
                }
            }
            for (sizes, at) |z, o| for (m[o + @as(usize, @intCast(z)) ..][0..64]) |b| try testing.expectEqual(@as(u8, 0xAA), b);
        }
    }
}
