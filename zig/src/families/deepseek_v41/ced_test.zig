//! Host tests of CED replay's programs (TF_DSV41_PREFILL=replay): encoder pass + decoder pass == the full segment.
const std = @import("std");
const testing = std.testing;
const calls = @import("block_calls.zig");
const block = @import("block.zig");
const bp = @import("block_prefill.zig");
const check = @import("calls_check.zig");
const ced = @import("ced.zig");
const Config = @import("config.zig").Config;
const dspark_emit = @import("dspark_emit.zig");
const buffers = @import("buffers.zig");
const fwd = @import("forward.zig");
const fp = @import("forward_prefill.zig");

test {
    _ = ced;
    _ = @import("forward_score.zig");
}

const limit: i64 = 4096;

fn widths(a: std.mem.Allocator) !block.Widths {
    var w: block.Widths = .{};
    try check.parseDense(a, &w, @embedFile("fixtures/dense-k2.txt"));
    try check.parseExperts(a, &w, @embedFile("fixtures/expert-k2.txt"));
    for (0..40) |L| try w.gm.put(a, @intCast(L), .{ (1 << 3) | (1 << 4), (1 << 3) | (1 << 4) });
    return w;
}

fn poolOf(split: bool) block.Pool {
    const pages = @divExact(limit, block.Pool.page);
    return .{ .comp_pages = if (split) @divExact(pages, 2) + 2 else pages + 1, .ik_pages = pages + 1, .pts = pages, .split = split };
}

fn roleOf(x: calls.Arg) []const u8 {
    return switch (x) {
        .t => |t| switch (t.role) {
            .buf => |b| b,
            .weight => |w| w,
            .empty => "",
        },
        else => "",
    };
}

fn named(c: calls.Call, name: []const u8) ?calls.Arg {
    for (c.args) |x| if (std.mem.eql(u8, x.name, name)) return x.arg;
    return null;
}

/// The same launch on the same roles (names and every tensor's role).
fn same(x: calls.Call, y: calls.Call) bool {
    if (!std.mem.eql(u8, x.name, y.name) or x.args.len != y.args.len) return false;
    for (x.args, y.args) |p, q| if (!std.mem.eql(u8, roleOf(p.arg), roleOf(q.arg))) return false;
    return true;
}

/// The first index at or after `from` where `needle` occurs in `hay`.
fn find(hay: []const calls.Call, from: usize, needle: []const calls.Call) ?usize {
    var i = from;
    outer: while (i + needle.len <= hay.len) : (i += 1) {
        for (needle, 0..) |c, j| if (!same(c, hay[i + j])) continue :outer;
        return i;
    }
    return null;
}

test "CED: the encoder pass + the decoder pass are the whole segment's calls, layer 20's compressor at the encoder's end" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    var w = try widths(a);
    const d = try ced.decoderStart(&cfg);
    // the fixture's layers (0-24): the encoder 0 .. 20, the decoder 20 .. 24
    var layers: [25]u32 = undefined;
    for (&layers, 0..) |*l, i| l.* = @intCast(i);
    const enc_layers = layers[0 .. d + 1];
    const dec_layers = layers[d..];
    // short segments, split boundaries, top-k, replay rows; contiguous, pooled and split KV; R0 = 0 and past it
    for ([_]?block.Pool{ null, poolOf(false), poolOf(true) }) |pool| for ([_]i64{ 12, 30, 64, 100, ced.keep }) |n| for ([_]i64{ 0, 1000 }) |start| {
        var o: block.Options = .{ .limit = limit, .rope_rows = limit + 2048 };
        o.pool = pool;
        const whole = try bp.emitPrefill(a, &cfg, &w, o, &layers, n, start, false);
        const enc = try bp.emitReplay(a, &cfg, &w, o, enc_layers, n, start, .encoder);
        const dec = try bp.emitReplay(a, &cfg, &w, o, dec_layers, n, start, .decoder);
        // the encoder: the whole segment's calls through layer 20's attention site, then its compressor, the stash
        const stash = enc[enc.len - 1];
        try testing.expectEqualStrings("glue.ced_stash", stash.name);
        // the common prefix (layer 20's site included), the compressor's projection, then _compress's calls
        var c0: usize = 0;
        while (c0 < enc.len and c0 < whole.len and same(enc[c0], whole[c0])) c0 += 1;
        const proj_end = for (enc[c0..], c0..) |c, i| {
            if (std.mem.eql(u8, c.name, "glue.proj")) break i + 1;
        } else return error.TestNoProjection;
        const prefix = enc[0..c0];
        const comp_proj = enc[c0..proj_end];
        const comp = enc[proj_end .. enc.len - 1];
        try testing.expect(comp_proj.len >= 3 and comp.len >= 4);
        try testing.expect(std.mem.indexOf(u8, roleOf(comp_proj[0].args[1].arg), "L20.attn.comp_wkv") != null);
        // the whole segment without the compressor's two runs is the decoder pass after its two glue steps
        const rest = whole[prefix.len..];
        const ip = find(rest, 0, comp_proj) orelse return error.TestNoProjection;
        const ic = find(rest, ip + comp_proj.len, comp) orelse return error.TestNoCompressor;
        var left: std.ArrayList(calls.Call) = .empty;
        try left.appendSlice(a, rest[0..ip]);
        try left.appendSlice(a, rest[ip + comp_proj.len .. ic]);
        try left.appendSlice(a, rest[ic + comp.len ..]);
        try testing.expectEqualStrings("glue.positions", dec[0].name);
        try testing.expectEqualStrings("glue.ced_load", dec[1].name);
        try testing.expectEqual(left.items.len, dec.len - 2);
        for (left.items, dec[2..]) |x, y| try testing.expectEqualStrings(x.name, y.name);
        // windows from R0 = the pass's start
        try testing.expectEqual(@as(usize, 4), dec[0].args.len);
        try testing.expectEqual(start, dec[0].args[3].arg.i);
        // the stash: the encoder's streams / normed input / current coefficients into the ring, the decoder's set 0
        try testing.expectEqualStrings("w.out", roleOf(stash.args[1].arg));
        for (ced.roles, 5..) |role, j| {
            try testing.expectEqualStrings(role, roleOf(stash.args[j].arg));
            try testing.expectEqual(@as(i64, ced.ring), stash.args[j].arg.t.shape[0]);
            try testing.expectEqualStrings(role, roleOf(dec[1].args[j].arg));
        }
        try testing.expectEqualStrings("w.x0", roleOf(dec[1].args[0].arg));
        try testing.expectEqualStrings("w.c0.pre", roleOf(dec[1].args[2].arg));
        for (stash.args[0..5], dec[1].args[0..5]) |x, y| {
            try testing.expectEqual(n, x.arg.t.shape[0]);
            try testing.expectEqual(n, y.arg.t.shape[0]);
        }
        // No repeated compressor: short CUDA boundaries use a spare; the wide site owns all four streams.
        var boundaries: usize = 0;
        for (dec) |c| {
            for (c.args) |x| if (x.arg == .t and x.arg.t.role == .weight) try testing.expect(std.mem.indexOf(u8, x.arg.t.role.weight, "comp_wkv") == null);
            if (std.mem.eql(u8, c.name, "_site") and named(c, "POST_ON").?.b) {
                try testing.expectEqualStrings(roleOf(named(c, "X").?), roleOf(named(c, "XOUT").?));
                try testing.expect(!named(c, "SPLIT").?.b);
                boundaries += 1;
            }
            if (std.mem.eql(u8, c.name, "tf_dsv41_mhc_cuda_v1.run") and c.args[2].arg.t.role != .empty) {
                const same_streams = std.mem.eql(u8, roleOf(c.args[0].arg), roleOf(c.args[1].arg));
                try testing.expectEqual(c.args[19].arg.i != 0, same_streams);
                boundaries += 1;
            }
            if (std.mem.eql(u8, c.name, "_fused")) try testing.expectEqualStrings("w.lo", roleOf(named(c, "LO").?));
        }
        try testing.expect(boundaries >= 2 * dec_layers.len - 1);
    };
}

test "scored prompt: the decoder replay's own calls, each row's window its true 128 positions, then the head" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    var w = try widths(a);
    const layers = [_]u32{ 20, 21, 22, 23, 24 };
    for ([_]?block.Pool{ poolOf(false), poolOf(true) }) |pool| for ([_]i64{ 12, 64, ced.keep }) |n| for ([_]i64{ 0, 1000 }) |start| {
        var o: block.Options = .{ .limit = limit, .rope_rows = limit + 2048 };
        o.pool = pool;
        const dec = try bp.emitReplay(a, &cfg, &w, o, &layers, n, start, .decoder);
        const got = try @import("forward_score.zig").emit(a, &cfg, &w, o, &layers, n, start);
        const whole = try bp.emitPrefill(a, &cfg, &w, o, &layers, n, start, true);
        try testing.expectEqualStrings("glue.positions", got[0].name);
        try testing.expectEqual(@as(usize, 3), got[0].args.len); // no fourth: a window reaches back 127 rows, not to R0
        for (dec[1..], got[1..dec.len]) |x, y| try testing.expect(same(x, y));
        // behind the replay: the calls the whole segment ends with, the head and the served logits' rounding last
        const end = got[dec.len..];
        try testing.expect(end.len >= 3);
        for (whole[whole.len - end.len ..], end) |x, y| {
            try testing.expectEqualStrings(x.name, y.name);
            for (x.args, y.args) |p, q| {
                // the whole segment's layer 20 site took one turn of the two coefficient sets more
                const r = [2][]const u8{ roleOf(p.arg), roleOf(q.arg) };
                if (std.mem.startsWith(u8, r[0], "w.c") and std.mem.startsWith(u8, r[1], "w.c")) {
                    if (r[0].len == r[1].len and std.mem.eql(u8, r[0][4..], r[1][4..])) continue;
                }
                try testing.expectEqualStrings(r[0], r[1]);
            }
        }
        var heads: usize = 0;
        for (end) |c| for (c.args) |x| {
            if (std.mem.eql(u8, roleOf(x.arg), "w.logits") and !std.mem.eql(u8, c.name, "glue.kit_logits")) heads += 1;
        };
        try testing.expectEqual(@as(usize, 1), heads);
        for (dec) |c| for (c.args) |x| try testing.expect(!std.mem.eql(u8, roleOf(x.arg), "w.logits"));
    };
}

test "scored prompt: its segments bring every entering row to both ranks, and never run as a group" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    const w = try widths(a);
    const score = @import("forward_score.zig");
    const group = @import("forward_prefill_group.zig");
    const lim: i64 = 131072;
    const pages = @divExact(lim, block.Pool.page);
    const count = struct {
        fn of(cs: []const calls.Call, name: []const u8) usize {
            var n: usize = 0;
            for (cs) |c| n += @intFromBool(std.mem.eql(u8, c.name, name));
            return n;
        }
    }.of;
    for ([_]u32{ 0, 1 }) |rank| for ([_]bool{ false, true }) |fused| {
        const o: block.Options = .{ .world = 2, .rank = rank, .gm_v2 = .one, .limit = lim, .rope_rows = lim, .taps = true, .stream_rb = 2, .mhc_pf_split = true, .mhc_pf_fused = fused, .pf_attn_own = true, .pool = .{ .comp_pages = pages + 1, .ik_pages = pages + 1, .pts = pages, .split = false } };
        var state: fp.State = .{ .mode = .replay, .scores = true, .group = 4 };
        var f = hostForward(a, &cfg, &w, o, &state);
        const layers = try f.backbone(a);
        const enc = try fp.encoderLayers(&f, layers);
        var p: buffers.Plan = .{ .a = a };
        try fp.planPrograms(&f, &p, 2048, layers);
        for ([_]i64{ 2048, 2047, 1040, 624, 512, 511, 17 }) |n| for ([_]i64{ 0, 2048, 120000 }) |start| {
            var ta = std.heap.ArenaAllocator.init(testing.allocator);
            defer ta.deinit();
            const b = ta.allocator();
            const got = try bp.emitReplay(b, &cfg, &w, score.segmentOptions(o), enc, n, start, .encoder);
            // the served segment hands the other rank 128 rows only; a scored one has mixed them all itself
            const served = try bp.emitReplay(b, &cfg, &w, o, enc, n, start, .encoder);
            try testing.expectEqual(@as(usize, if (n >= 512) 1 else 0), count(served, "glue.mhc_sync_tail"));
            for ([_][]const u8{ "glue.mhc_sync_tail", "glue.mhc_swap", "glue.mhc_gather_out" }) |name| try testing.expectEqual(@as(usize, 0), count(got, name));
            try testing.expectEqualStrings("glue.ced_stash", got[got.len - 1].name);
            // nothing checks a buffer's end at run time: every role of it is planned at its size
            var need: buffers.Plan = .{ .a = b };
            try need.add(got);
            for (need.sizes.keys(), need.sizes.values()) |role, bytes| {
                errdefer std.debug.print("{s}: {d} bytes, planned {d} ({d} rows at {d})\n", .{ role, bytes, p.sizes.get(role) orelse 0, n, start });
                try testing.expect((p.sizes.get(role) orelse 0) >= bytes);
            }
        };
        // a group's rows would pass unscored
        state.ws_ok = true;
        try testing.expect(group.wants(&f, 8192) and group.next(&f, 8192) != null);
        var pass: score.Pass = undefined;
        state.score = &pass;
        try testing.expect(!group.wants(&f, 8192) and group.next(&f, 8192) == null);
    };
}

test "CED: the decoder pass needs the decoder's first layer first, the encoder ends on a kv source" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    var w = try widths(a);
    const o: block.Options = .{ .limit = limit, .rope_rows = limit + 2048 };
    // an encoder pass ending on a layer that is not a kv source has no compressor to run
    try testing.expectError(error.Unsupported, bp.emitReplay(a, &cfg, &w, o, &.{ 0, 1, 2, 3 }, 40, 0, .encoder));
    try testing.expectError(error.Unsupported, bp.emitReplay(a, &cfg, &w, o, &.{}, 40, 0, .decoder));
}

test "CED: the decoder pass emits for every tail shape up to the served 1M limit (pooled and split KV)" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const cfg: Config = .{};
    var w = try widths(arena.allocator());
    const big: i64 = 1 << 20;
    const pages = @divExact(big, block.Pool.page);
    var layers: [40]u32 = undefined;
    for (&layers, 0..) |*l, i| l.* = @intCast(i);
    const dec = layers[try ced.decoderStart(&cfg)..];
    for ([_]bool{ false, true }) |split| {
        var o: block.Options = .{ .limit = big, .rope_rows = big + 2048, .index_budget = 64 << 20 };
        o.pool = .{ .comp_pages = if (split) @divExact(pages, 2) + 2 else pages + 1, .ik_pages = pages + 1, .pts = pages, .split = split };
        // a prompt of n <= 128 tokens: its n - 1 rows from 0; a longer one: 127 rows ending at n - 1 < the limit
        var m: i64 = 1;
        while (m <= ced.keep) : (m += 1) {
            var pa = std.heap.ArenaAllocator.init(testing.allocator);
            defer pa.deinit();
            _ = try bp.emitReplay(pa.allocator(), &cfg, &w, o, dec, m, 0, .decoder);
        }
        for ([_]i64{ 1, 4096 - 127, 65536, 524288 - 127, 524288, big - 1 - ced.keep }) |r0| {
            var pa = std.heap.ArenaAllocator.init(testing.allocator);
            defer pa.deinit();
            _ = try bp.emitReplay(pa.allocator(), &cfg, &w, o, dec, ced.keep, r0, .decoder);
        }
    }
}

test "CED: the decoder pass writes the tail's DSpark taps (layers 37-39, rows 0 .. m), the encoder none; one ingest takes them" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    var w = try widths(a);
    var layers: [40]u32 = undefined;
    for (&layers, 0..) |*l, i| l.* = @intCast(i);
    const d = try ced.decoderStart(&cfg);
    const targets = cfg.dspark_targets.items();
    const D: i64 = cfg.hidden;
    const T: i64 = @as(i64, @intCast(targets.len)) * D;
    for ([_]i64{ 12, 44, ced.keep }) |m| {
        const o: block.Options = .{ .limit = limit, .rope_rows = limit + 2048, .taps = true };
        const dec = try bp.emitReplay(a, &cfg, &w, o, layers[d..], m, 1000, .decoder);
        const enc = try bp.emitReplay(a, &cfg, &w, o, layers[0 .. d + 1], 2048, 0, .encoder);
        // each target layer's column block of "w.taps", the pass's m rows, written once
        var seen: [8]usize = @splat(0);
        for (dec) |c| for (c.args) |x| if (x.arg == .t and std.mem.eql(u8, roleOf(x.arg), "w.taps")) {
            try testing.expectEqual(m, x.arg.t.shape[0]);
            try testing.expectEqual(T, x.arg.t.stride[0]);
            const j: usize = @intCast(@divExact(x.arg.t.offset, 2 * D));
            try testing.expect(j < targets.len);
            seen[j] += 1;
        };
        for (seen[0..targets.len]) |k| try testing.expectEqual(@as(usize, 1), k);
        for (enc) |c| for (c.args) |x| try testing.expect(!std.mem.eql(u8, roleOf(x.arg), "w.taps"));
        // the hand-off: all m rows from taps row 0, at R0; the pass's ingest reads exactly them
        const h = ced.handoff(1000, @intCast(m), cfg.window).?;
        // the ingest's main_proj (not in the backbone fixture): a width of the DSpark blocks' own, as slot_drafts_test
        if (w.dense.get("dspark.main_proj") == null) try w.dense.put(a, "dspark.main_proj", try w.k2("L40.attn.wkv"));
        try testing.expectEqual(ced.Handoff{ .start = 1000, .row0 = 0, .n = @intCast(m) }, h);
        const ing = try dspark_emit.emitIngest(a, &cfg, &w, o, h.n, h.row0);
        var reads: usize = 0;
        for (ing) |c| for (c.args) |x| if (x.arg == .t and std.mem.eql(u8, roleOf(x.arg), "w.taps")) {
            try testing.expectEqual(m, x.arg.t.shape[0]);
            try testing.expectEqual(T, x.arg.t.shape[1]);
            try testing.expectEqual(@as(i64, 0), x.arg.t.offset);
            reads += 1;
        };
        try testing.expect(reads >= 1);
    }
}

test "CED: short decoder boundaries keep every reader on the old streams and hand off the new buffer" {
    for ([_]?block.Pool{ null, poolOf(false), poolOf(true) }) |pool| for ([_]i64{ 1, 9, 16 }) |n| for ([_]i64{ 0, 1000 }) |start| for ([_]bool{ false, true }) |r1| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const cfg: Config = .{};
        var w = try widths(a);
        var layers: [25]u32 = undefined;
        for (&layers, 0..) |*l, i| l.* = @intCast(i);
        const dec_layers = layers[try ced.decoderStart(&cfg)..];
        const o: block.Options = .{ .limit = limit, .rope_rows = limit + 2048, .pool = pool, .r1 = r1 };
        const dec = try bp.emitReplay(a, &cfg, &w, o, dec_layers, n, start, .decoder);
        var current: u1 = 0;
        var boundaries: usize = 0;
        for (dec) |c| {
            if (!std.mem.eql(u8, c.name, "tf_dsv41_mhc_cuda_v1.run") or c.args[19].arg.i != 0) continue;
            const input = roleOf(c.args[0].arg);
            const output = roleOf(c.args[1].arg);
            try testing.expectEqualStrings(if (current == 0) "w.x0" else "w.x1", input);
            if (std.mem.eql(u8, input, output)) {
                std.debug.print("boundary {d} writes its input {s} at {d} rows\n", .{ boundaries, input, n });
                return error.TestUnexpectedResult;
            }
            try testing.expectEqualStrings(if (current == 0) "w.x1" else "w.x0", output);
            try testing.expectEqual(n, c.args[0].arg.t.shape[0]);
            try testing.expectEqualDeep(c.args[0].arg.t.shape, c.args[1].arg.t.shape);
            current = 1 - current;
            boundaries += 1;
        }
        try testing.expectEqual(2 * dec_layers.len - 1, boundaries);
    };
}

test "CED: a rewind is the encoder pass that writes no pool row, its carries' projections and the stash kept" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    var w = try widths(a);
    const d = try ced.decoderStart(&cfg);
    var layers: [21]u32 = undefined;
    for (&layers, 0..) |*l, i| l.* = @intCast(i);
    try testing.expectEqual(layers.len, d + 1);
    for ([_]?block.Pool{ null, poolOf(false), poolOf(true) }) |pool| for ([_]i64{ 12, 100, 624, 2048 }) |n| for ([_]i64{ 0, 1360 }) |start| {
        var o: block.Options = .{ .limit = limit, .rope_rows = limit + 2048 };
        o.pool = pool;
        const enc = try bp.emitReplay(a, &cfg, &w, o, &layers, n, start, .encoder);
        const rew = try bp.emitReplay(a, &cfg, &w, o, &layers, n, start, .rewind);
        // the encoder's launches in its order, some left out
        var j: usize = 0;
        for (enc) |c| {
            if (j < rew.len and same(c, rew[j])) j += 1;
        }
        try testing.expectEqual(rew.len, j);
        try testing.expectEqualStrings("glue.ced_stash", rew[rew.len - 1].name);
        const Count = struct { rings: usize = 0, pool: usize = 0, index: usize = 0, carries: usize = 0, cores: usize = 0 };
        var got = [_]Count{ .{}, .{} };
        for ([_][]const calls.Call{ enc, rew }, &got) |cs, *x| for (cs) |c| {
            if (std.mem.eql(u8, c.name, "_kv_store")) if (named(c, "RATIO").?.i == 0) {
                x.rings += 1;
            } else {
                x.pool += 1;
            };
            x.index += @intFromBool(std.mem.eql(u8, c.name, "_index_k") or std.mem.eql(u8, c.name, "_pool_norm"));
            x.carries += @intFromBool(std.mem.eql(u8, c.name, "glue.proj"));
            x.cores += @intFromBool(std.mem.eql(u8, c.name, "_fused"));
        };
        try testing.expect(got[0].pool == 4 and got[0].index == 8 and got[0].carries == 4);
        try testing.expect(got[1].pool == 0 and got[1].index == 0 and got[1].carries == 3);
        try testing.expect(got[1].rings == 20 and got[0].rings == 20 and got[1].cores == got[0].cores);
    };
}

/// A replay-mode forward on the host: programs and plans only (no runner, no ranks).
fn hostForward(a: std.mem.Allocator, cfg: *const Config, w: *const block.Widths, o: block.Options, state: *fp.State) fwd.Forward {
    var f = fwd.Forward.init(a, cfg, w, o, undefined, undefined);
    f.prefill_state = state;
    return f;
}

test "CED: a rewind after a gated decode window reads its own Engram rows, as every prompt segment" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    const w = try widths(a);
    // rows past a program's cap: the first segment is refused before the runner's first call
    var state: fp.State = .{ .mode = .replay, .ready = true };
    var f = hostForward(a, &cfg, &w, .{ .gm_v2 = .one, .limit = 8192, .rope_rows = 8192, .prefill_rows = 4096 }, &state);
    const ids: [4096]u32 = @splat(7);
    f.slot.pos = 2704;
    f.gated = true; // the answer before it ended on a window whose Engram rows came through the gate (64 rows of it)
    f.hash_phase = .decode;
    try testing.expectError(error.Unsupported, fp.rewind(&f, &ids));
    try testing.expect(!f.gated); // else engram_rows copies the segment's 2,048 rows out of the gate's staging
    try testing.expect(!f.quiet and f.hash_phase == .decode and f.window_from == null and f.slot.pending == null);
}

test "CED: the boot's buffer plan holds a rewind's programs at every start and row count" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    const w = try widths(a);
    const lim: i64 = 131072;
    const pages = @divExact(lim, block.Pool.page);
    const pool: block.Pool = .{ .comp_pages = @divExact(pages, 2) + 2, .ik_pages = pages + 1, .pts = pages, .split = true };
    const o: block.Options = .{ .gm_v2 = .one, .limit = lim, .rope_rows = lim, .taps = true, .pool = pool, .stream_rb = 2 };
    var state: fp.State = .{ .mode = .replay };
    var f = hostForward(a, &cfg, &w, o, &state);
    const layers = try f.backbone(a);
    var p: buffers.Plan = .{ .a = a };
    try fp.planPrograms(&f, &p, 2048, layers);
    const enc = try fp.encoderLayers(&f, layers);
    for ([_]i64{ 0, 16, 2704, 4752, 5376, 14096, 30000, 64016, 120016 }) |start| for ([_]i64{ 2048, 624, 33, 17 }) |n| {
        var ta = std.heap.ArenaAllocator.init(testing.allocator);
        defer ta.deinit();
        var need: buffers.Plan = .{ .a = ta.allocator() };
        try need.add(try bp.emitReplay(ta.allocator(), &cfg, &w, o, enc, n, start, .rewind));
        for (need.sizes.keys(), need.sizes.values()) |role, bytes| try testing.expect((p.sizes.get(role) orelse 0) >= bytes);
    };
}
