//! Regression: budget under one grid step, then a piece_end rounding up past it, ends the round (no overflow).
const std = @import("std");
const sched = @import("sched.zig");

fn seqOf(key: usize, n: u64, done: u64, t: f64) sched.Seq {
    return .{ .key = key, .n = n, .submitted = t, .done = done, .save_at = null };
}

fn planOnce(p: *sched.Planner) !struct { pieces: []sched.Piece, finals: []usize } {
    var pieces: std.ArrayList(sched.Piece) = .empty;
    var finals: std.ArrayList(usize) = .empty;
    try p.plan(null, &pieces, &finals);
    return .{ .pieces = try pieces.toOwnedSlice(p.gpa), .finals = try finals.toOwnedSlice(p.gpa) };
}

test "a prompt mid-prefill and two arrivals leave the round 5 rows: the next piece is one grid step, the rest skip" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    for ([_]u64{ 4096, 2048, 1024 }) |rows| {
        var p = sched.Planner.init(arena.allocator(), .{ .rows = rows, .short = 512, .sessions = false });
        // A: mid-prefill, 2040 left; B: a short arrival (299 left); C: a long arrival
        try p.seqs.append(p.gpa, seqOf(1, 4096 + 2041, 4096, 0));
        try p.seqs.append(p.gpa, seqOf(2, 300, 0, 2));
        try p.seqs.append(p.gpa, seqOf(3, 150_000, 0, 2.8));
        const r = try planOnce(&p); // B whole, A to its last grid point within the budget, then 5 (or fewer) rows left
        var taken: u64 = 0;
        for (r.pieces) |pc| taken += pc.end - pc.start;
        // the overshoot is at most one grid step less one row
        try std.testing.expect(taken <= rows + sched.grid - 1);
        try std.testing.expectEqual(@as(u64, 2), r.pieces[0].key);
    }
}

test "the smallest repro: 2040 of 2048 rows to one prompt, a second prompt's minimum grid step (16) exceeds the 8 left" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var p = sched.Planner.init(arena.allocator(), .{ .rows = 2048, .sessions = false });
    try p.seqs.append(p.gpa, seqOf(1, 2041, 0, 0));
    try p.seqs.append(p.gpa, seqOf(2, 9000, 0, 1));
    const r = try planOnce(&p);
    try std.testing.expectEqual(@as(usize, 2), r.pieces.len);
    try std.testing.expectEqual(@as(u64, 16), r.pieces[1].end); // budget 8 -> -8, then skips
}

test "TF_DSV41_PF_GROUP: a whole group's rows only for the one request there is" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const s: sched.Settings = .{ .rows = 2048, .alone_rows = 8192, .decode_rows = 1024, .sessions = false };
    // alone: 8,192 rows at once, and what is left at the end
    var p = sched.Planner.init(arena.allocator(), s);
    try p.seqs.append(p.gpa, seqOf(1, 97_000, 0, 0));
    try std.testing.expectEqual(@as(u64, 8192), (try planOnce(&p)).pieces[0].end);
    // a second prompt: 2,048 rows a round for both together
    try p.seqs.append(p.gpa, seqOf(2, 50_000, 0, 1));
    var rows: u64 = 0;
    for ((try planOnce(&p)).pieces) |x| rows += x.end - x.start;
    try std.testing.expect(rows > 0 and rows <= 2048 + sched.grid - 1);
    // it leaves, a chat writes: the pieces beside a writer
    p.ended(2);
    var chat = seqOf(3, 100, 99, 2);
    chat.decoding = true;
    try p.seqs.append(p.gpa, chat);
    const beside = (try planOnce(&p)).pieces;
    try std.testing.expectEqual(@as(usize, 1), beside.len);
    try std.testing.expect(beside[0].end - beside[0].start <= 1024);
    // the switch off: the rows of today
    var off = s;
    off.alone_rows = 0;
    var q = sched.Planner.init(arena.allocator(), off);
    try q.seqs.append(q.gpa, seqOf(1, 97_000, 0, 0));
    try std.testing.expectEqual(@as(u64, 2048), (try planOnce(&q)).pieces[0].end);
}

test "TF_DSV41_LAYER_TURNS: beside a writer the piece is a whole group, but today's rows while a short prompt waits with a long one" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const s: sched.Settings = .{ .rows = 2048, .alone_rows = 8192, .decode_rows = 1024, .sessions = false, .turns = true };
    var writer = seqOf(9, 100, 99, 0);
    writer.decoding = true;
    const taken = struct {
        fn of(pieces: []const sched.Piece) u64 {
            var n: u64 = 0;
            for (pieces) |x| n += x.end - x.start;
            return n;
        }
    }.of;
    // two long prompts and a writer: one group; the same round without turns has 1,024 rows
    for ([_]bool{ true, false }) |on| {
        var q = s;
        q.turns = on;
        var p = sched.Planner.init(arena.allocator(), q);
        for ([_]sched.Seq{ writer, seqOf(1, 97_000, 0, 1), seqOf(2, 60_000, 0, 2) }) |x| try p.seqs.append(p.gpa, x);
        const n = taken((try planOnce(&p)).pieces);
        try std.testing.expect(if (on) n >= 8192 and n < 8192 + sched.grid else n <= 1024 + sched.grid - 1);
        // a step of 600 tokens comes: it is read whole in a round of today's rows, with turns too
        try p.seqs.append(p.gpa, seqOf(3, 600, 0, 3));
        p.after(0, 100); // whatever was owed is paid
        const r = (try planOnce(&p)).pieces;
        try std.testing.expectEqual(@as(usize, 3), r[0].key);
        try std.testing.expect(taken(r) <= 1024 + sched.grid - 1);
    }
    // alone beside the writer a short prompt is no reason to hold back: it is the only one
    var p = sched.Planner.init(arena.allocator(), s);
    for ([_]sched.Seq{ writer, seqOf(1, 5_000, 0, 1) }) |x| try p.seqs.append(p.gpa, x);
    try std.testing.expectEqual(@as(u64, 4999), taken((try planOnce(&p)).pieces));
}

test "edge cases: n 1 and cached n - 1 are finals at once; nothing is planned for them" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var p = sched.Planner.init(arena.allocator(), .{ .rows = 2048, .sessions = false });
    try p.seqs.append(p.gpa, seqOf(1, 1, 0, 0));
    try p.seqs.append(p.gpa, seqOf(2, 5000, 4999, 1)); // the longest strict-prefix hit
    const r = try planOnce(&p);
    try std.testing.expectEqual(@as(usize, 0), r.pieces.len);
    try std.testing.expectEqualSlices(usize, &.{ 1, 2 }, r.finals);
}

test "TF_DSV41_DEBT_BOUND: a new decoder is owed the last piece, not the whole solo prefill" {
    // TensorFold 79e082b8ae's case: 32 pieces of 0.25 s alone, then a 17-token request; 0.5 s owed at 62.5 ms a round
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    for ([_]bool{ true, false }) |bound| {
        var p = sched.Planner.init(arena.allocator(), .{ .sessions = false, .share = 0.5, .debt_bound = bound });
        try p.seqs.append(p.gpa, seqOf(1, 150_000, 0, 0));
        for (0..32) |_| {
            _ = try planOnce(&p);
            p.after(0.25, 0);
        }
        try p.seqs.append(p.gpa, seqOf(2, 17, 0, 8));
        try std.testing.expectEqualSlices(usize, &.{2}, (try planOnce(&p)).finals);
        p.after(0.25, 0.0625);
        var waits: usize = 0;
        while ((try planOnce(&p)).pieces.len == 0) : (waits += 1) {
            try std.testing.expect(waits < 256);
            p.after(0, 0.0625);
        }
        try std.testing.expectEqual(@as(usize, if (bound) 7 else 131), waits);
    }
}

test "TF_DSV41_LAYER_TURNS: a slice is paid in whole rounds, one at least, and the piece takes the full rows" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const W = struct {
        ctx: *u32,
        left: u32,
        fn round(ctx: *u32) ?f64 {
            if (ctx.* == 0) return null;
            ctx.* -= 1;
            return 0.0625;
        }
        /// a request comes when 85 rounds are left
        fn arrived(ctx: *u32) bool {
            return ctx.* <= 85 and ctx.* >= 80;
        }
    };
    var p = sched.Planner.init(arena.allocator(), .{ .sessions = false, .share = 0.5, .rows = 2048, .decode_rows = 1024, .turns = true });
    try p.seqs.append(p.gpa, seqOf(1, 150_000, 0, 0));
    var writer = seqOf(2, 17, 0, 8);
    writer.decoding = true;
    try p.seqs.append(p.gpa, writer);
    const r = try planOnce(&p);
    try std.testing.expectEqual(@as(u64, 2048), r.pieces[0].end);
    var rounds: u32 = 100;
    const w: struct { ctx: *u32, round: *const fn (*u32) ?f64, arrived: *const fn (*u32) bool } = .{ .ctx = &rounds, .round = W.round, .arrived = W.arrived };
    try std.testing.expect(p.turn(0.25, w)); // 0.25 s at half: four rounds
    try std.testing.expectEqual(@as(u32, 96), rounds);
    try std.testing.expect(p.turn(0.01, w)); // less than a round: one
    try std.testing.expectEqual(@as(u32, 95), rounds);
    // what the last round overpaid (0.0525 s) is no credit: the next slice is paid whole
    try std.testing.expect(p.turn(0.25, w));
    try std.testing.expectEqual(@as(u32, 91), rounds);
    // somebody waits for the piece's end: one round a slice; once nobody does, all that stayed owed is written
    rounds = 86;
    for ([_]u32{ 85, 84, 83, 82, 81, 80 }) |left| {
        try std.testing.expect(p.turn(0.25, w));
        try std.testing.expectEqual(left, rounds);
    }
    try std.testing.expect(p.turn(0.0625, w)); // 6 x 0.25 + 0.0625 s less the 6 rounds written: 1.1875 s, 19 rounds
    try std.testing.expectEqual(@as(u32, 61), rounds);
    rounds = 2;
    try std.testing.expect(!p.turn(0.25, w)); // the writers ended inside the turn: no further cut
    try std.testing.expectEqual(@as(u32, 0), rounds);
}

/// The measured case (MEASURED 2026-12-24): a 97,345-token prompt is read, a step of 573 new tokens on 20,272 kept ones comes.
fn stepBeside(p: *sched.Planner, long_done: u64) !void {
    try p.seqs.append(p.gpa, seqOf(1, 97_345, long_done, 0));
    var short = seqOf(2, 20_845, 20_272, 1);
    short.save_at = sched.snapshotPoint(20_845);
    try p.seqs.append(p.gpa, short);
}

test "TF_DSV41_ENDING_FIRST: a short request reads to its end before the long prompt gets a row, and the long one loses none" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const s: sched.Settings = .{ .rows = 2048, .alone_rows = 8192, .decode_rows = 1024 };
    // today: 573 - 1 rows of its own, and 1,488 and 2,032 of the long prompt's before its first word
    var off = sched.Planner.init(arena.allocator(), s);
    try stepBeside(&off, 8192);
    const a = try planOnce(&off);
    try std.testing.expectEqualSlices(sched.Piece, &.{ .{ .key = 2, .start = 20_272, .end = 20_832, .save = true }, .{ .key = 1, .start = 8192, .end = 9680, .save = false } }, a.pieces);
    try std.testing.expectEqual(@as(usize, 0), a.finals.len);
    const b = try planOnce(&off);
    try std.testing.expectEqualSlices(sched.Piece, &.{ .{ .key = 2, .start = 20_832, .end = 20_844, .save = false }, .{ .key = 1, .start = 9680, .end = 11_712, .save = false } }, b.pieces);
    try std.testing.expectEqualSlices(usize, &.{2}, b.finals);
    // on: its own rows alone
    var on_s = s;
    on_s.ending_first = true;
    var on = sched.Planner.init(arena.allocator(), on_s);
    try stepBeside(&on, 8192);
    const c = try planOnce(&on);
    try std.testing.expectEqualSlices(sched.Piece, a.pieces[0..1], c.pieces);
    const d = try planOnce(&on);
    try std.testing.expectEqualSlices(sched.Piece, b.pieces[0..1], d.pieces);
    try std.testing.expectEqualSlices(usize, &.{2}, d.finals);
    // it writes: the long prompt goes on where it stood, beside it; it leaves: whole groups to the end, every row once
    var at: u64 = 8192;
    for (0..40) |i| {
        if (i == 3) on.ended(2);
        const r = try planOnce(&on);
        for (r.pieces) |x| {
            try std.testing.expectEqual(@as(usize, 1), x.key);
            try std.testing.expectEqual(at, x.start);
            try std.testing.expect(x.end - x.start <= @as(u64, if (i < 3) 1024 else 8192));
            at = x.end;
        }
        on.after(0.1, 0.2);
    }
    try std.testing.expectEqual(@as(u64, 97_344), at);
}

test "TF_DSV41_ENDING_FIRST: two short requests share a round; beside a writer it holds too; two long prompts and one alone are planned as before" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const s: sched.Settings = .{ .rows = 2048, .alone_rows = 8192, .decode_rows = 1024, .sessions = false, .ending_first = true };
    var p = sched.Planner.init(arena.allocator(), s);
    try p.seqs.append(p.gpa, seqOf(1, 97_000, 0, 0));
    try p.seqs.append(p.gpa, seqOf(2, 601, 0, 1));
    try p.seqs.append(p.gpa, seqOf(3, 1401, 0, 2));
    const both = try planOnce(&p);
    try std.testing.expectEqualSlices(sched.Piece, &.{ .{ .key = 2, .start = 0, .end = 600, .save = false }, .{ .key = 3, .start = 0, .end = 1400, .save = false } }, both.pieces);
    try std.testing.expectEqualSlices(usize, &.{ 2, 3 }, both.finals);
    // a chat writes: 1,024 rows a round, and a request of 700 has them to itself
    var w = sched.Planner.init(arena.allocator(), s);
    var chat = seqOf(4, 100, 99, 0);
    chat.decoding = true;
    try w.seqs.append(w.gpa, chat);
    try w.seqs.append(w.gpa, seqOf(1, 97_000, 0, 0));
    try w.seqs.append(w.gpa, seqOf(2, 701, 0, 1));
    try std.testing.expectEqualSlices(sched.Piece, &.{.{ .key = 2, .start = 0, .end = 700, .save = false }}, (try planOnce(&w)).pieces);
    // nobody can end in a round, or nobody else is there: the switch changes nothing
    for ([_]usize{ 1, 2 }) |n| {
        var plans: [2][]sched.Piece = undefined;
        for (&plans, [_]bool{ false, true }) |*r, on| {
            var x = s;
            x.ending_first = on;
            var q = sched.Planner.init(arena.allocator(), x);
            for (0..n) |k| try q.seqs.append(q.gpa, seqOf(k + 1, 97_000 - 7000 * k, 0, 0));
            r.* = (try planOnce(&q)).pieces;
        }
        try std.testing.expectEqualSlices(sched.Piece, plans[0], plans[1]);
    }
}

test "TF_DSV41_ENDING_FIRST: whatever comes beside it, without end and of any length, a long prompt waits at most 4 reading turns in a row" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    // each request is followed at once by the next: new rows on 20,272 kept ones (573 measured; 1,500 is over a writer's round,
    // 2,500 and 5,000 over any; 2,049 fills one to the last row). With a chat that writes a round reads 1,024 rows.
    for ([_]u64{ 573, 1500, 2049, 2500, 5000 }) |new| for ([_]usize{ 1, 2, 3 }) |beside| for ([_]bool{ false, true }) |writer| {
        if (writer and beside == 3) continue; // four slots
        var p = sched.Planner.init(arena.allocator(), .{ .rows = 2048, .alone_rows = 8192, .decode_rows = 1024, .ending_first = true });
        if (writer) {
            var chat = seqOf(9000, 100, 99, 0);
            chat.decoding = true;
            try p.seqs.append(p.gpa, chat);
        }
        try p.seqs.append(p.gpa, seqOf(1, 97_345, 0, 1));
        const slots = beside + 1 + @intFromBool(writer);
        const half: u64 = if (writer) 512 else 1024;
        var key: usize = 100;
        var at: u64 = 0;
        var off: u32 = 0;
        var turns: u32 = 0;
        while (at < 97_344) : (turns += 1) {
            errdefer std.debug.print("new {d}, beside {d}, writer {}: turn {d}, row {d}, {d} turns without a row\n", .{ new, beside, writer, turns, at, off });
            try std.testing.expect(turns < 5 * (97_344 / half + 1)); // it ends
            while (p.seqs.items.len < slots) : (key += 1) {
                var step = seqOf(key, 20_272 + new, 20_272, @floatFromInt(key));
                step.save_at = sched.snapshotPoint(20_272 + new);
                try p.seqs.append(p.gpa, step);
            }
            const r = try planOnce(&p);
            var got: u64 = 0;
            for (r.pieces) |x| if (x.key == 1) {
                try std.testing.expectEqual(at, x.start);
                got += x.end - x.start;
                at = x.end;
            };
            if (off == sched.most_put_off and at < 97_344) try std.testing.expect(got >= half);
            off = if (got == 0) off + 1 else 0;
            try std.testing.expect(off <= sched.most_put_off);
            for (r.finals) |k| if (k != 1) p.ended(k); // one word, and the next comes
            p.after(0, 0.2); // a turn to read in every round
        }
    };
}

test "TF_DSV41_PF_GROUP_COMPANY: groups of half the size for so many rows after another request was in, whole ones for a prompt that never had one" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const s: sched.Settings = .{ .rows = 2048, .alone_rows = 8192, .decode_rows = 1024, .sessions = false, .ending_first = true, .company_rows = 10_000 };
    var p = sched.Planner.init(arena.allocator(), s);
    try p.seqs.append(p.gpa, seqOf(1, 97_000, 0, 0));
    for (1..4) |k| {
        try std.testing.expectEqual(@as(u64, 8192 * k), (try planOnce(&p)).pieces[0].end);
        try std.testing.expect(!p.watchful());
    }
    // a request comes, reads, writes and leaves
    try p.seqs.append(p.gpa, seqOf(2, 601, 0, 1));
    try std.testing.expectEqualSlices(usize, &.{2}, (try planOnce(&p)).finals);
    try std.testing.expect(!p.watchful());
    p.ended(2);
    try std.testing.expect(p.watchful());
    // 10,000 rows in halves: three of 4,096; then whole groups again
    var at: u64 = 3 * 8192;
    for ([_]u64{ 4096, 4096, 4096, 8192, 8192 }, 0..) |rows, i| {
        const r = try planOnce(&p);
        try std.testing.expectEqualSlices(sched.Piece, &.{.{ .key = 1, .start = at, .end = at + rows, .save = false }}, r.pieces);
        at += rows;
        try std.testing.expectEqual(i < 2, p.watchful());
    }
    // groups off: nothing to halve, nothing to wait for
    var off = s;
    off.alone_rows = 0;
    var q = sched.Planner.init(arena.allocator(), off);
    try q.seqs.append(q.gpa, seqOf(1, 97_000, 0, 0));
    q.seqs.items[0].company = 5000;
    try std.testing.expectEqual(@as(u64, 2048), (try planOnce(&q)).pieces[0].end);
    try std.testing.expect(!q.watchful());
}

test "TF_DSV41_LAYER_TURNS with TF_DSV41_ENDING_FIRST and TF_DSV41_PF_GROUP_COMPANY: turns set the round's rows, the short request gets them, groups are halved only for a prompt alone" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const s: sched.Settings = .{ .rows = 2048, .alone_rows = 8192, .decode_rows = 1024, .turns = true, .ending_first = true, .company_rows = 8192 };
    var p = sched.Planner.init(arena.allocator(), s);
    var chat = seqOf(4, 100, 99, 0);
    chat.decoding = true;
    try p.seqs.append(p.gpa, chat);
    try p.seqs.append(p.gpa, seqOf(1, 97_345, 0, 1));
    // beside the chat, in turns: whole groups, company or not
    for (0..2) |k| {
        try std.testing.expectEqualSlices(sched.Piece, &.{.{ .key = 1, .start = 8192 * k, .end = 8192 * (k + 1), .save = false }}, (try planOnce(&p)).pieces);
        p.after(0, 0.1);
    }
    // a step comes: two rounds of its own, no row of the long prompt's in them
    var step = seqOf(2, 20_845, 20_272, 2);
    step.save_at = sched.snapshotPoint(20_845);
    try p.seqs.append(p.gpa, step);
    try std.testing.expectEqualSlices(sched.Piece, &.{.{ .key = 2, .start = 20_272, .end = 20_832, .save = true }}, (try planOnce(&p)).pieces);
    p.after(0, 0.1);
    const last = try planOnce(&p);
    try std.testing.expectEqualSlices(sched.Piece, &.{.{ .key = 2, .start = 20_832, .end = 20_844, .save = false }}, last.pieces);
    try std.testing.expectEqualSlices(usize, &.{2}, last.finals);
    p.after(0, 0.1);
    // two write: whole groups in turns again
    try std.testing.expectEqual(@as(u64, 3 * 8192), (try planOnce(&p)).pieces[0].end);
    p.after(0, 0.1);
    // both leave: 8,192 rows in halves, then whole groups
    p.ended(4);
    p.ended(2);
    for ([_]u64{ 7, 8, 10 }) |k| {
        try std.testing.expectEqual(4096 * k, (try planOnce(&p)).pieces[0].end);
        p.after(0.1, 0);
    }
}
