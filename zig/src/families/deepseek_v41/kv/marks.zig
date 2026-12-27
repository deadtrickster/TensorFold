//! Session marks (TF_DSV41_SESSION_MARKS=1): extra prompt snapshots at the request's message cuts.
//!
//! Without marks a prompt keeps one snapshot, at its last grid point (ced.savePoint). Two misses follow:
//! - a new conversation with the same system prompt and tools re-prefills that whole block (the stored path parts
//!   inside the conversation's own system text, past any entry), #177;
//! - a prompt whose last message changes resumes no deeper than the previous turn's entry, or nowhere, #168.
//! A mark is one more `savePrompt` while the prompt prefills, so a later prompt finds a deeper entry. The store's
//! lookup is unchanged: it already takes the longest entry that strictly prefixes the prompt. An entry is keyed
//! by the exact ids (or the 0081 content-keyed words) it holds, so a mark can only help, never resume wrongly.
//!
//! The cuts, in priority order, at most `Rules.max` of them:
//! 1. the start of the last system message inside the leading system block (an OpenCode-style second system
//!    message: the first one with the tools is shared by every project, the second one is not);
//! 2. the end of the system block (`system_len`, the largest of the server's `shared_prefixes`);
//! 3. the rewind point near the end: the later of the last message start and `end - tail` (prompts >= rewind_min).
//! Each is floored to the 16-row grid and kept only with `gap` rows from `at`, from the final save, from the
//! others, and at least `min` (ced.session_min). The system marks (1, 2) need only `near` rows: they serve the
//! next conversation over the same block, whose first message parts right there, however short this one's is.

const std = @import("std");

/// The request's cut hints, as the server computed them (positions in prompt rows).
pub const Hints = struct {
    /// where each templated message begins (api.Request.message_starts; ascending; may be empty)
    starts: []const u32 = &.{},
    /// the server's shared prefixes (system_len - 2048, system_len - 512, system_len; may be empty)
    shared: []const u32 = &.{},
};

pub const Rules = struct {
    /// extra snapshots a request may take besides its final one
    max: u32 = 3,
    /// the fewest rows between two kept states (a mark this close to another buys too little for its snapshot)
    gap: u64 = 512,
    /// the same for the system marks: one grid step, as they serve the next chat, not this one
    near: u64 = 16,
    /// the rewind point's distance back from the final save when no later message start serves
    tail: u64 = 1024,
    /// a rewind mark only for prompts at least this long (a shorter tail re-prefills in about a second)
    rewind_min: u64 = 4096,
    /// snapshot alignment (ced.grid) and the smallest snapshot (ced.session_min)
    grid: u64 = 16,
    min: u64 = 64,
};

/// The final save plus `Rules.max` marks at most.
pub const max_cuts: usize = 1 + 4;

/// Where the system block ends: the largest shared prefix (0: unknown).
pub fn systemLen(h: Hints) u64 {
    var s: u64 = 0;
    for (h.shared) |x| s = @max(s, x);
    return s;
}

/// The snapshot cuts of a prompt of `n` rows resumed at `at`: ascending, the final save (if any) last.
/// `limit`: the last row a snapshot may stand at (the prefilled part's end, or the text before a first image).
/// `final`: the existing save point (ced.savePoint), null when the prompt takes none.
pub fn plan(n: u64, at: u64, limit: u64, final: ?u64, h: Hints, r: Rules, out: *[max_cuts]u64) []const u64 {
    var k: usize = 0;
    const end: u64 = final orelse (@min(limit, n) / r.grid * r.grid);
    var cand: [4]?u64 = @splat(null);
    const sys = systemLen(h);
    if (sys > 0) {
        // the last message start strictly inside the system block: its last system message's own start
        var last_in: ?u64 = null;
        for (h.starts) |s| if (s < sys and s > 0) {
            last_in = s;
        };
        cand[0] = last_in;
        cand[1] = sys;
        // Short user turns can put the end of a long system block too close
        // to the final save. Try the deepest earlier shared prefix supplied
        // by the server only after the usual marks, including rewind.
        if (sys <= limit and sys / r.grid * r.grid > end -| r.near) {
            var earlier: u64 = 0;
            for (h.shared) |x| {
                const cut = @as(u64, x) / r.grid * r.grid;
                if (cut <= end -| r.near) earlier = @max(earlier, cut);
            }
            if (earlier > 0) cand[3] = earlier;
        }
    }
    if (n >= r.rewind_min and end > r.gap) {
        var rewind: ?u64 = if (end >= r.tail) end - r.tail else null;
        for (h.starts) |s| if (s + r.gap <= end) {
            rewind = if (rewind) |x| @max(x, s) else s;
        };
        cand[2] = rewind;
    }
    var marks: [4]u64 = undefined;
    var m: usize = 0;
    for (cand, 0..) |c_, i| {
        if (m >= r.max or m >= marks.len) break;
        const c0 = c_ orelse continue;
        const g = @import("canon.zig").grid(r.grid);
        const c = c0 / g * g;
        const gap = if (i == 2) r.gap else r.near;
        if (c < r.min or c < at + gap or c > limit or c + gap > end) continue;
        const near = for (marks[0..m]) |x| {
            if (absDiff(x, c) < gap) break true;
        } else false;
        if (near) continue;
        marks[m] = c;
        m += 1;
    }
    std.mem.sort(u64, marks[0..m], {}, std.sort.asc(u64));
    for (marks[0..m]) |x| {
        out[k] = x;
        k += 1;
    }
    if (final) |f| {
        out[k] = f;
        k += 1;
    }
    return out[0..k];
}

fn absDiff(a: u64, b: u64) u64 {
    return if (a > b) a - b else b - a;
}

const t = std.testing;

test "no hints, short prompt: the final save alone, as without marks" {
    var buf: [max_cuts]u64 = undefined;
    try t.expectEqualSlices(u64, &.{4080}, plan(4090, 0, 4089, 4080, .{}, .{}, &buf));
    try t.expectEqualSlices(u64, &.{}, plan(4090, 4085, 4089, null, .{}, .{}, &buf));
    // max = 0 is the switch off: identical to the single save
    try t.expectEqualSlices(u64, &.{17408}, plan(17415, 0, 17414, 17408, .{ .starts = &.{ 1, 13900, 14420 }, .shared = &.{ 12372, 13884, 14396 } }, .{ .max = 0 }, &buf));
}

test "a new OpenCode session: the second system message's start and a rewind point" {
    var buf: [max_cuts]u64 = undefined;
    // [BOS SYSTEM effort][system 1 + tools: 13,904][SYSTEM system 2: 492][USER ...] 17,415 rows
    const h: Hints = .{ .starts = &.{ 1, 13904, 14396, 17413 }, .shared = &.{ 12348, 13884, 14396 } };
    const cuts = plan(17415, 0, 17414, 17408, h, .{}, &buf);
    // 13,904: the block every project shares; 14,384: system_len on the grid, `near` past it; the rewind point
    try t.expectEqualSlices(u64, &.{ 13904, 14384, 16384, 17408 }, cuts);
    // a longer second system message: both system marks and the rewind
    const long: Hints = .{ .starts = &.{ 1, 13904, 16000, 19413 }, .shared = &.{ 13952, 15488, 16000 } };
    try t.expectEqualSlices(u64, &.{ 13904, 16000, 18384, 19408 }, plan(19415, 0, 19414, 19408, long, .{}, &buf));
    // max = 2: the system marks first
    try t.expectEqualSlices(u64, &.{ 13904, 14384, 17408 }, plan(17415, 0, 17414, 17408, h, .{ .max = 2 }, &buf));
}

test "a later turn: the system marks are behind the resume, the rewind at the last message start" {
    var buf: [max_cuts]u64 = undefined;
    const h: Hints = .{ .starts = &.{ 1, 13904, 14396, 17413, 18000, 30000 }, .shared = &.{ 12348, 13884, 14396 } };
    // resumed at 29,000 (last turn's entry); last message starts at 30,000; final at 30,592
    try t.expectEqualSlices(u64, &.{ 30000 - 30000 % 16, 30592 }, plan(30600, 29000, 30599, 30592, h, .{}, &buf));
    // a long last message: end - tail is later than its start
    try t.expectEqualSlices(u64, &.{ 39568, 40592 }, plan(40600, 29000, 40599, 40592, h, .{}, &buf));
    // a last message shorter than `gap`: the start before it, or end - tail if later
    const short: Hints = .{ .starts = &.{ 1, 20000, 40300 }, .shared = &.{} };
    try t.expectEqualSlices(u64, &.{ 39568, 40592 }, plan(40600, 0, 40599, 40592, short, .{}, &buf));
}

test "no message starts (image prompts, an unproven template): system_len and end - tail" {
    var buf: [max_cuts]u64 = undefined;
    const h: Hints = .{ .shared = &.{ 6000, 7536, 8048 } };
    try t.expectEqualSlices(u64, &.{ 8048, 19984, 21008 }, plan(21010, 0, 21009, 21008, h, .{}, &buf));
    // a short prompt: no rewind
    try t.expectEqualSlices(u64, &.{ 2048, 3200 }, plan(3201, 0, 3200, 3200, .{ .shared = &.{2048} }, .{}, &buf));
}

test "marks stay inside the snapshotable part, past the resume, apart from each other" {
    var buf: [max_cuts]u64 = undefined;
    const h: Hints = .{ .starts = &.{ 1, 5000, 9000 }, .shared = &.{9000} };
    // a text-only fallback before an image at 7,000: limit 7,000, final 6,992; system_len 9,000 is past it
    try t.expectEqualSlices(u64, &.{ 4992, 5968, 6992 }, plan(20000, 0, 7000, 6992, h, .{}, &buf));
    // resumed at 4,800: 5,000 is `near` past it, a system mark; closer than `near` it goes
    try t.expectEqualSlices(u64, &.{ 4992, 8992, 18960, 19984 }, plan(20000, 4800, 19999, 19984, h, .{}, &buf));
    try t.expectEqualSlices(u64, &.{ 8992, 18960, 19984 }, plan(20000, 4980, 19999, 19984, h, .{}, &buf));
    // two system candidates closer than `gap` but `near` apart: both kept
    const close: Hints = .{ .starts = &.{ 1, 14000 }, .shared = &.{14200} };
    const cuts = plan(30000, 0, 29999, 29984, close, .{}, &buf);
    try t.expectEqualSlices(u64, &.{ 14000, 14192, 28960, 29984 }, cuts);
    // on the same grid point: one kept
    try t.expectEqualSlices(u64, &.{ 14000, 28960, 29984 }, plan(30000, 0, 29999, 29984, .{ .starts = &.{ 1, 14000 }, .shared = &.{14010} }, .{}, &buf));
    // never below session_min, never at or past the final save
    try t.expectEqualSlices(u64, &.{3984}, plan(4000, 0, 3999, 3984, .{ .starts = &.{ 1, 40, 3990 }, .shared = &.{40} }, .{}, &buf));
}

test "short turns keep the system block's end before the final save" {
    var buf: [max_cuts]u64 = undefined;
    // 3,260 system rows plus a short variable user turn. The server
    // supplies system_len - 2048, system_len - 512, system_len.
    const block: Hints = .{ .shared = &.{ 1212, 2748, 3260 } };
    try t.expectEqualSlices(u64, &.{ 3248, 3408 }, plan(3421, 0, 3420, 3408, block, .{}, &buf));
    try t.expectEqualSlices(u64, &.{ 3248, 3456 }, plan(3465, 0, 3464, 3456, block, .{}, &buf));
    try t.expectEqualSlices(u64, &.{ 3248, 3760 }, plan(3762, 0, 3761, 3760, block, .{}, &buf));
    // `near` before the final save; on it, the deepest earlier shared prefix
    try t.expectEqualSlices(u64, &.{ 3248, 3264 }, plan(3270, 0, 3269, 3264, block, .{}, &buf));
    try t.expectEqualSlices(u64, &.{ 2736, 3248 }, plan(3262, 0, 3261, 3248, block, .{}, &buf));
    // the final save is the block's end: nothing more
    try t.expectEqualSlices(u64, &.{3248}, plan(3255, 0, 3254, 3248, block, .{}, &buf));
    // resumed at the former fallback: the block's end is still a new save
    try t.expectEqualSlices(u64, &.{ 3248, 3408 }, plan(3421, 2736, 3420, 3408, block, .{}, &buf));
    try t.expectEqualSlices(u64, &.{3408}, plan(3421, 3248, 3420, 3408, block, .{}, &buf));
    try t.expectEqualSlices(u64, &.{3408}, plan(3421, 0, 3420, 3408, block, .{ .max = 0 }, &buf));
    // Respect an earlier image boundary and never invent a shared cut.
    try t.expectEqualSlices(u64, &.{3200}, plan(3421, 0, 3200, 3200, block, .{}, &buf));
    try t.expectEqualSlices(u64, &.{ 3248, 3408 }, plan(3421, 0, 3420, 3408, .{ .shared = &.{3260} }, .{}, &buf));
    try t.expectEqualSlices(u64, &.{3248}, plan(3255, 0, 3254, 3248, .{ .shared = &.{3260} }, .{}, &buf));
    const unordered: Hints = .{ .shared = &.{ 3260, 2748, 1212 } };
    try t.expectEqualSlices(u64, &.{ 3248, 3408 }, plan(3421, 0, 3420, 3408, unordered, .{}, &buf));
    // The system block's end and the rewind mark both fit.
    const long: Hints = .{ .shared = &.{ 1680, 3216, 3728 } };
    try t.expectEqualSlices(u64, &.{ 3072, 3728, 4096 }, plan(4097, 0, 4096, 4096, long, .{}, &buf));
}

test "a letibot first turn: the late block's start and the system block's end, each new chat resumes there" {
    var buf: [max_cuts]u64 = undefined;
    // [system + 66 tools: 29,440][SYSTEM late block: 157][USER short first message] 29,602 rows
    const h: Hints = .{ .starts = &.{ 1, 29440, 29597, 29600 }, .shared = &.{ 27549, 29085, 29597 } };
    try t.expectEqualSlices(u64, &.{ 28576, 29440, 29584, 29600 }, plan(29602, 0, 29601, 29600, h, .{}, &buf));
    // the next chat of the session resumed at 29,584: nothing to mark, the final save alone
    try t.expectEqualSlices(u64, &.{29600}, plan(29603, 29584, 29602, 29600, h, .{}, &buf));
    // another session (its late block parts at once) resumed at 29,440: the block's end again
    try t.expectEqualSlices(u64, &.{ 29584, 29728 }, plan(29740, 29440, 29739, 29728, h, .{}, &buf));
}

test "canonical rows: marks floor to the canonical grid, one where two fall together" {
    const canon = @import("canon.zig");
    canon.rows = 2048;
    defer canon.rows = 0;
    var buf: [max_cuts]u64 = undefined;
    const h: Hints = .{ .starts = &.{ 1, 29440, 29597, 29600 }, .shared = &.{ 27549, 29085, 29597 } };
    // the final save is the caller's canonical point (ced.savePoint): 28,672
    try t.expectEqualSlices(u64, &.{ 26624, 28672 }, plan(29602, 0, 29601, 28672, h, .{}, &buf));
}
