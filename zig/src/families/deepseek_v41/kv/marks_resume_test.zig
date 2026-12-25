// Session marks over the actual store (RAM entries on a host page pool): where a later prompt resumes.
// The target's prefill loop is replayed as target.zig runs it: resume, then a save at each cut of marks.plan.
const std = @import("std");
const sessions = @import("sessions");
const marks = @import("marks.zig");
const sess = @import("sess.zig");
const t = std.testing;

const fams = [_]sessions.Family{
    .{ .name = "comp.4", .ratio = 4, .row_bytes = 2 },
    .{ .name = "comp.1", .ratio = 1, .row_bytes = 2 },
};
/// ced.tag (the replay CED field): the tag the target's entries carry
const tag: u32 = 1 << 8 | 1 << 4;
const page: u32 = 256;

const Bound = struct {
    released: bool = false,
    fn bytes(_: *anyopaque) u64 {
        return 8 << 20; // a DeepSeek snapshot's order of size (kv/sess.zig Measure)
    }
    fn blobs(_: *anyopaque, _: std.mem.Allocator) ![]sessions.disk.Blob {
        return error.Unused;
    }
    fn release(ptr: *anyopaque) void {
        @as(*Bound, @ptrCast(@alignCast(ptr))).released = true;
    }
};

const Rig = struct {
    pool: sessions.Pool,
    host: sessions.HostPool,
    store: sessions.Store,
    slot: *sessions.Slot,
    bounds: std.ArrayList(*Bound) = .empty,
    saved: std.ArrayList(u64) = .empty,

    fn init(r: *Rig) !void {
        const a = t.allocator;
        r.pool = try sessions.Pool.init(a, .{ .families = &fams, .page = page }, 512 * page, 1, 0);
        r.host = try sessions.HostPool.init(a, &r.pool);
        r.store = try sessions.Store.init(a, t.io, &r.pool, r.host.store(), null, .{ .ram_bytes = 1 << 30 });
        r.slot = try r.pool.newSlot(200 * page);
        r.bounds = .empty;
        r.saved = .empty;
    }

    fn deinit(r: *Rig) void {
        const a = t.allocator;
        r.store.deinit();
        r.host.deinit();
        r.pool.deinit();
        for (r.bounds.items) |b| a.destroy(b);
        r.bounds.deinit(a);
        r.saved.deinit(a);
    }

    /// One request: the deepest entry prefixing `words`, then the prompt's snapshots at the plan's cuts.
    /// `limit`: the last row a snapshot may stand at (n - 1, or the text before an image). Returns the resume row.
    fn request(r: *Rig, words: []const i32, limit: u64, hints: marks.Hints, on: bool) !u64 {
        const a = t.allocator;
        const n: u64 = words.len;
        const hit = try r.store.find(tag, words);
        const at: u64 = if (hit) |h| (if (h.pos < n) h.pos else 0) else 0;
        const final = sess.savePoint(@min(n, limit + 1), at);
        var buf: [marks.max_cuts]u64 = undefined;
        const cuts = marks.plan(n, at, limit, final, hints, if (on) .{} else .{ .max = 0 }, &buf);
        r.saved.clearRetainingCapacity();
        for (cuts) |c| {
            try r.slot.ensure(c);
            const b = try a.create(Bound);
            b.* = .{};
            try r.bounds.append(a, b);
            const bounded: sessions.store.Bounded = .{ .ptr = b, .vtable = &.{ .nbytes = Bound.bytes, .blobs = Bound.blobs, .release = Bound.release } };
            _ = try r.store.save(r.slot, bounded, words[0..@intCast(c)], tag, 1);
            try r.saved.append(a, c);
        }
        _ = try r.slot.releaseAll();
        return at;
    }
};

/// Prompt words: `base` rows of a seeded sequence; the same seed spells the same rows.
fn spell(out: []i32, seed: u32) void {
    var x: u32 = seed *% 2654435761 +% 1;
    for (out) |*w| {
        x = x *% 1103515245 +% 12345;
        w.* = @intCast(10 + (x >> 8) % 120000);
    }
}

test "two sessions share a 14k system block: the second resumes at the block's mark" {
    for ([_]bool{ false, true }) |on| {
        var r: Rig = undefined;
        try r.init();
        defer r.deinit();
        const a = t.allocator;
        // [system 1 + tools: 13,904][system 2: 1,100, by project][user: 2,411]
        const n = 17415;
        const p1 = try a.alloc(i32, n);
        defer a.free(p1);
        const p2 = try a.alloc(i32, n + 40);
        defer a.free(p2);
        spell(p1[0..13904], 1);
        @memcpy(p2[0..13904], p1[0..13904]);
        spell(p1[13904..], 2);
        spell(p2[13904..], 3);
        const h1: marks.Hints = .{ .starts = &.{ 1, 13904, 15004 }, .shared = &.{ 12956, 14492, 15004 } };
        const h2: marks.Hints = .{ .starts = &.{ 1, 13904, 15044 }, .shared = &.{ 12996, 14532, 15044 } };
        try t.expectEqual(@as(u64, 0), try r.request(p1, n - 1, h1, on));
        if (on) try t.expectEqualSlices(u64, &.{ 13904, 14992, 16384, 17408 }, r.saved.items) else try t.expectEqualSlices(u64, &.{17408}, r.saved.items);
        const at = try r.request(p2, n + 40 - 1, h2, on);
        // off: the stored path parts at 13,904, past no entry (`prompt_changed`), the whole block again
        try t.expectEqual(@as(u64, if (on) 13904 else 0), at);
        if (!on) try t.expectEqual(sessions.store.Reason.prompt_changed, r.store.last.reason);
        // the store sees the shared 13,824+ rows (54 pages of 256): production's `at=13824 cached=0`
        if (!on) try t.expect(r.store.last.shared >= 13824 and r.store.last.shared <= 13904);
    }
}

test "the last message changes: the prompt resumes at the mark before it, not at the previous turn" {
    for ([_]bool{ false, true }) |on| {
        var r: Rig = undefined;
        try r.init();
        defer r.deinit();
        const a = t.allocator;
        // turn 1: 20,000 rows; turn 2 adds a reply and a last message of 900 rows (ends at 23,000)
        const n1 = 20000;
        const n2 = 23000;
        const p = try a.alloc(i32, n2);
        defer a.free(p);
        spell(p, 7);
        const q = try a.alloc(i32, n2 + 64);
        defer a.free(q);
        @memcpy(q[0..22100], p[0..22100]);
        spell(q[22100..], 8); // the last message's text differs from its start on (an edited or re-rendered turn)
        const sh: []const u32 = &.{ 1488, 3024, 3536 };
        try t.expectEqual(@as(u64, 0), try r.request(p[0..n1], n1 - 1, .{ .starts = &.{ 1, 3536, 19000 }, .shared = sh }, on));
        const at2 = try r.request(p, n2 - 1, .{ .starts = &.{ 1, 3536, 19000, 20000, 22100 }, .shared = sh }, on);
        try t.expectEqual(@as(u64, 19984), at2); // turn 1's final save
        if (on) try t.expectEqualSlices(u64, &.{ 22096, 22992 }, r.saved.items);
        const at3 = try r.request(q, n2 + 64 - 1, .{ .starts = &.{ 1, 3536, 19000, 20000, 22100 }, .shared = sh }, on);
        // off: back to turn 1's entry (2,116 rows again); on: the rewind mark at the last message's start
        try t.expectEqual(@as(u64, if (on) 22096 else 19984), at3);
    }
}

test "a tail edit without message starts: the rewind point end - tail" {
    var r: Rig = undefined;
    try r.init();
    defer r.deinit();
    const a = t.allocator;
    const n = 40000;
    const p = try a.alloc(i32, n);
    defer a.free(p);
    spell(p, 11);
    const q = try a.alloc(i32, n);
    defer a.free(q);
    @memcpy(q, p);
    spell(q[n - 300 ..], 12); // the last 300 rows differ (#168: a reminder or a timestamp at the end)
    _ = try r.request(p, n - 1, .{}, true);
    try t.expectEqualSlices(u64, &.{ 38960, 39984 }, r.saved.items);
    try t.expectEqual(@as(u64, 38960), try r.request(q, n - 1, .{}, true));
}

test "image-keyed prompts: a mark past the image holds content words, a different picture resumes before it" {
    var r: Rig = undefined;
    try r.init();
    defer r.deinit();
    const a = t.allocator;
    // [system 9,000][user text 1,000][image 2,000 rows at 10,000][text 3,000]: 15,000 rows
    const n = 15000;
    const img_at = 10000;
    const img_rows = 2000;
    const text = try a.alloc(i32, n);
    defer a.free(text);
    spell(text, 21);
    // the session key (target.zig buildSessKey): the image rows' content words above the text vocabulary
    const key1 = try a.dupe(i32, text);
    defer a.free(key1);
    const key2 = try a.dupe(i32, text);
    defer a.free(key2);
    for (0..img_rows) |k| {
        key1[img_at + k] = @intCast(@as(u32, 0x4000_0000) | @as(u32, @intCast(k)) | 0x10_0000);
        key2[img_at + k] = @intCast(@as(u32, 0x4000_0000) | @as(u32, @intCast(k)) | 0x20_0000);
    }
    const h: marks.Hints = .{ .shared = &.{ 6952, 8488, 9000 } };
    _ = try r.request(key1, n - 1, h, true);
    try t.expectEqualSlices(u64, &.{ 9000 - 9000 % 16, 13968, 14992 }, r.saved.items);
    // the same picture: past the image, at the deepest entry
    try t.expectEqual(@as(u64, 14992), try r.request(key1, n - 1, h, true));
    // another picture with the same text around it: never past the image's first row; the system mark serves
    const at = try r.request(key2, n - 1, h, true);
    try t.expect(at <= img_at);
    try t.expectEqual(@as(u64, 8992), at);
    // the text-only fallback (no full key): every cut at or before the text in front of the image
    var r2: Rig = undefined;
    try r2.init();
    defer r2.deinit();
    _ = try r2.request(text[0..img_at], img_at, h, true);
    for (r2.saved.items) |c| try t.expect(c <= img_at);
}
