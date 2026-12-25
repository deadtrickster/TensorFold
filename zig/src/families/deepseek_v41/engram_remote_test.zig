//! engram_remote.zig over the real row reader and real shard files, the other machine a fake in this process: exact
//! rows in every order of completion, and each way of losing it (gone, frozen, failing, lying) ends in the same rows.
const std = @import("std");
const t = std.testing;
const er = @import("engram_rows.zig");
const link = @import("engram_link.zig");
const remote = @import("engram_remote.zig");
const Rows = @import("engram_rows_linux.zig").Rows;
const shown = @import("sys").engram_source;
const nowNs = @import("engram_io.zig").nowNs;

const lo = 1000;
const count = 30000;

fn byteOf(layer: u64, row: u64, j: u64) u8 {
    const h = (row * 2654435761 + j * 40503 + layer * 7919) % (1 << 32);
    return if (j < 256) @truncate(h >> 7) else @intCast(100 + (h >> 9) % 40);
}

fn image(a: std.mem.Allocator, layer: u64) ![]u8 {
    const b = try a.alloc(u8, er.header_bytes + count * er.row_bytes);
    @memset(b, 0);
    for ([_]u64{ er.magic, layer, lo, lo + count, lo + count + 5, er.row_bytes }, 0..) |v, i| std.mem.writeInt(u64, b[8 * i ..][0..8], v, .little);
    for (0..count) |k| for (0..er.row_bytes) |j| {
        b[er.header_bytes + k * er.row_bytes + j] = byteOf(layer, lo + k, j);
    };
    return b;
}

/// The other machine: two tables in memory, four queues that each answer in order but not in step with each other.
const Fake = struct {
    a: std.mem.Allocator,
    tables: [2][]u8,
    bufs: std.ArrayList(Buf) = .empty,
    work: std.ArrayList(Read) = .empty,
    prng: std.Random.DefaultPrng = .init(9),
    alive: bool = true,
    room: usize = 1 << 20,
    /// reads that fail / never land / land on polls still allowed (null: all)
    fail: bool = false,
    frozen: bool = false,
    lands: ?usize = null,
    no_memory: bool = false,
    /// asking fails once everything asked before has landed
    stops: bool = false,
    /// the next so many looks find nothing, and the thread is then off its core for 30 ms
    naps: u32 = 0,
    cuts: u32 = 0,
    closed: bool = false,
    taken_after_cut: u32 = 0,

    const Buf = struct { mem: []align(4096) u8, used: bool };
    const Read = struct { tag: u32, queue: u8, at: []u8, from: []const u8, last: bool };

    fn of(p: *anyopaque) *Fake {
        return @ptrCast(@alignCast(p));
    }
    fn take(p: *anyopaque, n: usize) anyerror![]align(4096) u8 {
        const f = of(p);
        if (f.cuts > 0) f.taken_after_cut += 1;
        if (f.no_memory) return error.OutOfMemory;
        for (f.bufs.items) |*b| if (!b.used and b.mem.len >= n) {
            b.used = true;
            @memset(b.mem, 0xEE); // what a record not waited for would show
            return b.mem;
        };
        const m = try f.a.alignedAlloc(u8, .fromByteUnits(4096), std.mem.alignForward(usize, n, 4096));
        @memset(m, 0xEE);
        try f.bufs.append(f.a, .{ .mem = m, .used = true });
        return m;
    }
    fn give(p: *anyopaque, buf: []align(4096) u8) void {
        const f = of(p);
        for (f.bufs.items) |*b| if (b.mem.ptr == buf.ptr) {
            // a buffer with a read still on its way may only come back once the queues are cut
            for (f.work.items) |w| std.debug.assert(f.cuts > 0 or @intFromPtr(w.at.ptr) < @intFromPtr(b.mem.ptr) or @intFromPtr(w.at.ptr) >= @intFromPtr(b.mem.ptr) + b.mem.len);
            b.used = false;
            return;
        };
        unreachable;
    }
    fn post(p: *anyopaque, tag: u32, ti: u32, first: u64, buf: []align(4096) u8, rows: []const u64, from: usize) link.Failure!link.Posted {
        const f = of(p);
        std.debug.assert(f.cuts == 0);
        if (f.stops and from > 0 and f.work.items.len == 0) return error.EngramRemoteFailed;
        const n = @min(rows.len - from, f.room -| f.work.items.len, 700);
        var last: [4]?usize = @splat(null);
        for (rows[from..][0..n], from..) |row, k| {
            const q: u8 = @intCast(k / 7 % 4);
            const src = f.tables[ti][er.header_bytes + (row - first) * er.row_bytes ..][0..er.row_bytes];
            last[q] = f.work.items.len;
            f.work.append(f.a, .{ .tag = tag, .queue = q, .at = buf[k * er.row_bytes ..][0..er.row_bytes], .from = src, .last = false }) catch return error.EngramRemoteFailed;
        }
        var owed: u32 = 0;
        for (last) |x| if (x) |i| {
            f.work.items[i].last = true;
            owed += 1;
        };
        return .{ .records = n, .owed = owed };
    }
    fn poll(p: *anyopaque, tags: []u32) link.Failure!usize {
        const f = of(p);
        std.debug.assert(f.cuts == 0); // never looked at after the loss
        if (f.fail) return error.EngramRemoteFailed;
        if (f.frozen) return 0;
        if (f.naps > 0) {
            f.naps -= 1;
            _ = std.c.nanosleep(&.{ .sec = 0, .nsec = 30_000_000 }, null);
            return 0;
        }
        // queues move on by random stretches, until one of them has finished a batch's part: nothing taken means that
        // nothing had finished
        var got: usize = 0;
        while (got == 0 and f.work.items.len > 0 and f.lands != 0) got = f.stretch(tags);
        return got;
    }
    fn stretch(f: *Fake, tags: []u32) usize {
        const q: u8 = @intCast(f.prng.random().uintLessThan(u32, 4));
        var left = 1 + f.prng.random().uintLessThan(usize, 300);
        if (f.lands) |x| left = @min(left, x);
        var got: usize = 0;
        var i: usize = 0;
        while (i < f.work.items.len and left > 0 and got < tags.len) {
            const w = f.work.items[i];
            if (w.queue != q) {
                i += 1;
                continue;
            }
            @memcpy(w.at, w.from);
            if (w.last) {
                tags[got] = w.tag;
                got += 1;
            }
            _ = f.work.orderedRemove(i);
            left -= 1;
            if (f.lands) |*x| x.* -= 1;
        }
        return got;
    }
    fn there(p: *anyopaque) bool {
        return of(p).alive;
    }
    /// The card's last word: what was on its way may have landed anywhere up to now, right or torn.
    fn cut(p: *anyopaque) void {
        const f = of(p);
        for (f.work.items) |w| @memset(w.at, 0xDD);
        f.work.clearRetainingCapacity();
        f.cuts += 1;
    }
    fn close(p: *anyopaque) void {
        const f = of(p);
        f.closed = true;
        if (f.cuts == 0) cut(p);
        for (f.bufs.items) |b| {
            f.a.free(b.mem);
        }
        f.bufs.deinit(f.a);
        f.work.deinit(f.a);
    }
    fn as(f: *Fake) link.Link {
        return .{ .ptr = f, .vtable = &.{ .take = take, .give = give, .post = post, .poll = poll, .there = there, .cut = cut, .close = close } };
    }
};

fn anyHolds(r: *const Rows, p: [*]u8) bool {
    for (r.batches.items) |b| if (b.in_use and b.far != null and b.buf.ptr == p) return true;
    return false;
}

const Rig = struct {
    a: std.mem.Allocator,
    tmp: std.testing.TmpDir,
    images: [2][]u8,
    fake: *Fake,
    r: *Rows,

    fn open(a: std.mem.Allocator) !Rig {
        var g: Rig = undefined;
        g.a = a;
        g.tmp = std.testing.tmpDir(.{});
        errdefer g.tmp.cleanup();
        const io = t.io;
        g.images = .{ try image(a, 1), try image(a, 14) };
        for ([_]u32{ 1, 14 }, g.images) |l, b| {
            var nb: [32]u8 = undefined;
            try g.tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&nb, "engram-l{d}-r0of2.bin", .{l}), .data = b });
        }
        const dir = try g.tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dir);
        g.r = try Rows.open(a, dir, 0, 2, &.{ 1, 14 }, 4096);
        g.fake = try a.create(Fake);
        g.fake.* = .{ .a = a, .tables = g.images };
        return g;
    }

    fn on(g: *Rig) !?link.Why {
        return remote.open(g.r, g.fake.as(), 20 * std.time.ns_per_ms, &.{ lo + 3, lo + 77, 5 });
    }

    fn close(g: *Rig) void {
        g.r.close();
        g.a.destroy(g.fake);
        for (g.images) |b| g.a.free(b);
        g.tmp.cleanup();
    }

    fn pick(g: *Rig, rnd: std.Random, n: usize) ![]i64 {
        const idx = try g.a.alloc(i64, n);
        for (idx) |*x| x.* = @intCast(lo + rnd.uintLessThan(u64, count));
        return idx;
    }

    /// Table `li`'s rows through the reader, every byte against the arithmetic above.
    fn expect(g: *Rig, li: usize, idx: []const i64) !void {
        const out = try g.a.alloc(u16, idx.len * er.values);
        defer g.a.free(out);
        const rec = try g.a.alloc(u8, idx.len * er.row_bytes);
        defer g.a.free(rec);
        try g.r.rowsWithRecords(li, idx, out, rec);
        const layer: u64 = if (li == 0) 1 else 14;
        for (idx, 0..) |row, k| for (0..er.row_bytes) |j| if (rec[k * er.row_bytes + j] != byteOf(layer, @intCast(row), j)) {
            std.debug.print("table {d} row {d} byte {d}: {x}\n", .{ li, row, j, rec[k * er.row_bytes + j] });
            return error.WrongRow;
        };
    }
};

test "engram remote: rows asked over the link equal the table, whatever order the queues finish in" {
    var g = try Rig.open(t.allocator);
    defer g.close();
    try t.expectEqual(@as(?link.Why, null), try g.on());
    var prng = std.Random.DefaultPrng.init(1);
    const rnd = prng.random();
    g.fake.room = 1500; // the queues fill: a batch is asked in parts
    for (0..60) |round| {
        const n = if (round % 5 == 0) 6000 + rnd.uintLessThan(usize, 3000) else 1 + rnd.uintLessThan(usize, 200);
        const next = try g.pick(rnd, n);
        defer t.allocator.free(next);
        // both tables asked ahead, others read in between, then these
        for (0..2) |li| try g.r.issue(li, next);
        const now = try g.pick(rnd, 40);
        defer t.allocator.free(now);
        for (0..2) |li| try g.expect(li, now);
        for (0..2) |li| try g.expect(li, next);
    }
    try t.expect(g.r.remote == .on);
    try t.expectEqual(@as(u32, 0), g.fake.cuts);
    for (g.fake.bufs.items) |b| try t.expect(!b.used or g.fake.work.items.len > 0 or anyHolds(g.r, b.mem.ptr)); // none leaked
}

test "engram remote: lost with a piece on its way and another table's batch pending, the same call returns the rows" {
    for ([_]link.Why{ .closed, .failed, .late, .memory }) |how| for ([_]?usize{ 0, 1, 2500, 9000 }) |lands| {
        var g = try Rig.open(t.allocator);
        defer g.close();
        try t.expectEqual(@as(?link.Why, null), try g.on());
        const lost0 = shown.lost.load(.monotonic);
        var prng = std.Random.DefaultPrng.init(2);
        const rnd = prng.random();
        const small = try g.pick(rnd, 100);
        defer t.allocator.free(small);
        try g.expect(0, small);
        // 12,000 rows of table 1 and 5,000 of table 14 on their way, some landed, some batches complete
        const big = try g.pick(rnd, 12000);
        defer t.allocator.free(big);
        const other = try g.pick(rnd, 5000);
        defer t.allocator.free(other);
        g.fake.lands = lands;
        try g.r.issue(1, small);
        try g.r.issue(0, big);
        try g.r.issue(1, other);
        switch (how) {
            .closed => g.fake.alive = false,
            .failed => g.fake.fail = true,
            .late => g.fake.frozen = true,
            else => g.fake.no_memory = true,
        }
        const t0 = nowNs();
        if (how == .memory) {
            g.fake.lands = null;
            const more = try g.pick(rnd, 9000);
            defer t.allocator.free(more);
            try g.expect(0, more);
        }
        try g.expect(0, big);
        try g.expect(1, other);
        try g.expect(1, small);
        try g.expect(0, small);
        try t.expect(g.r.remote == .lost);
        try t.expectEqual(lost0 + 1, shown.lost.load(.monotonic));
        try t.expectEqual(@as(u32, 1), g.fake.cuts);
        if (how == .late) try t.expect(nowNs() - t0 >= 19 * std.time.ns_per_ms);
        // it never goes back, and the link's memory is not asked for again
        g.fake.alive = true;
        g.fake.frozen = false;
        g.fake.fail = false;
        for (0..5) |_| {
            const more = try g.pick(rnd, 3000);
            defer t.allocator.free(more);
            for (0..2) |li| try g.r.issue(li, more);
            for (0..2) |li| try g.expect(li, more);
        }
        try t.expectEqual(@as(u32, 0), g.fake.taken_after_cut);
    };
}

test "engram remote: lost half asked for, with all that was asked landed, the drive still reads the batch" {
    var g = try Rig.open(t.allocator);
    defer g.close();
    try t.expectEqual(@as(?link.Why, null), try g.on());
    g.fake.room = 1;
    g.fake.stops = true;
    var prng = std.Random.DefaultPrng.init(6);
    const idx = try g.pick(prng.random(), 200);
    defer t.allocator.free(idx);
    try g.expect(1, idx);
    try t.expect(g.r.remote == .lost);
}

test "engram remote: gone between two windows, the next read sees it before it asks" {
    var g = try Rig.open(t.allocator);
    defer g.close();
    try t.expectEqual(@as(?link.Why, null), try g.on());
    g.fake.alive = false;
    var prng = std.Random.DefaultPrng.init(3);
    const idx = try g.pick(prng.random(), 500);
    defer t.allocator.free(idx);
    try g.expect(0, idx);
    try t.expect(g.r.remote == .lost);
    try t.expectEqual(@as(usize, 0), g.fake.work.items.len);
}

test "engram remote: a thread that looks 100 ms late finds its rows and loses nothing" {
    var g = try Rig.open(t.allocator);
    defer g.close();
    try t.expectEqual(@as(?link.Why, null), try g.on());
    var prng = std.Random.DefaultPrng.init(4);
    const idx = try g.pick(prng.random(), 300);
    defer t.allocator.free(idx);
    try g.r.issue(0, idx);
    _ = std.c.nanosleep(&.{ .sec = 0, .nsec = 100_000_000 }, null);
    try g.expect(0, idx);
    try t.expect(g.r.remote == .on);
}

test "engram remote: off its core for longer than the limit right after a look, a thread finds its rows at the next one" {
    var g = try Rig.open(t.allocator);
    defer g.close();
    g.fake.naps = 1; // while the opening compares
    try t.expectEqual(@as(?link.Why, null), try g.on());
    var prng = std.Random.DefaultPrng.init(5);
    for ([_]enum { rows, drain, ask }{ .rows, .drain, .ask }) |where| {
        const idx = try g.pick(prng.random(), 300);
        defer t.allocator.free(idx);
        g.fake.room = if (where == .ask) 64 else 1 << 20;
        if (where == .ask) g.fake.naps = 2; // the first look is the one before anything is asked
        try g.r.issue(0, idx);
        if (where != .ask) g.fake.naps = 1;
        if (where == .drain) for (g.r.batches.items, 0..) |b, bi| if (b.in_use) try g.r.drain(@intCast(bi));
        try g.expect(0, idx);
        try t.expectEqual(@as(u32, 0), g.fake.naps);
        try t.expect(g.r.remote == .on);
    }
}

test "engram remote: a table with one wrong byte is not used" {
    // the first record, the last, one of the manifest's
    for ([_]u64{ 0, count - 1, 77 }) |row| {
        var g = try Rig.open(t.allocator);
        defer g.close();
        const theirs = try t.allocator.dupe(u8, g.images[1]);
        defer t.allocator.free(theirs);
        theirs[er.header_bytes + row * er.row_bytes + 263] ^= 1;
        g.fake.tables[1] = theirs;
        try t.expectEqual(link.Why.identity, (try g.on()).?);
        try t.expect(g.fake.closed and g.r.remote == .off);
    }
}
