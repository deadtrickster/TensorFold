//! Two ranks' real stores over real files, one drive slow or full, and a link that gives a silent peer up (#295).
const std = @import("std");
const t = std.testing;
const sessions = @import("kv").sessions;
const lockstep = @import("lockstep.zig");
const session_jobs = @import("session_jobs.zig");
const Store = sessions.Store;
const Bounded = sessions.store.Bounded;

/// The link's patience (120 s on the machines) and a drive that needs longer than that.
const patience_ms = 1000;
const slow_ms = 2500;

const page = 64;
const chat_len = 3 * page + 5;
const fams = [_]sessions.Family{.{ .name = "comp.2", .ratio = 2, .row_bytes = 584 }};

/// The exchange both ranks must enter: a rank alone in it for longer than the link waits gets error.PeerFailed.
const Link = struct {
    votes: [1 << 14][2]std.atomic.Value(u8) = @splat(@splat(.init(0))),

    const End = struct {
        link: *Link,
        me: usize,
        round: usize = 0,

        fn all(ptr: *anyopaque, ok: bool) anyerror!bool {
            const e: *End = @ptrCast(@alignCast(ptr));
            const v = &e.link.votes[e.round];
            e.round += 1;
            v[e.me].store(if (ok) 1 else 2, .release);
            var waited: usize = 0;
            while (v[1 - e.me].load(.acquire) == 0) : (waited += 1) {
                if (waited == patience_ms) return error.PeerFailed;
                try t.io.sleep(.fromMilliseconds(1), .awake);
            }
            return ok and v[1 - e.me].load(.acquire) == 1;
        }

        fn agree(e: *End) lockstep.Agree {
            return .{ .ctx = e, .all = all };
        }
    };
};

const Drive = enum { good, slow, full };

/// The host pool, its page reads (what a park writes from) and writes (what a restore fills) as slow as the drive.
const Pages = struct {
    host: sessions.HostPool,
    drive: Drive = .good,

    fn store(p: *Pages) sessions.PageStore {
        return .{ .ptr = p, .vtable = &.{ .read = read, .write = write, .copyPage = copy, .fence = fence, .waitFence = waitFence, .publish = publish } };
    }
    fn of(ptr: *anyopaque) !*Pages {
        const p: *Pages = @ptrCast(@alignCast(ptr));
        switch (p.drive) {
            .good => {},
            .slow => try t.io.sleep(.fromMilliseconds(slow_ms), .awake),
            .full => return error.NoSpaceLeft,
        }
        return p;
    }
    fn read(ptr: *anyopaque, fam: u32, pages: []const u32, dst: []u8) anyerror!void {
        return (try of(ptr)).host.store().read(fam, pages, dst);
    }
    fn write(ptr: *anyopaque, fam: u32, pages: []const u32, src: []const u8) anyerror!void {
        return (try of(ptr)).host.store().write(fam, pages, src);
    }
    fn copy(ptr: *anyopaque, fam: u32, src: u32, dst: u32) anyerror!void {
        const p: *Pages = @ptrCast(@alignCast(ptr));
        return p.host.store().copyPage(fam, src, dst);
    }
    fn fence(_: *anyopaque) anyerror!u64 {
        return 0;
    }
    fn waitFence(_: *anyopaque, _: u64) anyerror!void {}
    fn publish(_: *anyopaque) anyerror!void {}
};

/// A kept state of 3,000 bytes, the same on both ranks.
const State = struct {
    var bytes: [3000]u8 = @splat(7);
    fn bounded() Bounded {
        return .{ .ptr = &bytes, .vtable = &.{ .nbytes = nbytes, .blobs = blobs, .release = release }, .logical_bytes = 3000 };
    }
    fn nbytes(_: *anyopaque) u64 {
        return 3000;
    }
    fn blobs(_: *anyopaque, gpa: std.mem.Allocator) anyerror![]sessions.disk.Blob {
        const out = try gpa.alloc(sessions.disk.Blob, 1);
        out[0] = .{ .name = "rings", .bytes = &bytes, .owned = false };
        return out;
    }
    fn release(_: *anyopaque) void {}
};

const Rank = struct {
    pool: sessions.Pool,
    pages: Pages,
    disk: *sessions.Disk,
    store: Store,
    slot: *sessions.Slot,
    end: Link.End,
    threaded: bool,
    err: ?anyerror = null,

    fn init(r: *Rank, root: []const u8, link: *Link, me: u32, drive: Drive, threaded: bool) !void {
        r.pool = try sessions.Pool.init(t.allocator, .{ .families = &fams, .page = page }, 64 * page, 2, me);
        r.pages = .{ .host = try sessions.HostPool.init(t.allocator, &r.pool), .drive = drive };
        r.disk = try sessions.Disk.open(t.allocator, t.io, .{ .root = root, .compat = @splat(7), .rank = me, .world = 2, .chunk = 64 << 10, .staging = 4, .lanes = 2, .min_tokens = 1 });
        // room for two states: the third save writes the oldest chat, and only that one
        r.store = try Store.init(t.allocator, t.io, &r.pool, r.pages.store(), r.disk, .{ .ram_bytes = 6000, .skip_covered = false, .delta = false, .async_io = threaded });
        r.slot = try r.pool.newSlot(16 * page);
        r.end = .{ .link = link, .me = me };
        r.threaded = threaded;
        r.err = null;
    }

    fn deinit(r: *Rank) void {
        r.store.deinit();
        r.disk.close();
        r.pages.host.deinit();
        r.pool.deinit();
    }

    fn ids(chat: u32) [chat_len]i32 {
        var v: [chat_len]i32 = undefined;
        for (&v, 0..) |*x, i| x.* = @intCast(chat * 100_000 + i);
        return v;
    }

    fn settle(r: *Rank) !void {
        if (!r.threaded) return r.store.settleAll();
        try session_jobs.settle(&r.store, r.end.agree(), t.io, @intCast(r.end.me));
    }

    /// sessions_gpu.savePrompt, then the next piece of the prompt: its page vote (pool_growth.reserve).
    fn run(r: *Rank) void {
        r.err = if (r.prompts()) |_| null else |e| e;
    }

    fn prompts(r: *Rank) !void {
        for (1..4) |chat| {
            const v = ids(@intCast(chat));
            try r.slot.ensure(v.len);
            _ = try r.store.save(r.slot, State.bounded(), &v, 1, 0);
            try r.settle();
            _ = try r.slot.releaseAll();
            if (!try Link.End.all(&r.end, true)) return error.PoolExhausted;
        }
    }

    fn has(r: *Rank, chat: u32) !?sessions.store.Hit {
        const v = ids(chat) ++ [_]i32{9};
        return r.store.find(1, &v);
    }

    fn files(r: *Rank) !usize {
        var n: usize = 0;
        var it = r.disk.dir.iterate();
        while (try it.next(t.io)) |_| n += 1;
        return n;
    }
};

const Pair = struct {
    tmp: std.testing.TmpDir,
    root: [:0]u8,
    link: *Link,
    ranks: [2]Rank,

    fn init(p: *Pair, drive: Drive, threaded: bool) !void {
        p.tmp = t.tmpDir(.{});
        try p.tmp.dir.createDirPath(t.io, "tier");
        p.root = try p.tmp.dir.realPathFileAlloc(t.io, "tier", t.allocator);
        p.link = try t.allocator.create(Link);
        p.link.* = .{};
        for (&p.ranks, 0..) |*r, me| try r.init(p.root, p.link, @intCast(me), if (me == 1) drive else .good, threaded);
    }
    fn deinit(p: *Pair) void {
        for (&p.ranks) |*r| r.deinit();
        t.allocator.destroy(p.link);
        t.allocator.free(p.root);
        p.tmp.cleanup();
    }
    fn both(p: *Pair, comptime f: fn (*Rank) void) !void {
        const other = try std.Thread.spawn(.{}, f, .{&p.ranks[1]});
        f(&p.ranks[0]);
        other.join();
    }
};

test "a slow drive on one rank: written on the launching thread the peer gives up, on the store's thread the pair goes on" {
    {
        var p: Pair = undefined;
        try p.init(.slow, false);
        defer p.deinit();
        try p.both(Rank.run);
        // #295: the fast rank alone in a vote of a few bytes, the slow one still in its write
        try t.expectEqual(@as(?anyerror, error.PeerFailed), p.ranks[0].err);
    }
    var p: Pair = undefined;
    try p.init(.slow, true);
    defer p.deinit();
    try p.both(Rank.run);
    for (&p.ranks) |*r| {
        try t.expectEqual(@as(?anyerror, null), r.err);
        // the oldest chat alone left RAM, and its file is there
        try t.expectEqual(@as(u64, 1), r.store.stats.parks);
        try t.expectEqual(@as(usize, 1), try r.files());
        try t.expect(!(try r.has(1)).?.ram and (try r.has(2)).?.ram and (try r.has(3)).?.ram);
    }
    try p.both(restore);
    for (&p.ranks) |*r| {
        try t.expectEqual(@as(?anyerror, null), r.err);
        try t.expectEqual(@as(u64, 4 * page), r.slot.tokens()); // the chat's 197 tokens in whole pages
        _ = try r.slot.releaseAll();
    }
}

/// sessions_gpu.restoreAs of the chat on the drive: begun, waited for together, then settled.
fn restore(r: *Rank) void {
    r.err = if (restored(r)) |_| null else |e| e;
}

fn restored(r: *Rank) !void {
    const j = try r.store.beginRestore((try r.has(1)).?.id, r.slot);
    try session_jobs.wait(&r.store, r.end.agree(), t.io);
    var got = (try r.store.settle(j)).?;
    defer got.deinit(t.allocator);
    if (!try Link.End.all(&r.end, true)) return error.PoolExhausted;
}

test "a drive only one rank finds full: the conversation is kept on neither, and both go on" {
    {
        var p: Pair = undefined;
        try p.init(.full, false);
        defer p.deinit();
        try p.both(Rank.run);
        try t.expectEqual(@as(?anyerror, error.NoSpaceLeft), p.ranks[1].err); // one rank's end, so the pair's
        try t.expectEqual(@as(?anyerror, error.PeerFailed), p.ranks[0].err);
    }
    var p: Pair = undefined;
    try p.init(.full, true);
    defer p.deinit();
    try p.both(Rank.run);
    for (&p.ranks) |*r| {
        try t.expectEqual(@as(?anyerror, null), r.err);
        try t.expectEqual(@as(usize, 0), try r.files());
        try t.expect((try r.has(1)) == null and (try r.has(2)).?.ram and (try r.has(3)).?.ram);
        try t.expectEqual(@as(u32, 2), r.store.ram_count);
        try t.expectEqual(@as(u64, 6000), r.store.bounded_total);
    }
}
