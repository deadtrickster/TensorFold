// Image prompts in pieces: the round planner's actual pieces read each image row from the one vision row table, and
// the actual session store resumes the same picture across pieces but never a different one (0081 keys).
const std = @import("std");
const sessions = @import("sessions");
const sched = @import("sched.zig");
const sess = @import("sess.zig");
const vp = @import("vision_pieces.zig");
const marks = @import("marks.zig");
const t = std.testing;

const Img = struct { at: u32, tokens: u32 };

/// The request's cache key (0081's shape): text rows their ids, a picture's rows top-bit words of its content.
fn requestKey(a: std.mem.Allocator, ids: []const u32, images: []const Img, pictures: []const u32) ![]u32 {
    const out = try a.dupe(u32, ids);
    for (images, pictures) |im, pic| for (0..im.tokens) |k| {
        out[im.at + k] = 0x8000_0000 | (pic *% 7919 +% @as(u32, @intCast(k)));
    };
    return out;
}

fn textIds(a: std.mem.Allocator, n: usize, seed: u32) ![]u32 {
    const out = try a.alloc(u32, n);
    for (out, 0..) |*x, i| x.* = 1000 + seed + @as(u32, @intCast(i % 5000));
    return out;
}

/// The planner's pieces of one request admitted alone (no store: nothing cached) at `rows` a round.
fn piecesOf(a: std.mem.Allocator, n: u64, rows: u64, cached_store: ?sched.Store) !std.ArrayList(sched.Piece) {
    return piecesMarked(a, n, rows, cached_store, null);
}

/// The target's marks of an admitted request: planned after its resume and handed to the planner (target.zig
/// `markPieces`, sched_host.zig `began`). `hints` null: TF_DSV41_SESSION_MARKS=0 (`Plan.setFinal`).
const Marking = struct { plan: *vp.Plan, hints: ?marks.Hints };

fn piecesMarked(a: std.mem.Allocator, n: u64, rows: u64, cached_store: ?sched.Store, mark: ?Marking) !std.ArrayList(sched.Piece) {
    var p = sched.Planner.init(a, .{ .rows = rows, .sessions = cached_store != null });
    defer p.deinit();
    var r = p.beginAdmit();
    defer r.deinit(a);
    const v = try p.admit(&r, .{ .key = 1, .n = n, .max_new = 16, .submitted = 0 }, cached_store, 0, null);
    try t.expect(v == .admit);
    if (mark) |m| {
        const cached = p.seq(1).?.done;
        if (m.hints) |h| m.plan.setMarks(n, cached, savePoint(n, cached), h, .{}) else m.plan.setFinal(cached, savePoint(n, cached), .{});
        p.setCuts(1, m.plan.cuts[0..m.plan.n_cuts]);
    }
    var all: std.ArrayList(sched.Piece) = .empty;
    var out: std.ArrayList(sched.Piece) = .empty;
    defer out.deinit(a);
    var finals: std.ArrayList(usize) = .empty;
    defer finals.deinit(a);
    while (true) {
        try p.plan(null, &out, &finals);
        try all.appendSlice(a, out.items);
        if (finals.items.len > 0) break;
        p.after(0.01, 0.01);
    }
    return all;
}

test "vision pieces: an early image then long text reads each image row from the one table, piece by piece" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const n: usize = 9000;
    const ids = try textIds(a, n, 0);
    // an early image across the first piece boundary, a later one inside a piece
    const images = [_]Img{ .{ .at = 1000, .tokens = 1500 }, .{ .at = 5000, .tokens = 300 } };
    const total_rows: usize = 1800;
    var plan = try vp.Plan.init(a, ids, &images, &.{}, .{ .sessions = false });
    defer plan.deinit(a);
    try t.expectEqual(@as(u64, 1000), plan.text_end);
    try t.expectEqual(@as(u64, 5300), plan.img_end);
    for ([_]u64{ 2048, 512, 4096 }) |rows| {
        var pieces = try piecesOf(a, n, rows, null);
        const seen = try a.alloc(u32, total_rows);
        @memset(seen, 0);
        var next: u64 = 0;
        var reading: usize = 0;
        for (pieces.items) |q| {
            try t.expectEqual(next, q.start); // the pieces cover the prompt in order
            next = q.end;
            var wants = false;
            for (q.start..q.end) |pos| {
                const want: u32 = if (pos >= 1000 and pos < 2500)
                    vp.vbase + @as(u32, @intCast(pos - 1000))
                else if (pos >= 5000 and pos < 5300)
                    vp.vbase + 1500 + @as(u32, @intCast(pos - 5000))
                else
                    ids[pos];
                try t.expectEqual(want, plan.model.?[pos]);
                if (want >= vp.vbase) {
                    seen[want - vp.vbase] += 1;
                    wants = true;
                }
            }
            try t.expectEqual(wants, plan.reads(q.start, q.end));
            reading += @intFromBool(wants);
        }
        try t.expectEqual(@as(u64, n - 1), next); // the last token: the first decode window's
        for (seen) |c| try t.expectEqual(@as(u32, 1), c); // every image row read once, at its table index
        try t.expect(reading >= 2 and reading < pieces.items.len); // image pieces and text-only pieces
        pieces.deinit(a);
    }
}

const fams = [_]sessions.Family{.{ .name = "comp.1", .ratio = 1, .row_bytes = 4 }};

const Bound = struct {
    fn bytes(_: *anyopaque) u64 {
        return 8;
    }
    fn blobs(_: *anyopaque, _: std.mem.Allocator) ![]sessions.disk.Blob {
        return error.Unused;
    }
    fn release(_: *anyopaque) void {}
    var one: u8 = 0;
    fn bounded() sessions.store.Bounded {
        return .{ .ptr = &one, .vtable = &.{ .nbytes = bytes, .blobs = blobs, .release = release } };
    }
};

/// A rank's session store and one slot, as sessions_gpu.zig drives them: rows commit by `commitWord`, snapshots at
/// the planner's save points, lookups by the plan's probe.
const World = struct {
    a: std.mem.Allocator,
    pool: sessions.Pool,
    host: sessions.HostPool,
    store: sessions.Store,
    /// the request the planner asks about
    plan: *const vp.Plan = undefined,
    ids: []const u32 = &.{},
    const tag: u32 = 41;

    fn init(w: *World, a: std.mem.Allocator) !void {
        w.a = a;
        w.pool = try sessions.Pool.init(a, .{ .families = &fams, .page = 16 }, 1 << 17, 1, 0);
        w.host = try sessions.HostPool.init(a, &w.pool);
        w.store = try sessions.Store.init(a, t.io, &w.pool, w.host.store(), null, .{});
    }

    fn deinit(w: *World) void {
        w.store.deinit();
        w.host.deinit();
        w.pool.deinit();
    }

    /// Sessions.find: the longest entry ending outside the prompt's images (`spans`).
    fn findIn(w: *World, probe: []const u32, spans: []const [2]u64) !?sessions.store.Hit {
        const x = try w.a.alloc(i32, probe.len);
        for (x, probe) |*d, s| d.* = @intCast(s);
        const h = (try vp.findOutside(&w.store, tag, x, spans)) orelse return null;
        return if (h.pos >= probe.len) null else h;
    }

    fn find(w: *World, probe: []const u32) !?sessions.store.Hit {
        return w.findIn(probe, &.{});
    }

    fn lookFn(ctx: *anyopaque, _: usize) anyerror!sched.Store.Look {
        const w: *World = @ptrCast(@alignCast(ctx));
        const h = (try w.findIn(w.plan.probe(w.ids), w.plan.spans)) orelse return .{ .miss = w.store.last };
        return .{ .hit = .{ .id = h.id, .pos = h.pos, .ram = h.ram }, .miss = w.store.last };
    }

    fn poolFn(ctx: *anyopaque, _: usize, hit: ?sched.Store.Hit, keep: []const u32, extra: u32, spills: *std.ArrayList(u32)) anyerror!sess.Plan {
        const w: *World = @ptrCast(@alignCast(ctx));
        const h: ?sessions.store.Hit = if (hit) |x| .{ .id = x.id, .pos = x.pos, .ram = x.ram } else null;
        return sess.admit(&w.store, h, w.ids.len, 16, 1 << 15, keep, extra, spills);
    }

    fn storeOf(w: *World) sched.Store {
        return .{ .ctx = w, .vtable = &.{ .look = lookFn, .pool = poolFn } };
    }

    /// One request through its pieces: the rows each piece commits (key words inside the key), its snapshots where
    /// the plan keeps them. Returns the planner's cached rows and whether any piece read the vision rows.
    const Served = struct { cached: u64, read: bool, cuts: []const u64 = &.{} };

    /// TF_DSV41_SESSION_MARKS=0: the planner's save alone, moved before an image it falls inside (`Plan.setFinal`).
    fn serve(w: *World, ids: []const u32, plan: *const vp.Plan, rows: u64) !Served {
        return w.serveMarked(ids, plan, rows, null);
    }

    /// `serve` with TF_DSV41_SESSION_MARKS (`hints` not null): the plan's marks from the request's hints (target.zig
    /// `markPieces`), a snapshot at each as the piece passes it (target.zig `piece`).
    fn serveMarked(w: *World, ids: []const u32, plan_in: *const vp.Plan, rows: u64, hints: ?marks.Hints) !Served {
        w.plan = plan_in;
        w.ids = ids;
        var marked = plan_in.*;
        marked.n_cuts = 0;
        var pieces = try piecesMarked(w.a, ids.len, rows, w.storeOf(), .{ .plan = &marked, .hints = hints });
        defer pieces.deinit(w.a);
        const cached = pieces.items[0].start;
        const plan = &marked;
        const slot = try w.pool.newSlot(1 << 15);
        var hist: std.ArrayList(i32) = .empty;
        // a resume puts the entry's words (the probe's) in the history, as Sessions.resumeHit
        for (plan.probe(ids)[0..@intCast(cached)]) |x| try hist.append(w.a, @intCast(x));
        const key: []const u32 = plan.key orelse &.{};
        const model = plan.model orelse ids;
        var read = false;
        for (pieces.items) |q| {
            read = read or plan.reads(q.start, q.end);
            // the planner ends a piece at each mark: none runs through one (its snapshot returns to the scheduler)
            try t.expect(!plan.crosses(q.start, q.end));
            var from = q.start;
            for (plan.cutsIn(q.start, q.end)) |c| {
                for (from..c) |at| try hist.append(w.a, @intCast(vp.commitWord(key, at, model[at])));
                try slot.ensure(c);
                if (c != q.end or !q.save) _ = try w.store.save(slot, Bound.bounded(), hist.items, tag, 1);
                from = c;
            }
            for (from..q.end) |at| try hist.append(w.a, @intCast(vp.commitWord(key, at, model[at])));
            try slot.ensure(q.end);
            if (q.save and plan.keeps(q.end)) _ = try w.store.save(slot, Bound.bounded(), hist.items, tag, 1);
        }
        _ = try slot.releaseAll();
        return .{ .cached = cached, .read = read, .cuts = try w.a.dupe(u64, plan.cuts[0..plan.n_cuts]) };
    }
};

/// ced.savePoint: the planner's save of a prompt of `n` rows resumed at `at`.
fn savePoint(n: u64, at: u64) ?u64 {
    const s = sched.snapshotPoint(n);
    return if (s > at and s >= 64) s else null;
}

/// core/cache_salt_key.zig's shape: the first four words masked by the salt, the first with the top bit.
fn saltKey(a: std.mem.Allocator, ids: []const u32, mask: [4]u32) ![]u32 {
    const out = try a.dupe(u32, ids);
    for (out[0..4], mask) |*w, m| w.* ^= m;
    out[0] = 0x8000_0000 | (out[0] & 0x7fff_ffff);
    return out;
}

test "salted text prompts (TF_DSV41_CACHE_SALT): the same salt resumes, no salt and another salt find nothing of it" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w: World = undefined;
    try w.init(a);
    defer w.deinit();
    const n: usize = 9000;
    const ids = try textIds(a, n, 0);
    const none: []const Img = &.{};
    const one = try vp.Plan.init(a, ids, none, try saltKey(a, ids, .{ 0x1234_5678, 0x9abc_def0, 0x0f1e_2d3c, 0xffff_0001 }), .{});
    const two = try vp.Plan.init(a, ids, none, try saltKey(a, ids, .{ 0x1334_5678, 0x9abc_def0, 0x0f1e_2d3c, 0xffff_0001 }), .{});
    const plain = try vp.Plan.init(a, ids, none, ids, .{});
    try t.expect(plain.key == null); // no salt: keyed by its ids, as without the switch
    try t.expectEqual(@as(u64, 0), (try w.serve(ids, &one, 2048)).cached); // the cold read
    try t.expectEqual(sched.snapshotPoint(n), (try w.serve(ids, &one, 2048)).cached); // its replay
    try t.expectEqual(@as(u64, 0), (try w.serve(ids, &two, 2048)).cached);
    try t.expectEqual(@as(u64, 0), (try w.serve(ids, &plain, 2048)).cached);
    try t.expectEqual(sched.snapshotPoint(n), (try w.serve(ids, &plain, 2048)).cached);
    try t.expectEqual(sched.snapshotPoint(n), (try w.serve(ids, &one, 2048)).cached); // each still finds its own
    // a salted prompt whose key cannot be kept by words is an error, never a plain lookup
    const key = try saltKey(a, ids, .{ 1, 2, 3, 4 });
    try t.expectError(error.BadSessionKey, vp.Plan.init(a, ids, none, key, .{ .served = false }));
    try t.expectError(error.BadSessionKey, vp.Plan.init(a, ids, none, key[0 .. n - 1], .{}));
}

/// [system: sys rows][user: 10 text rows, an image of `img` rows, text][assistant][user: question], n rows; the
/// question's last `q` rows (before the 2-row generation suffix) vary with `seed`.
fn chat(a: std.mem.Allocator, sys: usize, img: u32, n: usize, q: usize, seed: u32) !struct { ids: []u32, images: [1]Img } {
    const ids = try textIds(a, n, 0);
    for (ids[n - 2 - q .. n - 2], 0..) |*x, i| x.* = 90_000 + seed * 100 + @as(u32, @intCast(i));
    return .{ .ids = ids, .images = .{.{ .at = @intCast(sys + 10), .tokens = img }} };
}

test "vision pieces: marks: the next question resumes at the system block, never past another picture" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // the GPU case: a 19.5k system block, an image of 704 rows, the question's 8 rows end 2 rows before the prompt's
    // end; the planner's one save (snapshotPoint(n), 2 rows from the end) lies inside the question
    const sys: usize = 19_524;
    const n: usize = 20_290;
    const q1 = try chat(a, sys, 704, n, 8, 1);
    const q2 = try chat(a, sys, 704, n, 8, 2);
    const first_diff = n - 2 - 8;
    try t.expect(sched.snapshotPoint(n) > first_diff);
    const hints: marks.Hints = .{ .shared = &.{ sys - 2048, sys - 512, sys } }; // chat.zig shared_prefixes; no starts
    {
        // today (pieces, no marks): the next question finds nothing, image or not in the prompt
        var w: World = undefined;
        try w.init(a);
        defer w.deinit();
        const p1 = try vp.Plan.init(a, q1.ids, &q1.images, try requestKey(a, q1.ids, &q1.images, &.{1}), .{});
        _ = try w.serve(q1.ids, &p1, 2048);
        const p2 = try vp.Plan.init(a, q2.ids, &q2.images, try requestKey(a, q2.ids, &q2.images, &.{1}), .{});
        // Mode M1: even without marks, the pre-image prefix (19,520) survives when the post-image question changes
        try t.expectEqual(@as(u64, sys / 16 * 16), (try w.serve(q2.ids, &p2, 2048)).cached);
        // the same request again resumes at its own save
        const p1b = try vp.Plan.init(a, q1.ids, &q1.images, try requestKey(a, q1.ids, &q1.images, &.{1}), .{});
        try t.expectEqual(sched.snapshotPoint(n), (try w.serve(q1.ids, &p1b, 2048)).cached);
    }
    {
        // marks in pieces: the system block's end (19,520 on the grid) is kept; the rewind point is within `gap` of it
        var w: World = undefined;
        try w.init(a);
        defer w.deinit();
        const p1 = try vp.Plan.init(a, q1.ids, &q1.images, try requestKey(a, q1.ids, &q1.images, &.{1}), .{});
        _ = try w.serveMarked(q1.ids, &p1, 2048, hints);
        const p2 = try vp.Plan.init(a, q2.ids, &q2.images, try requestKey(a, q2.ids, &q2.images, &.{1}), .{});
        const r2 = try w.serveMarked(q2.ids, &p2, 2048, hints);
        try t.expectEqual(@as(u64, sys / 16 * 16), r2.cached);
        try t.expect(r2.read); // resumed before the image: its rows read again
        // another picture with the same ids and text: at most the text before its image
        const p3 = try vp.Plan.init(a, q2.ids, &q2.images, try requestKey(a, q2.ids, &q2.images, &.{2}), .{});
        const r3 = try w.serveMarked(q2.ids, &p3, 2048, hints);
        try t.expect(r3.cached <= q2.images[0].at);
        // without a key the marks stop at the first image
        var nk = try vp.Plan.init(a, q2.ids, &q2.images, &.{}, .{});
        nk.setMarks(n, 0, savePoint(n, 0), hints, .{});
        for (nk.cuts[0..nk.n_cuts]) |c| try t.expect(c <= nk.text_end);
    }
}

test "vision pieces: marks: text after the image, the question changed: the rewind point past the same picture only" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w: World = undefined;
    try w.init(a);
    defer w.deinit();
    // an image at row 20, then 16k of text, then the question: no system block, the rewind mark end - 1,024
    const n: usize = 16_850;
    const q1 = try chat(a, 10, 700, n, 8, 1);
    const q2 = try chat(a, 10, 700, n, 8, 2);
    try t.expect(sched.snapshotPoint(n) > n - 10);
    const p1 = try vp.Plan.init(a, q1.ids, &q1.images, try requestKey(a, q1.ids, &q1.images, &.{1}), .{});
    _ = try w.serveMarked(q1.ids, &p1, 2048, .{});
    const p2 = try vp.Plan.init(a, q2.ids, &q2.images, try requestKey(a, q2.ids, &q2.images, &.{1}), .{});
    const r2 = try w.serveMarked(q2.ids, &p2, 2048, .{});
    try t.expectEqual(@as(u64, sched.snapshotPoint(n) - 1024), r2.cached);
    try t.expect(!r2.read);
    // the same rows with another picture: never past its image (here nothing: the text before it is 20 rows)
    const p3 = try vp.Plan.init(a, q2.ids, &q2.images, try requestKey(a, q2.ids, &q2.images, &.{2}), .{});
    try t.expect((try w.find(p3.probe(q2.ids))) == null);
    try t.expectEqual(@as(u64, 0), (try w.serveMarked(q2.ids, &p3, 2048, .{})).cached);
}

/// server/image_key.zig `row`: image row `j`'s request cache-key word for a picture of identity `hash`.
fn imageRow(hash: u64, j: usize) u32 {
    return 0x8000_0000 | @as(u32, @truncate(std.hash.Wyhash.hash(hash, std.mem.asBytes(&j)) & 0x7fff_ffff));
}

/// The request's cache key with each image's rows as the server words them (image_key.row).
fn servedKey(a: std.mem.Allocator, ids: []const u32, images: []const Img, hashes: []const u64) ![]u32 {
    const out = try a.dupe(u32, ids);
    for (images, hashes) |im, h| for (0..im.tokens) |k| {
        out[im.at + k] = imageRow(h, k);
    };
    return out;
}

// The review's B1: two pictures whose first row words agree after sessWord (30 bits), a mark inside the image
test "vision pieces: marks: a cut inside an image moves before it; another picture never resumes past its start" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const pic_a: u64 = 29362;
    const pic_b: u64 = 50013;
    try t.expectEqual(try vp.sessWord(imageRow(pic_a, 0)), try vp.sessWord(imageRow(pic_b, 0)));
    try t.expect(imageRow(pic_a, 0) != imageRow(pic_b, 0));
    try t.expect(imageRow(pic_a, 1) != imageRow(pic_b, 1));
    const n: usize = 5122;
    const ids = try textIds(a, n, 0);
    const images = [_]Img{.{ .at = 4095, .tokens = 704 }};
    // no system hints, pieces of 2,048: the final save 5,120, the rewind end - 1,024 = 4,096 inside the image
    try t.expectEqual(@as(u64, 5120), sched.snapshotPoint(n));
    var w: World = undefined;
    try w.init(a);
    defer w.deinit();
    const pa = try vp.Plan.init(a, ids, &images, try servedKey(a, ids, &images, &.{pic_a}), .{});
    try t.expectEqual(@as(?u64, 4095), pa.inside(4096));
    try t.expectEqual(@as(u64, 4080), pa.back(4096, 16));
    try t.expect(!pa.keeps(4096) and pa.keeps(4080) and pa.keeps(4799) and pa.keeps(5120));
    const ra = try w.serveMarked(ids, &pa, 2048, .{});
    try t.expectEqual(@as(u64, 0), ra.cached);
    try t.expectEqualSlices(u64, &.{4080}, ra.cuts); // moved back to the grid before the image; 5,120 the planner's
    // the same picture again: the whole saved prefix
    const pa2 = try vp.Plan.init(a, ids, &images, try servedKey(a, ids, &images, &.{pic_a}), .{});
    try t.expectEqual(@as(u64, 5120), (try w.serveMarked(ids, &pa2, 2048, .{})).cached);
    // the other picture, its first row word the same: the text before the image only
    const pb = try vp.Plan.init(a, ids, &images, try servedKey(a, ids, &images, &.{pic_b}), .{});
    const rb = try w.serveMarked(ids, &pb, 2048, .{});
    try t.expect(rb.cached <= 4095);
    try t.expectEqual(@as(u64, 4080), rb.cached);
    try t.expect(rb.read); // its image rows run again
}

test "vision pieces: marks: a cut after a whole image stays; the same picture with another question resumes there" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const n: usize = 6000;
    const images = [_]Img{.{ .at = 4095, .tokens = 704 }};
    const q1 = try textIds(a, n, 0);
    const q2 = try a.dupe(u32, q1);
    for (q2[n - 26 .. n - 2], 0..) |*x, i| x.* = 90_000 + @as(u32, @intCast(i)); // the question: over the final save
    var w: World = undefined;
    try w.init(a);
    defer w.deinit();
    const p1 = try vp.Plan.init(a, q1, &images, try servedKey(a, q1, &images, &.{29362}), .{});
    const r1 = try w.serveMarked(q1, &p1, 2048, .{});
    // the rewind point end - 1,024 = 4,960 is past the image's end (4,799): kept where it stands
    // Mode M1: pre-image cut (4080) is preserved alongside the post-image rewind cut (4960)
    try t.expectEqualSlices(u64, &.{ 4080, sched.snapshotPoint(n) - 1024 }, r1.cuts);
    const p2 = try vp.Plan.init(a, q2, &images, try servedKey(a, q2, &images, &.{29362}), .{});
    const r2 = try w.serveMarked(q2, &p2, 2048, .{});
    try t.expectEqual(@as(u64, sched.snapshotPoint(n) - 1024), r2.cached);
    try t.expect(!r2.read);
    // another picture: never past its image's start
    const p3 = try vp.Plan.init(a, q2, &images, try servedKey(a, q2, &images, &.{50013}), .{});
    try t.expect((try w.serveMarked(q2, &p3, 2048, .{})).cached <= 4095);
}

test "vision pieces: marks: a final save inside an image moves before it, the planner's vetoed; abandon inside too" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // an image to the prompt's end: snapshotPoint(5,000) = 4,992 falls inside [4,001, 4,996)
    const n: usize = 5000;
    const ids = try textIds(a, n, 0);
    const images = [_]Img{.{ .at = 4001, .tokens = 995 }};
    var w: World = undefined;
    try w.init(a);
    defer w.deinit();
    const p1 = try vp.Plan.init(a, ids, &images, try servedKey(a, ids, &images, &.{29362}), .{});
    try t.expect(!p1.keeps(sched.snapshotPoint(n))); // the planner's save and a leaving prompt's rows there: vetoed
    try t.expect(!p1.keeps(4048));
    const r1 = try w.serveMarked(ids, &p1, 2048, .{});
    // the final save moved to 4,000 (a cut of ours), the rewind point 1,024 before it
    try t.expectEqualSlices(u64, &.{ 2976, 4000 }, r1.cuts);
    const p2 = try vp.Plan.init(a, ids, &images, try servedKey(a, ids, &images, &.{29362}), .{});
    try t.expectEqual(@as(u64, 4000), (try w.serveMarked(ids, &p2, 2048, .{})).cached);
    const p3 = try vp.Plan.init(a, ids, &images, try servedKey(a, ids, &images, &.{50013}), .{});
    try t.expectEqual(@as(u64, 4000), (try w.serveMarked(ids, &p3, 2048, .{})).cached);
    // two images back to back: a cut in the second moves before the first as well
    const two = [_]Img{ .{ .at = 1000, .tokens = 20 }, .{ .at = 1020, .tokens = 40 } };
    const pt = try vp.Plan.init(a, ids, &two, try servedKey(a, ids, &two, &.{ 1, 2 }), .{});
    try t.expectEqual(@as(u64, 992), pt.back(1030, 16));
    try t.expectEqual(@as(u64, 1020), pt.back(1020, 16)); // the first image whole: stays
}

// The second review's B1: an entry ending inside an image, written by a plan without the image intervals (the
// whole prefill, an older build): the lookup passes it over for the longest entry ending before the image
test "vision pieces: a stored entry ending inside an image never resumes, whoever wrote it" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const n: usize = 5122;
    const ids = try textIds(a, n, 0);
    const images = [_]Img{.{ .at = 4095, .tokens = 704 }};
    var w: World = undefined;
    try w.init(a);
    defer w.deinit();
    // A without intervals: its marks at the system hint 2,048 and the rewind point 4,096, one row into the image
    var legacy = try vp.Plan.init(a, ids, &images, try servedKey(a, ids, &images, &.{29362}), .{});
    legacy.spans = &.{};
    try t.expect(legacy.keeps(4096));
    const hints: marks.Hints = .{ .shared = &.{2048} };
    const ra = try w.serveMarked(ids, &legacy, 2048, hints);
    try t.expectEqualSlices(u64, &.{ 2048, 4080, 4096 }, ra.cuts);
    // B's first row word is A's: the words alone resume 4,096
    const pb = try vp.Plan.init(a, ids, &images, try servedKey(a, ids, &images, &.{50013}), .{});
    try t.expectEqual(@as(u64, 4096), (try w.find(pb.probe(ids))).?.pos);
    // with B's intervals: skips the inside entry at 4,096 and resumes at the pre-image cut 4,080 (still <= 4,095)
    try t.expectEqual(@as(u64, 4080), (try w.findIn(pb.probe(ids), pb.spans)).?.pos);
    try t.expectEqual(@as(u32, 4080), w.store.last.resumed);
    try t.expect(w.store.last.shared >= 4096);
    const rb = try w.serveMarked(ids, &pb, 2048, hints);
    try t.expect(rb.cached <= 4095);
    try t.expectEqual(@as(u64, 4080), rb.cached);
    try t.expect(rb.read);
    // A again with its intervals: its save after the image (5,120) still resumes
    const pa = try vp.Plan.init(a, ids, &images, try servedKey(a, ids, &images, &.{29362}), .{});
    try t.expectEqual(@as(u64, 5120), (try w.serveMarked(ids, &pa, 2048, hints)).cached);
    // only the inside entry stored: clear legacy.img_end so it acts as an image-unaware producer (no pre-image cut)
    var w2: World = undefined;
    try w2.init(a);
    defer w2.deinit();
    legacy.img_end = 0;
    _ = try w2.serveMarked(ids, &legacy, 2048, .{});
    try t.expect((try w2.findIn(pb.probe(ids), pb.spans)) == null);
    try t.expectEqual(@as(u64, 0), (try w2.serveMarked(ids, &pb, 2048, .{})).cached);
}

// The second review's SESSION_MARKS=0 regression: the final save inside an image still moves before it
test "vision pieces: no marks: a final save inside an image moves before it; safe finals unchanged" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const n: usize = 5000;
    const ids = try textIds(a, n, 0);
    const images = [_]Img{.{ .at = 4001, .tokens = 995 }};
    var w: World = undefined;
    try w.init(a);
    defer w.deinit();
    const p1 = try vp.Plan.init(a, ids, &images, try servedKey(a, ids, &images, &.{29362}), .{});
    const r1 = try w.serve(ids, &p1, 2048);
    try t.expectEqual(@as(u64, 0), r1.cached);
    try t.expectEqualSlices(u64, &.{4000}, r1.cuts); // 4,992 vetoed, moved to 4,000; no rewind mark
    var p2 = try vp.Plan.init(a, ids, &images, try servedKey(a, ids, &images, &.{29362}), .{});
    try t.expectEqual(@as(u64, 4000), (try w.serve(ids, &p2, 2048)).cached);
    // a final save outside every image: keeps the pre-image cut when text_end >= session_min, no cut when < session_min
    var q = try vp.Plan.init(a, ids, &[_]Img{.{ .at = 1000, .tokens = 100 }}, try servedKey(a, ids, &[_]Img{.{ .at = 1000, .tokens = 100 }}, &.{1}), .{});
    q.setFinal(0, savePoint(n, 0), .{});
    try t.expectEqualSlices(u64, &.{992}, q.cuts[0..q.n_cuts]);
    var q_short = try vp.Plan.init(a, ids, &[_]Img{.{ .at = 33, .tokens = 100 }}, try servedKey(a, ids, &[_]Img{.{ .at = 33, .tokens = 100 }}, &.{1}), .{});
    q_short.setFinal(0, savePoint(n, 0), .{});
    try t.expectEqual(@as(usize, 0), q_short.n_cuts);
    // moved to the resume point or below: no cut
    p2.setFinal(4000, savePoint(n, 4000), .{});
    try t.expectEqual(@as(usize, 0), p2.n_cuts);
}

test "vision pieces: marks: the default decode budget splits the last piece before the snapshot" {
    try checkPlannerMarks(.{ .rows = 2048, .sessions = true }, true);
}

test "vision pieces: marks: uncapped decoding reaches the snapshot in one last piece" {
    try checkPlannerMarks(.{ .rows = 2048, .decode_rows = 0, .sessions = true }, false);
}

fn checkPlannerMarks(settings: sched.Settings, capped: bool) !void {
    var p = sched.Planner.init(t.allocator, settings);
    defer p.deinit();
    try p.seqs.append(t.allocator, .{ .key = 1, .n = 6147, .submitted = 0, .done = 4096, .save_at = sched.snapshotPoint(6147) });
    try p.seqs.append(t.allocator, .{ .key = 2, .n = 33, .submitted = 1, .done = 0, .save_at = null });
    p.setCuts(1, &.{ 4608, 5120 });
    var out: std.ArrayList(sched.Piece) = .empty;
    defer out.deinit(t.allocator);
    var finals: std.ArrayList(usize) = .empty;
    defer finals.deinit(t.allocator);
    try p.plan(null, &out, &finals);
    try t.expectEqual(@as(usize, 2), out.items.len);
    try t.expectEqual(sched.Piece{ .key = 2, .start = 0, .end = 32, .save = false }, out.items[0]);
    try t.expectEqual(sched.Piece{ .key = 1, .start = 4096, .end = 4608, .save = false }, out.items[1]);
    try t.expectEqualSlices(usize, &.{2}, finals.items);
    // Key 2 is now decoding, so the planner applies the configured per-round cap.
    try p.plan(null, &out, &finals);
    try t.expectEqual(@as(usize, 1), out.items.len);
    try t.expectEqual(sched.Piece{ .key = 1, .start = 4608, .end = 5120, .save = false }, out.items[0]);
    if (capped) {
        try p.plan(null, &out, &finals);
        try t.expectEqual(@as(usize, 1), out.items.len);
        try t.expectEqual(sched.Piece{ .key = 1, .start = 5120, .end = 5632, .save = false }, out.items[0]);
    }
    try p.plan(null, &out, &finals);
    try t.expectEqual(@as(usize, 1), out.items.len);
    try t.expectEqual(sched.Piece{ .key = 1, .start = if (capped) 5632 else 5120, .end = 6144, .save = true }, out.items[0]);
    try p.plan(null, &out, &finals);
    try t.expectEqual(@as(usize, 1), out.items.len);
    try t.expectEqual(sched.Piece{ .key = 1, .start = 6144, .end = 6146, .save = false }, out.items[0]);
    try t.expectEqualSlices(usize, &.{1}, finals.items);
}

test "vision pieces: marks: a piece passes its marks in order, its own end once" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ids = try textIds(a, 20_000, 0);
    var p = try vp.Plan.init(a, ids, &[_]Img{}, &.{}, .{});
    p.setMarks(20_000, 0, savePoint(20_000, 0), .{ .shared = &.{ 6000, 7536, 8048 } }, .{});
    try t.expectEqualSlices(u64, &.{ 8048, 18_960 }, p.cuts[0..p.n_cuts]);
    try t.expectEqualSlices(u64, &.{8048}, p.cutsIn(6144, 8192));
    try t.expectEqualSlices(u64, &.{8048}, p.cutsIn(6000, 8048));
    try t.expectEqualSlices(u64, &.{}, p.cutsIn(8048, 10_240));
    try t.expectEqualSlices(u64, &.{ 8048, 18_960 }, p.cutsIn(0, 19_984));
    // resumed past a mark: only the later one
    p.setMarks(20_000, 12_000, savePoint(20_000, 12_000), .{ .shared = &.{ 6000, 7536, 8048 } }, .{});
    try t.expectEqualSlices(u64, &.{18_960}, p.cuts[0..p.n_cuts]);
}

test "vision pieces: the same picture resumes across pieces, a different one never does" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w: World = undefined;
    try w.init(a);
    defer w.deinit();
    const n: usize = 1200;
    const turn = try textIds(a, n + 200, 0); // the next turn: the same prompt and 200 more rows
    const ids = turn[0..n];
    const images = [_]Img{.{ .at = 80, .tokens = 256 }};
    // the first request: picture 1, an early image then long text, in 128-row pieces; its snapshot at row 1184
    const p1 = try vp.Plan.init(a, ids, &images, try requestKey(a, ids, &images, &.{1}), .{});
    const r1 = try w.serve(ids, &p1, 128);
    try t.expectEqual(@as(u64, 0), r1.cached);
    try t.expect(r1.read);
    // the next turn with the same picture resumes past the image: no piece reads the vision rows again
    const p2 = try vp.Plan.init(a, turn, &images, try requestKey(a, turn, &images, &.{1}), .{});
    const r2 = try w.serve(turn, &p2, 128);
    try t.expectEqual(@as(u64, sched.snapshotPoint(n)), r2.cached);
    try t.expect(!r2.read);
    // a different picture of the same size: may reuse only the pre-image text (80), never any row of picture 1
    const p3 = try vp.Plan.init(a, turn, &images, try requestKey(a, turn, &images, &.{2}), .{});
    try t.expectEqual(@as(u64, 80), (try w.find(p3.probe(turn))).?.pos);
    const r3 = try w.serve(turn, &p3, 512);
    try t.expectEqual(@as(u64, 80), r3.cached);
    try t.expect(r3.read);
    // picture 2's own entry now resumes picture 2 and still not picture 1
    const own = (try w.find(p3.probe(turn))).?;
    const first = (try w.find(p2.probe(turn))).?;
    try t.expectEqual(sched.snapshotPoint(turn.len), own.pos);
    try t.expectEqual(sched.snapshotPoint(turn.len), first.pos);
    try t.expect(own.id != first.id);
}

test "vision pieces: without the content key nothing past the first image is looked up or kept" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w: World = undefined;
    try w.init(a);
    defer w.deinit();
    const n: usize = 900;
    const ids = try textIds(a, n, 3);
    const images = [_]Img{.{ .at = 160, .tokens = 128 }};
    // the old pieces path (no key: the committed image ids name table rows, the same for any picture of this size)
    // would save [0, 880) with them; a later prompt with another picture would then resume past its image
    const raw = try vp.Plan.init(a, ids, &images, &.{}, .{ .sessions = false });
    const model = raw.model.?;
    {
        const slot = try w.pool.newSlot(1 << 12);
        try slot.ensure(880);
        const hist = try a.alloc(i32, 880);
        for (hist, model[0..880]) |*h, x| h.* = @intCast(x);
        _ = try w.store.save(slot, Bound.bounded(), hist, World.tag, 1);
        _ = try slot.releaseAll();
        try t.expectEqual(@as(u64, 880), (try w.find(model)).?.pos); // the false hit the key prevents
    }
    // with no key the plan looks up only the text before the image, and keeps nothing past it
    const p = try vp.Plan.init(a, ids, &images, &.{}, .{});
    try t.expect(p.key == null);
    try t.expectEqualSlices(u32, ids[0..160], p.probe(ids));
    try t.expect(p.keeps(160) and !p.keeps(176) and !p.keeps(880));
    const r = try w.serve(ids, &p, 256);
    try t.expect(r.cached <= 160);
    // a full-length key (any picture) is the only way past the image
    const k = try vp.Plan.init(a, ids, &images, try requestKey(a, ids, &images, &.{9}), .{});
    try t.expect(k.keeps(880));
    try t.expect((try w.find(k.probe(ids))) == null or (try w.find(k.probe(ids))).?.pos <= 160);
    // a short key (not the prompt's length: a rewritten prompt) is no key
    const s = try vp.Plan.init(a, ids, &images, ids[0..10], .{});
    try t.expect(s.key == null);
    // session words: a picture's word above the text and image ids, below the sign bit; text words unchanged
    try t.expectEqual(@as(u32, 1234), try vp.sessWord(1234));
    try t.expectEqual(vp.image_word | 5, try vp.sessWord(0x8000_0005));
    try t.expect(try vp.sessWord(0xffff_ffff) <= std.math.maxInt(i32));
    try t.expect(vp.image_word > vp.vbase + (1 << 24));
}

test "vision pieces: pre-image prefix survives image swap (#169 / #222)" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Case R1 (#222): 2.2K user text + image A -> swap to image B (MARKS=0 and MARKS=1, no system block)
    for ([_]bool{ false, true }) |marks_on| {
        var w: World = undefined;
        try w.init(a);
        defer w.deinit();
        const n: usize = 2182;
        const ids = try textIds(a, n, 11);
        const images = [_]Img{.{ .at = 1952, .tokens = 205 }};
        const p1 = try vp.Plan.init(a, ids, &images, try requestKey(a, ids, &images, &.{1}), .{});
        const r1 = if (marks_on) try w.serveMarked(ids, &p1, 512, .{}) else try w.serve(ids, &p1, 512);
        try t.expectEqual(@as(u64, 0), r1.cached);
        // Same-image replay must still resume full savePoint past the image
        const p_same = try vp.Plan.init(a, ids, &images, try requestKey(a, ids, &images, &.{1}), .{});
        const r_same = if (marks_on) try w.serveMarked(ids, &p_same, 512, .{}) else try w.serve(ids, &p_same, 512);
        try t.expectEqual(sched.snapshotPoint(n), r_same.cached);
        // Swap image A -> image B: must resume pre-image text prefix (1952)
        const p2 = try vp.Plan.init(a, ids, &images, try requestKey(a, ids, &images, &.{2}), .{});
        const r2 = if (marks_on) try w.serveMarked(ids, &p2, 512, .{}) else try w.serve(ids, &p2, 512);
        try t.expectEqual(@as(u64, 1952), r2.cached);
        try t.expect(vp.insideOf(p2.spans, r2.cached) == null);
    }

    // Case R2 (#169 B4): 7.5K user text + image A -> swap to image B (MARKS=0 and MARKS=1)
    {
        for ([_]bool{ false, true }) |marks_on| {
            var w: World = undefined;
            try w.init(a);
            defer w.deinit();
            const n: usize = 7765;
            const ids = try textIds(a, n, 22);
            const images = [_]Img{.{ .at = 7539, .tokens = 205 }};
            const p1 = try vp.Plan.init(a, ids, &images, try requestKey(a, ids, &images, &.{1}), .{});
            const r1 = if (marks_on) try w.serveMarked(ids, &p1, 512, .{}) else try w.serve(ids, &p1, 512);
            if (marks_on) {
                // MARKS=1 keeps both rewind (6736) and full pre-image cut (7536, recovering the 800 tokens)
                try t.expectEqualSlices(u64, &.{ 6736, 7536 }, r1.cuts);
            } else {
                try t.expectEqualSlices(u64, &.{7536}, r1.cuts);
            }
            const p2 = try vp.Plan.init(a, ids, &images, try requestKey(a, ids, &images, &.{2}), .{});
            const r2 = if (marks_on) try w.serveMarked(ids, &p2, 512, .{}) else try w.serve(ids, &p2, 512);
            try t.expectEqual(@as(u64, 7536), r2.cached);
            try t.expect(vp.insideOf(p2.spans, r2.cached) == null);
        }
    }

    // Case R3 (#169 B5): two images A & B -> swap B to C (MARKS=0), single pre-first-image snapshot at 4032
    {
        var w: World = undefined;
        try w.init(a);
        defer w.deinit();
        const n: usize = 6473;
        const ids = try textIds(a, n, 33);
        const images = [_]Img{ .{ .at = 4034, .tokens = 205 }, .{ .at = 6241, .tokens = 205 } };
        const p1 = try vp.Plan.init(a, ids, &images, try requestKey(a, ids, &images, &.{ 1, 2 }), .{});
        _ = try w.serve(ids, &p1, 512);
        const p2 = try vp.Plan.init(a, ids, &images, try requestKey(a, ids, &images, &.{ 1, 3 }), .{});
        const r2 = try w.serve(ids, &p2, 512);
        try t.expectEqual(@as(u64, 4032), r2.cached);
        try t.expect(vp.insideOf(p2.spans, r2.cached) == null);
    }

    // Case R4 (Safety / negative control): image-first (< session_min=64) must not invent a bogus cut
    {
        var w: World = undefined;
        try w.init(a);
        defer w.deinit();
        const n: usize = 512;
        const ids = try textIds(a, n, 44);
        const images = [_]Img{.{ .at = 33, .tokens = 205 }};
        const p1 = try vp.Plan.init(a, ids, &images, try requestKey(a, ids, &images, &.{1}), .{});
        const r1 = try w.serve(ids, &p1, 512);
        try t.expectEqualSlices(u64, &.{}, r1.cuts);
        const p2 = try vp.Plan.init(a, ids, &images, try requestKey(a, ids, &images, &.{2}), .{});
        const r2 = try w.serve(ids, &p2, 512);
        try t.expectEqual(@as(u64, 0), r2.cached);
    }

    // Case R5 (RAM guard / appendPreImageCut): skip redundant pre-image cut within r.gap of an earlier mark
    {
        const n: usize = 21_000;
        const ids = try textIds(a, n, 55);
        const images = [_]Img{.{ .at = 19_540, .tokens = 205 }};
        var p = try vp.Plan.init(a, ids, &images, try requestKey(a, ids, &images, &.{1}), .{});
        defer p.deinit(a);
        // sys=19_520 is kept (<= 20_992 - 512) and is 16 rows before pre=19_536 (< r.gap=512); must NOT add 19_536
        p.setMarks(n, 0, savePoint(n, 0), .{ .shared = &.{19_520} }, .{});
        try t.expectEqualSlices(u64, &.{19_520}, p.cuts[0..p.n_cuts]);
        // Direct helper check (shared with target.zig whole-prefill): earlier cut blocks, later cut does not
        var buf: [marks.max_cuts]u64 = undefined;
        buf[0] = 19_520;
        try t.expectEqual(@as(usize, 1), vp.Plan.appendPreImageCut(&buf, 1, 19_540, 0, 20_992, p.spans, .{}));
        buf[0] = 19_968; // post-image cut > pre: must NOT suppress pre=19_536
        try t.expectEqual(@as(usize, 2), vp.Plan.appendPreImageCut(&buf, 1, 19_540, 0, 20_992, p.spans, .{}));
        try t.expectEqual(@as(u64, 19_536), buf[1]);
        // Whole-prefill mergeCuts helper: backOf + appendPreImageCut + ascending sort + dedup
        var merged: [marks.max_cuts]u64 = undefined;
        const k1 = vp.Plan.mergeCuts(&.{ 2048, 19_968 }, p.spans, 0, 64, true, 19_540, 20_992, .{}, &merged);
        try t.expectEqualSlices(u64, &.{ 2048, 19_536, 19_968 }, merged[0..k1]);
        // Duplicate / inside-image cut collapses cleanly with pre=19_536; earlier cut within r.gap suppresses pre
        const k2 = vp.Plan.mergeCuts(&.{ 19_544, 19_968 }, p.spans, 0, 64, true, 19_540, 20_992, .{}, &merged);
        try t.expectEqualSlices(u64, &.{ 19_536, 19_968 }, merged[0..k2]);
        const k3 = vp.Plan.mergeCuts(&.{ 19_520, 19_968 }, p.spans, 0, 64, true, 19_540, 20_992, .{}, &merged);
        try t.expectEqualSlices(u64, &.{ 19_520, 19_968 }, merged[0..k3]);

        // Warm-resume gap guard (at > 0): resuming at 7520 with text_end=7539 (pre=7536, 16 rows later < 512)
        // skips the redundant 7536 snapshot across appendPreImageCut, setFinal, setMarks, and planWholePrefillCuts;
        // contrast at=2048 (pre - at = 5488 >= 512) keeps 7536.
        const nw: usize = 7765;
        const w_ids = try textIds(a, nw, 66);
        const w_imgs = [_]Img{.{ .at = 7539, .tokens = 205 }};
        var pw = try vp.Plan.init(a, w_ids, &w_imgs, try requestKey(a, w_ids, &w_imgs, &.{1}), .{});
        defer pw.deinit(a);
        try t.expectEqual(@as(usize, 0), vp.Plan.appendPreImageCut(&buf, 0, 7539, 7520, savePoint(nw, 7520), pw.spans, .{}));
        pw.setFinal(7520, savePoint(nw, 7520), .{});
        try t.expectEqualSlices(u64, &.{}, pw.cuts[0..pw.n_cuts]);
        pw.setMarks(nw, 7520, savePoint(nw, 7520), .{}, .{});
        try t.expectEqualSlices(u64, &.{}, pw.cuts[0..pw.n_cuts]);
        for ([_]bool{ false, true }) |marks_on| {
            const wp_skip = vp.Plan.planWholePrefillCuts(true, marks_on, true, false, nw, 7520, nw - 1, 7539, pw.spans, .{}, .{}, &merged);
            try t.expect(wp_skip.saved_final);
            try t.expectEqualSlices(u64, &.{7760}, merged[0..wp_skip.kept]);
        }
        try t.expectEqual(@as(usize, 1), vp.Plan.appendPreImageCut(&buf, 0, 7539, 2048, savePoint(nw, 2048), pw.spans, .{}));
        try t.expectEqual(@as(u64, 7536), buf[0]);
        pw.setFinal(2048, savePoint(nw, 2048), .{});
        try t.expectEqualSlices(u64, &.{7536}, pw.cuts[0..pw.n_cuts]);
        pw.setMarks(nw, 2048, savePoint(nw, 2048), .{}, .{});
        try t.expectEqualSlices(u64, &.{ 6736, 7536 }, pw.cuts[0..pw.n_cuts]);
        const wp_keep0 = vp.Plan.planWholePrefillCuts(true, false, true, false, nw, 2048, nw - 1, 7539, pw.spans, .{}, .{}, &merged);
        try t.expect(wp_keep0.saved_final);
        try t.expectEqualSlices(u64, &.{ 7536, 7760 }, merged[0..wp_keep0.kept]);
        const wp_keep1 = vp.Plan.planWholePrefillCuts(true, true, true, false, nw, 2048, nw - 1, 7539, pw.spans, .{}, .{}, &merged);
        try t.expect(wp_keep1.saved_final);
        try t.expectEqualSlices(u64, &.{ 6736, 7536, 7760 }, merged[0..wp_keep1.kept]);
    }

    // Case R6 (Whole-prefill caller coverage via planWholePrefillCuts, SESSION_MARKS=0 and SESSION_MARKS=1)
    {
        var out: [marks.max_cuts]u64 = undefined;
        // R1 (n=2182, image=[1952, 2157))
        const sp1 = [_][2]u64{.{ 1952, 2157 }};
        for ([_]bool{ false, true }) |marks_on| {
            const res = vp.Plan.planWholePrefillCuts(true, marks_on, true, false, 2182, 0, 2181, 1952, &sp1, .{}, .{}, &out);
            try t.expect(res.saved_final);
            try t.expectEqualSlices(u64, &.{ 1952, 2176 }, out[0..res.kept]);
            // text_fallback=true: saves only before image (1952)
            const fb = vp.Plan.planWholePrefillCuts(true, marks_on, true, true, 2182, 0, 2181, 1952, &sp1, .{}, .{}, &out);
            try t.expect(fb.saved_final);
            try t.expectEqualSlices(u64, &.{1952}, out[0..fb.kept]);
        }
        // Inside-image save_at (n=2100 -> save_at=2096 inside [1952, 2157)): moves back to 1952 and deduplicates
        for ([_]bool{ false, true }) |marks_on| {
            const inside = vp.Plan.planWholePrefillCuts(true, marks_on, true, false, 2100, 0, 2099, 1952, &sp1, .{}, .{}, &out);
            try t.expect(inside.saved_final);
            try t.expectEqualSlices(u64, &.{1952}, out[0..inside.kept]);
        }
        // R2 (n=7765, image=[7539, 7744))
        const sp2 = [_][2]u64{.{ 7539, 7744 }};
        const r2_0 = vp.Plan.planWholePrefillCuts(true, false, true, false, 7765, 0, 7764, 7539, &sp2, .{}, .{}, &out);
        try t.expect(r2_0.saved_final);
        try t.expectEqualSlices(u64, &.{ 7536, 7760 }, out[0..r2_0.kept]);
        const r2_1 = vp.Plan.planWholePrefillCuts(true, true, true, false, 7765, 0, 7764, 7539, &sp2, .{}, .{}, &out);
        try t.expect(r2_1.saved_final);
        try t.expectEqualSlices(u64, &.{ 6736, 7536, 7760 }, out[0..r2_1.kept]);
        // R3 (n=6473, two images [4034, 4239), [6241, 6446))
        const sp3 = [_][2]u64{ .{ 4034, 4239 }, .{ 6241, 6446 } };
        const r3_0 = vp.Plan.planWholePrefillCuts(true, false, true, false, 6473, 0, 6472, 4034, &sp3, .{}, .{}, &out);
        try t.expect(r3_0.saved_final);
        try t.expectEqualSlices(u64, &.{ 4032, 6464 }, out[0..r3_0.kept]);
        const r3_1 = vp.Plan.planWholePrefillCuts(true, true, true, false, 6473, 0, 6472, 4034, &sp3, .{}, .{}, &out);
        try t.expect(r3_1.saved_final);
        try t.expectEqualSlices(u64, &.{ 4032, 5440, 6464 }, out[0..r3_1.kept]);
    }
}
