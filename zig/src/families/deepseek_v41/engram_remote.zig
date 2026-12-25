//! TF_DSV41_ENGRAM_REMOTE on the row reader's side: batches asked from another machine, and the way back to the drive.
//!
//! Three states. `off`: this file does nothing. `on`: every batch is asked over the link. `lost`: entered once, on the
//! first sign that the other machine is gone or late, and never left; the batches still on their way are read from the
//! drive inside the call that noticed, so no window fails. A late record can do no harm: what the link's reads land in
//! is the link's own memory, no drive read uses it, and after `lost` none of it is used again or freed before `close`.
const std = @import("std");
const quiet = @import("builtin").is_test;
const io = @import("engram_io.zig");
const link = @import("engram_link.zig");
const format = @import("engram_rows.zig");
const Rows = format.Rows;
const row_bytes = format.row_bytes;
const nowNs = io.nowNs;
const shown = @import("sys").engram_source;
const log = std.log.scoped(.dsv41);

/// A batch asked over `link` at `asked_ns`.
pub const Far = struct { link: link.Link, asked_ns: u64 };

/// How long a call waits for rows before it looks at the service's line, and again between looks.
const look_ns = 200 * std.time.ns_per_us;

/// A batch for sorted unique `rows` of table `ti` asked over the link. Null: the link was lost before the batch was
/// made, so the caller reads from the drive. (Lost later, the batch is the drive's when this returns.)
pub fn start(r: *Rows, ti: u32, rows: []const u64) !?u32 {
    const l = r.remote.on;
    if (!l.vtable.there(l.ptr)) {
        try lose(r, .closed);
        return null;
    }
    const buf = l.vtable.take(l.ptr, rows.len * row_bytes) catch |e| {
        if (!quiet) log.err("engram: {d} bytes for rows from the other machine: {t}", .{ rows.len * row_bytes, e });
        try lose(r, .memory);
        return null;
    };
    var made = false;
    errdefer if (!made) l.vtable.give(l.ptr, buf);
    const owned = try r.gpa.dupe(u64, rows);
    errdefer if (!made) r.gpa.free(owned);
    const t = &r.tables[ti];
    try t.map.ensureUnusedCapacity(r.gpa, @intCast(owned.len));
    // `left` holds one of its own until every record is asked for: the batch is not complete in between
    const bi = try r.slotFor(.{ .table = ti, .rows = owned, .ext = &.{}, .buf = buf, .left = 1, .far = .{ .link = l, .asked_ns = nowNs() } });
    made = true;
    for (owned) |x| t.map.putAssumeCapacity(x, .{ .pending = bi });
    r.stats.reads += owned.len;
    r.stats.bytes += owned.len * row_bytes;
    try ask(r, bi);
    return bi;
}

/// Every record of batch `bi` asked for; while the queues are full, what has landed makes room.
fn ask(r: *Rows, bi: u32) !void {
    var sent: usize = 0;
    var moved = nowNs();
    while (r.remote == .on) {
        const b = &r.batches.items[bi];
        if (sent == b.rows.len) {
            b.far.?.asked_ns = nowNs();
            b.left -= 1;
            _ = shown.remote_rows.fetchAdd(b.rows.len, .monotonic);
            return;
        }
        const now = nowNs(); // read before looking: what is judged late was not there at this time
        const l = r.remote.on;
        const p = l.vtable.post(l.ptr, bi, b.table, r.tables[b.table].h.lo, b.buf, b.rows, sent) catch return lose(r, .failed);
        sent += p.records;
        b.left += p.owed;
        if (p.records > 0 or try pump(r)) {
            moved = now;
        } else if (now - moved > r.limit_ns) return lose(r, .late);
    }
}

/// Takes what has landed, without waiting; false: nothing.
pub fn pump(r: *Rows) !bool {
    var tags: [64]u32 = undefined;
    const l = r.remote.on;
    const n = l.vtable.poll(l.ptr, &tags) catch {
        try lose(r, .failed);
        return true;
    };
    for (tags[0..n]) |bi| r.batches.items[bi].left -= 1;
    return n > 0;
}

/// Until batch `bi` is there, or the drive reads it (the caller's own wait follows); the drive's batches: nothing.
pub fn wait(r: *Rows, bi: u32) !void {
    var looked: u64 = 0;
    while (r.remote == .on) {
        const b = &r.batches.items[bi];
        if (b.left == 0 or b.far == null) return;
        const now = nowNs(); // before looking, as in `ask`
        if (try pump(r)) continue;
        if (now -| b.far.?.asked_ns > r.limit_ns) return lose(r, .late);
        if (looked == 0) looked = now;
        if (now - looked > look_ns) {
            looked = now;
            const l = r.remote.on;
            if (!l.vtable.there(l.ptr)) return lose(r, .closed);
        }
        std.atomic.spinLoopHint();
    }
}

/// `on` to `lost`: the drive reads every batch still on its way, then the queues go. An error here is the drive's.
pub fn lose(r: *Rows, why: link.Why) !void {
    const l = r.remote.on;
    r.remote = .{ .lost = l };
    note();
    const t0 = nowNs();
    var batches: usize = 0;
    var rows: usize = 0;
    var bad: ?anyerror = null;
    var asked = t0; // when the oldest of them was asked for: what the caller waited for in all
    for (r.batches.items, 0..) |*b, i| if (b.in_use and b.far != null and b.left > 0) {
        asked = @min(asked, b.far.?.asked_ns);
        batches += 1;
        rows += b.rows.len;
        fromDrive(r, @intCast(i)) catch |e| {
            bad = e;
        };
    };
    const t1 = nowNs();
    l.vtable.cut(l.ptr);
    const t2 = nowNs();
    if (!quiet) log.err("engram: LOST the rows from the other machine ({s}): {d} batches with {d} rows on their way go to this Spark's drive ({d} us from the drive, which may have been asleep; queues closed in {d} us; {d} us in all since the oldest was asked for); the drive serves every row until the next start", .{ why.text(), batches, rows, (t1 - t0) / 1000, (t2 - t1) / 1000, (t2 - asked) / 1000 });
    if (bad) |e| return e;
}

/// The metrics' word for it, once a loss.
pub fn note() void {
    shown.state.store(2, .monotonic);
    _ = shown.lost.fetchAdd(1, .monotonic);
}

/// The metrics' count of rows the drive read although the setting asks for the other machine.
pub fn byDrive(rows: usize) void {
    _ = shown.drive_rows.fetchAdd(rows, .monotonic);
}

/// Batch `bi` (its rows, its place in the map) read from the drive instead. The link keeps the memory it was to land in.
fn fromDrive(r: *Rows, bi: u32) !void {
    const b = &r.batches.items[bi];
    byDrive(b.rows.len);
    b.far = null;
    b.buf = &.{};
    b.left = 0;
    b.failed = true; // until its reads are out: a failure here leaves it to `recover`
    const p = try io.plan(r.gpa, &r.tables[b.table], b.rows);
    b.ext = p.ext;
    b.buf = p.buf;
    b.split_reads = p.split_reads;
    b.failed = false;
    io.send(r, bi) catch |e| {
        r.batches.items[bi].failed = true;
        return e;
    };
}

/// Turns `on` a connected link: first, records of every table are read both ways and must be the same bytes.
/// `samples`: rows of the tables' manifest. Null: on. Else why not; the link is closed.
pub fn open(r: *Rows, l: link.Link, limit_ns: u64, samples: []const u64) !?link.Why {
    std.debug.assert(r.remote == .off);
    errdefer l.vtable.close(l.ptr);
    if (r.pool != null) {
        l.vtable.close(l.ptr);
        return .no_uring;
    }
    r.limit_ns = limit_ns;
    for (0..r.tables.len) |i| if (try prove(r, l, @intCast(i), samples)) |why| {
        l.vtable.close(l.ptr);
        return why;
    };
    r.stats = .{};
    r.remote = .{ .on = l };
    shown.state.store(1, .monotonic);
    return null;
}

const random_rows = 4096;

/// The first and last record of table `ti`, the manifest's in its range and 4,096 others: the drive's and the link's.
fn prove(r: *Rows, l: link.Link, ti: u32, samples: []const u64) !?link.Why {
    const h = r.tables[ti].h;
    if (h.hi == h.lo) return null;
    var ids: std.ArrayList(i64) = .empty;
    defer ids.deinit(r.gpa);
    try ids.appendSlice(r.gpa, &.{ @intCast(h.lo), @intCast(h.hi - 1) });
    for (samples) |x| if (x >= h.lo and x < h.hi) try ids.append(r.gpa, @intCast(x));
    var prng = std.Random.DefaultPrng.init(h.layer *% 1223 +% h.lo);
    for (0..random_rows) |_| try ids.append(r.gpa, @intCast(h.lo + prng.random().uintLessThan(u64, h.hi - h.lo)));
    std.mem.sort(i64, ids.items, {}, std.sort.asc(i64));
    var n: usize = 0;
    for (ids.items) |x| if (n == 0 or ids.items[n - 1] != x) {
        ids.items[n] = x;
        n += 1;
    };
    const rows = try r.gpa.alloc(u64, n);
    defer r.gpa.free(rows);
    for (rows, ids.items[0..n]) |*x, i| x.* = @intCast(i);
    const drive = try r.gpa.alloc(u8, n * row_bytes);
    defer r.gpa.free(drive);
    const out = try r.gpa.alloc(u16, n * format.values);
    defer r.gpa.free(out);
    try r.rowsWithRecords(ti, ids.items[0..n], out, drive);

    // given back only when every read has landed; on any other way out the caller closes the link
    const buf = l.vtable.take(l.ptr, n * row_bytes) catch return .memory;
    var sent: usize = 0;
    var owed: usize = 0;
    var moved_ns = nowNs();
    while (sent < n or owed > 0) {
        const now = nowNs();
        if (sent < n) {
            const p = l.vtable.post(l.ptr, 0, ti, h.lo, buf, rows, sent) catch return .failed;
            sent += p.records;
            owed += p.owed;
            if (p.records > 0) moved_ns = now;
        }
        var tags: [64]u32 = undefined;
        const got = l.vtable.poll(l.ptr, &tags) catch return .failed;
        owed -= got;
        if (got > 0) moved_ns = now else if (now -| moved_ns > r.limit_ns) return .late;
    }
    defer l.vtable.give(l.ptr, buf);
    if (!std.mem.eql(u8, buf[0 .. n * row_bytes], drive)) return .identity;
    return null;
}

/// With the reader: the link's queues and memory go, after the last batch that lay in it.
pub fn close(r: *Rows) void {
    switch (r.remote) {
        .off => {},
        .on => |l| {
            if (!quiet) log.info("engram: rows from the other machine to the end: {d} asked for", .{shown.remote_rows.load(.monotonic)});
            l.vtable.close(l.ptr);
        },
        .lost => |x| if (x) |l| l.vtable.close(l.ptr),
    }
    r.remote = .off;
}
