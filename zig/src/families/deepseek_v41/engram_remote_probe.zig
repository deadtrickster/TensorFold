//! `tf-dsv41-engram-remote`: this rank's Engram rows from the service and from the drive, by the engine's own reader:
//! the same bytes, how long a round's few rows and a prompt piece's thousands take, and what happens when it goes away.
const std = @import("std");
const er = @import("engram_rows.zig");
const link = @import("engram_link.zig");
const opener = @import("engram_remote_open.zig");
const Rows = @import("engram_rows_linux.zig").Rows;
const nowNs = @import("engram_io.zig").nowNs;

const usage =
    \\usage: tf-dsv41-engram-remote ADDR:PORT TABLES_DIR RANK [--release DIR] [--watch SECONDS] [--pieces N] [--rounds N]
    \\TABLES_DIR holds engram-manifest.json and, without --release, this rank's packed tables. --release DIR reads the
    \\drive's side in place from the release's shards. --watch: rounds of rows for SECONDS, each compared with the
    \\drive's, through whatever happens to the service meanwhile.
    \\       tf-dsv41-engram-remote make DIR ROWS             two small tables and their manifest, for a test
    \\       tf-dsv41-engram-remote serve DIR ADDR PORT [spoil|mute [MS]|loading]   a test's service over DIR's packed tables
    \\
;

const Side = struct { name: []const u8, r: *Rows };

fn unique(rnd: std.Random, h: er.Header, out: []i64) void {
    for (out) |*x| x.* = @intCast(h.lo + rnd.uintLessThan(u64, h.hi - h.lo));
}

fn us(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1000.0;
}

const Times = struct {
    list: std.ArrayList(u64) = .empty,
    fn add(t: *Times, a: std.mem.Allocator, ns: u64) !void {
        try t.list.append(a, ns);
    }
    /// median, 99th of a hundred, longest, in us
    fn read(t: *Times) [3]f64 {
        std.mem.sort(u64, t.list.items, {}, std.sort.asc(u64));
        const n = t.list.items.len;
        return .{ us(t.list.items[n / 2]), us(t.list.items[n * 99 / 100]), us(t.list.items[n - 1]) };
    }
};

pub fn main(init: std.process.Init) !u8 {
    const a = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len == 4 and std.mem.eql(u8, args[1], "make")) return make(init, args[2], try std.fmt.parseInt(u64, args[3], 10));
    if (args.len >= 5 and std.mem.eql(u8, args[1], "serve")) {
        try @import("engram_remote_serve.zig").run(init.arena.allocator(), init.io, args[2], args[3], try std.fmt.parseInt(u16, args[4], 10), if (args.len >= 6) std.meta.stringToEnum(@import("engram_remote_serve.zig").Fault, args[5]) orelse return error.Usage else .none, if (args.len == 7) try std.fmt.parseInt(u64, args[6], 10) else 3000);
        return 0;
    }
    if (args.len < 4) {
        std.debug.print("{s}", .{usage});
        return 2;
    }
    const rank = try std.fmt.parseInt(u32, args[3], 10);
    var release: ?[]const u8 = null;
    var watch: u64 = 0;
    var pieces: usize = 40;
    var rounds: usize = 2000;
    var i: usize = 4;
    while (i + 1 < args.len) : (i += 2) {
        if (std.mem.eql(u8, args[i], "--release")) release = args[i + 1] else if (std.mem.eql(u8, args[i], "--watch")) watch = try std.fmt.parseInt(u64, args[i + 1], 10) else if (std.mem.eql(u8, args[i], "--pieces")) pieces = try std.fmt.parseInt(usize, args[i + 1], 10) else if (std.mem.eql(u8, args[i], "--rounds")) rounds = try std.fmt.parseInt(usize, args[i + 1], 10) else return error.Usage;
    }
    var s = try link.address(args[1], rank, 2);
    s.require = watch == 0;
    const path = try std.fs.path.join(init.arena.allocator(), &.{ args[2], "engram-manifest.json" });
    const text = try std.Io.Dir.cwd().readFileAlloc(init.io, path, init.arena.allocator(), .limited(1 << 20));

    const drive = try open(init, release, args[2], rank);
    defer drive.close();
    const far = try open(init, release, args[2], rank);
    defer far.close();
    const t0 = nowNs();
    try opener.connect(a, far, s, rank, 2, text);
    std.debug.print("open: {s}, {d:.1} ms with the handshake and 2 x 4,148 records compared\n", .{ @tagName(far.remote), us(nowNs() - t0) / 1000 });

    var prng = std.Random.DefaultPrng.init(nowNs());
    const rnd = prng.random();
    if (watch > 0) return watching(a, rnd, drive, far, watch);
    const sides = [_]Side{ .{ .name = "remote", .r = far }, .{ .name = "drive", .r = drive } };
    std.debug.print("\na round: rows of both tables asked for, then waited for and turned into staging values (us)\n{s:>9} {s:>7} {s:>9} {s:>9} {s:>9}\n", .{ "tokens", "from", "median", "99 of 100", "longest" });
    for ([_]usize{ 1, 3, 5, 10, 21, 64 }) |tokens| {
        const idx = try a.alloc(i64, 2 * tokens * 12);
        defer a.free(idx);
        const out = try a.alloc(u16, tokens * 12 * er.values);
        defer a.free(out);
        for (sides) |side| {
            var times: Times = .{};
            defer times.list.deinit(a);
            for (0..rounds) |_| {
                for (0..2) |li| unique(rnd, side.r.tables[li].h, idx[li * tokens * 12 ..][0 .. tokens * 12]);
                const x = nowNs();
                for (0..2) |li| try side.r.issue(li, idx[li * tokens * 12 ..][0 .. tokens * 12]);
                for (0..2) |li| try side.r.rows(li, idx[li * tokens * 12 ..][0 .. tokens * 12], er.values, out);
                try times.add(a, nowNs() - x);
            }
            const m = times.read();
            std.debug.print("{d:>9} {s:>7} {d:>9.1} {d:>9.1} {d:>9.1}\n", .{ tokens, side.name, m[0], m[1], m[2] });
        }
    }

    const n = 2048 * 12;
    std.debug.print("\na piece of 2,048 tokens, both tables (ms): asked = the asking thread is held; there = the last row has landed\n{s:>7} {s:>9} {s:>9} {s:>9} {s:>9}\n", .{ "from", "asked", "there", "99 of 100", "staged" });
    const idx = try a.alloc(i64, 2 * n);
    defer a.free(idx);
    const out = try a.alloc(u16, n * er.values);
    defer a.free(out);
    for (sides) |side| {
        var asked: Times = .{};
        defer asked.list.deinit(a);
        var landed: Times = .{};
        defer landed.list.deinit(a);
        var staged: Times = .{};
        defer staged.list.deinit(a);
        for (0..pieces) |_| {
            for (0..2) |li| unique(rnd, side.r.tables[li].h, idx[li * n ..][0..n]);
            const x = nowNs();
            for (0..2) |li| try side.r.issue(li, idx[li * n ..][0..n]);
            const y = nowNs();
            for (side.r.batches.items, 0..) |b, bi| if (b.in_use) try side.r.drain(@intCast(bi));
            const z = nowNs();
            for (0..2) |li| try side.r.rows(li, idx[li * n ..][0..n], er.values, out);
            const w = nowNs();
            try asked.add(a, y - x);
            try landed.add(a, z - x);
            try staged.add(a, w - z);
        }
        const l = landed.read();
        std.debug.print("{s:>7} {d:>9.2} {d:>9.2} {d:>9.2} {d:>9.2}\n", .{ side.name, asked.read()[0] / 1000, l[0] / 1000, l[1] / 1000, staged.read()[0] / 1000 });
    }

    var same: usize = 0;
    for (0..pieces / 4 + 1) |k| {
        for (0..2) |li| unique(rnd, drive.tables[li].h, idx[li * n ..][0..n]);
        for (0..2) |li| same += try compare(a, drive, far, li, idx[li * n ..][0..if (k == 0) n else n]);
    }
    std.debug.print("\n{d} records read both ways: every byte the same. rows from {s} at the end\n", .{ same, @tagName(far.remote) });
    if (far.remote != .on) return 1;
    std.debug.print("ALL PASSED\n", .{});
    return 0;
}

fn open(init: std.process.Init, release: ?[]const u8, dir: []const u8, rank: u32) !*Rows {
    const layers = [_]u32{ 1, 14 };
    const rel = release orelse return Rows.open(init.gpa, dir, rank, 2, &layers, 65536);
    const et = @import("engram_tables.zig");
    const cfg: @import("config.zig").Config = .{};
    var spans: [2]et.Span = undefined;
    for (layers, &spans) |l, *sp| sp.* = try et.rankRows(&cfg, l, rank, 2);
    var p = try @import("pack.zig").Pack.open(init.gpa, init.io, rel);
    defer p.deinit();
    return er.openInplace(init.gpa, &p, &layers, &spans, 65536);
}

/// The records and the staging values of `idx` from both; the count, or the first row that differs.
fn compare(a: std.mem.Allocator, drive: *Rows, far: *Rows, li: usize, idx: []const i64) !usize {
    const rec = try a.alloc(u8, 2 * idx.len * er.row_bytes);
    defer a.free(rec);
    const out = try a.alloc(u16, 2 * idx.len * er.values);
    defer a.free(out);
    const half = idx.len * er.row_bytes;
    try far.rowsWithRecords(li, idx, out[0 .. idx.len * er.values], rec[0..half]);
    try drive.rowsWithRecords(li, idx, out[idx.len * er.values ..], rec[half..]);
    for (idx, 0..) |row, k| if (!std.mem.eql(u8, rec[k * er.row_bytes ..][0..er.row_bytes], rec[half + k * er.row_bytes ..][0..er.row_bytes])) {
        std.debug.print("DIFFERS: table {d} row {d}\n", .{ li, row });
        return error.EngramRowsDiffer;
    };
    if (!std.mem.eql(u16, out[0 .. idx.len * er.values], out[idx.len * er.values ..])) return error.EngramRowsDiffer;
    return idx.len;
}

/// Rounds and pieces in turn for `seconds`; the longest call before, in and after the one that met the loss.
fn watching(a: std.mem.Allocator, rnd: std.Random, drive: *Rows, far: *Rows, seconds: u64) !u8 {
    const until = nowNs() + seconds * std.time.ns_per_s;
    const n = 2048 * 12;
    const ahead = try a.alloc(i64, 2 * n);
    defer a.free(ahead);
    var few: [2][60]i64 = undefined;
    var records: usize = 0;
    var was = far.remote == .on;
    var worst = [_]u64{ 0, 0 };
    var k: usize = 0;
    while (nowNs() < until) : (k += 1) {
        // twenty pieces one after another, the queues never empty for long: a loss here meets thousands of rows on their
        // way; whatever it met is then compared
        if (was) for (0..20) |_| {
            for (0..2) |li| unique(rnd, far.tables[li].h, ahead[li * n ..][0..n]);
            const x = nowNs();
            for (0..2) |li| try far.issue(li, ahead[li * n ..][0..n]);
            for (far.batches.items, 0..) |b, bi| if (b.in_use) try far.drain(@intCast(bi));
            const y = nowNs();
            if (far.remote != .on) {
                for (0..2) |li| records += try compare(a, drive, far, li, ahead[li * n ..][0..n]);
                std.debug.print("LOST in the middle of two pieces: asked and there in {d:.1} ms, longest before {d:.1} ms; both pieces compared\n", .{ us(y - x) / 1000, us(worst[0]) / 1000 });
                was = false;
                break;
            }
            worst[0] = @max(worst[0], y - x);
            for (far.batches.items) |*b| b.read = true;
            far.settle(null);
        };
        // a piece of both tables on its way, a round's rows in between, then the piece
        for (0..2) |li| unique(rnd, far.tables[li].h, ahead[li * n ..][0..n]);
        const x = nowNs();
        for (0..2) |li| try far.issue(li, ahead[li * n ..][0..n]);
        for (0..2) |li| {
            unique(rnd, far.tables[li].h, &few[li]);
            var tmp: [60 * er.values]u16 = undefined;
            try far.rows(li, &few[li], er.values, &tmp);
        }
        const y = nowNs();
        worst[@intFromBool(!was)] = @max(worst[@intFromBool(!was)], y - x);
        if (was and far.remote != .on) {
            std.debug.print("LOST after {d} records: the call that met it took {d:.1} ms; longest before {d:.2} ms\n", .{ records, us(y - x) / 1000, us(worst[0]) / 1000 });
            was = false;
        }
        for (0..2) |li| records += try compare(a, drive, far, li, ahead[li * n ..][0..n]);
        for (0..2) |li| records += try compare(a, drive, far, li, &few[li]);
        if (was and far.remote != .on) {
            std.debug.print("LOST after {d} records, while a piece was waited for\n", .{records});
            was = false;
        }
    }
    std.debug.print("{d} records compared, all the same; rows from {s} at the end; longest call from the drive {d:.1} ms\nALL PASSED\n", .{ records, @tagName(far.remote), us(worst[1]) / 1000 });
    return 0;
}

/// Two tables of `rows` records of seeded random bytes as rank 0 of 2 would hold them, and their manifest.
fn make(init: std.process.Init, dir: []const u8, rows: u64) !u8 {
    const a = init.arena.allocator();
    const manifest = @import("engram_manifest.zig");
    var tables: [2]manifest.Table = undefined;
    for ([_]u32{ 1, 14 }, &tables) |layer, *t| {
        const lo: u64 = 1000 * @as(u64, layer);
        const b = try a.alloc(u8, @intCast(er.header_bytes + rows * er.row_bytes));
        @memset(b, 0);
        for ([_]u64{ er.magic, layer, lo, lo + rows, lo + rows, er.row_bytes }, 0..) |v, i| std.mem.writeInt(u64, b[8 * i ..][0..8], v, .little);
        var prng = std.Random.DefaultPrng.init(layer);
        prng.random().bytes(b[er.header_bytes..]);
        const name = try std.fmt.allocPrint(a, "engram-l{d}-r0of2.bin", .{layer});
        try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = try std.fs.path.join(a, &.{ dir, name }), .data = b });
        t.* = .{ .layer = layer, .file = name, .lo = lo, .hi = lo + rows, .total = lo + rows, .size = b.len, .sha = undefined };
        std.crypto.hash.sha2.Sha256.hash(b, &t.sha, .{});
    }
    const arena = try a.create(std.heap.ArenaAllocator);
    arena.* = .init(a);
    const m: manifest.Manifest = .{ .root = a, .arena = arena, .samples = &.{ 1000, 1500, 14001 }, .tables = &tables };
    try m.write(a, init.io, dir);
    return 0;
}
