//! Engram rows from another machine's memory: the setting, the handshake's bytes and the reader's interface.
//!
//! The other machine holds this rank's packed tables byte for byte and lets the network card here read them (one-sided
//! RDMA reads), so a record's place there is its place in the file. This file has no device code: engram_remote.zig is
//! the row reader's side, engram_remote_verbs.zig the card's.
const std = @import("std");
const format = @import("engram_rows.zig");
const environment = @import("sys").environment;

pub const max_tables = 4;
pub const max_queues = 16;
pub const version = 1;
pub const page = format.page;

/// A packed table as both sides name it: any field that differs is another table.
pub const Table = struct { layer: u32, lo: u64, hi: u64, total: u64, size: u64, sha: [32]u8 };

/// Why the rows come from the local drive although the setting asks for the other machine.
pub const Why = enum {
    absent, // nobody answers at the address
    loading,
    identity, // it holds other tables, or a record there differs from the drive's
    refused, // its reason is in the log
    device, // no card with this link's address, or the card refused a step
    memory, // no more registered memory
    closed, // the service is gone
    failed, // a read came back with an error
    late, // a batch was not there within the limit
    no_manifest, // the tables' own manifest is missing or names other files
    no_uring, // the drive's reader threads are in use: the remote reader needs io_uring or serial reads

    pub fn text(w: Why) []const u8 {
        return switch (w) {
            .absent => "no answer from the service",
            .loading => "the service is still loading its tables",
            .identity => "the service holds other rows than this rank's drive",
            .refused => "the service refused",
            .device => "no usable network card on this link",
            .memory => "the card registers no more memory",
            .closed => "the service closed the line",
            .failed => "a read failed",
            .late => "rows did not come in time",
            .no_manifest => "no manifest that names this rank's tables",
            .no_uring => "the drive is read by threads (no io_uring)",
        };
    }
};

pub const Settings = struct { host: []const u8, port: u16, require: bool = false, limit_ns: u64 = 50 * std.time.ns_per_ms };

/// Rank `rank`'s address in `text`: the only one, or its own of `world` in rank order.
pub fn address(text: []const u8, rank: u32, world: u32) !Settings {
    var it = std.mem.splitScalar(u8, text, ',');
    var n: u32 = 0;
    var mine: ?[]const u8 = null;
    while (it.next()) |raw| : (n += 1) {
        const one = std.mem.trim(u8, raw, " \t");
        _ = try parse(one);
        if (n == rank) mine = one;
        if (n == 0 and mine == null) mine = one;
    }
    if (n != 1 and n != world) return error.BadEngramRemote;
    return parse(mine.?);
}

fn parse(one: []const u8) !Settings {
    const colon = std.mem.lastIndexOfScalar(u8, one, ':') orelse return error.BadEngramRemote;
    const port = std.fmt.parseInt(u16, one[colon + 1 ..], 10) catch return error.BadEngramRemote;
    if (port == 0) return error.BadEngramRemote;
    var parts = std.mem.splitScalar(u8, one[0..colon], '.');
    var n: u32 = 0;
    while (parts.next()) |p| : (n += 1) _ = std.fmt.parseInt(u8, p, 10) catch return error.BadEngramRemote;
    if (n != 4) return error.BadEngramRemote;
    return .{ .host = one[0..colon], .port = port };
}

/// TF_DSV41_ENGRAM_REMOTE for this rank; null: off.
pub fn settings(rank: u32, world: u32) !?Settings {
    const text = std.mem.trim(u8, environment.rawText("TF_DSV41_ENGRAM_REMOTE") orelse return null, " \t");
    if (text.len == 0) return null;
    var s = try address(text, rank, world);
    s.require = try environment.read(bool, "TF_DSV41_ENGRAM_REMOTE_REQUIRE", false);
    s.limit_ns = @as(u64, try environment.read(u32, "TF_DSV41_ENGRAM_REMOTE_LIMIT_MS", 50)) * std.time.ns_per_ms;
    return s;
}

// ---------------------------------------------------------------- the handshake (PROTOCOL.md, version 1)

pub const Queue = extern struct { qpn: u32 = 0, psn: u32 = 0 };

const WireTable = extern struct { layer: u32, row_bytes: u32, lo: u64, hi: u64, total: u64, size: u64, sha: [32]u8, zero: u64 = 0 };

/// What a Spark asks for. Little-endian words, as both machines hold them.
pub const Hello = extern struct {
    magic: [8]u8 = "DSV41ERQ".*,
    version: u32 = version,
    rank: u32,
    world: u32,
    tables: u32,
    queues: u32,
    reads: u32,
    gid: [16]u8,
    mtu: u32,
    zero: u32 = 0,
    zero2: u64 = 0,
    table: [max_tables]WireTable = @splat(std.mem.zeroes(WireTable)),
    queue: [max_queues]Queue = @splat(.{}),

    pub fn set(h: *Hello, tables: []const Table) void {
        for (tables, h.table[0..tables.len]) |t, *w| w.* = .{ .layer = t.layer, .row_bytes = format.row_bytes, .lo = t.lo, .hi = t.hi, .total = t.total, .size = t.size, .sha = t.sha };
    }

    pub fn get(h: *const Hello, i: usize) Table {
        const w = h.table[i];
        return .{ .layer = w.layer, .lo = w.lo, .hi = w.hi, .total = w.total, .size = w.size, .sha = w.sha };
    }
};

pub const Status = enum(u32) { ready = 0, loading = 1, identity = 2, bad_request = 3, cannot = 4, _ };
pub const Held = extern struct { addr: u64 = 0, len: u64 = 0, rkey: u32 = 0, zero: u32 = 0, zero2: u64 = 0 };

/// What the service answers.
pub const Welcome = extern struct {
    magic: [8]u8 = "DSV41ERA".*,
    version: u32 = version,
    status: Status = .ready,
    started_ns: u64 = 0,
    queues: u32 = 0,
    reads: u32 = 0,
    gid: [16]u8 = @splat(0),
    mtu: u32 = 0,
    zero: u32 = 0,
    zero2: u64 = 0,
    table: [max_tables]Held = @splat(.{}),
    text: [192]u8 = @splat(0),
    queue: [max_queues]Queue = @splat(.{}),

    pub fn reason(w: *const Welcome) []const u8 {
        return std.mem.sliceTo(&w.text, 0);
    }

    /// The answer to `h`, or why it is none: every table at its full length, the queues asked for, no more reads.
    pub fn check(w: *const Welcome, h: *const Hello) ?Why {
        if (!std.mem.eql(u8, &w.magic, "DSV41ERA") or w.version != version) return .refused;
        switch (w.status) {
            .ready => {},
            .loading => return .loading,
            .identity => return .identity,
            else => return .refused,
        }
        if (w.queues != h.queues or w.reads == 0 or w.reads > h.reads or w.mtu == 0 or w.mtu > h.mtu) return .refused;
        for (w.table[0..h.tables], h.table[0..h.tables]) |have, want| if (have.addr == 0 or have.len != want.size) return .identity;
        for (w.queue[0..h.queues]) |q| if (q.qpn == 0) return .refused;
        return null;
    }
};

comptime {
    std.debug.assert(@import("builtin").cpu.arch.endian() == .little);
    std.debug.assert(@sizeOf(Hello) == 512 and @sizeOf(Welcome) == 512 and @sizeOf(WireTable) == 80 and @sizeOf(Held) == 32);
    std.debug.assert(@offsetOf(Hello, "gid") == 32 and @offsetOf(Hello, "mtu") == 48 and @offsetOf(Hello, "table") == 64 and @offsetOf(Hello, "queue") == 384);
    std.debug.assert(@offsetOf(Welcome, "started_ns") == 16 and @offsetOf(Welcome, "gid") == 32 and @offsetOf(Welcome, "table") == 64 and
        @offsetOf(Welcome, "text") == 192 and @offsetOf(Welcome, "queue") == 384);
}

// ---------------------------------------------------------------- the reader's interface

pub const Failure = error{EngramRemoteFailed};
pub const Posted = struct { records: usize, owed: u32 };

/// A connected service. One thread at a time (the gate's lock holds that for the rows, too).
pub const Link = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        /// Registered memory of at least `n` bytes. It belongs to the link: only remote reads ever land in it.
        take: *const fn (ptr: *anyopaque, n: usize) anyerror![]align(page) u8,
        give: *const fn (ptr: *anyopaque, buf: []align(page) u8) void,
        /// Asks for `rows[from..]` of table `ti` (first row `lo`) into `buf`, record k at k * row_bytes, as many as the
        /// queues have room for (possibly none); `owed`: completions that will carry `tag`.
        post: *const fn (ptr: *anyopaque, tag: u32, ti: u32, lo: u64, buf: []align(page) u8, rows: []const u64, from: usize) Failure!Posted,
        /// Completions that have landed, one tag each; returns at once.
        poll: *const fn (ptr: *anyopaque, tags: []u32) Failure!usize,
        /// The service's line, looked at without waiting: false once it is closed.
        there: *const fn (ptr: *anyopaque) bool,
        /// The queues destroyed: no byte lands after it returns. The memory stays until `close`.
        cut: *const fn (ptr: *anyopaque) void,
        close: *const fn (ptr: *anyopaque) void,
    };
};

/// What a row reader reads from: `off`: the drive, as without the setting. `lost` keeps the link's memory, nothing else.
pub const State = union(enum) { off, on: Link, lost: ?Link };

const testing = std.testing;

test "engram remote: an address for this rank, or one a rank; anything else is a wrong setting" {
    const both = "192.0.2.1:18611, 198.51.100.1:18611";
    try testing.expectEqualStrings("192.0.2.1", (try address(both, 0, 2)).host);
    try testing.expectEqualStrings("198.51.100.1", (try address(both, 1, 2)).host);
    // the recipe gives each Spark its own: two texts, neither a list
    try testing.expectEqualStrings("192.0.2.1", (try address("192.0.2.1:18611", 0, 2)).host);
    const own = try address("198.51.100.1:18611", 1, 2);
    try testing.expectEqualStrings("198.51.100.1", own.host);
    try testing.expectEqual(@as(u16, 18611), own.port);
    for ([_][]const u8{ "", ",", "192.0.2.1", "192.0.2.1:", "192.0.2.1:0", "192.0.2.1:99999", "memhost:18611", "192.0.2:18611", "192.0.2.1:18611,", "192.0.2.1:1,198.51.100.1:1,203.0.113.1:1" }) |bad|
        try testing.expectError(error.BadEngramRemote, address(bad, 0, 2));
    try testing.expectError(error.BadEngramRemote, address(both, 0, 4)); // four ranks, two addresses
}

test "engram remote: the handshake's bytes stand where the protocol's page puts them" {
    var h: Hello = .{ .rank = 1, .world = 2, .tables = 2, .queues = 16, .reads = 16, .gid = @splat(0xab), .mtu = 5 };
    h.set(&.{
        .{ .layer = 1, .lo = 192001740, .hi = 384006168, .total = 384006168, .size = 50689173088, .sha = @splat(0xf8) },
        .{ .layer = 14, .lo = 192007016, .hi = 384016682, .total = 384016682, .size = 50690555920, .sha = @splat(0xa6) },
    });
    h.queue[15] = .{ .qpn = 0x010203, .psn = 7 };
    const b = std.mem.asBytes(&h);
    const u32At = struct {
        fn at(x: []const u8, i: usize) u32 {
            return std.mem.readInt(u32, x[i..][0..4], .little);
        }
    }.at;
    const u64At = struct {
        fn at(x: []const u8, i: usize) u64 {
            return std.mem.readInt(u64, x[i..][0..8], .little);
        }
    }.at;
    try testing.expectEqualStrings("DSV41ERQ", b[0..8]);
    for ([_][2]u32{ .{ 8, 1 }, .{ 12, 1 }, .{ 16, 2 }, .{ 20, 2 }, .{ 24, 16 }, .{ 28, 16 }, .{ 48, 5 }, .{ 144, 14 }, .{ 148, 264 }, .{ 504, 0x010203 }, .{ 508, 7 } }) |x| try testing.expectEqual(x[1], u32At(b, x[0]));
    for ([_][2]u64{ .{ 152, 192007016 }, .{ 160, 384016682 }, .{ 168, 384016682 }, .{ 176, 50690555920 }, .{ 216, 0 } }) |x| try testing.expectEqual(x[1], u64At(b, x[0]));
    try testing.expectEqual(@as(u8, 0xa6), b[184]);
    try testing.expectEqual(@as(u8, 0xa6), b[215]);
    try testing.expectEqual(h.get(1), Table{ .layer = 14, .lo = 192007016, .hi = 384016682, .total = 384016682, .size = 50690555920, .sha = @splat(0xa6) });

    var w: Welcome = .{ .queues = 16, .reads = 16, .mtu = 5 };
    for (&w.queue) |*q| q.qpn = 9;
    w.table[0] = .{ .addr = 4096, .len = 50689173088, .rkey = 1 };
    w.table[1] = .{ .addr = 8192, .len = 50690555920, .rkey = 2 };
    try testing.expectEqual(@as(?Why, null), w.check(&h));
    // an answer that is not one: each named
    var x = w;
    x.status = .loading;
    try testing.expectEqual(Why.loading, x.check(&h).?);
    x.status = .identity;
    try testing.expectEqual(Why.identity, x.check(&h).?);
    x.status = @fromBackingInt(77);
    try testing.expectEqual(Why.refused, x.check(&h).?);
    x = w;
    x.table[1].len -= 264; // a table one record short
    try testing.expectEqual(Why.identity, x.check(&h).?);
    x = w;
    x.version = 2;
    try testing.expectEqual(Why.refused, x.check(&h).?);
    x = w;
    x.reads = 17;
    try testing.expectEqual(Why.refused, x.check(&h).?);
    x = w;
    x.queue[3].qpn = 0;
    try testing.expectEqual(Why.refused, x.check(&h).?);
}
