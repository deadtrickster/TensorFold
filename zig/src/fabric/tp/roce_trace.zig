//! TF_TP_ROCE_TRACE=<file>: the RoCE proxy's flight recorder, one record an exchange, in a file mapped by both the
//! process and the kernel, so a crash keeps the last exchanges. The proxy alone writes it; no kernel changes. Name a
//! file in memory (/dev/shm/...): a disk's file system can stall the proxy when it takes back a written page.
const std = @import("std");
const log = @import("log.zig");
const sock = @import("sock.zig");
const linux = std.os.linux;

pub const magic: u64 = 0x31_45_43_41_52_54_46_54; // "TFTRACE1"
pub const header_bytes = 4096;
/// 2^20 exchanges: about three hours of one reply at 95 exchanges a round, 48 MiB.
pub const default_records: u32 = 1 << 20;

/// All times are this rank's CLOCK_MONOTONIC ns; 0: not seen. The ranks' clocks are never compared: for one exchange,
/// (r0.arrive - r0.door) + (r1.arrive - r1.door) is twice the one-way time, and half their difference is who was late.
pub const Record = extern struct {
    seq: u32 = 0,
    bytes: u32 = 0,
    /// the proxy saw the kernel's doorbell: this rank's shard is staged
    door: u64 = 0,
    /// the write was handed to the HCA
    posted: u64 = 0,
    /// the peer's flag of every HCA it uses arrived in this rank's memory
    arrive: u64 = 0,
    /// the kernel's completed word: the shard is copied out
    done: u64 = 0,
    reserved: u64 = 0,
};

/// How much later rank 1's shard was staged than rank 0's (ns; negative: rank 0 was the late one), each rank's record
/// on its own clock. Off by half the difference of the two directions' one-way times.
pub fn lateness(r0: Record, r1: Record) i64 {
    const a0: i64 = @bitCast(r0.arrive -% r0.door);
    const a1: i64 = @bitCast(r1.arrive -% r1.door);
    return @divTrunc(a0 - a1, 2);
}

/// The mean one-way time of an exchange, doorbell to flag (ns), from each rank's own clock.
pub fn oneWay(r0: Record, r1: Record) i64 {
    const a0: i64 = @bitCast(r0.arrive -% r0.door);
    const a1: i64 = @bitCast(r1.arrive -% r1.door);
    return @divTrunc(a0 + a1, 2);
}

pub const Header = extern struct {
    magic: u64 = magic,
    rank: u32,
    record_bytes: u32 = @sizeOf(Record),
    capacity: u32,
    /// the last sequence recorded (the ring's head: record seq % capacity)
    last_seq: u32 = 0,
    /// CLOCK_REALTIME minus CLOCK_MONOTONIC at open, to place the file against a log
    epoch_ns: i64 = 0,
};

comptime {
    std.debug.assert(@sizeOf(Record) == 48);
    std.debug.assert(@sizeOf(Header) == 32);
}

pub const max_hcas = 2;

pub const Trace = struct {
    map: []align(std.heap.page_size_min) u8,
    capacity: u32,
    /// each flag word (slot, HCA) as last read, and when it changed: a peer that is early is seen before our doorbell
    flag: [2][max_hcas]u32 = @splat(@splat(0)),
    flag_at: [2][max_hcas]u64 = @splat(@splat(0)),
    /// exchanges posted whose arrival or completion was not seen yet (at most the transport's two slots)
    open: [2]?struct { seq: u32, hcas: u32 } = .{ null, null },

    pub fn fileBytes(capacity: u32) usize {
        return header_bytes + @as(usize, capacity) * @sizeOf(Record);
    }

    /// Creates `path`.r<rank> and maps it, every page written before the first exchange.
    pub fn init(path: []const u8, rank: u32, capacity: u32) !Trace {
        if (capacity == 0 or path.len == 0) return error.BadTrace;
        var buf: [512]u8 = undefined;
        const name = try std.fmt.bufPrintSentinel(&buf, "{s}.r{d}", .{ path, rank }, 0);
        const rc = linux.open(name, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o644);
        if (linux.errno(rc) != .SUCCESS) return error.TraceOpen;
        const fd: i32 = @intCast(rc);
        defer _ = linux.close(fd);
        const len = fileBytes(capacity);
        if (linux.errno(linux.ftruncate(fd, @intCast(len))) != .SUCCESS) return error.TraceSize;
        const map = try std.posix.mmap(null, len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .SHARED }, fd, 0);
        @memset(map, 0); // every page is present before the proxy's first pass over the ring
        const t: Trace = .{ .map = map, .capacity = capacity };
        t.header().* = .{ .rank = rank, .capacity = capacity, .epoch_ns = epochNs() };
        log.info("[tensorfold] tp roce: trace of the last {d} exchanges in {s}", .{ capacity, name });
        return t;
    }

    pub fn deinit(t: *Trace) void {
        std.posix.munmap(t.map);
    }

    pub fn header(t: *const Trace) *Header {
        return @ptrCast(@alignCast(t.map.ptr));
    }

    pub fn at(t: *const Trace, seq: u32) *Record {
        const all: [*]Record = @ptrCast(@alignCast(t.map[header_bytes..].ptr));
        return &all[seq % t.capacity];
    }

    /// A doorbell seen at `door` (0: rung before one seen in the same pass, its time unknown), its write over `hcas`
    /// HCAs posted at `posted`. The peer's flags may be here already, and once this write is posted the peer may put
    /// seq + 2 over them before the next look: an arrival seen so far is stamped now.
    pub fn begin(t: *Trace, seq: u32, bytes: u32, hcas: u32, door: u64, posted: u64) void {
        const slot = seq & 1;
        t.at(seq).* = .{ .seq = seq, .bytes = bytes, .door = door, .posted = posted };
        t.open[slot] = .{ .seq = seq, .hcas = @min(hcas, max_hcas) };
        t.stampArrival(slot);
        t.header().last_seq = seq;
    }

    fn stampArrival(t: *Trace, slot: usize) void {
        const op = t.open[slot] orelse return;
        const rec = t.at(op.seq);
        if (rec.arrive != 0) return;
        var last: u64 = 0;
        for (t.flag[slot][0..op.hcas], t.flag_at[slot][0..op.hcas]) |v, ns| {
            if (v != op.seq) return;
            last = @max(last, ns);
        }
        rec.arrive = last;
    }

    /// One look at the words the peer's NIC and this rank's kernel write; `now` is only read when one changed.
    pub fn poll(t: *Trace, flags: *const [2][max_hcas]*const std.atomic.Value(u32), completed: u32, now: *const fn () u64) void {
        for (flags, &t.flag, &t.flag_at) |words, *seen, *when| for (words, seen, when) |w, *v, *ns| {
            const x = w.load(.acquire);
            if (x == v.*) continue;
            v.* = x;
            ns.* = now();
        };
        for (&t.open, 0..) |*o, slot| {
            const op = o.* orelse continue;
            const rec = t.at(op.seq);
            t.stampArrival(slot);
            // the completed word only grows (wrapping): an exchange at or behind it has been copied out
            if (rec.arrive != 0 and completed -% op.seq < 1 << 31) {
                rec.done = now();
                o.* = null;
            }
        }
    }
};

fn epochNs() i64 {
    var real: std.c.timespec = undefined;
    var mono: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.REALTIME, &real);
    _ = std.c.clock_gettime(.MONOTONIC, &mono);
    const s = std.time.ns_per_s;
    return (@as(i64, @intCast(real.sec)) - @as(i64, @intCast(mono.sec))) * s + @as(i64, @intCast(real.nsec)) - @as(i64, @intCast(mono.nsec));
}

fn testNow() u64 {
    const T = struct {
        var t: u64 = 100;
    };
    T.t += 1;
    return T.t;
}

test "trace: an early peer is stamped before our doorbell, a late one after, and done waits for both HCAs" {
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    var pb: [256]u8 = undefined;
    const path = try std.fmt.bufPrint(&pb, ".zig-cache/tmp/{s}/t", .{&dir.sub_path});
    var t = try Trace.init(path, 1, 4);
    defer t.deinit();
    var words: [2][2]std.atomic.Value(u32) = @splat(@splat(.init(0)));
    const flags: [2][2]*const std.atomic.Value(u32) = .{ .{ &words[0][0], &words[0][1] }, .{ &words[1][0], &words[1][1] } };
    // seq 1 (slot 1), two HCAs: the peer is early on both; our doorbell comes later
    words[1][0].store(1, .release);
    t.poll(&flags, 0, testNow);
    words[1][1].store(1, .release);
    t.poll(&flags, 0, testNow);
    const door = testNow();
    t.begin(1, 40960, 2, door, testNow());
    t.poll(&flags, 0, testNow);
    try std.testing.expect(t.at(1).arrive != 0 and t.at(1).arrive < door);
    try std.testing.expectEqual(@as(u64, 0), t.at(1).done);
    t.poll(&flags, 1, testNow);
    try std.testing.expect(t.at(1).done > door);
    // seq 2 (slot 0), the peer late, its second HCA last; the first flag alone is not an arrival
    const door2 = testNow();
    t.begin(2, 10240, 2, door2, testNow());
    words[0][0].store(2, .release);
    t.poll(&flags, 1, testNow);
    try std.testing.expectEqual(@as(u64, 0), t.at(2).arrive);
    words[0][1].store(2, .release);
    t.poll(&flags, 1, testNow);
    try std.testing.expect(t.at(2).arrive > door2);
    try std.testing.expectEqual(@as(u64, 0), t.at(2).done);
    t.poll(&flags, 2, testNow);
    try std.testing.expect(t.at(2).done > t.at(2).arrive);
    // seq 3 on one HCA: the second flag never comes; the ring reuses slot 3 % 4 and the header names the head
    t.begin(3, 16, 1, testNow(), testNow());
    words[1][0].store(3, .release);
    t.poll(&flags, 3, testNow);
    try std.testing.expect(t.at(3).done != 0);
    try std.testing.expectEqual(@as(u32, 3), t.header().last_seq);
    try std.testing.expectEqual(@as(u32, 1), t.header().rank);
    t.begin(5, 16, 1, testNow(), testNow());
    try std.testing.expectEqual(@as(u32, 5), t.at(1).seq);
}

test "trace: two doorbells in one pass, and the peer's next write over the flags before the next look" {
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    var pb: [256]u8 = undefined;
    const path = try std.fmt.bufPrint(&pb, ".zig-cache/tmp/{s}/t", .{&dir.sub_path});
    var t = try Trace.init(path, 0, 8);
    defer t.deinit();
    var words: [2][2]std.atomic.Value(u32) = @splat(@splat(.init(0)));
    const flags: [2][2]*const std.atomic.Value(u32) = .{ .{ &words[0][0], &words[0][1] }, .{ &words[1][0], &words[1][1] } };
    // the poller was off its core: seq 1 is exchanged and 2 is staged when it looks; both of 1's flags are here
    for (&words[1]) |*w| w.store(1, .release);
    t.poll(&flags, 1, testNow);
    const door = testNow();
    t.begin(1, 10240, 2, 0, testNow());
    t.begin(2, 10240, 2, door, testNow());
    // the peer has this rank's 2 and writes 3 into 1's slot before the next look
    for (&words[1]) |*w| w.store(3, .release);
    t.poll(&flags, 1, testNow);
    try std.testing.expect(t.at(1).arrive != 0 and t.at(1).arrive < door);
    try std.testing.expect(t.at(1).done != 0);
    try std.testing.expectEqual(@as(u64, 0), t.at(1).door);
    try std.testing.expectEqual(door, t.at(2).door);
    try std.testing.expectEqual(@as(u64, 0), t.at(2).arrive);
}

test "trace: clocks an hour apart give the same lateness and one-way time" {
    // rank 1 staged 40 us after rank 0; 6 us each way. By hand: rank 0 waits 46 us, rank 1's peer came 34 us early.
    const hour: u64 = 3600 * std.time.ns_per_s;
    const r0: Record = .{ .door = 1_000_000, .arrive = 1_046_000 };
    const r1: Record = .{ .door = hour + 1_040_000, .arrive = hour + 1_006_000 };
    try std.testing.expectEqual(@as(i64, 40_000), lateness(r0, r1));
    try std.testing.expectEqual(@as(i64, 6_000), oneWay(r0, r1));
}

test "trace: a path that cannot be created refuses" {
    try std.testing.expectError(error.TraceOpen, Trace.init("/nonexistent/dir/t", 0, 4));
    try std.testing.expectError(error.BadTrace, Trace.init("", 0, 4));
}
