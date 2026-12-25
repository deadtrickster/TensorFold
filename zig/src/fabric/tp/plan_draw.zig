//! TF_TP_PLAN_DRAW: a follower opens its plan link again until the packets arrive on a CPU that spins anyway.
//!
//! The network card gives each new connection one of its receive queues by a hash of the ports, and each queue interrupts
//! one CPU. The follower's own thread spins for the next plan, but when the queue's CPU sleeps, the plan waits until it is
//! awake. Measured on two DGX Sparks, 60 connections: 0.09 ms on CPUs 15 to 17, 0.34 to 0.41 on 5 to 14, 0.64 to 0.66 on
//! 0 to 4, and 0.002 on the two that spin (the plan thread's and the RoCE proxy's). Every start draws one of these for good.
//! Drawing again costs a few connections at the start, no thread, and changes no byte of any plan.
const std = @import("std");
const builtin = @import("builtin");
const sock = @import("sock.zig");
const linux = std.os.linux;

/// Connections opened at most, and the time they may take: with 2 of 20 CPUs wanted, 200 all miss once in 10^9 starts.
pub const max_tries: u32 = 200;
pub const max_ns: u64 = 3 * std.time.ns_per_s;

const SO_INCOMING_CPU = 49;

/// The CPU that took the socket's last packet; null when the kernel does not say.
pub fn incomingCpu(fd: sock.Fd) ?u32 {
    if (comptime builtin.os.tag != .linux) return null;
    var cpu: i32 = -1;
    var len: linux.socklen_t = @sizeOf(i32);
    if (linux.errno(linux.getsockopt(fd, linux.SOL.SOCKET, SO_INCOMING_CPU, std.mem.asBytes(&cpu), &len)) != .SUCCESS) return null;
    return if (cpu < 0) null else @intCast(cpu);
}

/// The CPUs whose threads spin while a plan is due: the plan thread's (`plan`) and the RoCE proxy's (`proxy`).
pub const Wanted = struct {
    plan: ?u32 = null,
    proxy: ?u32 = null,

    pub fn has(w: Wanted, cpu: u32) bool {
        return w.plan == cpu or w.proxy == cpu;
    }

    pub fn none(w: Wanted) bool {
        return w.plan == null and w.proxy == null;
    }
};

/// What a start drew, in the words of its log line.
pub const Group = enum {
    fast,
    middle,
    slow,
    unknown,

    pub fn text(g: Group) []const u8 {
        return switch (g) {
            .fast => "FAST START, a plan waits under 0.1 ms for it",
            .middle => "MIDDLE START, a plan waits about 0.4 ms when it sleeps",
            .slow => "SLOW START, a plan waits about 0.65 ms when it sleeps",
            .unknown => "whether it sleeps between plans is not known on this machine",
        };
    }
};

/// The group of `cpu` as measured between two DGX Sparks (see the top); any CPU that spins is fast on every machine.
/// `spark`: this machine is one (`isSpark`).
pub fn groupOf(cpu: u32, wanted: Wanted, spark: bool) Group {
    if (wanted.has(cpu)) return .fast;
    if (!spark) return .unknown;
    return switch (cpu) {
        0...4 => .slow,
        5...14 => .middle,
        15...19 => .fast,
        else => .unknown,
    };
}

/// A GB10: its first and last CPU's capacities, and no 21st.
pub fn isSpark(capacity: *const fn (u32) ?u32) bool {
    return capacity(0) == 718 and capacity(19) == 1024 and capacity(20) == null;
}

pub const Drawn = struct {
    fd: sock.Fd,
    /// the CPU its packets arrive on; null when the kernel does not say
    cpu: ?u32,
    tries: u32,
    end: enum { awake, limit, unknown },
};

/// Connections from `from.connect()` until one's CPU is wanted; the others are closed. The last one stays whatever its CPU,
/// and `end` says why it is the last. Only a failed connection is an error.
pub fn draw(from: anytype, wanted: Wanted, tries: u32, budget_ns: u64) !Drawn {
    const until = from.now() +| budget_ns;
    var n: u32 = 1;
    while (true) : (n += 1) {
        const fd = try from.connect();
        const cpu = from.cpu(fd) orelse return .{ .fd = fd, .cpu = null, .tries = n, .end = .unknown };
        if (wanted.has(cpu)) return .{ .fd = fd, .cpu = cpu, .tries = n, .end = .awake };
        if (n >= tries or from.now() >= until) return .{ .fd = fd, .cpu = cpu, .tries = n, .end = .limit };
        from.close(fd);
    }
}

/// `draw` over real connections to rank 0.
pub const Dial = struct {
    host: []const u8,
    port: u16,
    deadline_ns: u64,

    pub fn connect(d: *Dial) sock.Error!sock.Fd {
        return sock.connect(d.host, d.port, d.deadline_ns);
    }
    pub fn cpu(_: *Dial, fd: sock.Fd) ?u32 {
        return incomingCpu(fd);
    }
    pub fn close(_: *Dial, fd: sock.Fd) void {
        sock.close(fd);
    }
    pub fn now(_: *Dial) u64 {
        return sock.nowNs();
    }
};

test "the groups are awakemap's, a spinning CPU is fast anywhere, and another machine gets no guess" {
    const w: Wanted = .{ .plan = 19, .proxy = 18 };
    for ([_]u32{ 0, 4, 5, 14, 15, 17, 18, 19, 20 }, [_]Group{ .slow, .slow, .middle, .middle, .fast, .fast, .fast, .fast, .unknown }) |cpu, g|
        try std.testing.expectEqual(g, groupOf(cpu, w, true));
    try std.testing.expectEqual(Group.fast, groupOf(3, .{ .plan = 3 }, true));
    try std.testing.expectEqual(Group.fast, groupOf(18, w, false));
    try std.testing.expectEqual(Group.unknown, groupOf(3, w, false));
    const Of = struct {
        fn gb10(cpu: u32) ?u32 {
            return if (cpu > 19) null else if (cpu == 19) 1024 else if (cpu < 5) 718 else 997;
        }
        fn more(cpu: u32) ?u32 {
            return if (cpu == 0) 718 else 1024;
        }
        fn nothing(_: u32) ?u32 {
            return null;
        }
    };
    try std.testing.expect(isSpark(&Of.gb10) and !isSpark(&Of.more) and !isSpark(&Of.nothing));
}

/// A card with a fixed run of queues, and which sockets are still open.
const Card = struct {
    cpus: []const ?u32,
    opened: u32 = 0,
    open: u64 = 0,
    at: u64 = 0,
    step: u64 = 1,
    refuse_at: u32 = std.math.maxInt(u32),

    fn connect(c: *Card) !sock.Fd {
        if (c.opened == c.refuse_at) return error.Timeout;
        const fd: sock.Fd = @intCast(c.opened);
        c.open |= @as(u64, 1) << @intCast(c.opened);
        c.opened += 1;
        c.at += c.step;
        return fd;
    }
    fn cpu(c: *Card, fd: sock.Fd) ?u32 {
        return c.cpus[@as(usize, @intCast(fd)) % c.cpus.len];
    }
    fn close(c: *Card, fd: sock.Fd) void {
        c.open &= ~(@as(u64, 1) << @intCast(fd));
    }
    fn now(c: *Card) u64 {
        return c.at;
    }
};

test "a draw ends at the first CPU that spins, and only that connection stays open" {
    const w: Wanted = .{ .plan = 19, .proxy = 18 };
    var c: Card = .{ .cpus = &.{ 3, 7, 0, 18, 19 } };
    const d = try draw(&c, w, 200, 1000);
    try std.testing.expectEqual(Drawn{ .fd = 3, .cpu = 18, .tries = 4, .end = .awake }, d);
    try std.testing.expectEqual(@as(u64, 1 << 3), c.open);
    var first: Card = .{ .cpus = &.{19} };
    try std.testing.expectEqual(@as(u32, 1), (try draw(&first, w, 200, 1000)).tries);
}

test "a draw is bounded in tries and in time, keeps its last connection, and says that it missed" {
    const w: Wanted = .{ .plan = 19 };
    var c: Card = .{ .cpus = &.{ 3, 18, 0 } };
    const d = try draw(&c, w, 5, 1000);
    try std.testing.expectEqual(Drawn{ .fd = 4, .cpu = 18, .tries = 5, .end = .limit }, d); // 18 is not wanted here
    try std.testing.expectEqual(@as(u64, 1 << 4), c.open);
    var slow: Card = .{ .cpus = &.{3}, .step = 400 };
    const s = try draw(&slow, w, 200, 1000);
    try std.testing.expectEqual(Drawn{ .fd = 2, .cpu = 3, .tries = 3, .end = .limit }, s);
    try std.testing.expectEqual(@as(u64, 1 << 2), slow.open);
}

test "a kernel that names no CPU keeps the first connection; a connection that fails is the caller's error, none left open" {
    const w: Wanted = .{ .plan = 19 };
    var c: Card = .{ .cpus = &.{null} };
    try std.testing.expectEqual(Drawn{ .fd = 0, .cpu = null, .tries = 1, .end = .unknown }, try draw(&c, w, 200, 1000));
    var gone: Card = .{ .cpus = &.{ 3, 4 }, .refuse_at = 2 };
    try std.testing.expectError(error.Timeout, draw(&gone, w, 200, 1000));
    try std.testing.expectEqual(@as(u64, 0), gone.open);
}
