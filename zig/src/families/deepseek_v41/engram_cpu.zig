//! TF_DSV41_ENGRAM_CPU: which cores the Engram gate's worker and the NVMe keep-alive run on.
//!
//! Both threads start on the first Engram window, from the thread that drives the GPU. That thread has pinned itself to
//! one core by then (TF_TP_PLAN_PIN) and spins there, and a new thread inherits its creator's cores: without this
//! setting the worker reads a round's rows only while that core is taken from the thread that launches the round.
const std = @import("std");
const linux = std.os.linux;
const is_linux = @import("builtin").os.tag == .linux;

pub const Set = linux.cpu_set_t;
pub const Mode = enum { off, auto };
/// fast: the worker, whose rows a launched window waits for. slow: the keep-alive, which nothing waits for.
pub const Kind = enum { fast, slow };
const bits = @bitSizeOf(usize);

pub fn mode() !Mode {
    const raw = @import("sys").environment.rawText("TF_DSV41_ENGRAM_CPU") orelse return .off;
    const v = std.mem.trim(u8, raw, " \t");
    if (v.len == 0) return .off;
    return std.meta.stringToEnum(Mode, v) orelse error.InvalidEnvironment;
}

fn has(s: *const Set, cpu: usize) bool {
    return s[cpu / bits] >> @intCast(cpu % bits) & 1 == 1;
}

fn add(s: *Set, cpu: usize) void {
    s[cpu / bits] |= @as(usize, 1) << @intCast(cpu % bits);
}

fn count(s: *const Set) usize {
    var n: usize = 0;
    for (s) |w| n += @popCount(w);
    return n;
}

/// The cores for `kind` among `capacity` (0: no such core or not allowed), without those in `taken`. A core is fast at
/// 90 % of the largest capacity. All alike: every core left serves both kinds.
pub fn choose(kind: Kind, capacity: []const u32, taken: *const Set) error{NoCpu}!Set {
    const top = std.mem.max(u32, capacity);
    const least = blk: {
        var m: u32 = std.math.maxInt(u32);
        for (capacity) |c| if (c > 0) {
            m = @min(m, c);
        };
        break :blk m;
    };
    const mixed = 10 * @as(u64, least) < 9 * @as(u64, top);
    var out: Set = @splat(0);
    for (capacity, 0..) |c, cpu| {
        if (c == 0 or has(taken, cpu)) continue;
        const fast = 10 * @as(u64, c) >= 9 * @as(u64, top);
        if (!mixed or fast == (kind == .fast)) add(&out, cpu);
    }
    return if (count(&out) == 0) error.NoCpu else out;
}

/// While open, the calling thread runs on the chosen cores, so a thread spawned inside inherits them; `leave` puts the
/// caller back. Off: nothing is read or changed.
pub const Guard = struct {
    before: ?Set = null,

    pub fn enter(kind: Kind) !Guard {
        if (comptime !is_linux) return .{};
        if (try mode() == .off) return .{};
        var before: Set = @splat(0);
        if (linux.errno(linux.sched_getaffinity(0, @sizeOf(Set), &before)) != .SUCCESS) return error.CpuAffinity;
        var taken: Set = @splat(0);
        if (count(&before) == 1) taken = before; // the caller pinned itself: its core is what the thread must leave
        if (@import("sys").environment.rawText("TF_TP_ROCE_CPU")) |v|
            if (std.fmt.parseInt(usize, std.mem.trim(u8, v, " "), 10)) |cpu| {
                if (cpu < linux.CPU_SETSIZE) add(&taken, cpu);
            } else |_| {}; // auto or off: tp's own check has judged the word
        var caps: [linux.CPU_SETSIZE]u32 = @splat(0);
        try capacities(&caps);
        const set = try choose(kind, &caps, &taken);
        try linux.sched_setaffinity(0, &set);
        return .{ .before = before };
    }

    pub fn leave(g: Guard) void {
        const s = g.before orelse return;
        // the caller's own cores, which it held a moment ago: nothing can refuse them but a broken host
        linux.sched_setaffinity(0, &s) catch |e| std.debug.panic("engram: the calling thread's cores could not be restored ({t})", .{e});
    }
};

/// Every online core's cpu_capacity; a host that publishes none (x86): 1024 each.
fn capacities(out: []u32) !void {
    var any = false;
    for (out, 0..) |*c, cpu| {
        var pb: [80]u8 = undefined;
        if (!try readable(try std.fmt.bufPrintSentinel(&pb, "/sys/devices/system/cpu/cpu{d}/topology/core_id", .{cpu}, 0), null)) continue;
        c.* = 1024;
        var v: u32 = 0;
        if (try readable(try std.fmt.bufPrintSentinel(&pb, "/sys/devices/system/cpu/cpu{d}/cpu_capacity", .{cpu}, 0), &v)) {
            if (v == 0) return error.CpuCapacity;
            c.* = v;
        }
        any = true;
    }
    if (!any) return error.CpuCapacity;
}

/// Whether `path` exists, its number into `into`; a file that exists and does not hold one is an error.
fn readable(path: [:0]const u8, into: ?*u32) !bool {
    const rc = linux.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    switch (linux.errno(rc)) {
        .SUCCESS => {},
        .NOENT => return false,
        else => return error.CpuCapacity,
    }
    const fd: i32 = @intCast(rc);
    defer _ = linux.close(fd);
    const p = into orelse return true;
    var b: [16]u8 = undefined;
    const n = linux.read(fd, &b, b.len);
    if (linux.errno(n) != .SUCCESS) return error.CpuCapacity;
    p.* = std.fmt.parseInt(u32, std.mem.trim(u8, b[0..n], " \n"), 10) catch return error.CpuCapacity;
    return true;
}

fn setOf(cpus: []const usize) Set {
    var s: Set = @splat(0);
    for (cpus) |c| add(&s, c);
    return s;
}

test "engram cores: a GB10 with the launch thread on 19 and the poller on 18" {
    // cpu_capacity as both Sparks publish it (read 2026-12-23): 0-4 718, 5-9 997, 10-14 731, 15-19 1017
    var caps: [32]u32 = @splat(0);
    for (0..5) |i| {
        caps[i] = 718;
        caps[5 + i] = 997;
        caps[10 + i] = 731;
        caps[15 + i] = 1017;
    }
    const taken = setOf(&.{ 18, 19 });
    try std.testing.expectEqual(setOf(&.{ 5, 6, 7, 8, 9, 15, 16, 17 }), try choose(.fast, &caps, &taken));
    try std.testing.expectEqual(setOf(&.{ 0, 1, 2, 3, 4, 10, 11, 12, 13, 14 }), try choose(.slow, &caps, &taken));
    // every fast core taken: no slow core stands in for one
    try std.testing.expectError(error.NoCpu, choose(.fast, &caps, &setOf(&.{ 5, 6, 7, 8, 9, 15, 16, 17, 18, 19 })));
    // cores all alike serve both kinds
    const same = [_]u32{ 1024, 1024, 1024, 0 };
    try std.testing.expectEqual(setOf(&.{ 0, 2 }), try choose(.fast, &same, &setOf(&.{1})));
    try std.testing.expectEqual(setOf(&.{ 0, 2 }), try choose(.slow, &same, &setOf(&.{1})));
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

test "engram cores: a thread born of a pinned one leaves its core only when asked, and the caller returns to it" {
    if (comptime !is_linux) return error.SkipZigTest;
    var before: Set = @splat(0);
    _ = linux.sched_getaffinity(0, @sizeOf(Set), &before);
    if (count(&before) < 2) return error.SkipZigTest;
    defer linux.sched_setaffinity(0, &before) catch {};
    defer _ = unsetenv("TF_DSV41_ENGRAM_CPU");
    const mine: usize = for (0..linux.CPU_SETSIZE) |c| {
        if (has(&before, c)) break c;
    } else unreachable;
    const pinned = setOf(&.{mine});
    try linux.sched_setaffinity(0, &pinned);
    const Child = struct {
        fn run(out: *Set) void {
            _ = linux.sched_getaffinity(0, @sizeOf(Set), out);
        }
    };
    inline for (.{ .{ "", true }, .{ "off", true }, .{ "auto", false } }) |case| {
        _ = setenv("TF_DSV41_ENGRAM_CPU", case[0], 1);
        var child: Set = @splat(0);
        {
            const g = try Guard.enter(.fast);
            defer g.leave();
            const t = try std.Thread.spawn(.{}, Child.run, .{&child});
            t.join();
        }
        try std.testing.expectEqual(case[1], has(&child, mine));
        var now: Set = @splat(0);
        _ = linux.sched_getaffinity(0, @sizeOf(Set), &now);
        try std.testing.expectEqual(pinned, now);
    }
    _ = setenv("TF_DSV41_ENGRAM_CPU", "fast", 1);
    try std.testing.expectError(error.InvalidEnvironment, Guard.enter(.fast));
}
