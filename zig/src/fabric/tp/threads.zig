//! TF_TP_FATE_THREADS=1: when a rank fails or its peer does, one line a thread of this process: what it is waiting for.
//! A link that stops leaves rank 0 waiting for an exchange rank 1 never starts; only rank 1's own threads can say why
//! (a wait for the drive, a lock, the plan's socket, the GPU). Read from /proc before anything is aborted.
const std = @import("std");
const linux = std.os.linux;
const is_linux = @import("builtin").os.tag == .linux;
const log = @import("log.zig");

/// One thread's /proc files, as the kernel wrote them.
pub const Raw = struct { comm: []const u8, stat: []const u8, wchan: []const u8, syscall: []const u8 };

/// `comm`, the state letter, the CPU it last ran on, the kernel's wait point and the system call by name with its first
/// two arguments ("in user code": the thread runs or spins).
pub fn describe(buf: []u8, tid: u32, raw: Raw, target: []const u8) []const u8 {
    const comm = std.mem.trim(u8, raw.comm, "\n");
    // the command may hold spaces and brackets: the fields start after the last ") "
    const tail = if (std.mem.lastIndexOf(u8, raw.stat, ") ")) |i| raw.stat[i + 2 ..] else "";
    var f = std.mem.tokenizeScalar(u8, tail, ' ');
    const state = f.next() orelse "?";
    var cpu: []const u8 = "?";
    var i: usize = 4; // the token after `state` is field 4; the last CPU is field 39
    while (f.next()) |v| : (i += 1) if (i == 39) {
        cpu = v;
        break;
    };
    const wchan = std.mem.trim(u8, raw.wchan, "\n");
    var s = std.mem.tokenizeAny(u8, raw.syscall, " \n");
    const nr = s.next() orelse "unreadable";
    const call: []const u8 = blk: {
        const n = std.fmt.parseInt(usize, nr, 10) catch break :blk if (std.mem.eql(u8, nr, "running")) "in user code" else nr;
        break :blk if (std.enums.fromInt(linux.SYS, n)) |x| @tagName(x) else nr;
    };
    return std.fmt.bufPrint(buf, "{d} {s} {s} cpu {s} at {s} in {s} {s} {s}{s}{s}", .{ tid, comm, state, cpu, if (wchan.len == 0 or std.mem.eql(u8, wchan, "0")) "-" else wchan, call, s.next() orelse "", s.next() orelse "", if (target.len > 0) " -> " else "", target }) catch buf[0..0];
}

/// Every thread of this process, each line given to `line`; how many. Never fails: a thread that ends meanwhile is left out.
pub fn each(ctx: anytype, comptime line: fn (@TypeOf(ctx), []const u8) void) u32 {
    if (comptime !is_linux) return 0;
    const rc = linux.open("/proc/self/task", .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, 0);
    if (linux.errno(rc) != .SUCCESS) return 0;
    const dir: i32 = @intCast(rc);
    defer _ = linux.close(dir);
    var n: u32 = 0;
    var ents: [4096]u8 align(8) = undefined;
    while (true) {
        const got = linux.getdents64(dir, &ents, ents.len);
        if (linux.errno(got) != .SUCCESS or got == 0) return n;
        var at: usize = 0;
        while (at < got) {
            // linux_dirent64: ino u64, off i64, reclen u16, type u8, the name
            const len = std.mem.readInt(u16, ents[at + 16 ..][0..2], .native);
            const name = std.mem.sliceTo(ents[at + 19 .. at + len], 0);
            at += len;
            const tid = std.fmt.parseInt(u32, name, 10) catch continue;
            var b: [4][512]u8 = undefined;
            const raw: Raw = .{ .comm = file(&b[0], tid, "comm") orelse continue, .stat = file(&b[1], tid, "stat") orelse continue, .wchan = file(&b[2], tid, "wchan") orelse "", .syscall = file(&b[3], tid, "syscall") orelse "" };
            var link: [128]u8 = undefined;
            var out: [512]u8 = undefined;
            line(ctx, describe(&out, tid, raw, descriptor(&link, raw.syscall)));
            n += 1;
        }
    }
}

/// What a waiting call's file descriptor is, for the calls whose first argument is one.
fn descriptor(buf: []u8, syscall: []const u8) []const u8 {
    var s = std.mem.tokenizeAny(u8, syscall, " \n");
    const n = std.fmt.parseInt(usize, s.next() orelse return "", 10) catch return "";
    const call = std.enums.fromInt(linux.SYS, n) orelse return "";
    switch (call) {
        .read, .write, .readv, .pread64, .pwrite64, .recvfrom, .recvmsg, .sendto, .sendmsg, .accept4, .ioctl, .io_uring_enter, .fsync, .fdatasync => {},
        else => return "",
    }
    const fd = std.fmt.parseInt(u64, s.next() orelse return "", 0) catch return "";
    var pb: [48]u8 = undefined;
    const path = std.fmt.bufPrintSentinel(&pb, "/proc/self/fd/{d}", .{fd}, 0) catch return "";
    const rc = linux.readlink(path, buf.ptr, buf.len);
    return if (linux.errno(rc) == .SUCCESS) buf[0..rc] else "";
}

fn file(buf: []u8, tid: u32, comptime what: []const u8) ?[]const u8 {
    var pb: [64]u8 = undefined;
    const path = std.fmt.bufPrintSentinel(&pb, "/proc/self/task/{d}/" ++ what, .{tid}, 0) catch return null;
    const rc = linux.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(rc) != .SUCCESS) return null;
    const fd: i32 = @intCast(rc);
    defer _ = linux.close(fd);
    const n = linux.read(fd, buf.ptr, buf.len);
    return if (linux.errno(n) == .SUCCESS) buf[0..n] else null;
}

pub fn report(rank: u32) void {
    const n = each(rank, struct {
        fn line(r: u32, text: []const u8) void {
            log.warn("[tensorfold] tp threads: rank {d}: {s}", .{ r, text });
        }
    }.line);
    if (n == 0) log.warn("[tensorfold] tp threads: rank {d}: this process' threads could not be read", .{rank});
}

test "threads: a line as proc(5) lays the fields out" {
    if (comptime !is_linux) return error.SkipZigTest;
    var buf: [512]u8 = undefined;
    // proc(5): the state is field 3 and the processor field 39; every other field here is 100 and its own number
    const stat = "7 (dsv41 (serve) x) S 104 105 106 107 108 109 110 111 112 113 114 115 116 117 118 119 120 121 122 123 124 125 126 127 128 129 130 131 132 133 134 135 136 137 138 19 140 141 142 143 144 145 146 147 148 149 150 151 152";
    var call: [64]u8 = undefined;
    const sys = try std.fmt.bufPrint(&call, "{d} 0x5 0xffff 0x1 0x0 0x0 0x0 0xffff 0xffff\n", .{@backingInt(linux.SYS.recvfrom)});
    try std.testing.expectEqualStrings("7 dsv41 (serve) x S cpu 19 at wait_woken in recvfrom 0x5 0xffff -> socket:[9]", describe(&buf, 7, .{ .comm = "dsv41 (serve) x\n", .stat = stat, .wchan = "wait_woken", .syscall = sys }, "socket:[9]"));
    try std.testing.expectEqualStrings("7 a R cpu ? at - in in user code  ", describe(&buf, 7, .{ .comm = "a\n", .stat = "7 (a) R 1", .wchan = "0", .syscall = "running\n" }, ""));
}

test "threads: a thread stuck in a read is named, with what it reads" {
    if (comptime !is_linux) return error.SkipZigTest;
    var fds: [2]i32 = undefined;
    try std.testing.expectEqual(linux.E.SUCCESS, linux.errno(linux.pipe2(&fds, .{ .CLOEXEC = true })));
    const Stuck = struct {
        tid: std.atomic.Value(u32) = .init(0),
        fd: i32,
        fn run(s: *@This()) void {
            s.tid.store(@intCast(linux.gettid()), .release);
            var b: [1]u8 = undefined;
            _ = linux.read(s.fd, &b, 1);
        }
    };
    var s: Stuck = .{ .fd = fds[0] };
    const t = try std.Thread.spawn(.{}, Stuck.run, .{&s});
    defer {
        _ = linux.close(fds[1]); // the end of the pipe wakes it
        t.join();
        _ = linux.close(fds[0]);
    }
    while (s.tid.load(.acquire) == 0) std.atomic.spinLoopHint();
    const Seen = struct {
        want: u32,
        found: bool = false,
        fn line(x: *@This(), text: []const u8) void {
            var b: [16]u8 = undefined;
            const head = std.fmt.bufPrint(&b, "{d} ", .{x.want}) catch unreachable;
            if (std.mem.startsWith(u8, text, head) and std.mem.indexOf(u8, text, " in read 0x") != null and std.mem.indexOf(u8, text, "-> pipe:[") != null) x.found = true;
        }
    };
    var seen: Seen = .{ .want = s.tid.load(.acquire) };
    // it reaches the read a moment after it gave its number
    while (!seen.found) try std.testing.expect(each(&seen, Seen.line) >= 2);
}
