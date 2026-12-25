//! Host control-channel preflight: every rank accepts the same session protocol before model boot plans.
const std = @import("std");
const tp = @import("tp");

/// Reject older peers before either rank waits for the new image settings frame or v6 op_sess_admit key payload or v7 op_sess_park.
pub const identity = [2]i64{ 0x4453563431534553, 7 };

/// TF_DSV41_IMAGES / TF_DSV41_BIAS_VL as one boot frame ("DSV41IMG", bit 0 images, bit 1 the image bias): both decide
/// the bias tensors a rank loads and the prefill programs both ranks enter, so a rank set otherwise must refuse to boot.
/// Bit 2: TF_DSV41_LAYER_TURNS, whose messages both ranks must expect (the slices' length is rank 0's alone).
pub fn imageWire(images: bool, bias: bool, turns: bool) [2]i64 {
    return .{ 0x44535634314d4947, @as(i64, @intFromBool(images)) | @as(i64, @intFromBool(bias)) << 1 | @as(i64, @intFromBool(turns)) << 2 };
}
const timeout_ns = 5 * std.time.ns_per_s;

pub fn preflight(plan: *tp.planlink.PlanLink) !void {
    try agree(plan, identity);
}

fn send(plan: *tp.planlink.PlanLink, peer: usize, words: []const i64, deadline: u64) !void {
    try tp.sock.sendBefore(plan.fds[peer], std.mem.sliceAsBytes(words), deadline);
}

fn recv(plan: *tp.planlink.PlanLink, peer: usize, words: []i64, deadline: u64) !void {
    try tp.sock.recvExact(plan.fds[peer], std.mem.sliceAsBytes(words), deadline);
}

pub fn agree(plan: *tp.planlink.PlanLink, mine: [2]i64) !void {
    if (plan.world == 0 or plan.rank >= plan.world or plan.world > tp.planlink.max_ranks)
        return error.BadSessionProtocolRank;
    if (plan.world == 1) return;
    const deadline = tp.sock.nowNs() + timeout_ns;
    var peer: [2]i64 = undefined;
    if (plan.rank == 0) {
        var ok = true;
        for (1..plan.world) |rank| {
            try send(plan, rank, &mine, deadline);
            try recv(plan, rank, &peer, deadline);
            ok = ok and std.mem.eql(i64, &mine, &peer);
        }
        const verdict = [_]i64{@intFromBool(ok)};
        for (1..plan.world) |rank| try send(plan, rank, &verdict, deadline);
        if (!ok) return error.SessionProtocolMismatch;
    } else {
        try recv(plan, 0, &peer, deadline);
        try send(plan, 0, &mine, deadline);
        var verdict: [1]i64 = undefined;
        try recv(plan, 0, &verdict, deadline);
        if (verdict[0] != 1 or !std.mem.eql(i64, &mine, &peer)) return error.SessionProtocolMismatch;
    }
}

fn run(plan: *tp.planlink.PlanLink, mine: [2]i64, result: *?anyerror) void {
    agree(plan, mine) catch |err| {
        result.* = err;
    };
}

test "session protocol: real host plan sockets accept identical ranks and both refuse either changed identity" {
    const t = std.testing;
    for (0..3) |scenario| {
        const listener = try tp.bootstrap.testListener();
        defer tp.sock.close(listener.fd);
        const deadline = tp.sock.nowNs() + timeout_ns;
        const follower_fd = try tp.sock.connect("localhost", listener.port, deadline);
        const root_fd = try tp.sock.accept(listener.fd, deadline);
        var root_fds: [tp.planlink.max_ranks]tp.sock.Fd = @splat(-1);
        var follower_fds = root_fds;
        root_fds[1] = root_fd;
        follower_fds[0] = follower_fd;
        var root = tp.planlink.PlanLink.init(0, 2, root_fds);
        defer root.close();
        var follower = tp.planlink.PlanLink.init(1, 2, follower_fds);
        defer follower.close();
        var root_identity = identity;
        var follower_identity = identity;
        if (scenario == 1) root_identity[1] += 1;
        if (scenario == 2) follower_identity[0] ^= 1;
        var result: [2]?anyerror = .{ null, null };
        const thread = try std.Thread.spawn(.{}, run, .{ &follower, follower_identity, &result[1] });
        run(&root, root_identity, &result[0]);
        thread.join();
        const expected: ?anyerror = if (scenario == 0) null else error.SessionProtocolMismatch;
        for (result) |err| try t.expectEqual(expected, err);
        if (scenario == 0) {
            try root.send(&.{99});
            var next: [1]i64 = undefined;
            try t.expectEqualSlices(i64, &.{99}, try follower.recv(&next));
        }
    }
}

test "session protocol: solo uses no sockets and invalid ranks fail before control I/O" {
    var plan = tp.planlink.PlanLink.init(0, 1, @splat(-1));
    try preflight(&plan);
    plan.world = 0;
    try std.testing.expectError(error.BadSessionProtocolRank, preflight(&plan));
    plan.world = 2;
    plan.rank = 2;
    try std.testing.expectError(error.BadSessionProtocolRank, preflight(&plan));
}

test "session protocol: ranks with different image settings both refuse; the same settings agree" {
    const t = std.testing;
    try t.expect(!std.mem.eql(i64, &imageWire(true, true, false), &imageWire(true, false, false)));
    try t.expect(!std.mem.eql(i64, &imageWire(true, false, false), &imageWire(false, false, false)));
    for ([_][3]bool{ .{ true, true, false }, .{ true, false, false }, .{ false, false, false }, .{ true, true, true } }) |other| {
        const listener = try tp.bootstrap.testListener();
        defer tp.sock.close(listener.fd);
        const deadline = tp.sock.nowNs() + timeout_ns;
        const follower_fd = try tp.sock.connect("localhost", listener.port, deadline);
        const root_fd = try tp.sock.accept(listener.fd, deadline);
        var root_fds: [tp.planlink.max_ranks]tp.sock.Fd = @splat(-1);
        var follower_fds = root_fds;
        root_fds[1] = root_fd;
        follower_fds[0] = follower_fd;
        var root = tp.planlink.PlanLink.init(0, 2, root_fds);
        defer root.close();
        var follower = tp.planlink.PlanLink.init(1, 2, follower_fds);
        defer follower.close();
        var result: [2]?anyerror = .{ null, null };
        const thread = try std.Thread.spawn(.{}, run, .{ &follower, imageWire(other[0], other[1], other[2]), &result[1] });
        run(&root, imageWire(true, true, false), &result[0]);
        thread.join();
        const expected: ?anyerror = if (other[0] and other[1] and !other[2]) null else error.SessionProtocolMismatch;
        for (result) |err| try t.expectEqual(expected, err);
    }
}
