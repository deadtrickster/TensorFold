//! Whole-prompt replay: keep the existing snapshot boundaries, but give the leader a chance to
//! stop dispatching work between them. The pieces planner owns its own cancellation points.
const std = @import("std");
const CancelCheck = @import("lanes").stream.CancelCheck;

pub const Pass = struct {
    rest: []const u32,
    rows: usize,
    group: usize,
    cancel: CancelCheck,

    /// `segments`: what the forward runs at once (TF_DSV41_PF_TBO: 2, TF_DSV41_PF_GROUP: its count).
    pub fn init(ids: []const u32, rows: usize, segments: usize, cancel: CancelCheck) Pass {
        return .{ .rest = ids, .rows = rows, .group = segments * rows, .cancel = cancel };
    }

    const Part = struct { ids: []const u32, ahead: []const u32 };

    pub fn next(p: *Pass) error{Cancelled}!?Part {
        // Check even after the last dispatch: a cancelled cut must not start a snapshot or replay.
        if (p.cancel.check(p.cancel.ptr)) return error.Cancelled;
        if (p.rest.len == 0) return null;
        const ids = p.rest[0..@min(p.group, p.rest.len)];
        p.rest = p.rest[ids.len..];
        return .{ .ids = ids, .ahead = p.rest[0..@min(p.rows, p.rest.len)] };
    }
};

const Stop = struct {
    requested: bool = false,

    fn check(ptr: *anyopaque) bool {
        const stop: *Stop = @ptrCast(@alignCast(ptr));
        return stop.requested;
    }

    fn hook(s: *Stop) CancelCheck {
        return .{ .ptr = s, .check = check };
    }
};

test "whole prefill: cancel before dispatch, between groups and before a snapshot" {
    const t = std.testing;
    const ids: [9000]u32 = @splat(7);
    for ([_]bool{ false, true }) |tbo| {
        const width: usize = if (tbo) 8192 else 4096;
        for ([_]usize{ 0, width, ids.len }) |stop_at| {
            var stop: Stop = .{};
            var pass = Pass.init(&ids, 4096, if (tbo) 2 else 1, stop.hook());
            var done: usize = 0;
            while (done < stop_at) done += (try pass.next()).?.ids.len;
            try t.expectEqual(stop_at, done);
            stop.requested = true;
            try t.expectError(error.Cancelled, pass.next());
        }
    }
}

test "whole prefill: a resumed range across image rows retains absolute vision indices and stops at the cache cut" {
    const t = std.testing;
    const vp = @import("kv").vision_pieces;
    const text: [10001]u32 = @splat(42);
    const images = [_]struct { at: u32, tokens: u32 }{.{ .at = 5000, .tokens = 1500 }};
    const ids = try vp.modelIds(t.allocator, &text, &images);
    defer t.allocator.free(ids);
    const cut = 9984;
    for ([_]bool{ false, true }) |tbo| {
        var stop: Stop = .{};
        var at: usize = 1024;
        var pass = Pass.init(ids[at..cut], 2048, if (tbo) 2 else 1, stop.hook());
        while (try pass.next()) |part| {
            try t.expectEqualSlices(u32, ids[at..][0..part.ids.len], part.ids);
            at += part.ids.len;
            try t.expectEqualSlices(u32, ids[at..@min(at + 2048, cut)], part.ahead);
        }
        try t.expectEqual(@as(usize, cut), at);
    }
}
