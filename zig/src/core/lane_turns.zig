//! Writing rounds inside a prompt piece: what the lane host lends a family that can stop a piece between its layers.
const std = @import("std");
const LaneHost = @import("lane_host.zig").LaneHost;

/// What a family gets for a round's pieces (`Rounds.VTable.turns`); each call on the engine's thread, inside a piece.
pub const Turns = struct {
    ctx: *anyopaque,
    /// One round of every writing stream, its tokens sent: its seconds; null: nobody writes, or a round failed.
    round: *const fn (ctx: *anyopaque) ?f64,
    /// A request has come since the piece began and a lane is free for it: it waits for the piece to end.
    arrived: *const fn (ctx: *anyopaque) bool,
    /// No round in flight and the piece's stream current again: the device is the piece's. Ends every turn.
    settle: *const fn (ctx: *anyopaque) anyerror!void,
};

/// The lane host's side for one round.
pub const Writers = struct {
    h: *LaneHost,
    /// requests queued when the round's pieces began, each already told to wait
    queued: usize,
    /// when the piece last went on (ns): what follows is the only time of the piece the planner has not been told
    resumed: ?i96 = null,
    /// a writing round's error: no later one runs, the piece goes on, and the lane host fails the round after it
    failed: ?anyerror = null,

    pub fn turns(w: *Writers) Turns {
        return .{ .ctx = w, .round = round, .arrived = arrived, .settle = settle };
    }

    fn self(ctx: *anyopaque) *Writers {
        return @ptrCast(@alignCast(ctx));
    }

    fn now(w: *const Writers) i96 {
        return std.Io.Clock.awake.now(w.h.io).toNanoseconds();
    }

    fn round(ctx: *anyopaque) ?f64 {
        const w = self(ctx);
        const h = w.h;
        if (w.failed != null) return null;
        const t0 = w.now();
        // a client that left takes its writing stream out here: the piece may run for seconds yet
        @import("lane_host_end.zig").takeWriterCancels(h);
        if (h.core.activeCount() == 0) return null;
        const lt = @import("lane_trace.zig");
        var traced = if (h.trace) |t| lt.Event.round(t, h.core.live.items.len) else undefined;
        h.core.step() catch |e| {
            if (h.trace) |t| t.endFailed(&traced);
            w.failed = e;
            return null;
        };
        if (h.trace) |t| t.end(&traced);
        // the prompts this round's plan carries to their ends stay in the list: the finals after the pieces hold them
        @import("lane_rounds.zig").deliverReady(h, h.finals.items);
        return @as(f64, @floatFromInt(w.now() - t0)) / 1e9;
    }

    fn arrived(ctx: *anyopaque) bool {
        const w = self(ctx);
        w.h.lock();
        defer w.h.unlock();
        return w.h.queued.items.len > w.queued and w.h.admitted.items.len < w.h.info_.lanes;
    }

    fn settle(ctx: *anyopaque) anyerror!void {
        const w = self(ctx);
        w.h.core.settle() catch |e| {
            w.failed = w.failed orelse e;
        };
        const back = w.h.core.backend.vtable.resume_piece orelse return error.NoPieces;
        try back(w.h.core.backend.ptr);
        w.resumed = w.now();
    }
};
