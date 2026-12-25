//! Prompt progress for ``return_progress`` requests: a fill's rows after each call that leaves it open, then its end.
const std = @import("std");
const LaneHost = @import("lane_host.zig").LaneHost;
const Job = LaneHost.Job;

fn send(job: *Job, done: u32, total: u32) void {
    const now = std.Io.Clock.awake.now(job.host.io).toNanoseconds();
    const ms: u64 = if (now > job.began) @intCast(@divTrunc(now - job.began, std.time.ns_per_ms)) else 0;
    LaneHost.emit(job, .{ .progress = .{ .done = done, .total = total, .cached = job.stream.cached, .time_ms = ms } });
}

/// After a prompt call that left the pass open: its rows so far, sent when they pass the last count sent.
pub fn chunk(h: *const LaneHost, job: *Job) void {
    if (!job.request.return_progress or !h.core.backend.vtable.reports_fill) return; // no `fill_at`: no honest count
    const s = &job.stream;
    const total: u32 = @intCast(s.prompt_len);
    const done = @min(@max(s.cached, s.fill_at.load(.monotonic)), total);
    if (done <= job.progress_rows) return; // a call that moved nothing, or a requeued pass: never a count back
    job.progress_rows = done;
    send(job, done, total);
}

/// A round planner's piece that left the prompt open: the rows to its ``end``; the last count waits for ``filled``.
pub fn piece(job: *Job, end: u64) void {
    if (!job.request.return_progress) return;
    const total: u32 = @intCast(job.stream.prompt_len);
    const done: u32 = @intCast(@min(@max(job.stream.cached, end), total));
    if (done <= job.progress_rows or done >= total) return;
    job.progress_rows = done;
    send(job, done, total);
}

/// The pass reported: a fill that sent progress ends at its whole prompt, before the prefilled event and any token.
pub fn filled(job: *Job) void {
    const total: u32 = @intCast(job.stream.prompt_len);
    if (job.progress_rows == 0 or job.progress_rows >= total) return; // filled in one call, or its end already sent
    job.progress_rows = total;
    send(job, total, total);
}
