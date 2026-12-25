//! Where DeepSeek's Engram rows come from in this process, for /metrics: written by the row reader, read by the server.
const std = @import("std");

/// 0: the drive, as without TF_DSV41_ENGRAM_REMOTE. 1: another machine's memory. 2: that machine was lost, the drive.
pub var state: std.atomic.Value(u32) = .init(0);
pub var lost: std.atomic.Value(u64) = .init(0);
/// Rows asked from each side while the setting is on.
pub var remote_rows: std.atomic.Value(u64) = .init(0);
pub var drive_rows: std.atomic.Value(u64) = .init(0);

/// The families, only while the setting is on.
pub fn render(w: *std.Io.Writer) !void {
    const s = state.load(.monotonic);
    if (s == 0) return;
    try w.print(
        \\# HELP tensorfold:engram_remote_state Engram rows of this rank: 1 from the other machine's memory, 2 that machine was lost and the drive serves them.
        \\# TYPE tensorfold:engram_remote_state gauge
        \\tensorfold:engram_remote_state {d}
        \\# HELP tensorfold:engram_remote_lost_total Times the other machine was lost, a start without it included.
        \\# TYPE tensorfold:engram_remote_lost_total counter
        \\tensorfold:engram_remote_lost_total {d}
        \\# HELP tensorfold:engram_rows_read_total Engram rows of this rank read, by source, while TF_DSV41_ENGRAM_REMOTE is set.
        \\# TYPE tensorfold:engram_rows_read_total counter
        \\tensorfold:engram_rows_read_total{{source="remote"}} {d}
        \\tensorfold:engram_rows_read_total{{source="drive"}} {d}
        \\
    , .{ s, lost.load(.monotonic), remote_rows.load(.monotonic), drive_rows.load(.monotonic) });
}
