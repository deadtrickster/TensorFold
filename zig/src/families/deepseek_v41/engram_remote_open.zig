//! TF_DSV41_ENGRAM_REMOTE at the opening of the Engram tables: this rank's tables by the hashes in their manifest, the
//! service asked for exactly those, and the reader switched over when records read both ways are the same.
const std = @import("std");
const quiet = @import("builtin").is_test;
const link = @import("engram_link.zig");
const remote = @import("engram_remote.zig");
const card = @import("engram_remote_verbs.zig");
const manifest = @import("engram_manifest.zig");
const format = @import("engram_rows.zig");
const Rows = format.Rows;
const log = std.log.scoped(.dsv41);

/// The setting unset: nothing. Else `r`'s rows come from the service from here on, or `r` stays with the drive and says
/// so (`lost`); with TF_DSV41_ENGRAM_REMOTE_REQUIRE=1 that is an error.
pub fn fromSetting(gpa: std.mem.Allocator, io: std.Io, r: *Rows, dir: []const u8, rank: u32, world: u32) !void {
    const s = (try link.settings(rank, world)) orelse return;
    const path = try std.fs.path.join(gpa, &.{ dir, manifest.filename });
    defer gpa.free(path);
    const text: ?[]u8 = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20)) catch null;
    defer if (text) |x| gpa.free(x);
    return connect(gpa, r, s, rank, world, text);
}

pub fn connect(gpa: std.mem.Allocator, r: *Rows, s: link.Settings, rank: u32, world: u32, text: ?[]const u8) !void {
    const why = (try tryOpen(gpa, r, s, rank, world, text)) orelse return;
    r.remote = .{ .lost = null };
    remote.note();
    if (!quiet) log.err("engram: LOST the rows from the other machine at the start ({s}:{d}: {s}): this Spark's drive serves every row until the next start", .{ s.host, s.port, why.text() });
    if (s.require) return error.EngramRemoteRequired;
}

fn tryOpen(gpa: std.mem.Allocator, r: *Rows, s: link.Settings, rank: u32, world: u32, text: ?[]const u8) !?link.Why {
    if (r.tables.len > link.max_tables) return error.BadEngramRemote;
    const m = manifest.Manifest.parse(gpa, text orelse return .no_manifest) catch return .no_manifest;
    defer m.deinit();
    var want: [link.max_tables]link.Table = undefined;
    for (r.tables, want[0..r.tables.len]) |t, *w| w.* = wanted(&m, t.h, rank, world) orelse return .no_manifest;
    return switch (try card.open(gpa, s, rank, world, want[0..r.tables.len])) {
        .no => |why| why,
        .link => |l| try remote.open(r, l, s.limit_ns, m.samples),
    };
}

/// The manifest's entry for the shard with header `h`: the file this rank opened, its rows and its length.
fn wanted(m: *const manifest.Manifest, h: format.Header, rank: u32, world: u32) ?link.Table {
    for (m.tables) |t| {
        const of = manifest.shardOf(t.file) orelse continue;
        if (of.layer != h.layer or of.rank != rank or of.world != world) continue;
        if (t.layer != h.layer or t.lo != h.lo or t.hi != h.hi or t.total != h.total) return null;
        if (t.size != format.header_bytes + (h.hi - h.lo) * format.row_bytes) return null;
        return .{ .layer = t.layer, .lo = t.lo, .hi = t.hi, .total = t.total, .size = t.size, .sha = t.sha };
    }
    return null;
}

test "engram remote: the tables asked for are the manifest's own for this rank, else none" {
    const a = std.testing.allocator;
    // rank 1's manifest, as it stands on the second Spark
    const text =
        \\{"format":"dsv41-engram-manifest","version":1,"row_bytes":264,"values":256,"seed":1,"samples":[0,384006167],"sources":[],"tables":[
        \\{"layer":1,"file":"engram-l1-r1of2.bin","lo":192001740,"hi":384006168,"total":384006168,"size":50689173088,"sha256":"f8442bda379eea209ae1583f6786105f7fb0b1a3f785cbd641a6af92d677a130"},
        \\{"layer":14,"file":"engram-l14-r1of2.bin","lo":192007016,"hi":384016682,"total":384016682,"size":50690555920,"sha256":"a65777b70f0156a4a246b6497a5e11c2c865de0c87f3309571854f6a0b0bde1a"}]}
    ;
    const m = try manifest.Manifest.parse(a, text);
    defer m.deinit();
    const h: format.Header = .{ .layer = 14, .lo = 192007016, .hi = 384016682, .total = 384016682, .row_bytes = 264 };
    const w = wanted(&m, h, 1, 2).?;
    try std.testing.expectEqual(@as(u64, 50690555920), w.size);
    try std.testing.expectEqual(@as(u8, 0xa6), w.sha[0]);
    try std.testing.expectEqual(@as(?link.Table, null), wanted(&m, h, 0, 2)); // the other rank's
    var x = h;
    x.hi -= 1; // another cut of the table
    try std.testing.expectEqual(@as(?link.Table, null), wanted(&m, x, 1, 2));
}
