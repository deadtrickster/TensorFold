//! TF_DSV41_PROFILE's prefill segments apart by size and position: one bucket a (rows, 32K of context, pass), as JSON; the first
//! 32K by 8K, a group of four pieces each, because a cold prompt starts slower than it goes on.

const std = @import("std");

/// `most`: the longest single call, which tells one stall from calls that are all slower.
pub const Total = struct { calls: u64 = 0, ns: u64 = 0, most: u64 = 0 };
pub const Calls = std.StringArrayHashMapUnmanaged(Total);

/// One segment's calls summed by name (`names`: borrowed, they outlive the splits), its wall and GPU time.
pub const Segment = struct {
    calls: Calls = .empty,
    wall_ns: u64 = 0,
    gpu_ns: u64 = 0,

    pub fn reset(s: *Segment) void {
        s.calls.clearRetainingCapacity();
        s.wall_ns = 0;
        s.gpu_ns = 0;
    }

    pub fn add(s: *Segment, gpa: std.mem.Allocator, name: []const u8, ns: u64) !void {
        const g = try s.calls.getOrPut(gpa, name);
        if (!g.found_existing) g.value_ptr.* = .{};
        g.value_ptr.calls += 1;
        g.value_ptr.ns += ns;
        g.value_ptr.most = @max(g.value_ptr.most, ns);
        s.gpu_ns += ns;
    }
};

/// The sizes a planned piece has; another count is filed under the next one up, marked as partial.
pub const sizes = [_]u64{ 128, 256, 512, 1024, 2048, 4096 };
pub const span: u64 = 32768;
pub const first_span: u64 = 8192;

pub const Key = struct {
    /// index into `sizes`; sizes.len: more rows than the largest
    size: u8,
    /// the count is the size itself, not a shorter piece
    full: bool,
    /// where the stretch of context begins that the segment starts in (`stretch`)
    at: u64,
    /// CED's decoder replay, not the encoder's pass
    tail: bool,

    fn stretch(start: u64) u64 {
        const by = if (start < span) first_span else span;
        return start / by * by;
    }

    pub fn of(rows: u64, start: u64, tail: bool) Key {
        for (sizes, 0..) |s, i| if (rows <= s) return .{ .size = @intCast(i), .full = rows == s, .at = stretch(start), .tail = tail };
        return .{ .size = sizes.len, .full = false, .at = stretch(start), .tail = tail };
    }
};

pub const Bucket = struct { segments: u64 = 0, rows: u64 = 0, wall_ns: u64 = 0, gpu_ns: u64 = 0, calls: Calls = .empty };

pub const Splits = struct {
    by: std.AutoArrayHashMapUnmanaged(Key, Bucket) = .empty,

    pub fn deinit(s: *Splits, gpa: std.mem.Allocator) void {
        for (s.by.values()) |*b| b.calls.deinit(gpa);
        s.by.deinit(gpa);
    }

    pub fn add(s: *Splits, gpa: std.mem.Allocator, rows: u64, start: u64, tail: bool, seg: *const Segment) !void {
        const g = try s.by.getOrPut(gpa, .of(rows, start, tail));
        if (!g.found_existing) g.value_ptr.* = .{};
        const b = g.value_ptr;
        for (seg.calls.keys(), seg.calls.values()) |k, v| {
            const c = try b.calls.getOrPut(gpa, k);
            if (!c.found_existing) c.value_ptr.* = .{};
            c.value_ptr.calls += v.calls;
            c.value_ptr.ns += v.ns;
            c.value_ptr.most = @max(c.value_ptr.most, v.most);
        }
        b.segments += 1;
        b.rows += rows;
        b.wall_ns += seg.wall_ns;
        b.gpu_ns += seg.gpu_ns;
    }

    /// `[{"size": 512, "full": true, "at": 0, "pass": "encoder", "segments": ..}, ..]`, in order of first use.
    pub fn write(s: *const Splits, w: *std.Io.Writer) !void {
        try w.writeAll("[");
        for (s.by.keys(), s.by.values(), 0..) |k, *b, i| {
            try w.print("{s}{{\"size\": {d}, \"full\": {}, \"at\": {d}, \"pass\": \"{s}\", \"segments\": {d}, \"rows\": {d}, \"wall_ms\": {d:.3}, \"gpu_ms\": {d:.3}, \"calls\": {{", .{
                if (i == 0) "" else ", ",             if (k.size < sizes.len) sizes[k.size] else 0, k.full,
                k.at,                if (k.tail) "replay" else "encoder",          b.segments,
                b.rows,                               ms(b.wall_ns),                                ms(b.gpu_ns),
            });
            for (b.calls.keys(), b.calls.values(), 0..) |n, v, j| try w.print("{s}\"{s}\": {{\"calls\": {d}, \"ms\": {d:.4}, \"most_ms\": {d:.4}}}", .{ if (j == 0) "" else ", ", n, v.calls, ms(v.ns), ms(v.most) });
            try w.writeAll("}}");
        }
        try w.writeAll("]");
    }
};

fn ms(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1e6;
}

const t = std.testing;

test "segments of two sizes, two positions and the replay are kept apart, and their sums are the whole" {
    const gpa = t.allocator;
    var s: Splits = .{};
    defer s.deinit(gpa);
    var seg: Segment = .{};
    defer seg.calls.deinit(gpa);
    // (rows, start, replay, gateup ns, down ns): 2,048 twice in the first 8K, once at its end, once past 32K, 512 beside a writer, a last piece
    const xs = [_][5]u64{ .{ 2048, 0, 0, 500, 300 }, .{ 2048, 6144, 0, 700, 100 }, .{ 2048, 8192, 0, 650, 90 }, .{ 2048, 32768, 0, 900, 50 }, .{ 512, 0, 0, 200, 150 }, .{ 1337, 34816, 0, 400, 80 }, .{ 127, 36000, 1, 30, 20 } };
    var rows: u64 = 0;
    var ns: u64 = 0;
    for (xs) |x| {
        seg.reset();
        try seg.add(gpa, "gateup2", x[3]);
        try seg.add(gpa, "down2", x[4]);
        try seg.add(gpa, "down2", x[4]);
        seg.wall_ns = x[3] + 2 * x[4] + 10;
        try s.add(gpa, x[0], x[1], x[2] == 1, &seg);
        rows += x[0];
        ns += x[3] + 2 * x[4];
    }
    try t.expectEqual(@as(usize, 6), s.by.count());
    const first = s.by.get(.of(2048, 0, false)).?;
    try t.expectEqual(@as(u64, 2), first.segments);
    try t.expectEqual(@as(u64, 4096), first.rows);
    try t.expectEqual(@as(u64, 1200), first.calls.get("gateup2").?.ns);
    try t.expectEqual(Total{ .calls = 4, .ns = 800, .most = 300 }, first.calls.get("down2").?);
    try t.expectEqual(@as(u64, 2020), first.wall_ns);
    // a 1,337-row last piece is not counted with the full 2,048-row ones of the same stretch
    const part = s.by.get(.{ .size = 4, .full = false, .at = 32768, .tail = false }).?;
    try t.expectEqual(@as(u64, 1337), part.rows);
    try t.expectEqual(@as(u64, 127), s.by.get(.of(100, 40000, true)).?.rows);
    var r2: u64 = 0;
    var n2: u64 = 0;
    for (s.by.values()) |b| {
        r2 += b.rows;
        n2 += b.gpu_ns;
    }
    try t.expectEqual(rows, r2);
    try t.expectEqual(ns, n2);
    var w: std.Io.Writer.Allocating = .init(gpa);
    defer w.deinit();
    try s.write(&w.writer);
    const j = try std.json.parseFromSlice(std.json.Value, gpa, w.written(), .{});
    defer j.deinit();
    try t.expectEqual(@as(usize, 6), j.value.array.items.len);
    for ([_]i64{ 0, 8192, 32768, 0, 32768, 32768 }, j.value.array.items) |at, x| try t.expectEqual(at, x.object.get("at").?.integer);
    try t.expectEqual(@as(f64, 0.0003), j.value.array.items[0].object.get("calls").?.object.get("down2").?.object.get("most_ms").?.float);
    try t.expectEqualStrings("replay", j.value.array.items[5].object.get("pass").?.string);
}

test "no segment: an empty list" {
    var s: Splits = .{};
    defer s.deinit(t.allocator);
    var w: std.Io.Writer.Allocating = .init(t.allocator);
    defer w.deinit();
    try s.write(&w.writer);
    try t.expectEqualStrings("[]", w.written());
}
