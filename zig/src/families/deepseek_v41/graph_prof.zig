//! TF_DSV41_GRAPH_PROFILE=<file>: every launch of the served decode graphs timed inside them, one line a kernel.

const std = @import("std");
const cuda = @import("cuda");
const calls = @import("block_calls.zig");
const profile = @import("profile.zig");
const marks = @import("marks.zig");

/// graphs that may hold events (a key past it runs unrecorded and is counted)
pub const max_tapes = 96;

/// What one recorded event ends or begins, in issue order.
pub const Kind = enum {
    /// the main stream reaches this call (its span ends at the next main cut)
    main,
    /// the same, and the call first waits for what the side stream still runs (Call.join)
    join,
    /// ... for what the deferred stream still runs (Call.defer_join)
    join_late,
    /// ... for both
    join_both,
    /// a side-stream call has ended
    side,
    /// a deferred-stream call (mHC coefficients) has ended
    late,
    /// an L2 prefetch launch: issued from main, its own time is not known
    prefetch,
    /// the graph's last recorded point
    end,

    fn joinsSide(k: Kind) bool {
        return k == .join or k == .join_both;
    }

    fn joinsLate(k: Kind) bool {
        return k == .join_late or k == .join_both;
    }
};

pub const Record = struct { kind: Kind, name: []const u8, ev: cuda.Event };

/// One graph's events, recorded at its capture and read after each replay.
pub const Tape = struct {
    tag: u64,
    label: []const u8,
    records: std.ArrayList(Record) = .empty,
    used: usize = 0,
    closing: cuda.Event,
    pending: bool = false,
};

pub const Total = struct { calls: u64 = 0, ms: f64 = 0 };

pub const GraphProf = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    path: []const u8,
    tapes: std.ArrayList(*Tape) = .empty,
    open_tape: ?*Tape = null,
    fresh: bool = false,
    /// label -> graphs read; "label name" -> time
    windows: std.StringArrayHashMapUnmanaged(Total) = .empty,
    totals: std.StringArrayHashMapUnmanaged(Total) = .empty,
    dropped: u64 = 0,

    pub fn fromEnv(gpa: std.mem.Allocator, d: *const cuda.Driver) !?*GraphProf {
        const p = @import("sys").environment.Process.get(.{}, "TF_DSV41_GRAPH_PROFILE") orelse return null;
        const x = try gpa.create(GraphProf);
        x.* = .{ .gpa = gpa, .d = d, .path = p };
        return x;
    }

    /// Before a graph's launch: its tape (made at the first one), its last replay read first.
    pub fn open(p: *GraphProf, tag: u64, comptime f: []const u8, args: anytype) !void {
        p.open_tape = null;
        p.fresh = true;
        for (p.tapes.items) |t| if (t.tag == tag) {
            if (t.pending) try p.read(t);
            p.open_tape = t;
            return;
        };
        if (p.tapes.items.len >= max_tapes) {
            p.dropped += 1;
            return;
        }
        const t = try p.gpa.create(Tape);
        errdefer p.gpa.destroy(t);
        t.* = .{ .tag = tag, .label = try std.fmt.allocPrint(p.gpa, f, args), .closing = try cuda.Event.init(p.d, true) };
        errdefer p.gpa.free(t.label);
        try p.tapes.append(p.gpa, t);
        p.open_tape = t;
    }

    /// After it: the end's event. A replay leaves times to read; a run of the body (a capture, or eager) does not count.
    pub fn close(p: *GraphProf, s: cuda.Stream) !void {
        const t = p.open_tape orelse return;
        p.open_tape = null;
        try t.closing.record(s);
        t.pending = p.fresh and t.used > 0;
    }

    /// The body of an open graph runs (a capture, or eagerly): its records start anew.
    pub fn begin(p: *GraphProf) void {
        const t = p.open_tape orelse return;
        if (p.fresh) t.used = 0;
        p.fresh = false;
    }

    pub fn record(p: *GraphProf, s: cuda.Stream, kind: Kind, c: ?*const calls.Call) !void {
        const t = p.open_tape orelse return;
        var kb: [256]u8 = undefined;
        const name = if (c) |x| try profile.keyOf(&kb, x, null) else "after the calls";
        if (t.used == t.records.items.len) try t.records.append(p.gpa, .{ .kind = kind, .name = "", .ev = try cuda.Event.init(p.d, true) });
        const r = &t.records.items[t.used];
        if (!std.mem.eql(u8, r.name, name)) {
            const own = try p.gpa.dupe(u8, name);
            p.gpa.free(r.name);
            r.name = own;
        }
        r.kind = kind;
        try marks.Marks.record(r.ev, s);
        t.used += 1;
    }

    fn read(p: *GraphProf, t: *Tape) !void {
        t.pending = false;
        try t.closing.synchronize();
        const rs = t.records.items[0..t.used];
        const at = try p.gpa.alloc(f64, rs.len + 1);
        defer p.gpa.free(at);
        for (rs, at[0..rs.len]) |r, *x| x.* = try rs[0].ev.elapsedMs(r.ev);
        at[rs.len] = try rs[0].ev.elapsedMs(t.closing);
        const spans = try p.gpa.alloc(Span, 2 * rs.len);
        defer p.gpa.free(spans);
        const kinds = try p.gpa.alloc(Kind, rs.len);
        defer p.gpa.free(kinds);
        for (rs, kinds) |r, *k| k.* = r.kind;
        for (spansOf(kinds, at, spans)) |x| try p.add(&p.totals, t.label, switch (x.what) {
            .own => rs[x.i].name,
            .waited => "(main waits for the side or deferred stream)",
        }, x.ms);
        try p.add(&p.windows, t.label, "", at[rs.len]);
    }

    fn add(p: *GraphProf, map: *std.StringArrayHashMapUnmanaged(Total), label: []const u8, name: []const u8, ms: f64) !void {
        var kb: [320]u8 = undefined;
        const key = if (name.len == 0) label else try std.fmt.bufPrint(&kb, "{s} {s}", .{ label, name });
        const g = try map.getOrPut(p.gpa, key);
        if (!g.found_existing) {
            errdefer map.swapRemoveAt(g.index); // the key still borrows the stack text until dupe succeeds
            g.key_ptr.* = try p.gpa.dupe(u8, key);
            g.value_ptr.* = .{};
        }
        g.value_ptr.calls += 1;
        g.value_ptr.ms += ms;
    }

    fn write(p: *const GraphProf, w: *std.Io.Writer) !void {
        try w.print("{{\"graphs\": {d}, \"dropped\": {d}, \"windows\": {{", .{ p.tapes.items.len, p.dropped });
        for (p.windows.keys(), p.windows.values(), 0..) |k, v, i| try w.print("{s}\"{s}\": {{\"calls\": {d}, \"ms\": {d:.4}}}", .{ if (i == 0) "" else ", ", k, v.calls, v.ms });
        try w.writeAll("}, \"calls\": {");
        for (p.totals.keys(), p.totals.values(), 0..) |k, v, i| try w.print("{s}\"{s}\": {{\"calls\": {d}, \"ms\": {d:.4}}}", .{ if (i == 0) "" else ", ", k, v.calls, v.ms });
        try w.writeAll("}}\n");
    }

    /// Reads what the last replays left, writes the file and frees everything.
    pub fn finish(p: *GraphProf, io: std.Io) void {
        for (p.tapes.items) |t| if (t.pending) p.read(t) catch |e| std.log.err("graph profile: a last window is not in it ({t})", .{e});
        var w: std.Io.Writer.Allocating = .init(p.gpa);
        defer w.deinit();
        p.write(&w.writer) catch |e| std.log.err("graph profile: {s} is incomplete ({t})", .{ p.path, e });
        if (std.Io.Dir.cwd().writeFile(io, .{ .sub_path = p.path, .data = w.written() })) |_| {
            std.log.info("graph profile: {s} written ({d} graphs, {d} left out)", .{ p.path, p.tapes.items.len, p.dropped });
        } else |e| std.log.err("graph profile: {s} not written ({t})", .{ p.path, e });
        for (p.tapes.items) |t| {
            for (t.records.items) |*r| {
                r.ev.deinit();
                p.gpa.free(r.name);
            }
            t.records.deinit(p.gpa);
            t.closing.deinit();
            p.gpa.free(t.label);
            p.gpa.destroy(t);
        }
        p.tapes.deinit(p.gpa);
        for ([_]*std.StringArrayHashMapUnmanaged(Total){ &p.windows, &p.totals }) |m| {
            for (m.keys()) |k| p.gpa.free(k);
            m.deinit(p.gpa);
        }
        p.gpa.destroy(p);
    }
};

pub const Span = struct { i: usize, what: enum { own, waited }, ms: f64 };

/// The spans of one replay. `at[i]`: when event i was passed; `at[len]`: the graph's end. A main call lasts to the next
/// main cut, less what it waited for the streams it joins; a side call lasts from its stream's last end, or its fork.
pub fn spansOf(kinds: []const Kind, at: []const f64, out: []Span) []Span {
    std.debug.assert(at.len == kinds.len + 1 and out.len >= 2 * kinds.len);
    var n: usize = 0;
    // each stream's last end: a join waits for its own stream only
    var side_end: f64 = 0;
    var late_end: f64 = 0;
    for (kinds, 0..) |k, i| switch (k) {
        .main, .join, .join_late, .join_both, .prefetch, .end => {
            var to = at[kinds.len];
            for (i + 1..kinds.len) |j| if (kinds[j] != .side and kinds[j] != .late) {
                to = at[j];
                break;
            };
            const free = @max(if (k.joinsSide()) side_end else 0, if (k.joinsLate()) late_end else 0);
            const wait = std.math.clamp(free - at[i], 0, @max(0, to - at[i]));
            if (wait > 0) {
                out[n] = .{ .i = i, .what = .waited, .ms = wait };
                n += 1;
            }
            out[n] = .{ .i = i, .what = .own, .ms = @max(0, to - at[i] - wait) };
            n += 1;
        },
        .side, .late => {
            // the fork: main's place when it was issued = the next main cut (nothing of main lies between them)
            var from: f64 = 0;
            for (i + 1..kinds.len) |j| if (kinds[j] != .side and kinds[j] != .late) {
                from = at[j];
                break;
            };
            var j = i;
            while (j > 0) {
                j -= 1;
                if (if (k == .side) kinds[j].joinsSide() else kinds[j].joinsLate()) break;
                if (kinds[j] == k) {
                    from = @max(from, at[j]);
                    break;
                }
            }
            out[n] = .{ .i = i, .what = .own, .ms = @max(0, at[i] - from) };
            n += 1;
            const last = if (k == .side) &side_end else &late_end;
            last.* = @max(last.*, at[i]);
        },
    };
    return out[0..n];
}

test "graph profile: main spans add up to the graph, a join's wait and the side calls stand apart" {
    // main a at 0, side s1 ends 5, main b at 2, side s2 ends 9, join c at 6 waits to 9 and ends at 12, tail to 13
    const k = [_]Kind{ .main, .side, .main, .side, .join, .end };
    const at = [_]f64{ 0, 5, 2, 9, 6, 12, 13 };
    var buf: [12]Span = undefined;
    const s = spansOf(&k, &at, &buf);
    try std.testing.expectEqual(@as(usize, 7), s.len);
    const want = [_]f64{ 2, 3, 4, 3, 3, 3, 1 }; // a; s1 from its fork at 2; b; s2 from 6 (its fork); wait 6-9; c 9-12; tail
    for (want, s) |x, y| try std.testing.expectApproxEqAbs(x, y.ms, 1e-9);
    try std.testing.expectEqual(.waited, s[4].what);
    var main: f64 = 0;
    for (s) |x| if (k[x.i] != .side) {
        main += x.ms;
    };
    try std.testing.expectApproxEqAbs(@as(f64, 13), main, 1e-9);
}

/// What the joining call of `[main, side ends 5, late ends 9, k at 6, end at 12]` waited.
fn waitOf(k: Kind) f64 {
    var buf: [10]Span = undefined;
    for (spansOf(&.{ .main, .side, .late, k, .end }, &.{ 0, 5, 9, 6, 12, 13 }, &buf)) |s| if (s.what == .waited) return s.ms;
    return 0;
}

test "graph profile: a join waits for its own stream, not for the other one" {
    try std.testing.expectEqual(@as(f64, 0), waitOf(.join)); // the side stream was done at 5
    try std.testing.expectEqual(@as(f64, 3), waitOf(.join_late)); // 6 to 9
    try std.testing.expectEqual(@as(f64, 3), waitOf(.join_both));
    try std.testing.expectEqual(@as(f64, 0), waitOf(.main));
}

test "graph profile: a branch's join does not end the deferred stream's queue" {
    // late a ends 9; main joins the branch at 6; late b, issued behind it (next main cut 7), starts when a ends and ends 11
    var buf: [10]Span = undefined;
    const s = spansOf(&.{ .main, .late, .join, .late, .end }, &.{ 0, 9, 6, 11, 7, 12 }, &buf);
    try std.testing.expectEqual(@as(usize, 3), s[3].i);
    try std.testing.expectEqual(@as(f64, 2), s[3].ms); // 9 to 11, not 7 to 11
}

test "graph profile: the file is one JSON object, labels before names" {
    const gpa = std.testing.allocator;
    var p: GraphProf = .{ .gpa = gpa, .d = undefined, .path = "" };
    defer for ([_]*std.StringArrayHashMapUnmanaged(Total){ &p.windows, &p.totals }) |m| {
        for (m.keys()) |x| gpa.free(x);
        m.deinit(gpa);
    };
    try p.add(&p.windows, "05r", "", 35);
    for (0..3) |_| try p.add(&p.totals, "05r", "tf_dsv41_dense3_v1.linear attn.wq_b.lanes", 0.0625);
    var w: std.Io.Writer.Allocating = .init(gpa);
    defer w.deinit();
    try p.write(&w.writer);
    const j = try std.json.parseFromSlice(std.json.Value, gpa, w.written(), .{});
    defer j.deinit();
    const c = j.value.object.get("calls").?.object.get("05r tf_dsv41_dense3_v1.linear attn.wq_b.lanes").?.object;
    try std.testing.expectEqual(@as(i64, 3), c.get("calls").?.integer);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1875), c.get("ms").?.float, 1e-9);
}
