//! TF_DSV41_PROFILE=<file>: eager windows' calls timed on the GPU plus host wall, summed by name, written as JSON.

const std = @import("std");
const cuda = @import("cuda");
const calls = @import("block_calls.zig");
const run = @import("run.zig");
const split = @import("profile_rows.zig");

pub const Profile = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    path: []const u8,
    events: std.ArrayList(cuda.Event) = .empty,
    /// this window's calls (they outlive it: `end` reads their names and sites) and the index of each one's start event
    open: std.ArrayList(struct { call: *const calls.Call, at: usize }) = .empty,
    used: usize = 0,
    totals: std.StringArrayHashMapUnmanaged(Total) = .empty,
    windows: u64 = 0,
    wall_ns: u64 = 0,
    gpu_ns: u64 = 0,
    t0: u64 = 0,
    /// the open window is a prefill segment (beginPrefill): its times go to `pf`
    prefill: bool = false,
    pf: Totals = .{},
    /// the last prefill window's calls (`prefillRows` files them) and every segment's by its size and position
    seg: split.Segment = .{},
    splits: split.Splits = .{},

    pub const Totals = struct {
        calls: std.StringArrayHashMapUnmanaged(Total) = .empty,
        windows: u64 = 0,
        wall_ns: u64 = 0,
        gpu_ns: u64 = 0,
        /// prompt rows the encoder / full segments covered, and the decoder replays'
        rows: u64 = 0,
        tail_rows: u64 = 0,
    };

    pub const Total = struct { calls: u64 = 0, ns: u64 = 0 };

    /// The runner's view of `p` (Runner.prof).
    pub fn timer(p: *Profile) run.Timer {
        return .{ .ptr = p, .vtable = &timer_vtable };
    }

    const timer_vtable: run.Timer.VTable = .{
        .begin = struct {
            fn f(ptr: *anyopaque) void {
                self(ptr).begin();
            }
        }.f,
        .beginPrefill = struct {
            fn f(ptr: *anyopaque) void {
                self(ptr).beginPrefill();
            }
        }.f,
        .prefillRows = struct {
            fn f(ptr: *anyopaque, rows: u64, start: u64, tail: bool) anyerror!void {
                return self(ptr).prefillRows(rows, start, tail);
            }
        }.f,
        .before = struct {
            fn f(ptr: *anyopaque, s: cuda.Stream, c: *const calls.Call) anyerror!void {
                return self(ptr).before(s, c);
            }
        }.f,
        .after = struct {
            fn f(ptr: *anyopaque, s: cuda.Stream) anyerror!void {
                return self(ptr).after(s);
            }
        }.f,
        .end = struct {
            fn f(ptr: *anyopaque, s: cuda.Stream) anyerror!void {
                return self(ptr).end(s);
            }
        }.f,
        .close = struct {
            fn f(ptr: *anyopaque, io: std.Io) void {
                self(ptr).close(io);
            }
        }.f,
    };

    fn self(ptr: *anyopaque) *Profile {
        return @ptrCast(@alignCast(ptr));
    }

    pub fn fromEnv(gpa: std.mem.Allocator, d: *const cuda.Driver) !?*Profile {
        const p = @import("sys").environment.Process.get(.{}, "TF_DSV41_PROFILE") orelse return null;
        const x = try gpa.create(Profile);
        x.* = .{ .gpa = gpa, .d = d, .path = p };
        return x;
    }

    fn event(p: *Profile) !*cuda.Event {
        if (p.used == p.events.items.len) try p.events.append(p.gpa, try cuda.Event.init(p.d, true));
        p.used += 1;
        return &p.events.items[p.used - 1];
    }

    pub fn begin(p: *Profile) void {
        p.prefill = false;
        p.used = 0;
        p.open.clearRetainingCapacity();
        p.t0 = nowNs();
    }

    /// A prefill segment's window (its end adds to the prefill totals).
    pub fn beginPrefill(p: *Profile) void {
        p.begin();
        p.prefill = true;
    }

    /// The rows the last prefill window covered, from prompt row `start` (`tail`: a CED decoder replay's).
    pub fn prefillRows(p: *Profile, rows: u64, start: u64, tail: bool) !void {
        if (tail) p.pf.tail_rows += rows else p.pf.rows += rows;
        try p.splits.add(p.gpa, rows, start, tail, &p.seg);
    }

    /// Before a call: its start event on the stream.
    pub fn before(p: *Profile, s: cuda.Stream, c: *const calls.Call) !void {
        const at = p.used;
        try (try p.event()).record(s);
        try p.open.append(p.gpa, .{ .call = c, .at = at });
    }

    /// After a call: its end event.
    pub fn after(p: *Profile, s: cuda.Stream) !void {
        try (try p.event()).record(s);
    }

    /// The window's end: wait for the stream, add every call's time and the window's wall time.
    pub fn end(p: *Profile, s: cuda.Stream) !void {
        defer p.open.clearRetainingCapacity();
        try s.synchronize();
        const wall = nowNs() -| p.t0;
        const map = if (p.prefill) &p.pf.calls else &p.totals;
        if (p.prefill) {
            p.pf.wall_ns += wall;
            p.pf.windows += 1;
            p.seg.reset();
            p.seg.wall_ns = wall;
        } else {
            p.wall_ns += wall;
            p.windows += 1;
        }
        const rows = rowsOf(p.open.items);
        var kb: [256]u8 = undefined;
        for (p.open.items) |o| {
            const key = try keyOf(&kb, o.call, if (p.prefill) null else rows);
            const ms = try p.events.items[o.at].elapsedMs(p.events.items[o.at + 1]);
            const ns: u64 = @intFromFloat(@max(0.0, ms) * 1e6);
            const g = try map.getOrPut(p.gpa, key);
            if (!g.found_existing) {
                errdefer map.swapRemoveAt(g.index); // the key still borrows the stack text until dupe succeeds
                g.key_ptr.* = try p.gpa.dupe(u8, key);
                g.value_ptr.* = .{};
            }
            g.value_ptr.calls += 1;
            g.value_ptr.ns += ns;
            if (p.prefill) p.pf.gpu_ns += ns else p.gpu_ns += ns;
            if (p.prefill) try p.seg.add(p.gpa, g.key_ptr.*, ns);
        }
        p.prefill = false;
    }

    /// The totals as one JSON object.
    fn write(p: *const Profile, w: *std.Io.Writer) !void {
        try w.print("{{\"windows\": {d}, \"wall_ms\": {d:.3}, \"gpu_ms\": {d:.3}, \"calls\": {{", .{ p.windows, @as(f64, @floatFromInt(p.wall_ns)) / 1e6, @as(f64, @floatFromInt(p.gpu_ns)) / 1e6 });
        for (p.totals.keys(), p.totals.values(), 0..) |k, v, i| try w.print("{s}\"{s}\": {{\"calls\": {d}, \"ms\": {d:.4}}}", .{ if (i == 0) "" else ", ", k, v.calls, @as(f64, @floatFromInt(v.ns)) / 1e6 });
        try w.print("}}, \"prefill\": {{\"segments\": {d}, \"rows\": {d}, \"tail_rows\": {d}, \"wall_ms\": {d:.3}, \"gpu_ms\": {d:.3}, \"calls\": {{", .{ p.pf.windows, p.pf.rows, p.pf.tail_rows, @as(f64, @floatFromInt(p.pf.wall_ns)) / 1e6, @as(f64, @floatFromInt(p.pf.gpu_ns)) / 1e6 });
        for (p.pf.calls.keys(), p.pf.calls.values(), 0..) |k, v, i| try w.print("{s}\"{s}\": {{\"calls\": {d}, \"ms\": {d:.4}}}", .{ if (i == 0) "" else ", ", k, v.calls, @as(f64, @floatFromInt(v.ns)) / 1e6 });
        try w.print("}}}}, \"prefill_by_rows\": ", .{});
        try p.splits.write(w);
        try w.print("}}\n", .{});
    }

    /// Writes the totals (JSON) and frees everything.
    pub fn close(p: *Profile, io: std.Io) void {
        var w: std.Io.Writer.Allocating = .init(p.gpa);
        defer w.deinit();
        p.write(&w.writer) catch |e| std.log.err("profile: {s} is incomplete ({t})", .{ p.path, e });
        if (std.Io.Dir.cwd().writeFile(io, .{ .sub_path = p.path, .data = w.written() })) |_| {
            std.log.info("profile: {s} written ({d} windows, {d} prefill segments)", .{ p.path, p.windows, p.pf.windows });
        } else |e| std.log.err("profile: {s} not written ({t})", .{ p.path, e });
        for (p.events.items) |*e| e.deinit();
        p.events.deinit(p.gpa);
        p.open.deinit(p.gpa);
        p.splits.deinit(p.gpa);
        p.seg.calls.deinit(p.gpa);
        for (p.totals.keys()) |k| p.gpa.free(k);
        p.totals.deinit(p.gpa);
        for (p.pf.calls.keys()) |k| p.gpa.free(k);
        p.pf.calls.deinit(p.gpa);
        p.gpa.destroy(p);
    }
};

/// The window's rows: the first dimension of the residual streams ("w.x0" / "w.x1"); null when no call names them.
fn rowsOf(open: anytype) ?i64 {
    for (open) |o| for (o.call.args) |n| switch (n.arg) {
        .t => |t| switch (t.role) {
            .buf => |b| if (b.len == 4 and std.mem.startsWith(u8, b, "w.x") and t.shape.len == 2) return t.shape[0],
            else => {},
        },
        else => {},
    };
    return null;
}

/// The first weight an argument names, without its layer: "s.L12.attn.wq_b.lanes" -> "attn.wq_b.lanes".
fn siteOf(args: []const calls.Arg) ?[]const u8 {
    for (args) |a| switch (a) {
        .t => |t| {
            const role = switch (t.role) {
                .weight => |w| w,
                .buf => |b| if (std.mem.startsWith(u8, b, "s.")) b[2..] else continue,
                else => continue,
            };
            if (role.len < 2 or role[0] != 'L' or !std.ascii.isDigit(role[1])) return role;
            const dot = std.mem.indexOfScalar(u8, role, '.') orelse return role;
            return role[dot + 1 ..];
        },
        .list => |l| if (siteOf(l)) |s| return s,
        else => {},
    };
    return null;
}

/// A call's line in the report: "<rows>r <kernel> <weight site>", so one kernel's sites and row counts stay apart.
pub fn keyOf(buf: []u8, c: *const calls.Call, rows: ?i64) ![]const u8 {
    var w: std.Io.Writer = .fixed(buf);
    if (rows) |r| try w.print("{d:0>2}r ", .{@as(u64, @intCast(r))});
    try w.writeAll(c.name);
    if (c.side) try w.writeAll(" (side)");
    for (c.args) |n| if (siteOf(&.{n.arg})) |s| {
        try w.print(" {s}", .{s});
        break;
    };
    return w.buffered();
}

test "profile: a call's line names its rows, kernel and weight site, the layer left out" {
    const t = std.testing;
    const x: calls.Arg = .{ .t = .{ .role = .{ .buf = "w.x0" }, .dt = .bf16, .shape = &.{ 6, 20480 }, .stride = &.{ 20480, 1 } } };
    const w: calls.Arg = .{ .t = .{ .role = .{ .buf = "s.L12.attn.wq_b.lanes" }, .dt = .i32, .shape = &.{4}, .stride = &.{1} } };
    const g: calls.Arg = .{ .t = .{ .role = .{ .weight = "L3.moe.gate" }, .dt = .bf16, .shape = &.{4}, .stride = &.{1} } };
    const a: calls.Call = .{ .triton = false, .name = "tf_dsv41_dense3_v1.linear", .args = &.{ .{ .arg = .{ .i = 2 } }, .{ .arg = .{ .list = &.{ x, w } } } } };
    const b: calls.Call = .{ .triton = false, .name = "tf_dsv41_router_gemv_v2.route", .args = &.{ .{ .arg = x }, .{ .arg = g } } };
    const open = [_]struct { call: *const calls.Call, at: usize }{ .{ .call = &a, .at = 0 }, .{ .call = &b, .at = 2 } };
    var buf: [256]u8 = undefined;
    try t.expectEqual(@as(?i64, 6), rowsOf(&open));
    try t.expectEqualStrings("06r tf_dsv41_router_gemv_v2.route moe.gate", try keyOf(&buf, &b, 6));
    try t.expectEqualStrings("tf_dsv41_dense3_v1.linear attn.wq_b.lanes", try keyOf(&buf, &a, null));
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

test "the profile's file is one JSON object: the decode calls, the prefill's sums, and the prefill by piece size" {
    const gpa = std.testing.allocator;
    var p: Profile = .{ .gpa = gpa, .d = undefined, .path = "" };
    defer {
        p.totals.deinit(gpa);
        p.pf.calls.deinit(gpa);
        p.seg.calls.deinit(gpa);
        p.splits.deinit(gpa);
    }
    try p.totals.put(gpa, "fused", .{ .calls = 40, .ns = 2_000_000 });
    for ([_][2]u64{ .{ 2048, 0 }, .{ 512, 40960 } }) |x| {
        p.seg.reset();
        try p.seg.add(gpa, "rot", x[0] * 1000);
        p.seg.wall_ns = x[0] * 1100;
        const g = try p.pf.calls.getOrPutValue(gpa, "rot", .{});
        g.value_ptr.calls += 1;
        g.value_ptr.ns += x[0] * 1000;
        p.pf.windows += 1;
        try p.prefillRows(x[0], x[1], false);
    }
    var w: std.Io.Writer.Allocating = .init(gpa);
    defer w.deinit();
    try p.write(&w.writer);
    const j = try std.json.parseFromSlice(std.json.Value, gpa, w.written(), .{});
    defer j.deinit();
    const o = j.value.object;
    try std.testing.expectEqual(@as(i64, 40), o.get("calls").?.object.get("fused").?.object.get("calls").?.integer);
    try std.testing.expectEqual(@as(i64, 2560), o.get("prefill").?.object.get("rows").?.integer);
    const by = o.get("prefill_by_rows").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), by.len);
    try std.testing.expectEqual(@as(i64, 512), by[1].object.get("size").?.integer);
    try std.testing.expectEqual(@as(i64, 32768), by[1].object.get("at").?.integer);
}
