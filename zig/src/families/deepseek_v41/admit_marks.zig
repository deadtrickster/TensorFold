//! TF_DSV41_ADMIT_READERS: the threads of a start's check of every quantized group's codebook mark.
//!
//! Each mark is four bytes at its own place in the checkpoint, 47,887 of them in the 2.9 bit one. One read after another
//! they take a start 8 to 10 s before the first weight is read; the drives answer dozens of such reads at once.

const std = @import("std");

const readers_max = 16;

/// The quantized group at `prefix`, planned at `k2` halves of a bit.
pub const Mark = struct { prefix: []const u8, k2: u32, expert: bool };

/// Hands every quantized group of `plan` to `sink.mark`, in the plan's order; the release's own forms carry no mark.
pub fn each(plan: anytype, sink: anytype) !void {
    for (plan.layers) |layer| {
        for (layer.groups) |g| try group(g, sink);
        for (layer.experts) |projection| switch (projection.form) {
            .exl3 => |x| for (x.prefixes, x.parts) |prefix, part| {
                try sink.mark(.{ .prefix = prefix, .k2 = part.group.k2(), .expert = true });
            },
            .mxfp4 => {},
        };
    }
    if (plan.head) |g| try group(g, sink);
    if (plan.dspark) |draft| try group(draft.main_proj, sink);
}

fn group(g: anytype, sink: anytype) !void {
    if (g.form != .exl3) return; // release forms: dtypes, shapes and 32-blocks checked when planned (plan_release.zig)
    try sink.mark(.{ .prefix = g.prefix, .k2 = g.form.exl3.part.group.k2(), .expert = false });
}

/// A sink that keeps the marks for `checkAll`; the prefixes stay the plan's.
pub const List = struct {
    gpa: std.mem.Allocator,
    items: std.ArrayList(Mark) = .empty,

    pub fn mark(l: *List, m: Mark) !void {
        try l.items.append(l.gpa, m);
    }
    pub fn deinit(l: *List) void {
        l.items.deinit(l.gpa);
    }
};

/// `sink.mark` on every mark, from `readers` threads. Refused with the error one thread would have met first.
pub fn checkAll(marks: []const Mark, readers: u32, sink: anytype) !void {
    const Work = struct {
        const Self = @This();
        const Fault = struct { at: usize, err: anyerror };
        marks: []const Mark,
        sink: @TypeOf(sink),
        next: std.atomic.Value(usize) = .init(0),
        /// no mark from here on is needed: an earlier one has failed
        end: std.atomic.Value(usize),
        faults: [readers_max]?Fault = @splat(null),

        fn run(w: *Self, me: usize) void {
            while (true) {
                const i = w.next.fetchAdd(1, .monotonic);
                if (i >= w.end.load(.monotonic)) return;
                w.sink.mark(w.marks[i]) catch |err| {
                    w.faults[me] = .{ .at = i, .err = err };
                    _ = w.end.fetchMin(i, .monotonic);
                    return;
                };
            }
        }
    };
    var w: Work = .{ .marks = marks, .sink = sink, .end = .init(marks.len) };
    var threads: [readers_max]?std.Thread = @splat(null);
    const n = @max(1, @min(readers, readers_max));
    for (threads[1..n], 1..) |*th, me| th.* = std.Thread.spawn(.{}, Work.run, .{ &w, me }) catch null; // the others check its share
    w.run(0);
    for (threads) |started| if (started) |th| th.join();
    // marks are handed out in order, so every one before a failed one was checked too: the lowest is the first
    var first: ?Work.Fault = null;
    for (w.faults) |f| if (f) |x| {
        if (first == null or x.at < first.?.at) first = x;
    };
    if (first) |f| return f.err;
}

const t = std.testing;

test "every mark is checked once from any count of readers, and the first bad one in the plan's order decides" {
    const Sink = struct {
        seen: []std.atomic.Value(u32),
        bad: [2]usize,
        fn mark(s: @This(), m: Mark) !void {
            _ = s.seen[m.k2].fetchAdd(1, .monotonic);
            if (m.k2 == s.bad[0]) {
                for (0..2000) |_| std.atomic.spinLoopHint(); // the later fault is found first
                return error.First;
            }
            if (m.k2 == s.bad[1]) return error.Later;
        }
    };
    const n = 3000;
    const marks = try t.allocator.alloc(Mark, n);
    defer t.allocator.free(marks);
    for (marks, 0..) |*m, i| m.* = .{ .prefix = "", .k2 = @intCast(i), .expert = false };
    const seen = try t.allocator.alloc(std.atomic.Value(u32), n);
    defer t.allocator.free(seen);
    for ([_]u32{ 1, 2, 8, 16 }) |readers| {
        @memset(seen, .init(0));
        try checkAll(marks, readers, Sink{ .seen = seen, .bad = .{ n, n } });
        for (seen) |s| try t.expectEqual(@as(u32, 1), s.raw);
        for (0..20) |_| try t.expectError(error.First, checkAll(marks, readers, Sink{ .seen = seen, .bad = .{ 1500, 1503 } }));
        try t.expectError(error.Later, checkAll(marks, readers, Sink{ .seen = seen, .bad = .{ n, n - 1 } }));
        try checkAll(marks[0..0], readers, Sink{ .seen = seen, .bad = .{ n, n } });
    }
}

test "marks read from a checkpoint folder by many threads are the ones in the files, and one wrong mark is found" {
    const pack_mod = @import("pack.zig");
    const exl3 = @import("core").exl3_layout;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var marks: std.ArrayList(Mark) = .empty;
    const Sink = struct {
        pack: *const pack_mod.Pack,
        fn mark(s: @This(), m: Mark) !void {
            if (try s.pack.codebook(t.io, m.prefix) != .mul1) return error.UnsupportedCudaCodebook;
        }
    };
    for (0..3) |file| {
        var specs: std.ArrayList(pack_mod.Spec) = .empty;
        for (0..200) |i| {
            const prefix = try std.fmt.allocPrint(aa, "layers.{d}.ffn.experts.{d}.w1", .{ file, i });
            try marks.append(aa, .{ .prefix = prefix, .k2 = 5, .expert = true });
            try specs.append(aa, .{ .name = try std.fmt.allocPrint(aa, "{s}.mul1", .{prefix}), .dtype = "I32", .shape = &.{} });
        }
        const image = try pack_mod.image(aa, specs.items);
        const data = image[8 + std.mem.readInt(u64, image[0..8], .little) ..];
        for (0..200) |i| std.mem.writeInt(u32, data[4 * i ..][0..4], exl3.marker_mul1, .little);
        try tmp.dir.writeFile(t.io, .{ .sub_path = try std.fmt.allocPrint(aa, "{d}.safetensors", .{file}), .data = image });
        if (file == 2) {
            std.mem.writeInt(u32, data[4 * 137 ..][0..4], exl3.marker_mcg, .little);
            try tmp.dir.writeFile(t.io, .{ .sub_path = "wrong", .data = image });
        }
    }
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(dir);
    for ([_]bool{ true, false }) |good| {
        if (!good) try tmp.dir.rename("wrong", tmp.dir, "2.safetensors", t.io);
        var p = try pack_mod.Pack.open(a, t.io, dir);
        defer p.deinit();
        for ([_]u32{ 1, 8, 16 }) |readers| {
            const r = checkAll(marks.items, readers, Sink{ .pack = &p });
            if (good) try r else try t.expectError(error.UnsupportedCudaCodebook, r);
        }
    }
}
