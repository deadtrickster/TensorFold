//! TF_DSV41_PREPARED_READERS above 1: a prepared file's tensors read by that many threads, straight from the drive into
//! the layer's own buffers. Nothing enters the page cache, where a load of several ranks otherwise keeps every file it has
//! read until all ranks are up (checkpoint_drop.zig puts the dropping off).
//!
//! One thread through the page cache fetches at most the drive's read-ahead setting at a time (128 KiB by default), and
//! WILLNEED on a whole file is cut to the same size: 1.1 GiB/s from drives that do several times that. More than one
//! reader for these files is TensorFold 0ec2bbedf3's (micachi), there through the page cache.

const std = @import("std");
const builtin = @import("builtin");
const direct_io = @import("core").direct_io;
const Allocator = std.mem.Allocator;

/// Every reader takes the next piece of the file; 8 MiB a piece.
const piece_bytes = direct_io.chunk;
/// A tensor's last bytes, and buffers the drive cannot write into, go through a reader's own memory in pieces of this.
const staged_bytes = 64 << 10;
const readers_max = 16;
/// Buffers from this size on ask for 2 MiB pages: first use of 4 KiB pages costs more than the copy they save.
const large_bytes = 4 << 20;

/// How a file is read past the page cache: its path, opened again for that, and the count of readers.
pub const Straight = struct { path: [:0]const u8, readers: u32 };

/// `into.len` bytes at `offset`, a multiple of 4096.
pub const Payload = struct { into: []u8, offset: u64 };

/// What a layer's buffers are allocated from: whole pages when the drive writes into them.
pub fn layerAllocator(readers: u32, gpa: Allocator) Allocator {
    return if (readers > 1) std.heap.page_allocator else gpa;
}

const Piece = struct {
    into: []u8,
    offset: u64,

    /// The drive writes it where it belongs; any other piece fits `staged_bytes`.
    fn straight(p: Piece) bool {
        return std.mem.isAligned(@intFromPtr(p.into.ptr), direct_io.alignment) and p.into.len % direct_io.alignment == 0;
    }
};

fn cut(gpa: Allocator, payloads: []const Payload) !std.ArrayList(Piece) {
    var pieces: std.ArrayList(Piece) = .empty;
    errdefer pieces.deinit(gpa);
    for (payloads) |p| {
        if (p.offset % direct_io.alignment != 0) return error.BadEntry;
        const whole = std.mem.isAligned(@intFromPtr(p.into.ptr), direct_io.alignment);
        var at: usize = 0;
        while (at < p.into.len) {
            const left = p.into.len - at;
            const n = if (whole and left >= direct_io.alignment)
                @min(piece_bytes, std.mem.alignBackward(usize, left, direct_io.alignment))
            else
                @min(staged_bytes, left);
            try pieces.append(gpa, .{ .into = p.into[at..][0..n], .offset = p.offset + at });
            at += n;
        }
    }
    return pieces;
}

const Failure = @typeInfo(@typeInfo(@TypeOf(direct_io.File.read)).@"fn".return_type.?).error_union.error_set;

const Work = struct {
    file: direct_io.File,
    pieces: []const Piece,
    next: std.atomic.Value(usize) = .init(0),
    failed: std.atomic.Value(bool) = .init(false),
    first: Failure = error.ReadFailed, // written once, by the reader that set `failed`

    fn run(w: *Work) void {
        var stage: [staged_bytes]u8 align(direct_io.alignment) = undefined;
        while (!w.failed.load(.monotonic)) {
            const i = w.next.fetchAdd(1, .monotonic);
            if (i >= w.pieces.len) return;
            w.one(w.pieces[i], &stage) catch |err| {
                if (w.failed.cmpxchgStrong(false, true, .monotonic, .monotonic) == null) w.first = err;
            };
        }
    }

    fn one(w: *Work, p: Piece, stage: direct_io.Buffer) Failure!void {
        if (p.straight()) {
            _ = try w.file.read(@alignCast(p.into), p.offset, p.into.len);
        } else {
            @memcpy(p.into, try w.file.read(stage, p.offset, p.into.len));
        }
    }
};

/// Every payload read; an error of any reader is returned after all have stopped, and the buffers then hold nothing usable.
pub fn readAll(gpa: Allocator, s: Straight, payloads: []const Payload) !void {
    var pieces = try cut(gpa, payloads);
    defer pieces.deinit(gpa);
    for (payloads) |p| largePages(p.into);
    var file = try direct_io.File.open(s.path);
    defer file.close();
    if (!file.direct and !builtin.is_test) std.log.scoped(.dsv41).warn("dsv41 prepared: {s} is read through the page cache: its file system refuses direct reads", .{s.path});
    var w: Work = .{ .file = file, .pieces = pieces.items };
    var threads: [readers_max]?std.Thread = @splat(null);
    const n = @min(s.readers, readers_max, pieces.items.len);
    if (n > 1) for (threads[1..n]) |*th| {
        th.* = std.Thread.spawn(.{}, Work.run, .{&w}) catch null; // those that did start read its share
    };
    w.run();
    for (threads) |started| if (started) |th| th.join();
    // the joins order every reader's writes before this read
    if (w.failed.load(.monotonic)) return w.first;
}

/// Advice only: a kernel without large pages gives the same bytes.
fn largePages(into: []u8) void {
    if (comptime builtin.os.tag != .linux) return;
    if (into.len < large_bytes) return;
    const lo = std.mem.alignForward(usize, @intFromPtr(into.ptr), std.heap.page_size_min);
    const hi = std.mem.alignBackward(usize, @intFromPtr(into.ptr) + into.len, std.heap.page_size_min);
    _ = std.os.linux.madvise(@ptrFromInt(lo), hi - lo, std.os.linux.MADV.HUGEPAGE);
}

const t = std.testing;

/// A file of `n` known bytes, padded to a page as prepared files are, and its path.
fn fixture(tmp: *std.testing.TmpDir, bytes: []u8) ![:0]u8 {
    for (bytes, 0..) |*b, i| b.* = @truncate((i *% 131) ^ (i >> 7) ^ (i >> 13) ^ 0x5a);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "f.bin", .data = bytes });
    const real = try tmp.dir.realPathFileAlloc(t.io, "f.bin", t.allocator);
    defer t.allocator.free(real);
    return t.allocator.dupeSentinel(u8, real, 0);
}

test "tensors of every length, in buffers the drive can write into and in others, hold the file's bytes and no more" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const bytes = try t.allocator.alloc(u8, (21 << 20) + (3 << 12));
    defer t.allocator.free(bytes);
    const path = try fixture(&tmp, bytes);
    defer t.allocator.free(path);
    const at = [_]struct { offset: usize, len: usize }{
        .{ .offset = 0, .len = 1 },
        .{ .offset = 4096, .len = 4095 },
        .{ .offset = 8192, .len = 4096 },
        .{ .offset = 12288, .len = 70001 },
        .{ .offset = 20 << 12, .len = (17 << 20) + 313 }, // three pieces and a tail
        .{ .offset = bytes.len - 4096, .len = 4000 }, // the file's last page
    };
    for ([_]u32{ 2, 3, 8, 16 }) |readers| for ([_]usize{ 0, 16 }) |shift| { // 16: as malloc places large buffers
        var into: [at.len][]align(4096) u8 = undefined;
        var payloads: [at.len]Payload = undefined;
        for (at, &into, &payloads) |a, *b, *p| {
            b.* = try t.allocator.alignedAlloc(u8, .fromByteUnits(4096), shift + a.len + 64);
            @memset(b.*, 0xee);
            p.* = .{ .into = b.*[shift..][0..a.len], .offset = a.offset };
        }
        defer for (into) |b| t.allocator.free(b);
        try readAll(t.allocator, .{ .path = path, .readers = readers }, &payloads);
        for (at, into) |a, b| {
            try t.expectEqualSlices(u8, bytes[a.offset..][0..a.len], b[shift..][0..a.len]);
            for (b[0..shift]) |x| try t.expectEqual(@as(u8, 0xee), x);
            for (b[shift + a.len ..]) |x| try t.expectEqual(@as(u8, 0xee), x);
        }
    };
}

test "nothing of a file read past the page cache stays in it" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const bytes = try t.allocator.alloc(u8, 16 << 20);
    defer t.allocator.free(bytes);
    const path = try fixture(&tmp, bytes);
    defer t.allocator.free(path);
    const f = try tmp.dir.openFile(t.io, "f.bin", .{});
    defer f.close(t.io);
    const linux = std.os.linux;
    if (linux.errno(linux.fsync(f.handle)) != .SUCCESS) return error.SkipZigTest; // only written pages can be dropped
    _ = linux.fadvise(f.handle, 0, 0, linux.POSIX_FADV.DONTNEED);
    if (try cachedPages(f.handle, bytes.len) != 0) return error.SkipZigTest; // a file system that lives in memory
    const into = try t.allocator.alignedAlloc(u8, .fromByteUnits(4096), bytes.len);
    defer t.allocator.free(into);
    try readAll(t.allocator, .{ .path = path, .readers = 4 }, &.{.{ .into = into, .offset = 0 }});
    try t.expectEqualSlices(u8, bytes, into);
    try t.expectEqual(@as(usize, 0), try cachedPages(f.handle, bytes.len));
    // the count itself sees a page that is there
    var one: [1]u8 = undefined;
    _ = try f.readPositionalAll(t.io, &one, 5 << 20);
    try t.expect(try cachedPages(f.handle, bytes.len) > 0);
}

fn cachedPages(fd: std.posix.fd_t, len: usize) !usize {
    const map = try std.posix.mmap(null, len, .{ .READ = true }, .{ .TYPE = .SHARED }, fd, 0);
    defer std.posix.munmap(map);
    const seen = try t.allocator.alloc(u8, len / std.heap.pageSize());
    defer t.allocator.free(seen);
    if (std.os.linux.errno(std.os.linux.mincore(map.ptr, len, seen.ptr)) != .SUCCESS) return error.Mincore;
    var n: usize = 0;
    for (seen) |s| n += s & 1;
    return n;
}

test "a file cut short, a missing one and an offset off its page are errors, whichever reader meets them" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const bytes = try t.allocator.alloc(u8, 20 << 20);
    defer t.allocator.free(bytes);
    const path = try fixture(&tmp, bytes);
    defer t.allocator.free(path);
    const into = try t.allocator.alignedAlloc(u8, .fromByteUnits(4096), bytes.len);
    defer t.allocator.free(into);
    const all: []const Payload = &.{.{ .into = into, .offset = 0 }};
    for ([_]u64{ bytes.len - 1, bytes.len - 4096, (8 << 20) + 77 }) |len| {
        const f = try tmp.dir.openFile(t.io, "f.bin", .{ .mode = .read_write });
        defer f.close(t.io);
        try f.setLength(t.io, len);
        for ([_]u32{ 2, 8 }) |readers| try t.expectError(error.EndOfFile, readAll(t.allocator, .{ .path = path, .readers = readers }, all));
    }
    try t.expectError(error.BadEntry, readAll(t.allocator, .{ .path = path, .readers = 2 }, &.{.{ .into = into[0..4096], .offset = 512 }}));
    try t.expectError(error.FileNotFound, readAll(t.allocator, .{ .path = "/nonexistent/L0.bin", .readers = 2 }, all));
}

test "a layer's images are the same from every count of readers; a changed byte is refused under VERIFY, a cut file always" {
    const prepared = @import("prepared.zig");
    const named = @import("named.zig");
    const pack_mod = @import("pack.zig");
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);
    var p = pack_mod.Pack.init(a);
    defer p.deinit();
    var c = try prepared.Cache.open(a, t.io, root, try prepared.packDigest(t.io, &p), .{ .rank = 0, .world = 1, .o_groups = 4, .blocks = &.{0}, .dspark = false }, true, true);
    defer c.deinit();
    var src: named.Builder = .{ .gpa = a, .io = t.io, .pack = &p };
    defer src.deinit();
    for ([_][]const u8{ "large", "small", "one" }, [_]usize{ (9 << 20) + 313, 65536, 1 }, 1..) |name, len, k| {
        const bytes = try a.alignedAlloc(u8, .@"16", len);
        for (bytes, 0..) |*b, i| b.* = @truncate((i *% 131) ^ (i >> 7) ^ k);
        try src.out.append(a, .{ .name = try a.dupe(u8, name), .kind = .u8, .shape = .{ len, 1, 1, 1 }, .rank = 1, .bytes = bytes });
    }
    try c.put(&src, "L0");
    const Read = struct {
        fn same(cache: *prepared.Cache, pk: *const pack_mod.Pack, want: []const named.Named, readers: u32, verify: bool) !bool {
            cache.readers = readers;
            cache.verify = verify;
            var back: named.Builder = .{ .gpa = layerAllocator(readers, t.allocator), .io = t.io, .pack = pk };
            defer back.deinit();
            if (!try cache.get(&back, "L0", want)) {
                try t.expectEqual(@as(usize, 0), back.out.items.len);
                return false;
            }
            try t.expectEqual(want.len, back.out.items.len);
            for (want, back.out.items) |w, g| {
                try t.expectEqualStrings(w.name, g.name);
                try t.expectEqualSlices(u8, w.bytes, g.bytes);
            }
            return true;
        }
    };
    for ([_]u32{ 1, 2, 4, 8, 16 }) |readers| for ([_]bool{ false, true }) |verify| try t.expect(try Read.same(&c, &p, src.out.items, readers, verify));
    const file = try std.fmt.allocPrint(a, "{s}/L0.bin", .{c.root});
    defer a.free(file);
    const f = try std.Io.Dir.cwd().openFile(t.io, file, .{ .mode = .read_write });
    defer f.close(t.io);
    const len = try f.length(t.io);
    var one: [1]u8 = undefined;
    _ = try f.readPositionalAll(t.io, &one, len / 2);
    try f.writePositionalAll(t.io, &.{one[0] ^ 1}, len / 2);
    for ([_]u32{ 1, 8 }) |readers| try t.expect(!try Read.same(&c, &p, src.out.items, readers, true));
    try f.writePositionalAll(t.io, &one, len / 2);
    for ([_]u32{ 1, 8 }) |readers| try t.expect(try Read.same(&c, &p, src.out.items, readers, true));
    try f.setLength(t.io, len - 4096);
    for ([_]u32{ 1, 8 }) |readers| try t.expect(!try Read.same(&c, &p, src.out.items, readers, false));
}
