//! CUDA device resources adapt the one shared named checkpoint representation.
const std = @import("std");
const marks = @import("admit_marks.zig");
const cuda = @import("cuda");
const named = @import("named.zig");
const stacks = @import("ex_stacks.zig");
pub const Tensor = struct {
    ptr: u64,
    len: usize,
    kind: named.Kind,
    sha256: [32]u8,
    shape: [4]usize = @splat(1),
    rank: u8 = 0,
    pub fn dims(t: *const Tensor) []const usize {
        return t.shape[0..t.rank];
    }
};
pub const Weights = struct {
    gpa: std.mem.Allocator,
    bufs: std.ArrayList(cuda.DeviceBuffer) = .empty,
    map: std.StringHashMapUnmanaged(Tensor) = .empty,
    bytes: usize = 0,
    digest: bool = true,
    non_bos_guard: bool = false,
    /// the guarded layers whose gate rows were checked against DeepSeek's, and in which form (cuda_non_bos_guard.zig gate)
    guarded: @import("non_bos_guard.zig").Checked = .none,
    /// TF_DSV41_BIAS32: the router's bias rows in 32 bits (router_bias32.zig), and how many took the pack's place
    bias32: ?@import("router_bias32.zig").Table = null,
    bias32_rows: u32 = 0,
    pair_stacks: ?bool = null,
    driver: ?*const cuda.Driver = null,
    source: cuda.copy_source.Stage = .{},
    dirty: bool = false,
    poisoned: bool = false,
    engram_shard_rank: u32 = 0,
    engram_shard_world: u32 = 1,
    engram_wkv_fp8: bool = false,
    engram_quant_fn: ?cuda.Function = null,
    fn finish(w: *Weights) !void {
        if (w.dirty) try w.driver.?.synchronize();
        w.dirty = false;
        try w.source.close();
    }
    /// Failure leaves every owner intact. The caller must retain Weights and Driver and retry close after recovery.
    pub fn close(w: *Weights) !void {
        try w.finish();
        for (w.bufs.items) |*buf| buf.free();
        w.bufs.deinit(w.gpa);
        var keys = w.map.keyIterator();
        while (keys.next()) |key| w.gpa.free(key.*);
        w.map.deinit(w.gpa);
        w.* = undefined;
    }
    /// A failure closes admission. Host copy sources and device buffers remain owned until a successful drain.
    pub fn upload(w: *Weights, d: *const cuda.Driver, b: *const named.Builder) !void {
        if (w.poisoned) return error.UploadPoisoned;
        if (w.driver != null and w.driver.? != d) return error.WrongDriver;
        w.driver = d;
        errdefer {
            w.poisoned = true;
            w.finish() catch {};
        }
        var paired: std.AutoHashMapUnmanaged(usize, void) = .empty;
        defer paired.deinit(w.gpa);
        try paired.ensureTotalCapacity(w.gpa, @intCast(b.out.items.len));
        if (w.pair_stacks orelse try stacks.enabled()) {
            const names = try w.gpa.alloc([]const u8, b.out.items.len);
            defer w.gpa.free(names);
            const lengths = try w.gpa.alloc(usize, b.out.items.len);
            defer w.gpa.free(lengths);
            for (b.out.items, names, lengths) |n, *name, *len| {
                name.* = n.name;
                len.* = n.bytes.len;
            }
            const pairs = try stacks.pairs(w.gpa, names, lengths);
            defer w.gpa.free(pairs);
            for (pairs) |pair| {
                if (paired.contains(pair[0]) or paired.contains(pair[1])) return error.DuplicateWeight;
                try w.transfer(d, &.{ b.out.items[pair[0]], b.out.items[pair[1]] });
                paired.putAssumeCapacity(pair[0], {});
                paired.putAssumeCapacity(pair[1], {});
            }
        }
        for (b.out.items, 0..) |n, i| if (!paired.contains(i)) {
            const own = if (w.bias32) |table| try table.replace(n) else null;
            w.bias32_rows += @intFromBool(own != null);
            try w.transfer(d, &.{own orelse n});
        };
        if (w.non_bos_guard) for (b.out.items) |n| {
            var image: [2 * @import("non_bos_guard.zig").experts]f32 align(16) = undefined;
            var key: [96]u8 = undefined;
            const adapter = @import("cuda_non_bos_guard.zig");
            try adapter.gate(n, &w.guarded);
            const own = if (w.bias32) |table| try table.replace(n) else null;
            if (try adapter.bias(own orelse n, &image, &key)) |guarded| try w.transfer(d, &.{guarded});
        };
        try w.finish();
    }
    fn isPlainF32(n: named.Named) bool {
        return n.kind == .f32 and (std.mem.endsWith(u8, n.name, ".plain") or std.mem.endsWith(u8, n.name, ".ix_wp")) and (n.bytes.len & 3) == 0;
    }
    const PlainSlice = struct {
        byte_lo: usize,
        byte_len: usize,
        rows: usize,
    };
    fn plainSlice(w: *const Weights, n: named.Named) !?PlainSlice {
        if (w.engram_shard_world <= 1) return null;
        if (!isPlainF32(n) or n.rank != 2) return null;
        if (!std.mem.endsWith(u8, n.name, ".engram.wkv.plain")) return null;
        const part = try @import("partition.zig").share(@intCast(n.shape[0]), w.engram_shard_rank, w.engram_shard_world);
        const row_bytes = n.shape[1] * 4;
        if (n.bytes.len != n.shape[0] * row_bytes) return null;
        return .{ .byte_lo = @as(usize, part.lo) * row_bytes, .byte_len = @as(usize, part.len) * row_bytes, .rows = part.len };
    }
    fn isEngramWkvFp8(w: *const Weights, n: named.Named) bool {
        if (!w.engram_wkv_fp8 or w.engram_quant_fn == null) return false;
        if (!isPlainF32(n) or n.rank != 2) return false;
        if (!std.mem.endsWith(u8, n.name, ".engram.wkv.plain")) return false;
        if (n.shape[0] == 0 or n.shape[1] == 0 or (n.shape[1] & 31) != 0) return false;
        return n.bytes.len == n.shape[0] * n.shape[1] * 4;
    }
    fn devLen(w: *const Weights, n: named.Named) !usize {
        if (w.isEngramWkvFp8(n)) {
            const rows = if (try w.plainSlice(n)) |sl| sl.rows else n.shape[0];
            return @import("float_linear.zig").engramFp8Bytes(rows, n.shape[1]);
        }
        if (try w.plainSlice(n)) |sl| return sl.byte_len / 2;
        return if (isPlainF32(n)) n.bytes.len / 2 else n.bytes.len;
    }
    fn transfer(w: *Weights, d: *const cuda.Driver, items: []const named.Named) !void {
        var total: usize = 0;
        for (items, 0..) |n, i| {
            if (w.map.contains(n.name)) return error.DuplicateWeight;
            for (items[0..i]) |old| if (std.mem.eql(u8, old.name, n.name)) return error.DuplicateWeight;
            total = try std.math.add(usize, total, try w.devLen(n));
        }
        const held = try std.math.add(usize, w.bytes, total);
        try w.map.ensureUnusedCapacity(w.gpa, @intCast(items.len));
        try w.bufs.ensureUnusedCapacity(w.gpa, 1);
        var keys: [2][]u8 = undefined;
        var made: usize = 0;
        var published = false;
        errdefer if (!published) {
            for (keys[0..made]) |key| w.gpa.free(key);
        };
        for (items, 0..) |n, i| {
            keys[i] = try w.gpa.dupe(u8, n.name);
            made += 1;
        }
        const buf = try cuda.DeviceBuffer.alloc(d, total);
        w.bufs.appendAssumeCapacity(buf);
        var offset: usize = 0;
        for (items, 0..) |n, i| {
            var sha: [32]u8 = @splat(0);
            const sl = try w.plainSlice(n);
            const src_bytes = if (sl) |s| n.bytes[s.byte_lo .. s.byte_lo + s.byte_len] else n.bytes;
            if (w.digest) std.crypto.hash.sha2.Sha256.hash(src_bytes, &sha, .{});
            const dlen = try w.devLen(n);
            const dkind: named.Kind = if (w.isEngramWkvFp8(n)) .u8 else if (isPlainF32(n)) .bf16 else n.kind;
            var shape = n.shape;
            if (sl) |s| shape[0] = s.rows;
            w.map.putAssumeCapacity(keys[i], .{ .ptr = buf.ptr + offset, .len = dlen, .kind = dkind, .sha256 = sha, .shape = shape, .rank = n.rank });
            offset += dlen;
        }
        w.bytes = held;
        published = true;
        offset = 0;
        for (items) |n| {
            if (w.isEngramWkvFp8(n)) {
                const sl = try w.plainSlice(n);
                const src = if (sl) |s| n.bytes[s.byte_lo .. s.byte_lo + s.byte_len] else n.bytes;
                const rows = if (sl) |s| s.rows else n.shape[0];
                const cols = n.shape[1];
                const row_src_bytes = cols * 4;
                const row_bf16_bytes = cols * 2;
                const max_chunk_rows = @max(@as(usize, 1), @import("host_stage.zig").upload_chunk / row_src_bytes);
                // Bypass any installed boot pack arena (`hook = null`) so temporary BF16 staging frees immediately.
                var tmp_bf16 = try cuda.DeviceBuffer.allocVia(d, @min(rows, max_chunk_rows) * row_bf16_bytes, null);
                defer {
                    d.synchronize() catch {};
                    tmp_bf16.free();
                }
                const fp8_base = buf.ptr + offset;
                const scale_base = fp8_base + std.mem.alignForward(usize, rows * cols, 256);
                const qfn = w.engram_quant_fn.?;
                var r0: usize = 0;
                while (r0 < rows) {
                    const nr = @min(rows - r0, max_chunk_rows);
                    const src_len = nr * row_src_bytes;
                    const bf16_len = nr * row_bf16_bytes;
                    const copy = try w.source.take(d, bf16_len);
                    const from = r0 * row_src_bytes;
                    var j: usize = 0;
                    while (j < src_len) : (j += 4) {
                        copy[j / 2] = src[from + j + 2];
                        copy[j / 2 + 1] = src[from + j + 3];
                    }
                    w.dirty = true;
                    try w.source.copyTo(tmp_bf16, 0, .{ .d = d, .handle = null });
                    var qargs: cuda.Args = .{};
                    qargs.add(tmp_bf16.ptr);
                    qargs.add(fp8_base + r0 * cols);
                    qargs.add(scale_base + r0 * @sizeOf(f32));
                    qargs.add(@as(c_int, @intCast(nr)));
                    qargs.add(@as(c_int, @intCast(cols)));
                    try cuda.launch.launch(qfn, .{ .grid = .{ .x = @intCast(nr) }, .block = .{ .x = 256 } }, .{ .d = d, .handle = null }, &qargs);
                    r0 += nr;
                }
                try d.synchronize();
                w.dirty = false;
                offset += @import("float_linear.zig").engramFp8Bytes(rows, cols);
            } else if (isPlainF32(n)) {
                const sl = try w.plainSlice(n);
                const src = if (sl) |s| n.bytes[s.byte_lo .. s.byte_lo + s.byte_len] else n.bytes;
                const chunk = std.mem.alignBackward(usize, @import("host_stage.zig").upload_chunk, 4);
                var from: usize = 0;
                while (from < src.len) {
                    const len = @min(src.len - from, chunk);
                    const half = len / 2;
                    const copy = try w.source.take(d, half);
                    var j: usize = 0;
                    while (j < len) : (j += 4) {
                        copy[j / 2] = src[from + j + 2];
                        copy[j / 2 + 1] = src[from + j + 3];
                    }
                    w.dirty = true;
                    try w.source.copyTo(buf, offset + from / 2, .{ .d = d, .handle = null });
                    from += len;
                }
                offset += src.len / 2;
            } else {
                var from: usize = 0;
                while (from < n.bytes.len) {
                    const len = @min(n.bytes.len - from, @import("host_stage.zig").upload_chunk);
                    const copy = try w.source.take(d, len);
                    @memcpy(copy, n.bytes[from..][0..len]);
                    w.dirty = true;
                    try w.source.copyTo(buf, offset + from, .{ .d = d, .handle = null });
                    from += len;
                }
                offset += n.bytes.len;
            }
        }
    }
    pub fn get(w: *const Weights, name: []const u8) ?Tensor {
        return if (w.poisoned) null else w.map.get(name);
    }
};

pub fn admitWidth(book: @import("core").exl3_load.Codebook, halves: u32) !void {
    if (book != .mul1) return error.UnsupportedCudaCodebook;
    if (cuda.exl3.variantIndex(halves, .mul1, 4) == null) return error.UnsupportedCudaWidth;
}

pub fn admitExpertWidths(lo: u32, hi: u32) !void {
    if (lo > hi) return error.UnsupportedCudaExpertWidth;
    admitWidth(.mul1, lo) catch return error.UnsupportedCudaExpertWidth;
    admitWidth(.mul1, hi) catch return error.UnsupportedCudaExpertWidth;
    _ = @import("block.zig").k2Range(lo, hi) catch return error.UnsupportedCudaExpertWidth;
}

// This adapter executes the chain's mul1 tiled route. The shared loader still represents all T20 codebooks.
pub fn load(w: *Weights, d: *const cuda.Driver, io: std.Io, cfg: *const @import("config.zig").Config, pack: *const @import("pack.zig").Pack, plan: *const @import("plan.zig").Plan) !void {
    try admitPlan(io, cfg, pack, plan);
    var b: named.Builder = .{ .gpa = w.gpa, .io = io, .pack = pack };
    defer b.deinit();
    try @import("cuda_load_prefetch.zig").all(&b, plan, cfg, try @import("core").checkpoint_read_ahead.optInReaders());
    try w.upload(d, &b);
    @import("core").checkpoint.cache.files(io, pack.dir, pack.files.items);
}
/// One group's mark against the kernels this backend has.
const MarkCheck = struct {
    io: std.Io,
    pack: *const @import("pack.zig").Pack,

    pub fn mark(c: MarkCheck, m: marks.Mark) !void {
        try admitWidth(try c.pack.codebook(c.io, m.prefix), m.k2);
        if (m.expert) return admitExpertWidths(m.k2, m.k2);
        if (std.mem.indexOfScalar(u32, &cuda.qlinear.block.dense.linear_k2s, m.k2) == null) return error.UnsupportedCudaWidth;
    }
};

pub fn admitPlan(io: std.Io, cfg: *const @import("config.zig").Config, pack: *const @import("pack.zig").Pack, plan: *const @import("plan.zig").Plan) !void {
    try cfg.validateRelease();
    if (plan.leftovers.len != 0 or pack.missing != 0) return error.UnclaimedTensor;
    const check: MarkCheck = .{ .io = io, .pack = pack };
    const readers = try @import("sys").environment.read(u32, "TF_DSV41_ADMIT_READERS", 1);
    if (readers <= 1) return marks.each(plan, check);
    var list: marks.List = .{ .gpa = std.heap.page_allocator };
    defer list.deinit();
    try marks.each(plan, &list);
    return marks.checkAll(list.items.items, readers, check);
}

test {
    _ = marks;
}
