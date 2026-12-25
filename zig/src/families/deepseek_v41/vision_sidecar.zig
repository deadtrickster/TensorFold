//! TCP client for the DeepSeek-V4.1 vision/video sidecar (`tools/vision/vision_encoder.py`) (0074).
const std = @import("std");
const Allocator = std.mem.Allocator;
const api = @import("engine_api");
const json = @import("json");

pub const Sidecar = struct {
    host: [4]u8 = .{ 127, 0, 0, 1 },
    port: u16 = 18950,
    max_images: u32 = 50,
    max_rows: u32 = 40000,
    dim: u32 = 5120,

    pub fn parseAddr(raw: []const u8) ?struct { host: [4]u8, port: u16 } {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (s.len == 0) return null;
        const colon = std.mem.lastIndexOfScalar(u8, s, ':') orelse return null;
        const host_s = s[0..colon];
        const port = std.fmt.parseInt(u16, s[colon + 1 ..], 10) catch return null;
        if (port == 0) return null;
        if (std.mem.eql(u8, host_s, "localhost") or std.mem.eql(u8, host_s, "127.0.0.1")) {
            return .{ .host = .{ 127, 0, 0, 1 }, .port = port };
        }
        var octs: [4]u8 = undefined;
        var it = std.mem.splitScalar(u8, host_s, '.');
        for (&octs) |*o| {
            const tok = it.next() orelse return null;
            o.* = std.fmt.parseInt(u8, tok, 10) catch return null;
        }
        if (it.next() != null) return null;
        return .{ .host = octs, .port = port };
    }

    // One process-wide TF_DSV41_VISION_ADDR. Keep the timestamp and result in one atomic
    // so concurrent health and request threads never observe a torn cache entry.
    const nowMs = @import("sys").rank_auth.nowMs;
    var cached = std.atomic.Value(u64).init(0);

    fn remember(up: bool) void {
        cached.store((nowMs() << 1) | @as(u64, @intFromBool(up)), .monotonic);
    }

    pub fn ready() bool {
        const last = cached.load(.monotonic);
        if (last != 0 and nowMs() -| (last >> 1) < 1000) return last & 1 != 0;
        const raw = @import("sys").environment.rawText("TF_DSV41_VISION_ADDR") orelse return false;
        const hp = parseAddr(raw) orelse return false;
        const sc: Sidecar = .{ .host = hp.host, .port = hp.port };
        const up = sc.ping() catch false;
        remember(up);
        return up;
    }

    fn ping(self: *const Sidecar) !bool {
        var buf: [256]u8 = undefined;
        var fba = std.heap.FixedBufferAllocator.init(&buf);
        const reply = try self.exchange(fba.allocator(), "{\"ping\":true}", .ping);
        return std.mem.eql(u8, reply.hdr, "{\"ok\":true}");
    }

    const probe_timeout_ms = 250;
    const media_connect_timeout_ms = 2_000;

    fn connect(self: *const Sidecar, timeout_ms: c_int) !std.c.fd_t {
        const fd = std.c.socket(std.posix.AF.INET, std.posix.SOCK.STREAM, 0);
        if (fd < 0) return error.VisionConnect;
        errdefer _ = std.c.close(fd);
        var addr: std.c.sockaddr.in = .{
            .family = std.posix.AF.INET,
            .port = std.mem.nativeToBig(u16, self.port),
            .addr = @bitCast(self.host),
        };
        const c = std.c;
        const flags = c.fcntl(fd, c.F.GETFL);
        const nonblock: c_int = @bitCast(@as(u32, @bitCast(c.O{ .NONBLOCK = true })));
        if (flags < 0 or c.fcntl(fd, c.F.SETFL, flags | nonblock) < 0) return error.VisionConnect;
        if (c.connect(fd, @ptrCast(&addr), @sizeOf(c.sockaddr.in)) != 0) {
            if (c.errno(@as(c_int, -1)) != .INPROGRESS) return error.VisionConnect;
            var pfd = [_]c.pollfd{.{ .fd = fd, .events = c.POLL.OUT, .revents = 0 }};
            if (c.poll(&pfd, 1, timeout_ms) != 1) return error.VisionConnect;
            var err: c_int = 0;
            var len: c.socklen_t = @sizeOf(c_int);
            if (c.getsockopt(fd, c.SOL.SOCKET, c.SO.ERROR, &err, &len) != 0 or err != 0) return error.VisionConnect;
        }
        if (c.fcntl(fd, c.F.SETFL, flags) < 0) return error.VisionConnect;
        if (@hasDecl(c.SO, "NOSIGPIPE")) {
            const one: c_int = 1;
            if (c.setsockopt(fd, c.SOL.SOCKET, c.SO.NOSIGPIPE, &one, @sizeOf(c_int)) != 0) return error.VisionConnect;
        }
        const tv: c.timeval = .{ .sec = 1, .usec = 0 };
        if (c.setsockopt(fd, c.SOL.SOCKET, c.SO.SNDTIMEO, &tv, @sizeOf(c.timeval)) != 0) return error.VisionConnect;
        return fd;
    }

    fn writeAll(fd: std.c.fd_t, data: []const u8, until: u64) !void {
        const flags: u32 = if (@hasDecl(std.posix.MSG, "NOSIGNAL")) std.posix.MSG.NOSIGNAL else 0;
        var off: usize = 0;
        while (off < data.len) {
            if (nowMs() >= until) return error.VisionIo;
            const n = std.c.send(fd, data.ptr + off, data.len - off, flags);
            if (n <= 0) return error.VisionIo;
            off += @intCast(n);
        }
    }

    fn readExact(fd: std.c.fd_t, buf: []u8, until: u64, op: Op) !void {
        var off: usize = 0;
        var misses: u8 = 0;
        while (off < buf.len) {
            const left = until -| nowMs();
            if (left == 0) return error.VisionIo;
            var pfd = [_]std.c.pollfd{.{ .fd = fd, .events = std.c.POLL.IN, .revents = 0 }};
            // An image can keep the encoder too busy to serve independent health probes.
            // Wait on its own socket within the original deadline. Only multi-minute video
            // decodes need the existing periodic liveness check.
            const wait_ms = if (op == .videos) @min(left, 1000) else left;
            const rc = std.c.poll(&pfd, 1, @intCast(wait_ms));
            if (rc < 0) {
                if (std.c.errno(rc) == .INTR) continue;
                return error.VisionIo;
            }
            if (rc == 0) {
                if (op != .videos) return error.VisionIo;
                misses = if (ready()) 0 else misses + 1;
                if (misses >= 3) return error.VisionIo;
                continue;
            }
            const n = std.c.recv(fd, buf.ptr + off, buf.len - off, std.posix.MSG.DONTWAIT);
            if (n < 0) switch (std.c.errno(n)) {
                .INTR, .AGAIN => continue,
                else => return error.VisionIo,
            };
            if (n == 0) return error.VisionIo;
            off += @intCast(n);
        }
    }

    const Op = union(enum) { ping, images, videos: u32 };
    const Reply = struct { hdr: []u8, blob: []u8 };

    fn exchange(self: *const Sidecar, a: Allocator, req_json: []const u8, op: Op) !Reply {
        return self.exchangeOnce(a, req_json, op) catch |err| {
            if (err == error.VisionConnect or err == error.VisionIo) remember(false);
            return err;
        };
    }

    fn exchangeOnce(self: *const Sidecar, a: Allocator, req_json: []const u8, op: Op) !Reply {
        // A cached probe can fail while the encoder can still accept media. Retry only connect:
        // resending a request after writing bytes could make the sidecar encode it twice.
        const fd = if (op == .ping)
            try self.connect(probe_timeout_ms)
        else
            self.connect(media_connect_timeout_ms) catch blk: {
                _ = std.c.nanosleep(&.{ .sec = 0, .nsec = 100_000_000 }, null);
                break :blk try self.connect(media_connect_timeout_ms);
            };
        defer _ = std.c.close(fd);
        var len_buf: [4]u8 = undefined;
        std.mem.writeInt(u32, &len_buf, @intCast(req_json.len), .little);
        const until = nowMs() +| switch (op) {
            .ping => @as(u64, probe_timeout_ms),
            .images => 90_000,
            .videos => |clips| 90_000 * @as(u64, clips),
        };
        try writeAll(fd, &len_buf, until);
        try writeAll(fd, req_json, until);

        var hdr_len_buf: [4]u8 = undefined;
        try readExact(fd, &hdr_len_buf, until, op);
        const hdr_len = std.mem.readInt(u32, &hdr_len_buf, .little);
        const limit: u32 = switch (op) {
            .ping => 256,
            .images => 64 << 20,
            .videos => 128 << 20,
        };
        if (hdr_len == 0 or hdr_len > limit) return error.VisionProtocol;
        const hdr_bytes = try a.alloc(u8, hdr_len);
        try readExact(fd, hdr_bytes, until, op);

        var blob_len_buf: [8]u8 = undefined;
        try readExact(fd, &blob_len_buf, until, op);
        const blob_len = std.mem.readInt(u64, &blob_len_buf, .little);
        if (blob_len > (512 << 20) or (op != .images and blob_len != 0)) return error.VisionProtocol;
        // The blob is BF16 rows: allocate it as f32 words so `prepare` can hand the same buffer to the
        // request as PreparedImage.pixels without a second copy (the request arena holds it to the end).
        const words = try a.alloc(f32, @intCast((blob_len + 3) / 4));
        const blob = std.mem.sliceAsBytes(words)[0..@intCast(blob_len)];
        if (blob_len > 0) try readExact(fd, blob, until, op);

        return .{ .hdr = hdr_bytes, .blob = blob };
    }

    pub fn decodeVideos(ctx: *anyopaque, a: Allocator, req_json: []const u8, clips: u32) anyerror![]const u8 {
        const self: *const Sidecar = @ptrCast(@alignCast(ctx));
        return (try self.exchange(a, req_json, .{ .videos = clips })).hdr;
    }

    pub fn rpc(self: *const Sidecar, a: Allocator, req_json: []const u8) !struct { hdr: json.Value, blob: []u8 } {
        const res = try self.exchange(a, req_json, .images);
        const parsed = switch (try json.parseText(a, res.hdr)) {
            .ok => |v| v,
            .err => return error.VisionProtocol,
        };
        if (parsed != .object) return error.VisionProtocol;
        const ok = parsed.get("ok") orelse return error.VisionProtocol;
        if (ok != .bool or !ok.bool) return error.VisionFailed;
        return .{ .hdr = parsed, .blob = res.blob };
    }

    /// `api.Vision.prepare` callback: sends one image's raw bytes to `vision_encoder.py`,
    /// receives BF16 [rows, 5120] rows packed into `PreparedImage.pixels` ([]f32).
    pub fn prepare(ctx: *anyopaque, a: Allocator, bytes: []const u8, max_tokens: u32) anyerror!api.PreparedImage {
        const self: *const Sidecar = @ptrCast(@alignCast(ctx));
        const enc_len = std.base64.standard.Encoder.calcSize(bytes.len);
        const b64 = try a.alloc(u8, enc_len);
        defer a.free(b64);
        _ = std.base64.standard.Encoder.encode(b64, bytes);

        const cap = @min(max_tokens, self.max_rows);
        const req = try std.fmt.allocPrint(a, "{{\"images\":[{{\"data\":\"{s}\"}}],\"max_rows\":{d}}}", .{ b64, cap });
        defer a.free(req);

        const res = try self.rpc(a, req);
        const imgs = res.hdr.get("images") orelse return error.VisionProtocol;
        if (imgs != .array or imgs.array.len != 1 or imgs.array[0] != .object) return error.VisionProtocol;
        const info = imgs.array[0];
        const rows_v = info.get("rows") orelse return error.VisionProtocol;
        const rows_i = rows_v.int64() orelse return error.VisionProtocol;
        if (rows_i <= 0 or rows_i > max_tokens) return error.VisionProtocol;
        const rows: u32 = @intCast(rows_i);
        const hash_v = info.get("hash") orelse return error.VisionProtocol;
        if (hash_v != .int) return error.VisionProtocol;
        const hash: u64 = std.fmt.parseInt(u64, hash_v.int, 10) catch return error.VisionProtocol;

        const expected_bytes: usize = @as(usize, rows) * self.dim * 2;
        if (res.blob.len != expected_bytes or expected_bytes % 4 != 0) return error.VisionProtocol;
        const f32_len = expected_bytes / 4;
        // rpc read the rows into an f32-aligned buffer: hand that buffer out as-is, no copy.
        const pixels: []f32 = @as([*]f32, @ptrCast(@alignCast(res.blob.ptr)))[0..f32_len];
        return .{
            .pixels = pixels,
            .gh = rows,
            .gw = self.dim,
            .tokens = rows,
            .hash = hash,
        };
    }

    pub fn explain(err: anyerror) ?[]const u8 {
        return switch (err) {
            error.VisionConnect => "vision encoder sidecar is unreachable (TF_DSV41_VISION_ADDR)",
            error.VisionFailed => "vision encoder rejected the image or exceeded --max-rows",
            error.VisionProtocol, error.VisionIo => "vision encoder sidecar protocol error",
            else => null,
        };
    }
};

test "an image can stay quiet through three missed probe intervals" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const Slow = struct {
        fn reply(fd: std.c.fd_t) void {
            _ = std.c.nanosleep(&.{ .sec = 4, .nsec = 0 }, null);
            _ = std.c.send(fd, "x", 1, std.posix.MSG.NOSIGNAL);
        }
    };
    var pair: [2]std.c.fd_t = undefined;
    try std.testing.expectEqual(0, std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &pair));
    defer _ = std.c.close(pair[0]);
    defer _ = std.c.close(pair[1]);
    const encoder = try std.Thread.spawn(.{}, Slow.reply, .{pair[1]});
    defer encoder.join();
    var buf: [1]u8 = undefined;
    try Sidecar.readExact(pair[0], &buf, Sidecar.nowMs() + 10_000, .images);
    try std.testing.expectEqualStrings("x", &buf);
    try std.testing.expectError(error.VisionIo, Sidecar.readExact(pair[0], &buf, Sidecar.nowMs() + 25, .images));
}
