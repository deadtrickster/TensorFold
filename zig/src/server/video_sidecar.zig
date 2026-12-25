//! Video input expansion via the DeepSeek-V4.1 vision sidecar (`TF_DSV41_VISION_ADDR`) (0074).
//! Replaces `video_url` / `video` / `input_video` parts in chat messages with `[Video N (Xs):]`,
//! `[Timestamp: Ts]` + `image_url` frame parts, and `[End of video N]` so frames flow through `images.zig`.
const std = @import("std");
const json = @import("json");
const errors = @import("errors.zig");
const Value = json.Value;
const Cx = errors.Cx;

fn isVideoPart(p: Value) bool {
    if (p != .object) return false;
    const t = p.get("type") orelse return false;
    if (t != .string) return false;
    return std.mem.eql(u8, t.string, "video_url") or std.mem.eql(u8, t.string, "video") or std.mem.eql(u8, t.string, "input_video");
}

fn isImagePart(p: Value) bool {
    if (p != .object) return false;
    const t = p.get("type") orelse return false;
    if (t != .string) return false;
    return std.mem.eql(u8, t.string, "image_url") or std.mem.eql(u8, t.string, "image") or std.mem.eql(u8, t.string, "input_image");
}

fn extractVideoRecord(cx: *Cx, p: Value) errors.Refused!Value {
    const out = try json.newObject(cx.a);
    const url_v: ?Value = blk: {
        if (p.get("video_url")) |vu| {
            if (vu == .string) break :blk vu;
            if (vu == .object) break :blk vu.get("url");
        }
        if (p.get("video")) |v| {
            if (v == .string) break :blk v;
            if (v == .object) break :blk v.get("url");
        }
        if (p.get("input_video")) |iv| {
            if (iv == .string) break :blk iv;
            if (iv == .object) break :blk iv.get("url");
        }
        break :blk p.get("url");
    };
    if (url_v) |u| {
        if (u == .string and u.string.len > 0) {
            try out.put(cx.a, "url", u);
            return .{ .object = out };
        }
    }
    return cx.refuse("video part must contain a non-empty url or base64 data URL");
}

test "a video transport failure is retryable and too many media parts are still refused" {
    const Fake = struct {
        fn decode(ctx: *anyopaque, a: std.mem.Allocator, bytes: []const u8, clips: u32) anyerror![]const u8 {
            const seen: *u32 = @ptrCast(@alignCast(ctx));
            _ = a;
            _ = bytes;
            seen.* = clips;
            return error.VisionConnect;
        }
    };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    var seen: u32 = 0;
    var vision: @import("engine_api").Vision = undefined;
    vision.ctx = &seen;
    vision.max_images = 50;
    vision.decode_videos = Fake.decode;
    const messages = (try json.parseText(cx.a,
        \\[{"role":"user","content":[{"type":"image_url"},{"type":"video_url","video_url":"data:,clip"}]}]
    )).ok;
    const content = messages.array[0].get("content").?.array;
    var parts: [26]Value = @splat(content[0]);
    parts[25] = content[1];
    try messages.array[0].object.put(cx.a, "content", .{ .array = &parts });
    try std.testing.expectError(error.Refused, expand(&cx, messages, vision));
    try std.testing.expectEqual(@as(u32, 1), seen);
    try std.testing.expectEqual(@as(u16, 503), cx.status());
    vision.max_images = 25;
    try std.testing.expectError(error.Refused, expand(&cx, messages, vision));
    try std.testing.expectEqual(@as(u16, 400), cx.status());
}

/// If `messages` contains any `video_url` / `video` / `input_video` parts and `TF_DSV41_VISION_ADDR` is set,
/// decode them through the sidecar and return a rewritten messages array with frame `image_url` parts.
pub fn expand(cx: *Cx, messages_opt: ?Value, vision: @import("engine_api").Vision) errors.Refused!?Value {
    const messages = messages_opt orelse return null;
    if (messages != .array) return null;
    var videos: std.ArrayList(Value) = .empty;
    var n_images: usize = 0;
    for (messages.array) |m| {
        if (m != .object) continue;
        const c = m.get("content") orelse continue;
        if (c != .array) continue;
        for (c.array) |p| {
            if (isVideoPart(p)) try videos.append(cx.a, try extractVideoRecord(cx, p)) else if (isImagePart(p)) n_images += 1;
        }
    }
    if (videos.items.len == 0) return null;
    const decode = vision.decode_videos orelse return cx.refuse("video input requires TF_DSV41_VISION_ADDR");
    const max_images = vision.max_images;
    if (n_images >= max_images or videos.items.len > max_images - n_images) {
        return cx.refuse(try std.fmt.allocPrint(cx.a, "at most {d} images and video frames combined per request", .{max_images}));
    }
    const budget: u32 = max_images - @as(u32, @intCast(n_images));
    const req_obj = try json.newObject(cx.a);
    try req_obj.put(cx.a, "videos", .{ .array = videos.items });
    try req_obj.put(cx.a, "frame_budget", try json.intValue(cx.a, budget));
    const req_bytes = json.stringify(cx.a, .{ .object = req_obj }, .{ .ascii = false }) catch return error.OutOfMemory;

    const bytes = decode(vision.ctx, cx.a, req_bytes, @intCast(videos.items.len)) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return cx.wait("vision_unavailable", "video encoder sidecar unavailable ({s})", .{@errorName(e)}),
    };
    const reply = switch (try json.parseText(cx.a, bytes)) {
        .ok => |v| v,
        .err => return cx.wait("vision_unavailable", "video encoder sidecar returned invalid JSON", .{}),
    };
    if (reply != .object) return cx.fail(.server, "video encoder sidecar returned invalid JSON", .{});
    const ok = reply.get("ok") orelse Value{ .bool = false };
    if (ok != .bool or !ok.bool) {
        const msg = if (reply.get("error")) |ev| (if (ev == .string) ev.string else "video decode failed") else "video decode failed";
        return cx.refuse(msg);
    }
    const clips = reply.get("videos") orelse return cx.fail(.server, "video encoder missing videos array", .{});
    if (clips != .array or clips.array.len != videos.items.len) return cx.fail(.server, "video encoder returned wrong clip count", .{});

    var new_msgs: std.ArrayList(Value) = .empty;
    var clip_idx: usize = 0;
    for (messages.array) |m| {
        if (m != .object) {
            try new_msgs.append(cx.a, m);
            continue;
        }
        const c = m.get("content") orelse {
            try new_msgs.append(cx.a, m);
            continue;
        };
        if (c != .array) {
            try new_msgs.append(cx.a, m);
            continue;
        }
        var has_vid = false;
        for (c.array) |p| if (isVideoPart(p)) {
            has_vid = true;
            break;
        };
        if (!has_vid) {
            try new_msgs.append(cx.a, m);
            continue;
        }
        var new_parts: std.ArrayList(Value) = .empty;
        for (c.array) |p| {
            if (!isVideoPart(p)) {
                try new_parts.append(cx.a, p);
                continue;
            }
            const clip = clips.array[clip_idx];
            clip_idx += 1;
            const dur_v = clip.get("duration") orelse Value{ .float = 0 };
            const dur = dur_v.float64() orelse 0;
            const frames = (clip.get("frames") orelse Value{ .array = &.{} });
            if (frames != .array) return cx.fail(.server, "video encoder missing frames", .{});

            const open_txt = try json.newObject(cx.a);
            try open_txt.put(cx.a, "type", .{ .string = "text" });
            try open_txt.put(cx.a, "text", .{ .string = try std.fmt.allocPrint(cx.a, "[Video {d} ({d:.1}s):]", .{ clip_idx, dur }) });
            try new_parts.append(cx.a, .{ .object = open_txt });

            for (frames.array) |fr| {
                const ts = if (fr.get("timestamp")) |tv| (tv.float64() orelse 0) else 0;
                const url = (fr.get("url") orelse continue);
                if (url != .string) continue;
                const ts_obj = try json.newObject(cx.a);
                try ts_obj.put(cx.a, "type", .{ .string = "text" });
                try ts_obj.put(cx.a, "text", .{ .string = try std.fmt.allocPrint(cx.a, "[Timestamp: {d:.1}s]", .{ts}) });
                try new_parts.append(cx.a, .{ .object = ts_obj });

                const iu_inner = try json.newObject(cx.a);
                try iu_inner.put(cx.a, "url", url);
                const iu_obj = try json.newObject(cx.a);
                try iu_obj.put(cx.a, "type", .{ .string = "image_url" });
                try iu_obj.put(cx.a, "image_url", .{ .object = iu_inner });
                try new_parts.append(cx.a, .{ .object = iu_obj });
            }

            const close_txt = try json.newObject(cx.a);
            try close_txt.put(cx.a, "type", .{ .string = "text" });
            try close_txt.put(cx.a, "text", .{ .string = try std.fmt.allocPrint(cx.a, "[End of video {d}]", .{clip_idx}) });
            try new_parts.append(cx.a, .{ .object = close_txt });
        }
        const new_m = try json.newObject(cx.a);
        for (m.object.keys(), m.object.values()) |k, v| {
            if (std.mem.eql(u8, k, "content")) {
                try new_m.put(cx.a, k, .{ .array = new_parts.items });
            } else {
                try new_m.put(cx.a, k, v);
            }
        }
        try new_msgs.append(cx.a, .{ .object = new_m });
    }
    return .{ .array = new_msgs.items };
}
