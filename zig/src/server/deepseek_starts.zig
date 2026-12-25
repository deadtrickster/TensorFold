//! The native DeepSeek encoder's message starts (TF_DSV41_SESSION_MARKS=1, 0090): where its role tokens stand.
//!
//! The encoder (families/deepseek_v41/serve/template.zig) opens every message after the first with a role token
//! (<｜System｜>, <｜User｜>, <｜Assistant｜>, <｜latest_reminder｜>), and it reports no byte offsets, so the byte
//! proof of message_starts.zig has nothing to prove. One scan of the ids finds the same rows. The rows are hints
//! for the engine's session marks (where to keep more prompt snapshots) and for the reply's cache account; an
//! entry is keyed by its exact ids, so a role token a message's own text spells can only add a useless mark.
const std = @import("std");
const model_text = @import("model_text.zig");
const dsv41_chat = @import("dsv41_chat");
const dsv41 = if (@hasDecl(dsv41_chat, "template")) dsv41_chat.template else dsv41_chat;

pub const roles = [_][]const u8{ dsv41.SYSTEM, dsv41.USER, dsv41.ASSISTANT, dsv41.REMINDER };

/// The rows of `ids` (past the first) holding a role token, ascending; the generation prefix's own
/// <｜Assistant｜> (in the last two rows) is not a message. Empty when the vocabulary holds none of them.
pub fn scan(t: model_text.Text, a: std.mem.Allocator, ids: []const u32) std.mem.Allocator.Error![]const u32 {
    var role_ids: [roles.len]u32 = undefined;
    var k: usize = 0;
    for (roles) |r| if (t.tokenId(r)) |id| {
        role_ids[k] = id;
        k += 1;
    };
    return scanIds(a, ids, role_ids[0..k]);
}

pub fn scanIds(a: std.mem.Allocator, ids: []const u32, role_ids: []const u32) std.mem.Allocator.Error![]const u32 {
    if (role_ids.len == 0 or ids.len < 3) return &.{};
    var out: std.ArrayList(u32) = .empty;
    for (ids[1 .. ids.len - 2], 1..) |id, i| {
        if (std.mem.indexOfScalar(u32, role_ids, id) != null) try out.append(a, @intCast(i));
    }
    return out.items;
}

test "role rows past the first, the generation prefix left out" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // [BOS][SYSTEM] effort, system 1, tools [SYSTEM] system 2 [USER] u [ASSISTANT][</think>] r [EOS][USER] u [ASSISTANT][<think>]
    const S: u32 = 9;
    const U: u32 = 10;
    const A: u32 = 11;
    const ids = [_]u32{ 0, S, 50, 51, 52, S, 53, 54, U, 55, A, 7, 56, 1, U, 57, A, 8 };
    try std.testing.expectEqualSlices(u32, &.{ 1, 5, 8, 10, 14 }, try scanIds(a, &ids, &.{ S, U, A }));
    try std.testing.expectEqual(@as(usize, 0), (try scanIds(a, &ids, &.{})).len);
    try std.testing.expectEqual(@as(usize, 0), (try scanIds(a, ids[0..2], &.{ S, U, A })).len);
}

/// The probe ends with one synthetic user message. Its role token (and possibly
/// some content) also matches the real prompt, but belongs outside the system
/// block. Use the probe, not the conversation, which can have later turns.
pub fn systemEnd(t: model_text.Text, probe: []const u32, shared: usize) usize {
    return beforeUser(probe, shared, t.tokenId(dsv41.USER));
}

fn beforeUser(probe: []const u32, shared: usize, user_id: ?u32) usize {
    const id = user_id orelse return shared;
    const at = std.mem.lastIndexOfScalar(u32, probe, id) orelse return shared;
    return @min(shared, at);
}

test "the last role strictly inside the system block is the second system, even with a shared user marker" {
    const probe = [_]u32{ 0, 9, 10, 52, 9, 53, 10, 55, 11, 8 };
    try std.testing.expectEqual(@as(usize, 6), beforeUser(&probe, 7, 10));
    try std.testing.expectEqual(@as(usize, 6), beforeUser(&probe, probe.len, 10));
    try std.testing.expectEqual(@as(usize, 4), beforeUser(&probe, 4, 10));
    try std.testing.expectEqual(@as(usize, 7), beforeUser(&probe, 7, null));
    try std.testing.expectEqual(@as(usize, 7), beforeUser(&probe, 7, 12));
}

test "role rows after expanded image spans use the final token positions" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const ids = [_]u32{ 0, 9, 52, 9, 53, 10, 42, 42, 42, 11, 54, 10, 42, 42, 55, 11, 8 };
    try std.testing.expectEqualSlices(u32, &.{ 1, 3, 5, 9, 11 }, try scanIds(arena.allocator(), &ids, &.{ 9, 10, 11 }));
}
