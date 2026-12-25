//! A prompt's progress on a chat or completions stream (``return_progress``): llama.cpp's ``prompt_progress`` chunk.
const std = @import("std");
const json = @import("json");
const api = @import("engine_api");
const Allocator = std.mem.Allocator;

/// `chunk` as llama.cpp's server streams it: ``prompt_progress`` beside a choice that writes nothing (chat: a role
/// delta with null content), and the same counts under ``tensorfold.progress``.
pub fn put(a: Allocator, chunk: *json.Object, p: api.Progress, is_chat: bool) Allocator.Error!void {
    const llama = try json.newObject(a);
    try llama.put(a, "total", try json.intValue(a, p.total));
    try llama.put(a, "cache", try json.intValue(a, p.cached));
    try llama.put(a, "processed", try json.intValue(a, p.done));
    try llama.put(a, "time_ms", try json.intValue(a, p.time_ms));
    const choice = try json.newObject(a);
    try choice.put(a, "index", .{ .int = "0" });
    if (is_chat) {
        const delta = try json.newObject(a);
        try delta.put(a, "role", .{ .string = "assistant" });
        try delta.put(a, "content", .null);
        try choice.put(a, "delta", .{ .object = delta });
    } else try choice.put(a, "text", .{ .string = "" });
    try choice.put(a, "finish_reason", .null);
    if (!is_chat) try choice.put(a, "logprobs", .null);
    const choices = try a.alloc(json.Value, 1);
    choices[0] = .{ .object = choice };
    try chunk.put(a, "choices", .{ .array = choices });
    try chunk.put(a, "prompt_progress", .{ .object = llama });
    const counts = try json.newObject(a);
    try counts.put(a, "done", try json.intValue(a, p.done));
    try counts.put(a, "total", try json.intValue(a, p.total));
    try counts.put(a, "cached", try json.intValue(a, p.cached));
    const block = try json.newObject(a);
    try block.put(a, "progress", .{ .object = counts });
    try chunk.put(a, "tensorfold", .{ .object = block });
}

test "prompt progress: a chunk carries llama.cpp's prompt_progress and a choice that writes nothing" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const p: api.Progress = .{ .done = 512, .total = 2048, .cached = 256, .time_ms = 75 };
    const chat = (try json.parse(a, "{\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0}]}")).ok;
    try put(a, chat.object, p, true);
    try std.testing.expectEqualStrings("{\"id\": \"c\", \"object\": \"chat.completion.chunk\", \"choices\": [{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": null}, \"finish_reason\": null}], " ++
        "\"prompt_progress\": {\"total\": 2048, \"cache\": 256, \"processed\": 512, \"time_ms\": 75}, \"tensorfold\": {\"progress\": {\"done\": 512, \"total\": 2048, \"cached\": 256}}}", try json.stringify(a, chat, .{}));
    const text = (try json.parse(a, "{\"id\":\"c\",\"object\":\"text_completion\",\"choices\":[{\"index\":0}]}")).ok;
    try put(a, text.object, p, false);
    try std.testing.expectEqualStrings("{\"id\": \"c\", \"object\": \"text_completion\", \"choices\": [{\"index\": 0, \"text\": \"\", \"finish_reason\": null, \"logprobs\": null}], " ++
        "\"prompt_progress\": {\"total\": 2048, \"cache\": 256, \"processed\": 512, \"time_ms\": 75}, \"tensorfold\": {\"progress\": {\"done\": 512, \"total\": 2048, \"cached\": 256}}}", try json.stringify(a, text, .{}));
}
