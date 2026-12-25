//! DSML invokes as written: a call goes out at its invoke name, then its values' JSON bytes as they arrive.
const std = @import("std");
const json = @import("json");
const reply_text = @import("reply_text.zig");
const tool_dsml = @import("tool_dsml.zig");
const Value = json.Value;
const tool_params = @import("tool_params.zig");
const Allocator = std.mem.Allocator;

const string_flag = "\" string=\"true\">";
const json_flag = "\" string=\"false\">";
const bare_flag = "\">";

/// What the Streamer does after the DSML state machine ran: go on, wait for text, or parse the block at its closer.
pub const Next = enum { more, wait, rejected, invalid, outside };

/// A DSML block's place: between invokes, in a name, between parameters, in a key, or in a value.
pub const Stage = enum { invokes, name, params, key, value };

/// The DSML block the Streamer is inside; every index is into the reply text, resumed and never rescanned.
pub const Dsml = struct {
    sp: *const tool_dsml.Spelling = &tool_dsml.spellings[0],
    param_open: ?[]const u8 = null, // resolved parameter opener for this block (locked on first parameter)
    param_close: ?[]const u8 = null, // resolved parameter closer for this block
    start: usize = 0, // the block opener's first byte
    stage: Stage = .invokes,
    at: usize = 0, // where the stage's reading resumes
    from: usize = 0, // the open name's, key's or value's first byte
    name: []const u8 = "", // the open invoke's offered name
    sent: usize = 0, // the block's headers that went out
    typed: bool = false, // the open value is JSON (``string="false"``)
    inferred: bool = false, // the open value omitted ``string=...``: finite JSON if valid, else string
    param_depth: usize = 0, // nesting depth of parameter tags inside the open value
    invoke_depth: usize = 0, // nesting depth of complete nested invokes inside the open value
    block_depth: usize = 0, // nesting depth of nested block openers inside the open value
    value_sent: usize = 0, // the open value's next byte to send
    output_start: usize = 0, // deltas belonging to earlier blocks stay if this one is invalid
    emitted_end: usize = 0, // end of `out` after the previous feed() while in this DSML block
    flushed: bool = false, // true once deltas from this block were already flushed on an earlier chunk
    index_start: i64 = -1,
    streamed_start: bool = false,
    skipped_orphan: bool = false,
};

/// The reply's ``text`` so far: the deltas the open DSML block adds, and what the Streamer should do next.
pub fn feed(s: anytype, text: []const u8, out: *std.ArrayList(Value)) Allocator.Error!Next {
    while (true) {
        const next = switch (s.dsml.stage) {
            .invokes => invokes(s, text),
            .name => try name(s, text, out),
            .params => try params(s, text, out),
            .key => try key(s, text, out),
            .value => try value(s, text, out),
        };
        if (next != .more) return next;
    }
}

/// The cut the reply's end left inside a streamed value: the bytes held back for a closer that never came.
pub fn cut(s: anytype, text: []const u8, out: *std.ArrayList(Value)) Allocator.Error!void {
    const d = &s.dsml;
    if (d.stage != .value) return;
    const p_close = d.param_close orelse d.sp.param_close;
    const end = text.len - closerTail(text[@min(d.from, text.len)..], d.sp, p_close);
    try sendValue(s, text, end, out);
    if (d.typed or d.inferred) try send(s, out, try s.a.dupe(u8, s.buffer.items)); // the value never closed
    s.pos = end;
}

/// Between invokes: the next whole invoke opener, or the block's closer once it made a call.
fn invokes(s: anytype, text: []const u8) Next {
    const d = &s.dsml;
    const i = word(text, &d.at) orelse return .wait;
    const open = tagAt(text, i, d.sp.invoke_open);
    const close = tagAt(text, i, d.sp.close);
    if (open == .whole) {
        d.from = i + d.sp.invoke_open.len;
        d.at = d.from;
        d.stage = .name;
        return .more;
    }
    if (close == .whole) {
        if (d.sent == 0) return .rejected; // a block without a call
        s.pos = i + d.sp.close.len;
        s.searched = s.pos;
        s.state = .outside;
        return .outside;
    }
    return if (open == .part or close == .part) .wait else .rejected;
}

/// An invoke's name: the bytes to the first quote, then ``>``; an offered name sends its header.
fn name(s: anytype, text: []const u8, out: *std.ArrayList(Value)) Allocator.Error!Next {
    const d = &s.dsml;
    const q = std.mem.indexOfScalarPos(u8, text, d.at, '"');
    if (has(text, d.from, d.at, q orelse text.len, d.sp.close)) return .rejected; // the block closed in the name
    const at = q orelse {
        d.at = text.len;
        return .wait;
    };
    d.at = at;
    if (at + 1 >= text.len) return .wait;
    if (text[at + 1] != '>') return .rejected;
    const written = reply_text.pyStrip(text[d.from..at]);
    d.name = s.known.get(try std.ascii.allocLowerString(s.a, written)) orelse return .rejected;
    try s.begin(d.name, out);
    d.sent += 1;
    d.at = at + 2;
    d.skipped_orphan = false;
    d.stage = .params;
    return .more;
}

/// Between parameters: the next whole parameter opener, or the invoke's closer.
fn params(s: anytype, text: []const u8, out: *std.ArrayList(Value)) Allocator.Error!Next {
    const d = &s.dsml;
    const i = word(text, &d.at) orelse return .wait;
    const close = tagAt(text, i, d.sp.invoke_close);
    if (close == .whole) {
        if (d.skipped_orphan and !s.args_open) return .rejected;
        try send(s, out, if (s.args_open) "}" else "{}");
        d.at = i + d.sp.invoke_close.len;
        d.stage = .invokes;
        return .more;
    }
    if (d.param_open) |p_open| {
        const param = tagAt(text, i, p_open);
        if (param == .whole) {
            d.from = i + p_open.len;
            d.at = d.from;
            d.stage = .key;
            return .more;
        }
        if (param == .part or close == .part) return .wait;
        switch (tool_dsml.abortedParamEnd(text, i, d.sp, p_open)) {
            .skip => |next| {
                d.skipped_orphan = true;
                d.at = next;
                return .more;
            },
            .wait => return .wait,
            .no => return .rejected,
        }
    }
    const primary = tagAt(text, i, d.sp.param_open);
    if (primary == .whole) {
        d.param_open = d.sp.param_open;
        d.param_close = d.sp.param_close;
        d.from = i + d.sp.param_open.len;
        d.at = d.from;
        d.stage = .key;
        return .more;
    }
    if (d.sp.alt_param_open) |alt_open| {
        const alt = tagAt(text, i, alt_open);
        if (alt == .whole) {
            d.param_open = alt_open;
            d.param_close = d.sp.alt_param_close.?;
            d.from = i + alt_open.len;
            d.at = d.from;
            d.stage = .key;
            return .more;
        }
        if (alt == .part) return .wait;
    }
    if (primary == .part or close == .part) return .wait;
    switch (tool_dsml.abortedParamEnd(text, i, d.sp, null)) {
        .skip => |next| {
            d.skipped_orphan = true;
            d.at = next;
            return .more;
        },
        .wait => return .wait,
        .no => return .rejected,
    }
}

/// A parameter's key: the bytes to the first quote, then its ``string`` flag; its JSON key goes out.
fn key(s: anytype, text: []const u8, out: *std.ArrayList(Value)) Allocator.Error!Next {
    const d = &s.dsml;
    const q = std.mem.indexOfScalarPos(u8, text, d.at, '"');
    const end = q orelse text.len;
    if (has(text, d.from, d.at, end, d.sp.invoke_close) or has(text, d.from, d.at, end, d.sp.close)) return .rejected;
    const at = q orelse {
        d.at = text.len;
        return .wait;
    };
    d.at = at;
    const flag = text[at..];
    const typed = std.mem.startsWith(u8, flag, json_flag);
    const is_string = std.mem.startsWith(u8, flag, string_flag);
    const inferred = !typed and !is_string and std.mem.startsWith(u8, flag, bare_flag);
    if (!typed and !is_string and !inferred) {
        return if (std.mem.startsWith(u8, string_flag, flag) or std.mem.startsWith(u8, json_flag, flag) or std.mem.startsWith(u8, bare_flag, flag)) .wait else .rejected;
    }
    const quoted = try json.quote(s.a, text[d.from..at], .{ .ascii = false });
    try send(s, out, try std.mem.concat(s.a, u8, &.{ if (s.args_open) "," else "{", quoted, if (typed or inferred) ":" else ":\"" }));
    s.args_open = true;
    d.typed = typed;
    d.inferred = inferred;
    d.from = at + (if (typed) json_flag.len else if (is_string) string_flag.len else bare_flag.len);
    d.at = d.from;
    d.value_sent = d.from;
    d.param_depth = 1;
    d.invoke_depth = 0;
    d.block_depth = 0;
    s.buffer.clearRetainingCapacity();
    d.stage = .value;
    return .more;
}

/// A parameter's value: a string's JSON bytes as they arrive, or a JSON value whole at its closer.
/// Balanced nested DSML markup of the same spelling stays literal value text.
fn value(s: anytype, text: []const u8, out: *std.ArrayList(Value)) Allocator.Error!Next {
    const d = &s.dsml;
    const p_open = d.param_open orelse d.sp.param_open;
    const p_close = d.param_close orelse d.sp.param_close;
    while (std.mem.indexOfScalarPos(u8, text, d.at, '<')) |lt| {
        const rest = text[lt..];
        if (std.mem.startsWith(u8, rest, p_close)) {
            d.param_depth -= 1;
            if (d.param_depth == 0) {
                try sendValue(s, text, lt, out);
                if (d.typed) {
                    // as ``tool_dsml.calls``: a ``string="false"`` value that is not JSON goes out as a string
                    switch (try json.parseText(s.a, s.buffer.items)) {
                        .ok => |v| {
                            if (!tool_params.finiteJson(s.buffer.items) or !tool_params.finiteDecoded(v)) return .invalid;
                            try send(s, out, try json.stringify(s.a, v, .{ .ascii = false, .compact = true }));
                        },
                        .err => try send(s, out, try json.quote(s.a, s.buffer.items, .{ .ascii = false })),
                    }
                } else if (d.inferred) {
                    switch (try json.parseText(s.a, s.buffer.items)) {
                        .ok => |v| {
                            if (!tool_params.finiteJson(s.buffer.items) or !tool_dsml.allFiniteFloats(v)) return .invalid;
                            try send(s, out, try json.stringify(s.a, v, .{ .ascii = false, .compact = true }));
                        },
                        .err => try send(s, out, try json.quote(s.a, s.buffer.items, .{ .ascii = false })),
                    }
                } else try send(s, out, "\"");
                d.at = lt + p_close.len;
                d.stage = .params;
                return .more;
            }
            d.at = lt + p_close.len;
            continue;
        }
        if (std.mem.startsWith(u8, p_close, rest)) {
            try sendValue(s, text, lt, out);
            d.at = lt;
            return .wait;
        }
        if (std.mem.startsWith(u8, rest, d.sp.invoke_close)) {
            if (d.invoke_depth == 0) return .rejected;
            d.invoke_depth -= 1;
            d.at = lt + d.sp.invoke_close.len;
            continue;
        }
        if (std.mem.startsWith(u8, d.sp.invoke_close, rest)) {
            try sendValue(s, text, lt, out);
            d.at = lt;
            return .wait;
        }
        if (std.mem.startsWith(u8, rest, d.sp.close)) {
            if (d.block_depth == 0) return .rejected;
            d.block_depth -= 1;
            d.at = lt + d.sp.close.len;
            continue;
        }
        if (std.mem.startsWith(u8, d.sp.close, rest)) {
            try sendValue(s, text, lt, out);
            d.at = lt;
            return .wait;
        }
        if (std.mem.startsWith(u8, rest, d.sp.open)) {
            d.block_depth += 1;
            d.at = lt + d.sp.open.len;
            continue;
        }
        if (std.mem.startsWith(u8, d.sp.open, rest)) {
            try sendValue(s, text, lt, out);
            d.at = lt;
            return .wait;
        }
        switch (tool_dsml.matchNestedInvokeOpen(text, lt, d.sp)) {
            .whole => |after| {
                d.invoke_depth += 1;
                d.at = after;
                continue;
            },
            .part => {
                try sendValue(s, text, lt, out);
                d.at = lt;
                return .wait;
            },
            .no => {},
        }
        switch (tool_dsml.matchNestedParamOpen(text, lt, p_open)) {
            .whole => |after| {
                d.param_depth += 1;
                d.at = after;
                continue;
            },
            .part => {
                try sendValue(s, text, lt, out);
                d.at = lt;
                return .wait;
            },
            .no => {},
        }
        d.at = lt + 1;
    }
    try sendValue(s, text, text.len, out);
    d.at = text.len;
    return .wait;
}

/// An arguments piece: out under the invoke's header, which went out before any key or value wrote one.
fn send(s: anytype, out: *std.ArrayList(Value), piece: []const u8) Allocator.Error!void {
    try out.append(s.a, try s.args(piece));
}

/// The value's bytes from ``value_sent`` to ``end``: escaped into the arguments, or into the buffer JSON decodes.
fn sendValue(s: anytype, text: []const u8, end: usize, out: *std.ArrayList(Value)) Allocator.Error!void {
    const d = &s.dsml;
    if (end <= d.value_sent) return;
    if (d.typed or d.inferred) try s.buffer.appendSlice(s.a, text[d.value_sent..end]) else try send(s, out, try s.esc(text[d.value_sent..end]));
    d.value_sent = end;
}

/// The first byte at or after ``at`` that is not whitespace, ``at`` moved to it; null while none is whole yet.
fn word(text: []const u8, at: *usize) ?usize {
    var i = at.*;
    defer at.* = i;
    while (i < text.len) {
        const n = reply_text.spaceAt(text, i);
        if (n > 0) {
            i += n;
            continue;
        }
        const full = if (text[i] < 0x80) 1 else std.unicode.utf8ByteSequenceLength(text[i]) catch 1;
        return if (i + full > text.len) null else i; // a cut sequence may still be whitespace
    }
    return null;
}

const Tag = enum { whole, part, no };

/// Whether ``text`` at ``i`` is ``tag`` whole, all of the text so far is its start, or neither.
fn tagAt(text: []const u8, i: usize, tag: []const u8) Tag {
    const rest = text[i..];
    if (std.mem.startsWith(u8, rest, tag)) return .whole;
    return if (rest.len < tag.len and std.mem.startsWith(u8, tag, rest)) .part else .no;
}

/// Whether ``tag`` lies whole in ``text[from..end]``, searched from ``at`` back by its length.
fn has(text: []const u8, from: usize, at: usize, end: usize, tag: []const u8) bool {
    const lo = @max(from, at -| (tag.len - 1));
    return lo < end and std.mem.indexOf(u8, text[lo..end], tag) != null;
}

/// How many bytes at the end of a value could begin one of the closers it watches for.
fn closerTail(written: []const u8, sp: *const tool_dsml.Spelling, param_close: []const u8) usize {
    var tail: usize = 0;
    for ([_][]const u8{ param_close, sp.invoke_close, sp.close }) |tag| tail = @max(tail, reply_text.partialTag(written, tag));
    return tail;
}
