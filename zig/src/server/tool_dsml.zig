//! DeepSeek's DSML tool-call blocks, ``<｜DSML｜tool_calls>``, V4.1's spaced ``<｜DSML｜ calls>``, and ``<｜DSML｜function_calls>``, as calls.
const std = @import("std");
const json = @import("json");
const reply_text = @import("reply_text.zig");
const Value = json.Value;
const tool_params = @import("tool_params.zig");
const Allocator = std.mem.Allocator;

pub const Error = error{ Invalid, OutOfMemory };
pub const Call = struct { name: []const u8, arguments: Value };

/// One spelling's tags: every one ``<｜DSML｜``, its separator, then its name.
pub const Spelling = struct {
    open: []const u8,
    close: []const u8,
    invoke_open: []const u8,
    invoke_close: []const u8,
    param_open: []const u8,
    param_close: []const u8,
    /// Optional alternate parameter tag spelling (used by ``function_calls``, which appears with spaced xgrammar or unspaced native parameter tags).
    alt_param_open: ?[]const u8 = null,
    alt_param_close: ?[]const u8 = null,
};

fn spelled(comptime block: [2][]const u8, comptime sep: []const u8) Spelling {
    const mark = "\u{ff5c}DSML\u{ff5c}" ++ sep;
    return .{
        .open = block[0],
        .close = block[1],
        .invoke_open = "<" ++ mark ++ "invoke name=\"",
        .invoke_close = "</" ++ mark ++ "invoke>",
        .param_open = "<" ++ mark ++ "parameter name=\"",
        .param_close = "</" ++ mark ++ "parameter>",
    };
}

/// Existing tool_calls and spaced calls, followed by the structural grammar's function_calls envelope.
pub const spellings = [_]Spelling{ spelled(reply_text.calls[2], ""), spelled(reply_text.calls[4], " "), grammarSpelling() };

/// xgrammar deepseek_v4_1_xml writes spaced parameter tags inside unspaced invokes, while native DeepSeek writes unspaced parameter tags.
fn grammarSpelling() Spelling {
    var sp = spelled(reply_text.calls[5], "");
    const parameters = spelled(reply_text.calls[5], " ");
    sp.alt_param_open = sp.param_open;
    sp.alt_param_close = sp.param_close;
    sp.param_open = parameters.param_open;
    sp.param_close = parameters.param_close;
    return sp;
}

/// The longest opener: a search resumed this far back finds one the last search saw only part of.
pub const open_max = @max(@max(spellings[0].open.len, spellings[1].open.len), spellings[2].open.len);

pub const Opener = struct { at: usize, spelling: *const Spelling };

/// The first block opener of either spelling at or after ``from``.
pub fn findOpen(text: []const u8, from: usize) ?Opener {
    var first: ?Opener = null;
    for (&spellings) |*sp| if (@import("tool_scan_work.zig").find(text, from, sp.open, false)) |at| {
        if (first == null or at < first.?.at) first = .{ .at = at, .spelling = sp };
    };
    return first;
}

/// Result of matching a nested DSML opener tag inside a parameter value.
pub const NestedMatch = union(enum) { whole: usize, part, no };

const string_flag = "\" string=\"true\">";
const json_flag = "\" string=\"false\">";
const bare_flag = "\">";
const esc_string_flag = "\\\" string=\\\"true\\\">";
const esc_json_flag = "\\\" string=\\\"false\\\">";
const esc_bare_flag = "\\\">";

/// Matches a complete nested ``<...invoke name="...">`` (or JSON-escaped ``name=\"...\">``) at ``lt``.
/// A malformed header without its closing ``>`` (such as ``<｜DSML｜invoke name="probe"``) returns ``.no``.
pub fn matchNestedInvokeOpen(text: []const u8, lt: usize, sp: *const Spelling) NestedMatch {
    const rest = text[lt..];
    const base = sp.invoke_open[0 .. sp.invoke_open.len - 1]; // up to `name=`
    if (!std.mem.startsWith(u8, rest, base)) {
        return if (std.mem.startsWith(u8, base, rest)) .part else .no;
    }
    var i = lt + base.len;
    if (i >= text.len) return .part;
    const escaped = text[i] == '\\';
    if (escaped) {
        i += 1;
        if (i >= text.len) return .part;
    }
    if (text[i] != '"') return .no;
    i += 1;
    while (i < text.len) : (i += 1) {
        const c = text[i];
        if (c == '\n' or c == '\r' or c == '<' or c == '>') return .no;
        if (escaped) {
            if (c == '\\') {
                if (i + 1 >= text.len) return .part;
                if (text[i + 1] == '"') {
                    if (i + 2 >= text.len) return .part;
                    return if (text[i + 2] == '>') .{ .whole = i + 3 } else .no;
                }
                i += 1;
                continue;
            }
            if (c == '"') return .no;
        } else if (c == '"') {
            if (i + 1 >= text.len) return .part;
            return if (text[i + 1] == '>') .{ .whole = i + 2 } else .no;
        }
    }
    return .part;
}

/// Matches a complete nested ``<...parameter name="..." ...>`` (or JSON-escaped equivalent) at ``lt``.
pub fn matchNestedParamOpen(text: []const u8, lt: usize, param_open: []const u8) NestedMatch {
    const rest = text[lt..];
    const base = param_open[0 .. param_open.len - 1]; // up to `name=`
    if (!std.mem.startsWith(u8, rest, base)) {
        return if (std.mem.startsWith(u8, base, rest)) .part else .no;
    }
    var i = lt + base.len;
    if (i >= text.len) return .part;
    const escaped = text[i] == '\\';
    if (escaped) {
        i += 1;
        if (i >= text.len) return .part;
    }
    if (text[i] != '"') return .no;
    i += 1;
    while (i < text.len) : (i += 1) {
        const c = text[i];
        if (c == '\n' or c == '\r' or c == '<' or c == '>') return .no;
        if (escaped) {
            if (c == '\\') {
                if (i + 1 >= text.len) return .part;
                if (text[i + 1] == '"') {
                    const flag = text[i..];
                    inline for (.{ esc_string_flag, esc_json_flag, esc_bare_flag }) |f| {
                        if (std.mem.startsWith(u8, flag, f)) return .{ .whole = i + f.len };
                    }
                    inline for (.{ esc_string_flag, esc_json_flag, esc_bare_flag }) |f| {
                        if (std.mem.startsWith(u8, f, flag)) return .part;
                    }
                    return .no;
                }
                i += 1;
                continue;
            }
            if (c == '"') return .no;
        } else if (c == '"') {
            const flag = text[i..];
            inline for (.{ string_flag, json_flag, bare_flag }) |f| {
                if (std.mem.startsWith(u8, flag, f)) return .{ .whole = i + f.len };
            }
            inline for (.{ string_flag, json_flag, bare_flag }) |f| {
                if (std.mem.startsWith(u8, f, flag)) return .part;
            }
            return .no;
        }
    }
    return .part;
}

const ScanResult = union(enum) { closed: usize, incomplete, malformed };

/// Scans a parameter value starting at ``start`` until its balanced closing ``param_close``.
/// Balanced nested DSML blocks, invokes, and parameters inside the value stay literal text.
pub fn scanParamValue(text: []const u8, start: usize, sp: *const Spelling, param_open: []const u8, param_close: []const u8) ScanResult {
    var param_depth: usize = 1;
    var invoke_depth: usize = 0;
    var block_depth: usize = 0;
    var at = start;
    while (std.mem.indexOfScalarPos(u8, text, at, '<')) |lt| {
        const rest = text[lt..];
        if (std.mem.startsWith(u8, rest, param_close)) {
            param_depth -= 1;
            if (param_depth == 0) return .{ .closed = lt };
            at = lt + param_close.len;
            continue;
        }
        if (std.mem.startsWith(u8, rest, sp.invoke_close)) {
            if (invoke_depth == 0) return .malformed;
            invoke_depth -= 1;
            at = lt + sp.invoke_close.len;
            continue;
        }
        if (std.mem.startsWith(u8, rest, sp.close)) {
            if (block_depth == 0) return .malformed;
            block_depth -= 1;
            at = lt + sp.close.len;
            continue;
        }
        if (std.mem.startsWith(u8, rest, sp.open)) {
            block_depth += 1;
            at = lt + sp.open.len;
            continue;
        }
        switch (matchNestedInvokeOpen(text, lt, sp)) {
            .whole => |after| {
                invoke_depth += 1;
                at = after;
                continue;
            },
            .part, .no => {},
        }
        switch (matchNestedParamOpen(text, lt, param_open)) {
            .whole => |after| {
                param_depth += 1;
                at = after;
                continue;
            },
            .part, .no => {},
        }
        at = lt + 1;
    }
    return .incomplete;
}

fn skipSpace(text: []const u8, from: usize) usize {
    var i = from;
    while (i < text.len) {
        const n = reply_text.spaceAt(text, i);
        if (n == 0) break;
        i += n;
    }
    return i;
}

pub const Aborted = union(enum) { no, wait, skip: usize };

fn abortedParamEndOpen(text: []const u8, i: usize, param_open: []const u8) Aborted {
    if (param_open.len < 3) return .no;
    const prefix = param_open[0 .. param_open.len - 2]; // strips trailing `="`
    const rest = text[i..];
    if (!std.mem.startsWith(u8, rest, prefix)) return .no;
    if (std.mem.startsWith(u8, rest, param_open)) return .no;
    const after = prefix.len;
    if (after >= rest.len) return .wait;
    if (rest[after] == '=' or rest[after] == '"') return .no;
    const lim = @min(rest.len, after + 64);
    for (rest[after..lim], after..) |c, off| {
        if (c == '>') return .{ .skip = i + off + 1 };
        if (c == '=' or c == '"' or c == '\n' or c == '\r') return .no;
    }
    return if (rest.len < after + 64) .wait else .no;
}

/// Detects a self-aborted orphan parameter opener like `<｜DSML｜ parameter name<|/dev/null>` (no `="`).
pub fn abortedParamEnd(text: []const u8, i: usize, sp: *const Spelling, locked: ?[]const u8) Aborted {
    if (locked) |open| return abortedParamEndOpen(text, i, open);
    switch (abortedParamEndOpen(text, i, sp.param_open)) {
        .no => {},
        else => |r| return r,
    }
    if (sp.alt_param_open) |alt| return abortedParamEndOpen(text, i, alt);
    return .no;
}

const ParamPair = struct { open: []const u8, close: []const u8 };

fn matchParamOpen(rest: []const u8, sp: *const Spelling, chosen: *?ParamPair) enum { matched, part, no } {
    if (chosen.*) |p| {
        if (std.mem.startsWith(u8, rest, p.open)) return .matched;
        return if (std.mem.startsWith(u8, p.open, rest)) .part else .no;
    }
    if (std.mem.startsWith(u8, rest, sp.param_open)) {
        chosen.* = .{ .open = sp.param_open, .close = sp.param_close };
        return .matched;
    }
    if (sp.alt_param_open) |alt| {
        if (std.mem.startsWith(u8, rest, alt)) {
            chosen.* = .{ .open = alt, .close = sp.alt_param_close.? };
            return .matched;
        }
        if (std.mem.startsWith(u8, alt, rest)) return .part;
    }
    return if (std.mem.startsWith(u8, sp.param_open, rest)) .part else .no;
}

/// Structurally scans a DSML block from ``after_open`` to its matching outer ``sp.close``.
fn scanBlock(text: []const u8, after_open: usize, sp: *const Spelling) ScanResult {
    var pos = after_open;
    var invokes_seen: usize = 0;
    var chosen: ?ParamPair = if (sp.alt_param_open == null) .{ .open = sp.param_open, .close = sp.param_close } else null;
    while (true) {
        pos = skipSpace(text, pos);
        if (pos >= text.len) return .incomplete;
        const rest = text[pos..];
        if (std.mem.startsWith(u8, rest, sp.close)) {
            if (invokes_seen == 0) return .malformed;
            return .{ .closed = pos + sp.close.len };
        }
        if (std.mem.startsWith(u8, rest, sp.invoke_open)) {
            const name_start = pos + sp.invoke_open.len;
            const q = std.mem.indexOfScalarPos(u8, text, name_start, '"') orelse {
                return if (std.mem.indexOf(u8, text[name_start..], sp.close) != null) .malformed else .incomplete;
            };
            if (std.mem.indexOf(u8, text[name_start..q], sp.close) != null) return .malformed;
            if (q + 1 >= text.len) return .incomplete;
            if (text[q + 1] != '>') return .malformed;
            pos = q + 2;
            invokes_seen += 1;
            var skipped_orphan = false;
            var params_seen: usize = 0;
            while (true) {
                pos = skipSpace(text, pos);
                if (pos >= text.len) return .incomplete;
                const prest = text[pos..];
                if (std.mem.startsWith(u8, prest, sp.invoke_close)) {
                    if (skipped_orphan and params_seen == 0) return .malformed;
                    pos += sp.invoke_close.len;
                    break;
                }
                switch (matchParamOpen(prest, sp, &chosen)) {
                    .matched => params_seen += 1,
                    .part => return .incomplete,
                    .no => {
                        const locked = if (chosen) |cp| cp.open else null;
                        switch (abortedParamEnd(text, pos, sp, locked)) {
                            .skip => |next| {
                                skipped_orphan = true;
                                pos = next;
                                continue;
                            },
                            .wait => return .incomplete,
                            .no => return if (std.mem.startsWith(u8, sp.invoke_close, prest)) .incomplete else .malformed,
                        }
                    },
                }
                const pair = chosen.?;
                const ns = pos + pair.open.len;
                const nq = std.mem.indexOfScalarPos(u8, text, ns, '"') orelse {
                    if (std.mem.indexOf(u8, text[ns..], sp.invoke_close) != null or std.mem.indexOf(u8, text[ns..], sp.close) != null) return .malformed;
                    return .incomplete;
                };
                if (std.mem.indexOf(u8, text[ns..nq], sp.invoke_close) != null or std.mem.indexOf(u8, text[ns..nq], sp.close) != null) return .malformed;
                const flag = text[nq..];
                const flag_len: usize = if (std.mem.startsWith(u8, flag, string_flag))
                    string_flag.len
                else if (std.mem.startsWith(u8, flag, json_flag))
                    json_flag.len
                else if (std.mem.startsWith(u8, flag, bare_flag))
                    bare_flag.len
                else if (std.mem.startsWith(u8, string_flag, flag) or std.mem.startsWith(u8, json_flag, flag) or std.mem.startsWith(u8, bare_flag, flag))
                    return .incomplete
                else
                    return .malformed;
                const v_start = nq + flag_len;
                switch (scanParamValue(text, v_start, sp, pair.open, pair.close)) {
                    .closed => |pe| pos = pe + pair.close.len,
                    .incomplete => return .incomplete,
                    .malformed => return .malformed,
                }
            }
            continue;
        }
        if (std.mem.startsWith(u8, sp.invoke_open, rest) or std.mem.startsWith(u8, sp.close, rest)) return .incomplete;
        return .malformed;
    }
}

/// Where the block ``o`` opens ends, past its own spelling's closer; null while it is not closed.
pub fn blockEnd(text: []const u8, o: Opener) ?usize {
    const after = o.at + o.spelling.open.len;
    return switch (scanBlock(text, after, o.spelling)) {
        .closed => |end| end,
        .incomplete => null,
        .malformed => (find(text, o.spelling.close, after) orelse return null) + o.spelling.close.len,
    };
}

/// The spelling whose block opener ``text`` starts with.
pub fn openedBy(text: []const u8) ?*const Spelling {
    for (&spellings) |*sp| if (std.mem.startsWith(u8, text, sp.open)) return sp;
    return null;
}

pub const Block = struct { inner: []const u8, spelling: *const Spelling };

/// ``payload`` as one whole block, its spelling's opener and closer around it; null for any other payload.
pub fn whole(payload: []const u8) ?Block {
    const sp = openedBy(payload) orelse return null;
    if (payload.len < sp.open.len + sp.close.len or !std.mem.endsWith(u8, payload, sp.close)) return null;
    return .{ .inner = payload[sp.open.len .. payload.len - sp.close.len], .spelling = sp };
}

fn find(hay: []const u8, needle: []const u8, from: usize) ?usize {
    if (from > hay.len) return null;
    return std.mem.indexOfPos(u8, hay, from, needle);
}

/// Strict finiteness check for inferred JSON values: rejects NaN and +/-Infinity (including numeric overflow like 1e400).
pub fn allFiniteFloats(v: Value) bool {
    return switch (v) {
        .float => |f| std.math.isFinite(f),
        .array => |items| for (items) |item| {
            if (!allFiniteFloats(item)) break false;
        } else true,
        .object => |obj| for (obj.values()) |item| {
            if (!allFiniteFloats(item)) break false;
        } else true,
        else => true,
    };
}

const ParamKind = enum { string, typed, inferred };

/// Every invoke of a block's inside in spelling ``sp``, or Invalid when any invoke or outer markup is malformed.
pub fn calls(a: Allocator, block: []const u8, sp: *const Spelling) Error![]Call {
    var out: std.ArrayList(Call) = .empty;
    var pos: usize = 0;
    var chosen: ?ParamPair = if (sp.alt_param_open == null) .{ .open = sp.param_open, .close = sp.param_close } else null;
    while (true) {
        pos = skipSpace(block, pos);
        if (pos >= block.len) break;
        if (!std.mem.startsWith(u8, block[pos..], sp.invoke_open)) return error.Invalid;
        const name_start = pos + sp.invoke_open.len;
        const q = std.mem.indexOfScalarPos(u8, block, name_start, '"') orelse return error.Invalid;
        if (!std.mem.startsWith(u8, block[q..], "\">")) return error.Invalid;
        const invoke_name = reply_text.pyStrip(block[name_start..q]);
        pos = q + 2;
        const arguments = try json.newObject(a);
        var skipped_orphan = false;
        while (true) {
            pos = skipSpace(block, pos);
            if (pos >= block.len) return error.Invalid;
            const rest = block[pos..];
            if (std.mem.startsWith(u8, rest, sp.invoke_close)) {
                if (skipped_orphan and arguments.count() == 0) return error.Invalid;
                pos += sp.invoke_close.len;
                break;
            }
            if (matchParamOpen(rest, sp, &chosen) != .matched) {
                const locked = if (chosen) |cp| cp.open else null;
                switch (abortedParamEnd(block, pos, sp, locked)) {
                    .skip => |next| {
                        skipped_orphan = true;
                        pos = next;
                        continue;
                    },
                    else => return error.Invalid,
                }
            }
            const pair = chosen.?;
            const ns = pos + pair.open.len;
            const nq = std.mem.indexOfScalarPos(u8, block, ns, '"') orelse return error.Invalid;
            if (std.mem.indexOf(u8, block[ns..nq], sp.invoke_close) != null or std.mem.indexOf(u8, block[ns..nq], sp.close) != null) return error.Invalid;
            const flag = block[nq..];
            const kind: ParamKind = if (std.mem.startsWith(u8, flag, string_flag))
                .string
            else if (std.mem.startsWith(u8, flag, json_flag))
                .typed
            else if (std.mem.startsWith(u8, flag, bare_flag))
                .inferred
            else
                return error.Invalid;
            const flag_len: usize = switch (kind) {
                .string => string_flag.len,
                .typed => json_flag.len,
                .inferred => bare_flag.len,
            };
            const v_start = nq + flag_len;
            const pe = switch (scanParamValue(block, v_start, sp, pair.open, pair.close)) {
                .closed => |end| end,
                .incomplete, .malformed => return error.Invalid,
            };
            const value = block[v_start..pe];
            pos = pe + pair.close.len;
            switch (kind) {
                .string => try arguments.put(a, block[ns..nq], .{ .string = value }),
                // V4.1 marks plain strings ``string="false"`` too (``256M``): text that is not JSON is that string
                .typed => switch (try json.parseText(a, value)) {
                    .ok => |v| {
                        if (!tool_params.finiteJson(value) or !tool_params.finiteDecoded(v)) return error.Invalid;
                        try arguments.put(a, block[ns..nq], v);
                    },
                    .err => try arguments.put(a, block[ns..nq], .{ .string = value }),
                },
                .inferred => switch (try json.parseText(a, value)) {
                    .ok => |v| {
                        if (!tool_params.finiteJson(value) or !allFiniteFloats(v)) return error.Invalid;
                        try arguments.put(a, block[ns..nq], v);
                    },
                    .err => try arguments.put(a, block[ns..nq], .{ .string = value }),
                },
            }
        }
        try out.append(a, .{ .name = invoke_name, .arguments = .{ .object = arguments } });
    }
    if (out.items.len == 0) return error.Invalid;
    return out.items;
}
