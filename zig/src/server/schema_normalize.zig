//! JSON Schema normalization for xgrammar: unanchored pattern search and required-first property ordering.
const std = @import("std");
const json = @import("json");
const Value = json.Value;
const Allocator = std.mem.Allocator;

/// Normalizes a JSON Schema for xgrammar: rewrites unanchored string `pattern` to search semantics
/// and places `required` object properties before optional ones (preserving relative order).
pub fn normalizeSchema(a: Allocator, value: Value) Allocator.Error!Value {
    return normalizeNode(a, value, 0, false, false);
}

/// Like `normalizeSchema`, but for XML-style tool parameters (`deepseek_v4_1_xml`, `qwen_xml`, etc.):
/// top-level string properties are emitted unquoted before `</...>`, so unanchored `pattern` search
/// uses `[^<]*` instead of `.*` to prevent swallowing closing XML parameter tags.
pub fn normalizeXmlToolSchema(a: Allocator, value: Value) Allocator.Error!Value {
    return normalizeNode(a, value, 0, true, false);
}

fn normalizeNode(a: Allocator, value: Value, depth: usize, xml_root: bool, xml_str: bool) Allocator.Error!Value {
    if (depth > 64) return value;
    if (value == .array) {
        const out = try a.alloc(Value, value.array.len);
        for (value.array, out) |item, *dst| dst.* = try normalizeNode(a, item, depth + 1, false, false);
        return .{ .array = out };
    }
    if (value != .object) return value;
    const req = value.get("required");
    const out = try json.newObject(a);
    for (value.object.keys(), value.object.values()) |k, v| {
        if (std.mem.eql(u8, k, "properties") and v == .object) {
            try out.put(a, k, .{ .object = try normalizeProperties(a, v.object, req, depth + 1, xml_root and depth == 0) });
        } else if (std.mem.eql(u8, k, "pattern") and v == .string) {
            try out.put(a, k, .{ .string = try searchPatternWith(a, v.string, xml_str) });
        } else if ((std.mem.eql(u8, k, "$defs") or std.mem.eql(u8, k, "definitions") or
            std.mem.eql(u8, k, "patternProperties") or std.mem.eql(u8, k, "dependentSchemas")) and v == .object)
        {
            const map = try json.newObject(a);
            for (v.object.keys(), v.object.values()) |dk, dv| try map.put(a, dk, try normalizeNode(a, dv, depth + 1, false, false));
            try out.put(a, k, .{ .object = map });
        } else if (std.mem.eql(u8, k, "items") or std.mem.eql(u8, k, "additionalProperties") or
            std.mem.eql(u8, k, "additionalItems") or std.mem.eql(u8, k, "contains") or
            std.mem.eql(u8, k, "propertyNames") or std.mem.eql(u8, k, "not") or
            std.mem.eql(u8, k, "if") or std.mem.eql(u8, k, "then") or std.mem.eql(u8, k, "else") or
            std.mem.eql(u8, k, "prefixItems") or std.mem.eql(u8, k, "anyOf") or
            std.mem.eql(u8, k, "oneOf") or std.mem.eql(u8, k, "allOf"))
        {
            try out.put(a, k, try normalizeNode(a, v, depth + 1, false, false));
        } else {
            try out.put(a, k, v);
        }
    }
    return .{ .object = out };
}

fn isRequired(req: ?Value, key: []const u8) bool {
    const r = req orelse return false;
    if (r != .array) return false;
    for (r.array) |item| if (item == .string and std.mem.eql(u8, item.string, key)) return true;
    return false;
}

fn normalizeProperties(a: Allocator, props: *json.Object, req: ?Value, depth: usize, xml_props: bool) Allocator.Error!*json.Object {
    const out = try json.newObject(a);
    // Required properties first (preserving relative order), then optional properties (preserving relative order).
    for (props.keys(), props.values()) |k, v| {
        if (isRequired(req, k)) try out.put(a, k, try normalizeNode(a, v, depth, false, xml_props));
    }
    for (props.keys(), props.values()) |k, v| {
        if (!isRequired(req, k)) try out.put(a, k, try normalizeNode(a, v, depth, false, xml_props));
    }
    return out;
}

fn isUnescapedEndAnchor(b: []const u8) bool {
    if (b.len == 0 or b[b.len - 1] != '$') return false;
    var slashes: usize = 0;
    var i = b.len - 1;
    while (i > 0 and b[i - 1] == '\\') : (i -= 1) slashes += 1;
    return (slashes % 2) == 0;
}

/// Converts a JSON Schema `pattern` (search semantics) into an xgrammar full-match regex.
pub fn searchPattern(a: Allocator, pat: []const u8) Allocator.Error![]const u8 {
    return searchPatternWith(a, pat, false);
}

pub fn searchPatternWith(a: Allocator, pat: []const u8, xml_str: bool) Allocator.Error![]const u8 {
    const wild: []const u8 = if (xml_str) "[^<]*" else ".*";
    if (pat.len == 0) return if (xml_str) "^[^<]*$" else "^.*$";
    var branches: std.ArrayList([]const u8) = .empty;
    var start: usize = 0;
    var depth: usize = 0;
    var in_class = false;
    var escaped = false;
    for (pat, 0..) |ch, i| {
        if (escaped) {
            escaped = false;
            continue;
        }
        if (ch == '\\') {
            escaped = true;
            continue;
        }
        if (in_class) {
            if (ch == ']') in_class = false;
            continue;
        }
        if (ch == '[') {
            in_class = true;
        } else if (ch == '(') {
            depth += 1;
        } else if (ch == ')') {
            depth -|= 1;
        } else if (ch == '|' and depth == 0) {
            try branches.append(a, pat[start..i]);
            start = i + 1;
        }
    }
    try branches.append(a, pat[start..]);
    if (branches.items.len == 1 and pat[0] == '^' and isUnescapedEndAnchor(pat)) return pat;
    var buf: std.ArrayList(u8) = .empty;
    try buf.append(a, '^');
    if (branches.items.len > 1) try buf.appendSlice(a, "(?:");
    for (branches.items, 0..) |raw, idx| {
        if (idx > 0) try buf.append(a, '|');
        var b = raw;
        const anchored_start = b.len > 0 and b[0] == '^';
        if (anchored_start) b = b[1..];
        const anchored_end = isUnescapedEndAnchor(b);
        if (anchored_end) b = b[0 .. b.len - 1];
        if (b.len == 0) {
            if (!anchored_start or !anchored_end) try buf.appendSlice(a, wild);
            continue;
        }
        if (!anchored_start) try buf.appendSlice(a, wild);
        if (!anchored_start or !anchored_end) {
            try buf.appendSlice(a, "(?:");
            try buf.appendSlice(a, b);
            try buf.append(a, ')');
        } else {
            try buf.appendSlice(a, b);
        }
        if (!anchored_end) try buf.appendSlice(a, wild);
    }
    if (branches.items.len > 1) try buf.append(a, ')');
    try buf.append(a, '$');
    return buf.items;
}

test "searchPattern rewrites unanchored JSON Schema patterns to full-match search and stays idempotent" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_]struct { in: []const u8, want: []const u8 }{
        .{ .in = "\\S", .want = "^.*(?:\\S).*$" },
        .{ .in = "^[a-z]+$", .want = "^[a-z]+$" },
        .{ .in = "^foo", .want = "^(?:foo).*$" },
        .{ .in = "bar$", .want = "^.*(?:bar)$" },
        .{ .in = "^a|b$", .want = "^(?:(?:a).*|.*(?:b))$" },
        .{ .in = "foo\\$", .want = "^.*(?:foo\\$).*$" },
        .{ .in = "foo\\\\$", .want = "^.*(?:foo\\\\)$" },
        .{ .in = "", .want = "^.*$" },
    };
    for (cases) |c| {
        const once = try searchPattern(a, c.in);
        try std.testing.expectEqualStrings(c.want, once);
        const twice = try searchPattern(a, once);
        try std.testing.expectEqualStrings(once, twice);
    }
}

test "normalizeSchema puts required properties before optional ones and preserves property named pattern" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const raw = (try json.parse(a,
        \\{"type":"object","properties":{"description":{"type":"string","pattern":"\\S"},"pattern":{"type":"string"},"id":{"type":"integer"}},"required":["id"]}
    )).ok;
    const norm = try normalizeSchema(a, raw);
    const props = norm.get("properties").?.object;
    const keys = props.keys();
    try std.testing.expectEqual(@as(usize, 3), keys.len);
    try std.testing.expectEqualStrings("id", keys[0]);
    try std.testing.expectEqualStrings("description", keys[1]);
    try std.testing.expectEqualStrings("pattern", keys[2]);
    try std.testing.expectEqualStrings("^.*(?:\\S).*$", props.get("description").?.strField("pattern").?);
    try std.testing.expectEqualStrings("string", props.get("pattern").?.strField("type").?);
}
