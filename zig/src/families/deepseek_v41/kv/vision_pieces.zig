//! An image prompt's rows and session identity, the same in one prefill and in pieces (TF_DSV41_PREFILL_PIECES=1).
//!
//! The model reads an image row as `vbase + r`: row r of the prompt's one vision row table (every image's rows in
//! prompt order), so a piece of any rows reads its image rows from that table at the same index as a whole prefill.
//! The session store keys an image row by its picture's content (0081: the request's cache key word, moved above the
//! text vocabulary); text rows stay their ids. Without a full-length key the store sees only the text before the
//! first image (0076): nothing past it is looked up or saved, since the committed image ids name rows, not pictures.
//! target.zig holds one `Plan` per slot from `begin` to `finish` or release; sessions_gpu.zig commits by `commitWord`.

const std = @import("std");
const sessions = @import("sessions");
const marks = @import("marks.zig");

/// image_opts.VBASE: a model id at or above it is the image row `id - vbase` of the prompt's vision row table.
pub const vbase: u32 = 1 << 24;
/// A session key word of an image row (0081): above the text vocabulary and the image ids, below the sign bit.
pub const image_word: u32 = 0x4000_0000;

/// The session store's word for a request cache-key word (a picture's word has the top bit; the store's are i32).
pub fn sessWord(w: u32) !u32 {
    const out = if (w & 0x8000_0000 != 0) image_word | (w & 0x3fff_ffff) else w;
    if (out > std.math.maxInt(i32)) return error.BadSessionKey;
    return out;
}

/// The session store's key words for a request's cache key (one word a prompt row).
pub fn sessKey(a: std.mem.Allocator, key: []const u32) ![]u32 {
    const out = try a.alloc(u32, key.len);
    errdefer a.free(out);
    for (out, key) |*o, w| o.* = try sessWord(w);
    return out;
}

/// Whether a request's cache key is a salted one (TF_DSV41_CACHE_SALT; core/cache_salt_key.zig): its first word has the
/// top bit, which no prompt's first row has without a salt.
pub fn saltedKey(key: []const u32) bool {
    return key.len > 0 and key[0] & 0x8000_0000 != 0;
}

/// The prompt as the model reads it: each image's placeholder rows its rows of the vision row table.
pub fn modelIds(a: std.mem.Allocator, ids: []const u32, images: anytype) ![]u32 {
    const out = try a.dupe(u32, ids);
    errdefer a.free(out);
    var row_off: u32 = 0;
    for (images) |im| {
        if (@as(u64, im.at) + im.tokens > out.len) return error.BadImageSpan;
        for (0..im.tokens) |k| out[im.at + k] = vbase + row_off + @as(u32, @intCast(k));
        row_off += im.tokens;
    }
    return out;
}

/// The word a slot's history keeps for prompt row `at` (Sessions.commitAt): inside its key the key word, past it the id.
pub fn commitWord(key: []const u32, at: usize, id: u32) u32 {
    return if (at < key.len) key[at] else id;
}

/// Each image's rows [at, at + tokens), in prompt order (owned), checked against a prompt of `n` rows.
pub fn spansOf(a: std.mem.Allocator, images: anytype, n: usize) ![][2]u64 {
    const out = try a.alloc([2]u64, images.len);
    errdefer a.free(out);
    for (images, out) |im, *sp| {
        if (@as(u64, im.at) + im.tokens > n) return error.BadImageSpan;
        sp.* = .{ im.at, @as(u64, im.at) + im.tokens };
    }
    return out;
}

/// The first row of the image in `spans` whose rows hold `end` strictly inside (start < end < its end), or null.
/// An entry cut there would hold that image's first rows only: a row's key word keeps ~30 bits of its picture
/// (sessWord), so two pictures can share it, and a later prompt with another picture would resume the first one's
/// rows (the store compares words, never the whole picture). A cut at an image's end holds all its rows.
pub fn insideOf(spans: []const [2]u64, end: u64) ?u64 {
    for (spans) |sp| if (sp[0] < end and end < sp[1]) return sp[0];
    return null;
}

/// A cut moved out of any image it falls inside: to the `grid` row at or before that image's start (again, if
/// that lands in an earlier image). Outside every image: the cut itself.
pub fn backOf(spans: []const [2]u64, cut: u64, grid: u64) u64 {
    var c = cut;
    while (insideOf(spans, c)) |s| c = s / grid * grid;
    return c;
}

/// The longest stored entry of `tag` that strictly prefixes `ids` and ends outside every image of `spans` (the
/// current prompt's), null: none. The store matches words only, so an entry ending strictly inside an image
/// (`insideOf`) may hold another picture's first rows whoever wrote it (the whole prefill, an older build): it is
/// passed over for the longest entry ending at or before that image's start. The miss account keeps the full
/// lookup's `shared`, its `resumed` the hit returned.
pub fn findOutside(store: *sessions.Store, tag: u32, ids: []const i32, spans: []const [2]u64) !?sessions.store.Hit {
    var len = ids.len;
    var first: ?sessions.store.Miss = null;
    const hit: ?sessions.store.Hit = while (true) {
        const h = (try store.find(tag, ids[0..len])) orelse break null;
        if (h.pos >= len) break null;
        const start = insideOf(spans, h.pos) orelse break h;
        if (first == null) first = store.last;
        len = @intCast(start + 1); // entries ending at the image's start or before it
    };
    if (first) |m| store.last = .{
        .reason = if (m.reason == .none) .between_marks else m.reason,
        .shared = m.shared,
        .resumed = if (hit) |h| @intCast(h.pos) else 0,
    };
    return hit;
}

/// A prompt's rows and session identity (owned; `deinit`).
pub const Plan = struct {
    /// the rows the model reads (null: no image, the prompt's ids)
    model: ?[]u32 = null,
    /// the session key words (null: the committed ids are the key)
    key: ?[]u32 = null,
    /// the first image row (the prompt's length without one) and the row after the last image
    text_end: u64 = 0,
    img_end: u64 = 0,
    /// each image's rows [at, at + tokens), in prompt order (owned)
    spans: []const [2]u64 = &.{},
    /// TF_DSV41_SESSION_MARKS (0090) in pieces: the extra snapshot rows, ascending; the planner's own save apart, or
    /// in its place when that falls inside an image (`setMarks`)
    cuts: [marks.max_cuts]u64 = undefined,
    n_cuts: usize = 0,

    pub const Options = struct {
        /// a session store is open
        sessions: bool = true,
        /// own prefill with the verify tail (the served shape 0081 keys)
        served: bool = true,
        /// build the model ids (the round planner's lookup needs only the key)
        model: bool = true,
    };

    pub fn init(a: std.mem.Allocator, ids: []const u32, images: anytype, request_key: []const u32, o: Options) !Plan {
        var p: Plan = .{ .text_end = ids.len };
        errdefer p.deinit(a);
        if (images.len == 0) {
            // a salted text prompt (TF_DSV41_CACHE_SALT): its states under its salt's words, never under its ids
            if (o.sessions and saltedKey(request_key)) {
                if (!o.served or request_key.len != ids.len) return error.BadSessionKey;
                p.key = try sessKey(a, request_key);
            }
            return p;
        }
        p.spans = try spansOf(a, images, ids.len);
        for (p.spans) |sp| {
            p.text_end = @min(p.text_end, sp[0]);
            p.img_end = @max(p.img_end, sp[1]);
        }
        if (o.model) p.model = try modelIds(a, ids, images);
        if (o.sessions and o.served and request_key.len == ids.len) p.key = try sessKey(a, request_key);
        return p;
    }

    pub fn deinit(p: *Plan, a: std.mem.Allocator) void {
        if (p.model) |m| a.free(m);
        if (p.key) |k| a.free(k);
        if (p.spans.len > 0) a.free(p.spans);
        p.* = .{};
    }

    fn hasImages(p: *const Plan) bool {
        return p.img_end > 0;
    }

    /// The ids the store looks up: the key, the text before the first image (an image prompt without one), the prompt.
    pub fn probe(p: *const Plan, ids: []const u32) []const u32 {
        if (p.key) |k| return k;
        return if (p.hasImages()) ids[0..@intCast(p.text_end)] else ids;
    }

    /// Whether a snapshot of rows [0, end) may be saved: only rows the key names (an image's by its picture), and
    /// never part of an image. Every snapshot in pieces asks it (marks, the planner's save, a leaving prompt's rows).
    pub fn keeps(p: *const Plan, end: u64) bool {
        if (p.inside(end) != null) return false;
        return p.key != null or !p.hasImages() or end <= p.text_end;
    }

    /// The first row of the image whose rows hold `end` strictly inside, or null (`insideOf`).
    pub fn inside(p: *const Plan, end: u64) ?u64 {
        return insideOf(p.spans, end);
    }

    /// A cut moved out of any image it falls inside (`backOf`).
    pub fn back(p: *const Plan, cut: u64, grid: u64) u64 {
        return backOf(p.spans, cut, grid);
    }

    /// The planner's save point as kept: `final` where `keeps` allows it, else moved before its image when that
    /// is past `at`, at least `min` and kept; null: no save.
    fn keptFinal(p: *const Plan, at: u64, final: ?u64, r: marks.Rules) ?u64 {
        const f = final orelse return null;
        if (p.keeps(f)) return f;
        const m = p.back(f, r.grid);
        return if (m > at and m >= r.min and p.keeps(m)) m else null;
    }

    /// Appends a grid-aligned pre-image cut at `text_end` into `cuts[0..n_cuts]` (returning the new length)
    /// when `pre` is past `at`, at least `r.min`, strictly before `limit` (if any), outside `spans`, and not
    /// within `r.gap` after an already-kept earlier cut (`x < pre and pre - x < r.gap`).
    pub fn appendPreImageCut(
        cuts: []u64,
        n_cuts: usize,
        text_end: u64,
        at: u64,
        limit: ?u64,
        spans: []const [2]u64,
        r: marks.Rules,
    ) usize {
        const pre = text_end / r.grid * r.grid;
        if (pre <= at or pre < r.min or insideOf(spans, pre) != null) return n_cuts;
        if (at > 0 and pre - at < r.gap) return n_cuts;
        if (limit) |lim| if (pre >= lim) return n_cuts;
        for (cuts[0..n_cuts]) |x| {
            if (x == pre) return n_cuts;
            if (x < pre and pre - x < r.gap) return n_cuts;
        }
        if (n_cuts >= cuts.len) return n_cuts;
        cuts[n_cuts] = pre;
        return n_cuts + 1;
    }

    pub const WholePrefillCuts = struct {
        kept: usize,
        saved_final: bool,
    };

    fn savePointFor(n: u64, at: u64, r: marks.Rules) ?u64 {
        const s = if (n > 0) (n - 1) / r.grid * r.grid else 0;
        return if (s > at and s >= r.min) s else null;
    }

    /// Pure whole-prefill cut planner matching `target.zig`: computes `save_at`, runs `marks.plan` when
    /// `session_marks` is enabled, merges/moves cuts via `mergeCuts` (including `appendPreImageCut` for
    /// content-keyed image prompts), and reports both `kept` and `saved_final`.
    pub fn planWholePrefillCuts(
        has_sessions: bool,
        session_marks: bool,
        has_images: bool,
        text_fallback: bool,
        n: u64,
        at: u64,
        prefill_end: u64,
        text_end: u64,
        spans: []const [2]u64,
        hints: marks.Hints,
        r: marks.Rules,
        out: *[marks.max_cuts]u64,
    ) WholePrefillCuts {
        if (!has_sessions) return .{ .kept = 0, .saved_final = false };
        const save_at: ?u64 = if (text_fallback) blk: {
            const s_at = savePointFor(text_end + 1, at, r) orelse break :blk null;
            break :blk if (s_at <= prefill_end) s_at else null;
        } else savePointFor(n, at, r);
        var cut_buf: [marks.max_cuts]u64 = undefined;
        const cuts: []const u64 = if (session_marks) blk: {
            const limit: u64 = if (text_fallback) @min(text_end, prefill_end) else prefill_end;
            break :blk marks.plan(n, at, limit, save_at, hints, r, &cut_buf);
        } else if (save_at) |s_at| blk: {
            cut_buf[0] = s_at;
            break :blk cut_buf[0..1];
        } else &.{};
        const add_pre = has_images and !text_fallback;
        const pre_limit: ?u64 = if (save_at) |s_at| @min(s_at, prefill_end + 1) else prefill_end + 1;
        const kept = mergeCuts(cuts, spans, at, r.min, add_pre, text_end, pre_limit, r, out);
        const saved_final = save_at != null and kept > 0 and out[kept - 1] == backOf(spans, save_at.?, r.grid);
        return .{ .kept = kept, .saved_final = saved_final };
    }

    /// Merges whole-prefill cuts from `marks.plan` / `save_at` with an optional pre-image cut:
    /// moves each cut out of `spans` via `backOf`, drops cuts `<= at` or `< session_min`,
    /// optionally appends `pre = text_end / r.grid * r.grid` via `appendPreImageCut`,
    /// sorts ascending, and deduplicates into `out`, returning the kept count.
    pub fn mergeCuts(
        cuts: []const u64,
        spans: []const [2]u64,
        at: u64,
        session_min: u64,
        add_pre: bool,
        text_end: u64,
        limit: ?u64,
        r: marks.Rules,
        out: *[marks.max_cuts]u64,
    ) usize {
        var sorted_buf: [marks.max_cuts]u64 = undefined;
        var n_sorted: usize = 0;
        for (cuts) |c0| {
            const c = backOf(spans, c0, r.grid);
            if (c <= at or c < session_min or n_sorted >= sorted_buf.len) continue;
            sorted_buf[n_sorted] = c;
            n_sorted += 1;
        }
        if (add_pre) {
            n_sorted = appendPreImageCut(&sorted_buf, n_sorted, text_end, at, limit, spans, r);
        }
        std.mem.sort(u64, sorted_buf[0..n_sorted], {}, std.sort.asc(u64));
        var kept: usize = 0;
        var last_cut: u64 = at;
        for (sorted_buf[0..n_sorted]) |c| {
            if (c <= last_cut) continue;
            out[kept] = c;
            kept += 1;
            last_cut = c;
        }
        return kept;
    }

    fn addCut(p: *Plan, c: u64) void {
        for (p.cuts[0..p.n_cuts]) |x| if (x == c) return;
        if (p.n_cuts >= p.cuts.len) return;
        p.cuts[p.n_cuts] = c;
        p.n_cuts += 1;
    }

    /// TF_DSV41_SESSION_MARKS=0 in pieces: pre-image cut when `hasImages()`, plus a final save moved before an
    /// image it falls inside (`keptFinal`).
    pub fn setFinal(p: *Plan, at: u64, final: ?u64, r: marks.Rules) void {
        p.n_cuts = 0;
        const fin = p.keptFinal(at, final, r);
        if (p.hasImages()) {
            p.n_cuts = appendPreImageCut(&p.cuts, p.n_cuts, p.text_end, at, fin, p.spans, r);
        }
        if (fin) |f| if (final == null or f != final.?) p.addCut(f);
        std.mem.sort(u64, p.cuts[0..p.n_cuts], {}, std.sort.asc(u64));
    }

    /// 0090's marks for a prompt of `n` rows resumed at `at`, as the whole prefill plans them (target.zig `prefill`):
    /// up to the prefilled part (the last row is the verify tail's), and without a key only the text before the first
    /// image (`keeps`). `final`: the planner's save point (ced.savePoint), kept out of `cuts` (the planner saves it).
    /// A cut inside an image moves back before it (`back`) and is dropped when that is not past `at` + `gap`, or
    /// within `gap` of a kept one; a final save inside an image (`keeps` vetoes the planner's) becomes a cut at its
    /// moved row, past `at` and at least `min`.
    pub fn setMarks(p: *Plan, n: u64, at: u64, final: ?u64, h: marks.Hints, r: marks.Rules) void {
        p.n_cuts = 0;
        if (n < 2) return;
        const prefilled = n - 1;
        const limit = if (p.key == null and p.hasImages()) @min(p.text_end, prefilled) else prefilled;
        // the final save as it stands, or moved out of its image (then a cut of ours, the planner's vetoed)
        const fin = p.keptFinal(at, final, r);
        const moved = fin != null and fin.? != final.?;
        var buf: [marks.max_cuts]u64 = undefined;
        const all = marks.plan(n, at, limit, fin, h, r, &buf);
        for (all[0 .. all.len - @intFromBool(fin != null)]) |c0| {
            const c = p.back(c0, r.grid);
            // marks.plan kept each at its own distance (`gap`, or `near` for the system block's): this is the floor
            if (!p.keeps(c) or c < r.min or c < at + r.near) continue;
            if (fin) |f| if (c + r.near > f) continue;
            const near = for (p.cuts[0..p.n_cuts]) |x| {
                if (@max(x, c) - @min(x, c) < r.near) break true;
            } else false;
            if (near) continue;
            p.cuts[p.n_cuts] = c;
            p.n_cuts += 1;
        }
        if (moved) p.addCut(fin.?);
        if (p.hasImages()) {
            p.n_cuts = appendPreImageCut(&p.cuts, p.n_cuts, p.text_end, at, fin, p.spans, r);
        }
        std.mem.sort(u64, p.cuts[0..p.n_cuts], {}, std.sort.asc(u64));
    }

    /// The marks a piece over rows [start, end) passes: start < cut <= end.
    pub fn cutsIn(p: *const Plan, start: u64, end: u64) []const u64 {
        var lo: usize = 0;
        while (lo < p.n_cuts and p.cuts[lo] <= start) lo += 1;
        var hi = lo;
        while (hi < p.n_cuts and p.cuts[hi] <= end) hi += 1;
        return p.cuts[lo..hi];
    }

    /// Whether a mark lies strictly inside rows [start, end) (the piece must stop there; the planner ends pieces at
    /// marks, `Planner.setCuts`).
    pub fn crosses(p: *const Plan, start: u64, end: u64) bool {
        const c = p.cutsIn(start, end);
        return c.len > 0 and c[0] < end;
    }

    /// Whether a mark stands at row `end` (a piece ending there snapshots).
    pub fn markAt(p: *const Plan, end: u64) bool {
        for (p.cuts[0..p.n_cuts]) |c| if (c == end) return true;
        return false;
    }

    /// Whether rows [start, end) read the vision row table (their embed fills image rows).
    pub fn reads(p: *const Plan, start: u64, end: u64) bool {
        const m = p.model orelse return false;
        if (end <= p.text_end or start >= p.img_end) return false;
        for (m[@intCast(start)..@intCast(@min(end, m.len))]) |id| if (id >= vbase) return true;
        return false;
    }
};

test {
    _ = @import("vision_pieces_test.zig");
}
