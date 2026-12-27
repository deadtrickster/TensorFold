//! The GPU target: draft/iface.zig's `Target` over forward.zig, so the lanes backend drives the real model.

const std = @import("std");
const quiet = @import("builtin").is_test; // a test's stderr is the build runner's channel
const iface = @import("draft/iface.zig");
const lanes = @import("lanes");
const fwd = @import("forward.zig");
const sg = @import("sessions_gpu.zig");
const batch = @import("batch.zig");
const samp = @import("sampling_gpu.zig");
const branches = @import("draft/branches.zig");
const pk = @import("serve_knobs.zig");
const ced = @import("ced.zig");
const marks = @import("kv").marks;
const pf = @import("forward_prefill.zig");
const short_join = @import("short_join.zig");
const follow = @import("forward_follow.zig");
const image_opts = @import("image_opts.zig");
const gg = @import("grammar_gpu.zig");
const lp = @import("logprob_gpu.zig");
const LogRow = lanes.logprob.Row;

pub const Error = error{ TreeWindow, Sampling, Slots, NotAChain, WindowRows };

pub const GpuTarget = struct {
    f: *fwd.Forward,
    prompt_row: ?*LogRow = null,
    prompt_k: u8 = 0,
    /// rows a prefill window takes (the decode path's buckets; the forward plans buffers for them)
    prefill_rows: u32 = 16,
    /// a slot that already holds the prompt: prefill returns this choice without running the prompt again
    resume_first: ?u32 = null,
    /// the most rows a window may take: the forward's buffers are planned for its buckets (run.zig has no bounds)
    max_rows: u32 = 16,
    /// the prompt through the forward's own prefill (2,048-row segments) instead of `prefill_rows`-row decode windows
    own_prefill: bool = false,
    /// with `own_prefill`: where the prompt's last token runs (`.verify`: first decode window; `.prefill`: last row)
    prompt_tail: pk.PromptTail = .prefill,
    /// the session store over the paged pool (null: every prompt from an empty slot, nothing kept)
    sessions: ?*sg.Sessions = null,
    /// several live slots (TF_DSV41_SLOTS > 1): windows in row mode over every slot, the prompt on the activated slot
    rows: ?*batch.Batch = null,
    /// the keyed sampler (model.zig makes it on every rank): sampled choices; null refuses them (error.Sampling)
    sampler: ?*samp.GpuSampler = null,
    /// structured output (grammar_gpu.zig, every rank): masked rows staged before their picks; null refuses them
    grammar: ?*gg.Masks = null,
    /// each slot's next first token's bits (`first_mask`, taken by its prefill / finish / tail); empty: none
    first_bits: [16][]const u32 = @splat(&.{}),
    /// a tree window's masks (its rows') while the resolver runs its chains
    tree_masks: []const u32 = &.{},
    tree_rows: usize = 0,
    masked_trees: u64 = 0, // tree windows with a row the grammar narrows (the tree log line)
    /// draft trees (`parents`): resolved as chain windows on the slot (draft/branches.zig), the last one kept by path
    tree: branches.Resolver = .{},
    /// the DSpark pass the lanes drive: with `.verify`, the prefilled tail's taps go to it before the first window
    pass: ?iface.Pass = null,
    ingest_window: u32 = 0,
    /// each slot's next request's reply budget (`admit`, before its prefill): its pool admission's price
    max_new: [16]?u64 = @splat(null),
    /// the next `begin`'s admission as the round planner decided it (kv/sched.zig); null: priced at `begin`
    admission: ?Planned = null,
    /// each slot's last `prefill`'s resume point and miss account (`resumed` / `missed`, for the reply's cache stats)
    last_resumed: [16]u64 = @splat(0),
    last_miss: [16]?@import("kv").sessions.store.Miss = @splat(null),
    /// releases wait for `settleReleases` (the rounds: after the next round's admissions are decided)
    defer_release: bool = false,
    /// the slot of the prompt piece that runs (`resumePiece`)
    reading: u32 = 0,
    /// TF_DSV41_ENGRAM_WARM=1 (`warm`): commit and draft-end Engram warms (every rank alike)
    engram_warm: bool = false,
    releasing: [16]bool = @splat(false),
    abandoning: [16]bool = @splat(false),
    /// TF_DSV41_PIECE_RUNS: rounds whose pieces ran as one multi-segment run
    piece_runs: u64 = 0,
    /// TF_DSV41_REPLAY_RUNS: slots whose decoder replay a batched run did (`finish` / `tail` skip it), and the runs
    replayed: [16]bool = @splat(false),
    replay_runs: u64 = 0,
    /// Per-slot images staged by `setImages` for the next prompt (borrowed until prefill finishes; 0074).
    slot_images: [16][]const lanes.stream.Image = @splat(&.{}),
    /// Per-slot prompt cache key staged by `setKey` for the next prompt (borrowed until prefill starts).
    slot_keys: [16][]const u32 = @splat(&.{}),
    /// Per-slot cut hints staged by `setMarks` for the next prompt (borrowed until prefill returns; 0090).
    slot_marks: [16]iface.Marks = @splat(.{}),
    /// Per-slot score staged by `setScore` for the next prompt in pieces (taken by `begin`; its rows are the stream's).
    slot_scores: [16]?iface.Score = @splat(null),
    /// TF_DSV41_SESSION_MARKS=1: extra prompt snapshots at the request's message cuts (kv/marks.zig); off: one, as before
    session_marks: bool = false,
    /// marks saved (the extra snapshots), for the log line
    marks_saved: u64 = 0,
    /// Per-slot prompt in pieces (`begin` to `finish`, `tail` or release): its model rows, session key and vision rows.
    slot_media: [16]Media = @splat(.{}),
    /// the slot `begin` last planned marks for (sched_host.zig `began` hands them to the round planner)
    begun: ?u32 = null,

    const vp = @import("kv").vision_pieces;
    const VisualRows = @import("vision_cuda.zig").Rows;
    comptime {
        std.debug.assert(vp.vbase == @import("image_opts.zig").VBASE);
    }

    /// A prompt in pieces with images: the rows the model reads (an image row indexes the prompt's one vision row
    /// table, whatever the piece), the session key (0088: an image's rows by its picture), the vision rows themselves.
    pub const Media = struct {
        plan: vp.Plan = .{},
        /// the stream's images (borrowed: the stream outlives its slot's prompt)
        images: []const lanes.stream.Image = &.{},
        /// rank 0's vision row table: uploaded by the first piece that reads it, kept until the prompt is in
        rows: ?VisualRows = null,
        /// `prompt_logprobs`: every row of the prompt is scored into the stream's list
        score: ?iface.Score = null,

        fn deinit(m: *Media, a: std.mem.Allocator) void {
            if (m.rows) |*r| r.deinit();
            m.plan.deinit(a);
            m.* = .{};
        }
    };

    fn clearMedia(t: *GpuTarget, slot: u32) void {
        if (slot < t.slot_images.len) t.slot_images[slot] = &.{};
        if (slot >= t.slot_media.len) return;
        if (t.slot_media[slot].rows) |*r| {
            if (t.f.vision == @as(?*anyopaque, @ptrCast(r))) t.f.vision = null;
        }
        t.slot_media[slot].deinit(t.f.gpa);
    }

    /// The rows the model reads for the slot's prompt (`ids` with each image's placeholders its vision rows).
    fn modelOf(t: *const GpuTarget, slot: u32, ids: []const u32) []const u32 {
        return if (slot < t.slot_media.len) t.slot_media[slot].plan.model orelse ids else ids;
    }

    /// The slot's vision rows on the forward for rows [start, end): uploaded when a piece first reads one.
    fn visionFor(t: *GpuTarget, slot: u32, start: u64, end: u64) !void {
        const m = &t.slot_media[slot];
        if (m.rows == null and m.plan.reads(start, end)) m.rows = try VisualRows.fromImages(t.f.runner.d, t.f.runner.stream, m.images, t.f.cfg.hidden);
        if (m.rows) |*r| t.f.vision = r;
    }

    /// A request's admission (kv/sched.zig Admission + the round's spills, with its first admission).
    pub const Planned = struct { need: u32, hit: ?@import("kv").sessions.store.Hit, spills: []const u32 = &.{}, miss: @import("kv").sessions.store.Miss = .{} };

    pub fn target(t: *GpuTarget) iface.Target {
        return .{ .ptr = t, .vtable = &vtable };
    }

    const vtable: iface.Target.VTable = .{ .prefill = prefill, .window = window, .keep = keep, .taps = taps, .release = release, .release_checked = releaseChecked, .available = available, .admit = admit, .begin = begin, .piece = piece, .resume_piece = resumePiece, .finish = finish, .tail = tail, .pieces = pieces, .replays = replays, .warm = warm, .first_mask = firstMask, .resumed = resumed, .missed = missed, .scored_prompt = scoredPrompt, .images = setImages, .key = setKey, .marks = setMarks, .score = setScore };

    fn setImages(p: *anyopaque, slot: u32, images: []const lanes.stream.Image) anyerror!void {
        const t = self_(p);
        if (slot >= t.slot_images.len) return error.Slots;
        t.slot_images[slot] = images;
    }

    fn takeImages(t: *GpuTarget, slot: u32) []const lanes.stream.Image {
        if (slot >= t.slot_images.len) return &.{};
        defer t.slot_images[slot] = &.{};
        return t.slot_images[slot];
    }

    fn setKey(p: *anyopaque, slot: u32, key: []const u32) anyerror!void {
        const t = self_(p);
        if (slot >= t.slot_keys.len) return error.Slots;
        t.slot_keys[slot] = key;
    }

    fn setMarks(p: *anyopaque, slot: u32, m: iface.Marks) anyerror!void {
        const t = self_(p);
        if (slot >= t.slot_marks.len) return error.Slots;
        t.slot_marks[slot] = m;
    }

    fn setScore(p: *anyopaque, slot: u32, s: iface.Score) anyerror!void {
        const t = self_(p);
        if (slot >= t.slot_scores.len) return error.Slots;
        if (!pf.state(t.f).scores) return error.LogprobsUnsupported;
        s.rows.clearRetainingCapacity();
        t.slot_scores[slot] = s;
    }

    fn takeScore(t: *GpuTarget, slot: u32) ?iface.Score {
        if (slot >= t.slot_scores.len) return null;
        defer t.slot_scores[slot] = null;
        return t.slot_scores[slot];
    }

    fn takeMarks(t: *GpuTarget, slot: u32) iface.Marks {
        if (slot >= t.slot_marks.len) return .{};
        defer t.slot_marks[slot] = .{};
        return t.slot_marks[slot];
    }

    /// TF_DSV41_SESSION_MARKS: 0 (default) | 1.
    /// The served shape in replay mode saves a turn's end (TF_DSV41_SESSION_KEEP_REPLY).
    fn keepsReply(t: *const GpuTarget) bool {
        return t.f.keep_reply and pf.state(t.f).mode == .replay and @import("kv/canon.zig").rows == 0;
    }

    pub fn sessionMarksEnv() !bool {
        return @import("sys").environment.read(bool, "TF_DSV41_SESSION_MARKS", false);
    }

    fn takeKey(t: *GpuTarget, slot: u32) []const u32 {
        if (slot >= t.slot_keys.len) return &.{};
        defer t.slot_keys[slot] = &.{};
        return t.slot_keys[slot];
    }

    fn admit(p: *anyopaque, slot: u32, max_new: u64) void {
        const t = self_(p);
        if (slot < t.max_new.len) t.max_new[slot] = max_new;
    }

    fn firstMask(p: *anyopaque, slot: u32, bits: []const u32) void {
        const t = self_(p);
        if (slot < t.first_bits.len) t.first_bits[slot] = bits;
    }

    fn resumed(p: *anyopaque, slot: u32) u64 {
        const t = self_(p);
        return if (slot < t.last_resumed.len) t.last_resumed[slot] else 0;
    }

    fn missed(p: *anyopaque, slot: u32) ?@import("kv").sessions.store.Miss {
        const t = self_(p);
        return if (slot < t.last_miss.len) t.last_miss[slot] else null;
    }

    /// The slot's first token's bits, once (empty: none).
    fn takeFirst(t: *GpuTarget, slot: u32) []const u32 {
        if (slot >= t.first_bits.len) return &.{};
        defer t.first_bits[slot] = &.{};
        return t.first_bits[slot];
    }

    /// Rank 0, before a forward's picks: its masked rows; none clears what an earlier forward staged.
    fn stage(t: *GpuTarget, rows: []const gg.Row) !void {
        const g = t.grammar orelse return if (rows.len > 0) error.StructuresUnsupported else {};
        try g.stage(rows);
    }

    /// Before a prompt's pick: its last row `row` drawn among `bits` (empty: unmasked).
    fn stageLast(t: *GpuTarget, row: u32, bits: []const u32) !void {
        return t.stage(if (bits.len > 0) &.{.{ .row = row, .bits = bits }} else &.{});
    }

    fn self_(p: *anyopaque) *GpuTarget {
        return @ptrCast(@alignCast(p));
    }

    fn scoredPrompt(p: *anyopaque, slot: u32, ids: []const u32, sampling: ?lanes.Sampling, draw: u64, k: u8, row: *LogRow, finish_: bool) anyerror!u32 {
        const t = self_(p);
        t.prompt_row = row;
        t.prompt_k = k;
        defer t.prompt_row = null;
        return if (finish_) finish(p, slot, ids, sampling, draw) else prefill(p, slot, ids, sampling, draw);
    }

    // Only the leader sees the client. Stop between complete Forward operations, never while a
    // follower is still expecting more rows of the same op_prefill. A poll is not a session cut.
    fn prefillRange(t: *GpuTarget, ids: []const u32, cancel: ?lanes.stream.CancelCheck) !void {
        const st = pf.state(t.f);
        if (cancel == null or st.mode != .replay) return t.f.prefill(ids);
        const rows: usize = if (st.k4) pf.K4.rows else @intCast(t.f.opts.prefill_rows);
        var pass = @import("whole_prefill.zig").Pass.init(ids, rows, if (t.f.opts.pf_tbo) 2 else @max(1, st.group), cancel.?);
        while (try pass.next()) |part| {
            if (part.ahead.len > 0) try t.f.prefillAhead(part.ahead);
            try t.f.prefill(part.ids);
        }
    }

    fn prefill(p: *anyopaque, slot: u32, ids: []const u32, sampling: ?lanes.Sampling, draw: u64) anyerror!u32 {
        const t = self_(p);
        const hints = t.takeMarks(slot);
        const bits = t.takeFirst(slot);
        if (!available(p, slot)) return error.SlotUnavailable;
        if (t.rows) |b| try b.beginPrefill(slot) else if (slot != 0) return error.Slots;
        if (t.f.opts.trace) try @import("layer_hash_forward.zig").begin(t.f, slot, ids);
        _ = t.takeReplayed(slot);
        const keyed = try t.keyedOf(sampling);
        t.tree.clear();
        if (slot < t.last_resumed.len) {
            t.last_resumed[slot] = 0;
            t.last_miss[slot] = null;
        }
        if (t.resume_first) |first| if (t.f.slot.pos == ids.len and t.f.slot.pending == null) {
            if (t.prompt_row != null) return error.LogprobsNoHeadSnapshot;
            return first;
        };
        // the request's pool pages, then a saved entry that prefixes the prompt: the slot continues, the rest prefills
        const max_new: ?u64 = if (slot < t.max_new.len) t.max_new[slot] else null;
        if (slot < t.max_new.len) t.max_new[slot] = null;
        // a failed prompt leaves the slot empty on every rank, its pages and reservation back
        errdefer if (t.sessions != null) t.abandon(slot);
        const imgs = t.takeImages(slot);
        const prompt_key = t.takeKey(slot);
        var vid_ids_owned: ?[]u32 = null;
        defer if (vid_ids_owned) |b| t.f.gpa.free(b);
        var vrows: ?@import("vision_cuda.zig").Rows = null;
        defer {
            if (vrows) |*vr| {
                t.f.vision = null;
                vr.deinit();
            }
        }
        const eff_ids: []const u32 = if (imgs.len > 0) blk: {
            vid_ids_owned = try vp.modelIds(t.f.gpa, ids, imgs);
            vrows = try @import("vision_cuda.zig").Rows.fromImages(t.f.runner.d, t.f.runner.stream, imgs, t.f.cfg.hidden);
            t.f.vision = &vrows.?;
            break :blk vid_ids_owned.?;
        } else ids;
        const text_end: usize = if (imgs.len > 0) blk: {
            var m: usize = eff_ids.len;
            for (imgs) |im| m = @min(m, @as(usize, im.at));
            break :blk m;
        } else eff_ids.len;
        // Image prompts keep pictures apart by their content key: only a prompt whose key names the same
        // pictures at the same rows may resume. Without a full-length key, fall back to the pure-text
        // prefix strictly before the first image (0076).
        var sess_key_owned: ?[]u32 = null;
        defer if (sess_key_owned) |k| t.f.gpa.free(k);
        const served = t.own_prefill and t.prompt_tail == .verify;
        const salted = vp.saltedKey(prompt_key); // TF_DSV41_CACHE_SALT: a text prompt keyed under its salt
        if (salted and imgs.len == 0 and t.sessions != null and !(served and prompt_key.len == ids.len)) return error.BadSessionKey;
        if (t.sessions != null and (imgs.len > 0 or salted) and prompt_key.len == ids.len and served) {
            sess_key_owned = try vp.sessKey(t.f.gpa, prompt_key);
        }
        const sess_key: ?[]const u32 = sess_key_owned;
        if (t.sessions) |ss| try ss.setKey(sess_key);
        const text_fallback = imgs.len > 0 and sess_key == null;
        // the images' rows: no resume and no snapshot ends strictly inside one (kv/vision_pieces.zig `insideOf`)
        const spans = try vp.spansOf(t.f.gpa, imgs, ids.len);
        defer t.f.gpa.free(spans);
        const can_sess = t.sessions != null and (!text_fallback or text_end >= ced.session_min);
        const at: usize = if (can_sess) blk: {
            const probe: []const u32 = if (sess_key) |k| k else if (text_fallback) eff_ids[0..text_end] else eff_ids;
            const extra: u64 = if (text_fallback) @intCast(eff_ids.len - text_end) else 0;
            const r = try @import("request_admission.zig").resumeRequest(t.sessions.?, probe, spans, (max_new orelse 0) + extra);
            if (slot < t.last_miss.len) t.last_miss[slot] = r.miss;
            break :blk @intCast(if (text_fallback) @min(r.at, text_end) else r.at);
        } else 0;
        if (slot < t.last_resumed.len) t.last_resumed[slot] = at;
        const rest = eff_ids[at..];
        if (t.own_prefill and t.prompt_tail == .verify) {
            // the rows before the last token prefill; the last token is the pending row of the first verify window
            const sp = pk.promptSplit(rest.len, .verify);
            pf.state(t.f).taps_rows = 0; // a one-token prompt prefills nothing: no stale taps handed over
            // sessions: plan the prompt's replay snapshot(s) via the shared pure whole-prefill helper
            // (ced.savePoint + optional TF_DSV41_SESSION_MARKS + pre-image cut for content-keyed image prompts)
            var cut_buf: [marks.max_cuts]u64 = undefined;
            const planned = vp.Plan.planWholePrefillCuts(
                t.sessions != null,
                t.session_marks,
                imgs.len > 0,
                text_fallback,
                eff_ids.len,
                at,
                at + sp.prefill,
                text_end,
                spans,
                .{ .starts = hints.starts, .shared = hints.shared },
                .{ .grid = ced.grid, .min = ced.session_min },
                &cut_buf,
            );
            const moved_cuts = cut_buf[0..planned.kept];
            var from: usize = at;
            for (moved_cuts) |s_at| {
                const cut: usize = @intCast(s_at);
                if (cut < from or cut > at + sp.prefill) return error.BadMark;
                try t.prefillRange(eff_ids[from..cut], hints.cancel);
                // full mode: the piece's last rows to the drafter first, so the snapshot's drafter rings hold them
                if (pf.state(t.f).mode == .full) try t.handTaps(slot);
                _ = try t.sessions.?.savePrompt();
                from = cut;
            }
            try t.prefillRange(eff_ids[from .. at + sp.prefill], hints.cancel);
            const marked = moved_cuts.len - @intFromBool(planned.saved_final);
            t.marks_saved += marked;
            if (!quiet and marked > 0) std.log.scoped(.dsv41).info("sessions: slot {d} prompt {d} resumed {d}, snapshots at {any} ({d} marks so far)", .{ slot, eff_ids.len, at, moved_cuts, t.marks_saved });
            // the decoder replay over the prompt's tail (full mode: nothing)
            try t.f.finishPrompt();
            if (vrows != null) t.f.vision = null;
            try t.handTaps(slot);
            var one: [1]u32 = undefined;
            var out = [_][]u32{&one};
            try window(p, &.{.{ .slot = slot, .start = eff_ids.len - sp.window, .tokens = eff_ids[eff_ids.len - sp.window ..], .parents = null, .draws = &.{draw}, .sampling = sampling, .masks = bits, .logprobs = if (t.prompt_row != null) t.prompt_k else null, .logrows = if (t.prompt_row) |v| @as([*]LogRow, @ptrCast(v))[0..1] else &.{} }}, &out);
            return one[0];
        }
        if (t.own_prefill) {
            // the keyed choice after the prompt: the last segment's last row
            try t.f.prefill(rest);
            const seg: usize = @import("forward_prefill.zig").segmentRows(t.f);
            const last = if (rest.len % seg == 0) seg else rest.len % seg;
            if (t.prompt_row != null) try lp.capture(t.f, @intCast(last - 1), 1);
            try t.stageLast(@intCast(last - 1), bits);
            if (keyed) |s| return t.promptPicked(try t.pickOne(@intCast(last - 1), s, draw));
            const picks = try t.f.gpa.alloc(u32, last);
            defer t.f.gpa.free(picks);
            try t.f.greedy(picks);
            return t.promptPicked(picks[last - 1]);
        }
        var at_ = at;
        var choice: [1]u32 = .{0};
        while (at_ < ids.len) {
            const n = @min(@min(t.prefill_rows, t.max_rows), ids.len - at_);
            try t.f.window(ids[at_ .. at_ + n]);
            if (at_ + n == ids.len) {
                if (t.prompt_row != null) try lp.capture(t.f, @intCast(n - 1), 1);
                // the keyed choice after the prompt's last row: the last row's greedy pick, or its sampled one
                try t.stageLast(@intCast(n - 1), bits);
                if (keyed) |s| choice[0] = try t.pickOne(@intCast(n - 1), s, draw) else {
                    var rows: [64]u32 = undefined;
                    try t.f.greedy(rows[0..n]);
                    choice[0] = rows[n - 1];
                }
            }
            try t.f.keep(@intCast(n - 1));
            at_ += n;
        }
        return t.promptPicked(choice[0]);
    }

    fn promptPicked(t: *GpuTarget, token: u32) !u32 {
        if (t.prompt_row) |row| try lp.rows(t.f, 0, &.{token}, t.prompt_k, @as([*]LogRow, @ptrCast(row))[0..1]);
        return token;
    }

    /// The pieces path's slot for an operation: activated (row mode), or the one slot.
    fn onSlot(t: *GpuTarget, slot: u32) !void {
        if (t.rows) |b| try b.beginPrefill(slot) else if (slot != 0) return error.Slots;
    }

    fn begin(p: *anyopaque, slot: u32, ids: []const u32) anyerror!iface.Target.Begun {
        const t = self_(p);
        if (!available(p, slot)) return error.SlotUnavailable;
        if (!(t.own_prefill and t.prompt_tail == .verify)) return error.NoPieces;
        if (t.f.opts.trace) try @import("layer_hash_forward.zig").begin(t.f, slot, ids);
        _ = t.takeReplayed(slot); // a batched replay of a request that never finished is not this one's
        const planned = t.admission;
        t.admission = null;
        t.begun = null;
        try t.onSlot(slot);
        t.tree.clear();
        const max_new: ?u64 = if (slot < t.max_new.len) t.max_new[slot] else null;
        if (slot < t.max_new.len) t.max_new[slot] = null;
        errdefer if (t.sessions != null) t.abandon(slot);
        pf.state(t.f).taps_rows = 0;
        // the prompt's images and cache key (lanes.begin stages both): its model rows and session identity until
        // `finish`, the same in every piece and in sched_host's lookup (kv/vision_pieces.zig)
        const imgs = t.takeImages(slot);
        const request_key = t.takeKey(slot);
        const hints = t.takeMarks(slot);
        const score = t.takeScore(slot);
        if (score != null and imgs.len > 0) return error.LogprobsUnsupported; // an image's rows are no tokens to score
        const media = &t.slot_media[slot];
        t.clearMedia(slot);
        media.* = .{ .images = imgs, .score = score, .plan = try vp.Plan.init(t.f.gpa, ids, imgs, request_key, .{ .sessions = t.sessions != null }) };
        errdefer t.clearMedia(slot);
        const ss = t.sessions orelse return .{};
        // an image's rows commit as its picture's key words on every rank (the admission carries them to the followers);
        // no key: the committed ids are the key, and an image prompt resumes and keeps only its text before the image
        try ss.setKey(media.plan.key);
        // a scored prompt looks nothing up (sched_host.lookFn): each of its rows runs
        const probe = if (score != null) ids[0..0] else media.plan.probe(ids);
        if (planned) |a| {
            // the planner looked up this probe (sched_host.lookFn); a hit past it (another prompt) or ending strictly
            // inside one of this prompt's images (vision_pieces.findOutside) restores nothing
            const fits = if (a.hit) |h| h.pos < probe.len and media.plan.inside(h.pos) == null else true;
            const r = try ss.resumePlanned(probe, a.need, if (fits) a.hit else null, a.spills, a.miss);
            const damaged = r.damaged or !fits;
            if (damaged) try @import("request_admission.zig").afterMiss(ss, ids, max_new orelse 0);
            t.markPieces(slot, ids.len, if (damaged) 0 else r.at, hints);
            return .{ .at = r.at, .damaged = damaged, .miss = r.miss };
        }
        const before = ss.stats.damaged;
        const r = try @import("request_admission.zig").resumeRequest(ss, probe, media.plan.spans, (max_new orelse 0) + (ids.len - probe.len));
        const damaged = ss.stats.damaged != before;
        t.markPieces(slot, ids.len, if (damaged) 0 else r.at, hints);
        return .{ .at = r.at, .damaged = damaged, .miss = r.miss };
    }

    /// TF_DSV41_SESSION_MARKS in pieces: the prompt's mark rows (0090's cuts; `piece` snapshots there). Off: only
    /// the planner's save moved before an image it falls inside (`Plan.setFinal`), else none.
    fn markPieces(t: *GpuTarget, slot: u32, n: usize, at: u64, hints: iface.Marks) void {
        const plan = &t.slot_media[slot].plan;
        plan.n_cuts = 0;
        if (t.sessions == null or t.slot_media[slot].score != null) return;
        if (t.session_marks)
            plan.setMarks(n, at, ced.savePoint(n, at), .{ .starts = hints.starts, .shared = hints.shared }, .{})
        else
            plan.setFinal(at, ced.savePoint(n, at), .{});
        t.begun = slot;
    }

    /// The mark rows of the prompt `begin` just planned (once; none without marks): the round planner ends its
    /// pieces at them (kv/sched.zig `setCuts`), so a marked piece returns to the scheduler after its snapshot.
    pub fn takeBegunCuts(t: *GpuTarget) []const u64 {
        const slot = t.begun orelse return &.{};
        t.begun = null;
        const plan = &t.slot_media[slot].plan;
        return plan.cuts[0..plan.n_cuts];
    }

    fn piece(p: *anyopaque, slot: u32, raw_ids: []const u32, start: u64, end: u64, save_: bool) anyerror!void {
        const t = self_(p);
        const score = t.slot_media[slot].score;
        const save = save_ and score == null; // a scored prompt is not kept
        try t.onSlot(slot);
        t.reading = slot;
        const plan = &t.slot_media[slot].plan;
        const ids = t.modelOf(slot, raw_ids);
        if (start == end and save) {
            // a leaving prompt's finished rows kept as they stand (the lane host: its client left mid-prompt)
            if (t.f.slot.pos != start or start < ced.session_min or end + 1 > ids.len) return error.NotAChain;
            if (t.sessions) |ss| if (plan.keeps(start)) {
                _ = try ss.savePrompt();
            };
            return;
        }
        if (start == end) return;
        if (t.f.slot.pos != start or start >= end or end + 1 > ids.len) return error.NotAChain;
        if (score) |s| return t.scoredPiece(slot, ids, start, end, s) catch |err| {
            if (err == error.PoolExhausted) t.abandon(slot);
            return err;
        };
        try t.visionFor(slot, start, end);
        defer t.f.vision = null;
        const End = struct {
            target: *GpuTarget,
            slot: u32,
            pub fn snapshot(e: @This()) !void {
                if (e.target.sessions) |ss| _ = try ss.savePrompt();
            }
            pub fn handoff(e: @This()) !void {
                try e.target.handTaps(e.slot);
            }
        };
        const last = ids.len - 1;
        const full = pf.state(t.f).mode == .full;
        // TF_DSV41_SESSION_MARKS: the piece stops at each mark inside it for a snapshot, as a piece ending there would
        // (rows by `plan.key`, so a mark past an image holds its picture's words; without a key none passes the image)
        const cuts = plan.cutsIn(start, end);
        var from: u64 = start;
        for (cuts) |c| {
            if (c == end) break; // the piece's own end: its snapshot below
            if (c < ced.session_min or !plan.keeps(c)) return error.BadMark;
            try t.f.prefillAhead(ids[c..@min(last, c + (c - from))]);
            t.f.prefill(ids[from..c]) catch |err| {
                if (err == error.PoolExhausted) t.abandon(slot);
                return err;
            };
            @import("piece_handoff.zig").finish(End{ .target = t, .slot = slot }, full, true) catch |err| {
                if (err == error.PoolExhausted) t.abandon(slot);
                return err;
            };
            t.noteMark(slot, c);
            from = c;
        }
        const at_mark = cuts.len > 0 and cuts[cuts.len - 1] == end;
        // the next round's piece of this prompt read ahead behind this one, up to the prompt's last token
        if (end < last) try t.f.prefillAhead(ids[end..@min(last, end + (end - from))]);
        t.f.prefill(ids[from..end]) catch |err| {
            if (err == error.PoolExhausted) t.abandon(slot);
            return err;
        };
        const keep_end = (save or at_mark) and end >= ced.session_min and plan.keeps(end);
        @import("piece_handoff.zig").finish(End{ .target = t, .slot = slot }, full, keep_end) catch |err| {
            if (err == error.PoolExhausted) t.abandon(slot);
            return err;
        };
        if (at_mark and !save and keep_end) t.noteMark(slot, end);
    }

    /// TF_DSV41_LAYER_TURNS: the piece's slot after other slots' windows ran inside it (their pending windows kept).
    fn resumePiece(p: *anyopaque) anyerror!void {
        const t = self_(p);
        return t.onSlot(t.reading);
    }

    /// A scored prompt's piece: rows before the cut as a prompt is read (forward_score.zig), rows from it on as a reply is
    /// written (TF_DSV41_PROMPT_LOGPROBS_WRITE): the decoder's replay at the cut as behind a prompt, then a round's window
    /// after another, each kept whole. Only what follows a token is given instead of chosen.
    /// (The idea of scoring through decode windows: Archmonger, DeepSeek-v4.1-Flash-2x-DGX-Sparks 0139.)
    fn scoredPiece(t: *GpuTarget, slot: u32, ids: []const u32, start: u64, end: u64, s: iface.Score) !void {
        const scoring = @import("forward_score.zig");
        const last = ids.len - 1;
        const cut = scoring.writtenFrom(last, pf.state(t.f).score_write);
        if (start < cut) {
            const to = @min(end, cut);
            if (to < cut) try t.f.prefillAhead(ids[to..@min(cut, to + (to - start))]);
            const sink: lp.Sink = .{ .gpa = s.gpa, .ids = ids, .k = s.k, .rows = s.rows };
            try scoring.prefill(t.f, ids[start..to], &sink);
        }
        if (end <= cut) return;
        if (t.rows == null or slot >= t.replayed.len) return error.LogprobsUnsupported; // the served rounds only
        if (start <= cut) {
            // `finish`'s replay, here; the drafter is handed nothing: a scored prompt's reply is one token
            pf.state(t.f).taps_rows = 0;
            try t.f.finishPrompt();
            t.replayed[slot] = true;
        }
        const whole = comptime blk: {
            var x: [scoring.written_rows]u32 = undefined;
            for (&x, 0..) |*r, i| r.* = @intCast(i);
            break :blk x;
        };
        var at = @max(start, cut);
        while (at < end) {
            const n: usize = @intCast(@min(scoring.written_rows, end - at));
            var rows: [scoring.written_rows]LogRow = undefined;
            var pick: [scoring.written_rows]u32 = undefined;
            var draws: [scoring.written_rows]u64 = undefined;
            for (draws[0..n], at + 1..) |*d, p| d.* = p;
            var out = [_][]u32{pick[0..n]};
            try window(t, &.{.{ .slot = slot, .start = at, .tokens = ids[@intCast(at)..][0..n], .parents = null, .draws = draws[0..n], .sampling = null, .logprobs = s.k, .logrows = rows[0..n] }}, &out);
            // the window's logits are still captured: scored against the prompt's next tokens, not against the picks
            try lp.rows(t.f, 0, ids[@intCast(at + 1)..][0..n], s.k, rows[0..n]);
            try s.rows.appendSlice(s.gpa, rows[0..n]);
            try keep(t, slot, whole[0..n]); // as a reply's round whose guesses were all right
            at += n;
        }
    }

    /// A mark's snapshot in pieces, counted with the whole prefill's (the log line at the first and every 64th).
    fn noteMark(t: *GpuTarget, slot: u32, at: u64) void {
        t.marks_saved += 1;
        if (!quiet and (t.marks_saved == 1 or t.marks_saved % 64 == 0)) std.log.scoped(.dsv41).info("sessions: slot {d} prompt piece snapshot at mark {d} ({d} marks so far)", .{ slot, at, t.marks_saved });
    }

    fn finish(p: *anyopaque, slot: u32, raw_ids: []const u32, sampling: ?lanes.Sampling, draw: u64) anyerror!u32 {
        const t = self_(p);
        const bits = t.takeFirst(slot);
        defer t.clearMedia(slot);
        try t.onSlot(slot);
        const ids = t.modelOf(slot, raw_ids);
        if (ids.len == 0 or t.f.slot.pos != ids.len - 1) return error.NotAChain;
        if (t.slot_media[slot].score) |s| if (s.rows.items.len != ids.len - 1) return error.LogprobRow;
        if (pf.state(t.f).mode == .replay and !t.takeReplayed(slot)) {
            // the decoder replay over the prompt's tail, its taps the drafter's context (the vision rows on, as `prefill`)
            pf.state(t.f).taps_rows = 0;
            if (t.slot_media[slot].rows) |*r| t.f.vision = r;
            defer t.f.vision = null;
            try t.f.finishPrompt();
            try t.handTaps(slot);
        }
        var one: [1]u32 = undefined;
        var out = [_][]u32{&one};
        try window(p, &.{.{ .slot = slot, .start = ids.len - 1, .tokens = ids[ids.len - 1 ..], .parents = null, .draws = &.{draw}, .sampling = sampling, .masks = bits, .logprobs = if (t.prompt_row != null) t.prompt_k else null, .logrows = if (t.prompt_row) |v| @as([*]LogRow, @ptrCast(v))[0..1] else &.{} }}, &out);
        return one[0];
    }

    /// The pieces as one multi-segment run, then each one's snapshot; false: not runnable together, nothing has run.
    fn piecesTogether(t: *GpuTarget, list: []const iface.Target.Piece) !bool {
        var segs: [16]pf.MultiSeg = undefined;
        for (list, segs[0..list.len]) |q, *seg| {
            // an image prompt's model rows: a segment with image rows is not runnable (image_opts.textOnly)
            const ids = t.modelOf(q.slot, q.ids);
            if (q.start >= q.end or q.end + 1 > ids.len) return error.NotAChain;
            seg.* = .{ .slot = q.slot, .start = q.start, .ids = ids[q.start..q.end] };
        }
        if (!try pf.runnable(t.f, segs[0..list.len])) return false;
        try t.onSlot(list[0].slot); // the slots' pending windows kept (every rank), as each `piece` does
        try t.f.prefillMulti(segs[0..list.len]);
        t.piece_runs += 1;
        if (t.piece_runs == 1 or t.piece_runs % 256 == 0) std.log.scoped(.dsv41).info("piece runs: {d} (this one {d} segments in one run)", .{ t.piece_runs, list.len });
        // the session save after the round's prefill, a piece at a time
        // (a piece ending at a mark snapshots as one ending at the save point)
        for (list) |q| {
            const plan = &t.slot_media[q.slot].plan;
            const at_mark = plan.markAt(q.end);
            if (!(q.save or at_mark) or q.end < ced.session_min or !plan.keeps(q.end)) continue;
            const ss = t.sessions orelse continue;
            t.snapshotOf(ss, q.slot) catch |err| {
                if (err == error.PoolExhausted) t.abandon(q.slot); // as in `piece`
                try short_join.leave(q, err); // the rows of the others are in
                continue;
            };
            if (at_mark and !q.save) t.noteMark(q.slot, q.end);
        }
        return true;
    }

    fn snapshotOf(t: *GpuTarget, ss: anytype, slot: u32) !void {
        try t.onSlot(slot);
        _ = try ss.savePrompt();
    }

    /// TF_DSV41_SHORT_JOIN: the round's pieces in its order, each with the later ones a run may hold beside it (short_join.zig);
    /// one with pictures, scored, or through a mark is read alone, as is one of no class or whose bounds are wrong (`piece` says so).
    fn shortPieces(t: *GpuTarget, list: []const iface.Target.Piece) !void {
        if (list.len > short_join.most) return error.TooManySlots;
        var rows: [short_join.most]i64 = undefined;
        for (list, rows[0..list.len]) |q, *n| {
            const ids = t.modelOf(q.slot, q.ids);
            const own = &t.slot_media[q.slot];
            const alone = q.start > q.end or q.end + 1 > ids.len or own.score != null or own.plan.crosses(q.start, q.end) or own.plan.reads(q.start, q.end) or image_opts.hasImage(ids[q.start..q.end]);
            n.* = if (alone) 0 else @intCast(q.end - q.start);
        }
        const Reader = struct {
            t: *GpuTarget,
            pub fn together(x: @This(), run: []const iface.Target.Piece) !bool {
                return x.t.piecesTogether(run);
            }
            pub fn refused(_: @This(), err: anyerror) bool {
                if (!follow.recoverable(follow.op_pf_multi, err)) return false;
                std.log.scoped(.dsv41).warn("short prompts: a run was refused before its first launch ({t}), its pieces are read one by one", .{err});
                return true;
            }
            pub fn alone(x: @This(), q: iface.Target.Piece) !void {
                return piece(x.t, q.slot, q.ids, q.start, q.end, q.save);
            }
        };
        return short_join.read(Reader{ .t = t }, list, rows[0..list.len], t.f.opts.short_join);
    }

    /// A round's pieces of several slots (TF_DSV41_PIECE_RUNS): their encoder passes in one run, then each snapshot.
    fn pieces(p: *anyopaque, list: []const iface.Target.Piece) anyerror!void {
        const t = self_(p);
        if (t.f.opts.short_join > 0 and list.len > 1 and t.f.pf_switch != null) return t.shortPieces(list);
        // a piece through a mark (TF_DSV41_SESSION_MARKS) stops there for its snapshot: one piece at a time. The
        // round planner ends pieces at marks (kv/sched.zig `setCuts`), so this holds only for a planner without them
        const marked = for (list) |q| {
            if (q.slot < t.slot_media.len and (t.slot_media[q.slot].score != null or t.slot_media[q.slot].plan.crosses(q.start, q.end) or t.slot_media[q.slot].plan.reads(q.start, q.end))) break true;
        } else false;
        if (!marked and list.len > 1 and list.len <= 16 and pf.state(t.f).mode == .replay and t.f.pf_switch != null and try t.piecesTogether(list)) return;
        for (list) |q| try piece(p, q.slot, q.ids, q.start, q.end, q.save);
    }

    /// Iface.Target.warm: row mode warms on every rank; one slot, this rank's reads. Off unless TF_DSV41_ENGRAM_WARM=1.
    fn warm(p: *anyopaque, asks: []const iface.Warm) void {
        const t = self_(p);
        if (!t.engram_warm or asks.len == 0) return;
        if (t.rows) |b| {
            b.warmEngram(asks) catch |e| if (!quiet) std.log.scoped(.dsv41).warn("engram warm: {t} (the windows read their own rows)", .{e});
            return;
        }
        for (asks) |a| if (a.slot == 0) t.f.prefetchEngram(a.start, a.ids);
    }

    /// TF_DSV41_ENGRAM_WARM: 0 (default) | 1.
    pub fn engramWarmEnv() !bool {
        return @import("sys").environment.read(bool, "TF_DSV41_ENGRAM_WARM", false);
    }

    /// `finish` up to the last token (TF_DSV41_TAIL_JOIN): the decoder replay and its taps, no window pending.
    fn tail(p: *anyopaque, slot: u32, ids: []const u32, sampling: ?lanes.Sampling, draw: u64) anyerror!?u32 {
        _ = draw;
        const t = self_(p);
        _ = t.takeFirst(slot); // the first token comes from the round's window, its bits the lane core's
        defer t.clearMedia(slot);
        try t.onSlot(slot);
        if (ids.len == 0 or t.f.slot.pos != ids.len - 1) return error.NotAChain;
        _ = try t.keyedOf(sampling); // refused here as `finish` would, not in the round
        if (pf.state(t.f).mode == .replay and !t.takeReplayed(slot)) {
            pf.state(t.f).taps_rows = 0;
            if (t.slot_media[slot].rows) |*r| t.f.vision = r;
            defer t.f.vision = null;
            try t.f.finishPrompt();
            try t.handTaps(slot);
        }
        return null;
    }

    /// The releases held since the last round (`defer_release`) run now, slot by slot.
    pub fn settleReleases(t: *GpuTarget) void {
        for (&t.releasing, 0..) |*x, s| if (x.*) {
            t.completeRelease(@intCast(s)) catch |e| {
                if (!quiet) std.log.err("dsv41 deferred release {d}: {t}", .{ s, e });
            };
        };
    }

    fn window(p: *anyopaque, segments: []const iface.Segment, choices: [][]u32) anyerror!void {
        const t = self_(p);
        if (t.rows) |b| return b.targetWindow(segments, choices, t.sampler, t.grammar);
        if (segments.len != 1) return error.Slots;
        const s = segments[0];
        if (s.logrows.len != (if (s.logprobs != null) s.tokens.len else @as(usize, 0))) return error.LogprobRow;
        if (s.slot != 0) return error.Slots;
        if (s.parents != null) {
            t.tree_masks = s.masks;
            t.tree_rows = s.tokens.len;
            defer t.tree_masks = &.{};
            defer t.noteTree(!gg.allowsAll(s.masks)); // a row the grammar narrows (empty masks allow all)
            return t.tree.window(.{ .ptr = t, .vtable = &chains }, s, choices[0]);
        }
        t.tree.clear();
        const keyed = try t.keyedOf(s.sampling);
        // a chain window never kept keeps every row: the lanes' undrafted step sends the next row without a keep
        if (t.f.slot.pending) |w| {
            if (s.start != w.start + w.n) return error.NotAChain;
            try t.f.keep(w.n - 1);
        }
        if (s.start != t.f.slot.pos) return error.NotAChain;
        if (s.tokens.len > t.max_rows) return error.WindowRows;
        var masked: [gg.max_rows]gg.Row = undefined;
        try t.stage(try gg.segmentRows(&masked, &.{s}));
        try t.f.window(s.tokens);
        if (s.logprobs != null) try lp.capture(t.f, 0, s.tokens.len);
        if (keyed) |smp| try t.sampler.?.choose(0, @intCast(s.tokens.len), smp, s.draws, choices[0][0..s.tokens.len]) else try t.f.greedy(choices[0][0..s.tokens.len]);
        if (s.logprobs) |k| try lp.rows(t.f, 0, choices[0][0..s.tokens.len], k, s.logrows);
    }

    /// The slot's pending window (a chain window never kept), if any.
    pub fn hasPending(t: *const GpuTarget, slot: u32) bool {
        if (t.rows) |b| return slot < b.ss.n and b.pending(slot) != null;
        return slot == 0 and t.f.slot.pending != null;
    }

    /// The slot's pending window dropped on every rank, nothing committed (calibration timing).
    pub fn dropWindow(t: *GpuTarget, slot: u32) !void {
        if (t.rows) |b| return b.drop(slot);
        if (slot != 0) return error.Slots;
        t.tree.clear();
        if (t.f.slot.pending != null) try t.f.drop();
    }

    /// The prompt's prefilled tail's taps into the DSpark pass: its last `ingest_window` rows, one ingest.
    fn handTaps(t: *GpuTarget, slot: u32) !void {
        const st = pf.state(t.f);
        return t.handTapsAt(slot, st.taps_at, st.taps_rows, 0);
    }

    /// The drafter's context from "w.taps": positions [at, at + rows) at rows [base, base + rows), the last window.
    fn handTapsAt(t: *GpuTarget, slot: u32, at: u64, n: u32, base: u32) !void {
        const ps = t.pass orelse return;
        const h = ced.handoff(at, n, t.ingest_window) orelse return;
        var rows: [256]u32 = undefined;
        if (h.n > rows.len) return error.WindowRows;
        for (rows[0..h.n], 0..) |*r, i| r.* = base + h.row0 + @as(u32, @intCast(i));
        const k: u32 = @intCast(t.f.cfg.dspark_targets.items().len);
        const tp: iface.Taps = .{ .address = t.f.runner.addressOf("w.taps") orelse return error.Unbound, .rows = base + n, .stride = k * t.f.cfg.hidden };
        try ps.ingest(slot, h.start, tp, rows[0..h.n]);
    }

    /// A batched run replayed `slot`'s tail (TF_DSV41_REPLAY_RUNS): true once, and the flag cleared.
    fn takeReplayed(t: *GpuTarget, slot: u32) bool {
        if (slot >= t.replayed.len or !t.replayed[slot]) return false;
        t.replayed[slot] = false;
        return true;
    }

    /// TF_DSV41_REPLAY_RUNS: the round's finished prompts' decoder replays in one run, before their `finish` / `tail`.
    fn replays(p: *anyopaque, list: []const iface.Target.Final) anyerror!void {
        const t = self_(p);
        if (list.len < 2 or pf.state(t.f).mode != .replay or t.f.pf_switch == null) return;
        var segs: [16]pf.MultiSeg = undefined;
        var n: usize = 0;
        for (list) |q| {
            // an image prompt's model rows: a tail with image rows is not runnable (checked independently of f.images)
            const ids = t.modelOf(q.slot, q.ids);
            if (ids.len < 2 or n == segs.len) continue;
            if (q.slot < t.slot_media.len and t.slot_media[q.slot].score != null) continue; // its own replay, perhaps done
            const end: u64 = ids.len - 1;
            const tl = ced.tailOf(end);
            if (tl.m <= 32) continue;
            if (q.slot < t.slot_media.len and t.slot_media[q.slot].plan.reads(tl.r0, end)) continue;
            // TF_DSV41_SHORT_JOIN: a tail with pictures is replayed alone, the others still together
            if (t.f.opts.short_join > 0 and (image_opts.hasImage(ids[tl.r0..end]) or n == t.f.opts.short_join)) continue;
            // a tail over a saved reply replays alone (`finish`: the stashed part only)
            if (t.rows) |b| if (!b.ss.state(q.slot).ced.covers(tl.r0, end)) continue;
            segs[n] = .{ .slot = q.slot, .start = tl.r0, .ids = ids[tl.r0..end] };
            n += 1;
        }
        if (n < 2 or !try pf.replayRunnable(t.f, segs[0..n])) return;
        try t.onSlot(segs[0].slot); // the slots' pending windows kept (every rank), as each `finish` does
        var slots: [16]u32 = undefined;
        for (segs[0..n], slots[0..n]) |seg, *x| x.* = seg.slot;
        var out: [16]pf.Replayed = undefined;
        t.f.replayMulti(slots[0..n], &out) catch |err| {
            // refused on every rank before a launch: each prompt's `finish` replays its own tail
            if (!follow.recoverable(follow.op_ced_multi, err)) return err;
            std.log.scoped(.dsv41).warn("replay runs: a run of {d} tails was refused before its first launch ({t}), each is replayed alone", .{ n, err });
            return;
        };
        for (out[0..n]) |o| {
            t.replayed[o.slot] = true;
            try t.handTapsAt(o.slot, o.at, o.rows, o.row0);
        }
        t.replay_runs += 1;
        if (t.replay_runs == 1 or t.replay_runs % 256 == 0) std.log.scoped(.dsv41).info("replay runs: {d} (this one {d} slots' tails in one run)", .{ t.replay_runs, n });
    }

    /// T > 0: the sampling the sampler keys (null: greedy); refused without a sampler.
    fn keyedOf(t: *const GpuTarget, sampling: ?lanes.Sampling) !?lanes.Sampling {
        if (!samp.sampled(sampling)) return null;
        if (t.sampler == null) return error.Sampling;
        return sampling;
    }

    /// The keyed choice of "w.logits" row `row`, drawn at `draw`.
    fn pickOne(t: *GpuTarget, row: u32, s: lanes.Sampling, draw: u64) !u32 {
        var one: [1]u32 = undefined;
        try t.sampler.?.choose(row, 1, s, &.{draw}, &one);
        return one[0];
    }

    fn keep(p: *anyopaque, slot: u32, path: []const u32) anyerror!void {
        const t = self_(p);
        if (t.rows) |b| return b.keepPath(slot, path);
        if (slot != 0) return error.Slots;
        if (t.tree.live) return t.f.keep(try t.tree.keep(path));
        // a chain keeps rows 0..k: the forward commits row 0 + k accepted drafts
        for (path, 0..) |row, i| if (row != i) return error.NotAChain;
        if (path.len == 0) return error.NotAChain;
        try t.f.keep(@intCast(path.len - 1));
    }

    fn taps(p: *anyopaque, slot: u32) iface.Taps {
        const t = self_(p);
        if (t.rows) |b| if (b.tapsOf(slot)) |x| return .{ .address = x.address, .rows = x.rows, .stride = @intCast(t.f.cfg.dspark_targets.items().len * t.f.cfg.hidden) };
        const n: u32 = if (t.f.slot.pending) |w| w.n else @intCast(t.f.ids.len);
        const D: u32 = t.f.cfg.hidden;
        const k: u32 = @intCast(t.f.cfg.dspark_targets.items().len);
        return .{ .address = t.f.runner.addressOf("w.taps") orelse 0, .rows = n, .stride = k * D, .map = t.tree.map() };
    }

    /// The tree resolver's chains: a chain window through `window` (its rules and refusals), dropped on every rank.
    const chains: branches.Chains.VTable = .{ .run = chainRun, .drop = chainDrop, .scored = chainScored };

    fn chainRun(p: *anyopaque, slot: u32, start: u64, tokens: []const u32, draws: []const u64, sampling: ?lanes.Sampling, out: []u32) anyerror!void {
        const t = self_(p);
        var one = [_][]u32{out};
        const masks = try t.chainMasks(tokens.len);
        defer t.f.gpa.free(masks);
        return window(p, &.{.{ .slot = slot, .start = start, .tokens = tokens, .parents = null, .draws = draws, .sampling = sampling, .masks = masks }}, &one);
    }

    /// TF_DSV41_TREE: the tree windows so far, logged at the first, the first under a grammar and every 256th.
    fn noteTree(t: *GpuTarget, masked: bool) void {
        t.masked_trees += @intFromBool(masked);
        const st = t.tree.stats;
        if (st.trees != 1 and st.trees % 256 != 0 and !(masked and t.masked_trees == 1)) return;
        std.log.scoped(.dsv41).info("tree windows: {d} ({d} under a grammar), {d} chains, {d} rows run again", .{ st.trees, t.masked_trees, st.chains, st.rerun_rows });
    }

    /// A tree chain's bits: chain row i takes the tree row the resolver put there (empty without a grammar).
    fn chainMasks(t: *GpuTarget, n: usize) ![]u32 {
        return @import("target_masks.zig").chain(t.f.gpa, t.tree_masks, t.tree_rows, t.tree.rows[0..n]);
    }

    fn chainScored(p: *anyopaque, s: iface.Segment, out: []u32) anyerror!void {
        const t = self_(p);
        const masks = try t.chainMasks(s.tokens.len);
        defer t.f.gpa.free(masks);
        var chain = s;
        chain.masks = masks;
        var one = [_][]u32{out};
        return window(p, &.{chain}, &one);
    }

    fn chainDrop(p: *anyopaque, slot: u32) anyerror!void {
        if (slot != 0) return error.Slots;
        return self_(p).f.drop();
    }

    fn empty(t: *GpuTarget, slot: u32) !void {
        t.tree.clear();
        if (t.rows) |b| return b.release(slot);
        if (slot != 0) return error.Slots;
        try t.f.release();
    }
    fn abandon(t: *GpuTarget, slot: u32) void {
        if (slot >= t.releasing.len) return;
        t.releasing[slot] = true;
        t.abandoning[slot] = true;
        t.completeRelease(slot) catch |e| {
            if (!quiet) std.log.err("dsv41 abandon {d}: {t}", .{ slot, e });
        };
    }
    fn available(p: *anyopaque, slot: u32) bool {
        const t = self_(p);
        return slot < t.releasing.len and !t.releasing[slot];
    }
    fn completeRelease(t: *GpuTarget, slot: u32) !void {
        t.clearMedia(slot);
        if (t.abandoning[slot]) try t.empty(slot) else try t.releaseNow(slot);
        t.releasing[slot] = false;
        t.abandoning[slot] = false;
    }
    fn releaseChecked(p: *anyopaque, slot: u32) !void {
        const t = self_(p);
        if (slot >= t.releasing.len) return error.Slots;
        t.releasing[slot] = true;
        if (!t.defer_release) try t.completeRelease(slot);
    }
    fn release(p: *anyopaque, slot: u32) void {
        releaseChecked(p, slot) catch |e| {
            if (!quiet) std.log.err("dsv41 release {d}: {t}", .{ slot, e });
        };
    }
    fn releaseNow(t: *GpuTarget, slot: u32) !void {
        if (t.rows) |b| {
            if (t.sessions) |ss| if (!(t.own_prefill and t.prompt_tail == .verify)) {
                b.saveTurn(slot, ss) catch {
                    try b.release(slot);
                };
                return;
            } else if (t.keepsReply()) {
                // the unverified window goes; the entry ends at the last kept row
                try b.drop(slot);
                b.saveTurn(slot, ss) catch |e| {
                    if (!quiet) std.log.scoped(.dsv41).warn("sessions: slot {d}: the turn's end not saved ({t})", .{ slot, e });
                    try b.release(slot);
                };
                return;
            };
            return b.release(slot);
        }
        if (slot != 0) return error.Slots;
        t.tree.clear();
        if (t.sessions) |ss| {
            if (t.own_prefill and t.prompt_tail == .verify) {
                if (!t.keepsReply()) return t.f.release();
                if (t.f.slot.pending != null) try t.f.drop();
                _ = ss.save() catch {
                    try t.f.release();
                    return;
                };
                return;
            }
            if (t.f.slot.pending) |w| try t.f.keep(w.n - 1);
            _ = ss.save() catch {
                try t.f.release();
                return;
            };
            return;
        }
        try t.f.release();
    }
};
