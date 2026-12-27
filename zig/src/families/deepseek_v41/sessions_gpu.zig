//! Sessions on the GPU path: DeepSeek-V4.1's side of the family-neutral store over the paged pool (snapshot, resume).

const std = @import("std");
const quiet = @import("builtin").is_test; // a test's stderr is the build runner's channel
const pf = @import("forward_prefill.zig");
const cuda = @import("cuda");
const kv = @import("kv");
const fwd = @import("forward.zig");
const eh = @import("engram_host.zig");
const kvs = @import("cuda_kv.zig");
const buffers = @import("buffers.zig");
const ced = @import("ced.zig");
const rowmode = @import("rowmode.zig");
const slots_mod = @import("slots.zig");
const graphs = @import("graphs.zig");
const lockstep = @import("lockstep.zig");
const dspark_emit = @import("dspark_emit.zig");

const sessions = kv.sessions;
const Store = sessions.Store;
const Blob = sessions.disk.Blob;

pub const Error = error{ NoPool, BadBlob, SlotNotActive };

pub const Options = struct {
    /// TF_DSV41_SESSIONS (default 1)
    enabled: bool = true,
    disk: ?[]const u8 = null,
    disk_budget: u64 = 64 << 30,
    disk_min_tokens: u64 = 1024,
    /// TF_SESSIONS_DISK_URING (default 1): batched ids reads on one io_uring
    uring: bool = true,
    /// TF_DSV41_SESSION_RESIDENT / _RESIDENT_GIB: idle chats and bytes kept in RAM (null: unlimited; 0: none idle)
    resident: ?u32 = null,
    resident_bytes: ?u64 = null,
    /// TF_DSV41_SESSION_RAM_MIB (default 256)
    ram_bytes: u64 = 256 << 20,
    staging_mib: u32 = 128,
    skip_covered: bool = false,
    delta: bool = false,
    /// TF_DSV41_SESSION_SLOTS=1: the store with several live slots too (default off)
    several: bool = false,
    /// TF_DSV41_SESSION_REWIND=1: a prompt that parts from a longer entry resumes inside it (replay mode; default off)
    rewind: bool = false,
    /// TF_DSV41_SESSION_DISK_THREAD=1: files written and read on the store's thread, the wait agreed (session_jobs.zig)
    disk_thread: bool = false,
    /// TF_DSV41_SESSION_KEEP_REPLY (default 0): the served shape saves a turn's end, the reply included
    keep_reply: bool = false,
    /// TF_DSV41_SESSION_STOP_S (default 60; 0: off): a planned stop parks idle chats to NVMe for up to this long
    stop_s: u32 = 60,
    /// TF_DSV41_SESSION_STOP_GIB: bytes the stop writes at most (null: 90% of the NVMe budget, so no trim takes them)
    stop_bytes: ?u64 = null,
};

fn flag(name: [:0]const u8) !bool {
    return @import("sys").environment.read(bool, name, false);
}

/// The store's policy from the family's options: an unset residency stays unlimited, as sessions.Policy reads null.
fn policy(o: Options) sessions.store.Policy {
    return .{ .ram_bytes = o.ram_bytes, .chats = o.resident, .resident_bytes = o.resident_bytes, .skip_covered = o.skip_covered, .delta = o.delta, .async_io = o.disk_thread };
}

test "the default session options keep idle chats unlimited; an explicit 0 keeps none" {
    const unset = policy(.{});
    try std.testing.expectEqual(@as(?u32, null), unset.chats);
    try std.testing.expectEqual(@as(?u64, null), unset.resident_bytes);
    const zero = policy(.{ .resident = 0, .resident_bytes = 0 });
    try std.testing.expectEqual(@as(?u32, 0), zero.chats);
    try std.testing.expectEqual(@as(?u64, 0), zero.resident_bytes);
}

pub fn optionsFromEnv() !Options {
    var o: Options = .{};
    o.enabled = try @import("sys").environment.read(bool, "TF_DSV41_SESSIONS", o.enabled);
    o.disk = try @import("sys").environment.path("TF_DSV41_SESSION_DISK", @import("sys").environment.Process.get(.{}, "TF_DSV41_SESSION_DISK"));
    if (try @import("sys").environment.read(?f64, "TF_DSV41_SESSION_DISK_GIB", null)) |v| o.disk_budget = @intFromFloat(v * (1 << 30));
    o.disk_min_tokens = try @import("sys").environment.read(u64, "TF_DSV41_SESSION_DISK_MIN", o.disk_min_tokens);
    o.uring = try @import("sys").environment.read(bool, "TF_SESSIONS_DISK_URING", o.uring);
    o.resident = try @import("sys").environment.read(?u32, "TF_DSV41_SESSION_RESIDENT", o.resident);
    if (try @import("sys").environment.read(?f64, "TF_DSV41_SESSION_RESIDENT_GIB", null)) |v| o.resident_bytes = @intFromFloat(v * (1 << 30));
    if (try @import("sys").environment.read(?u64, "TF_DSV41_SESSION_RAM_MIB", null)) |v| o.ram_bytes = v << 20;
    o.staging_mib = try @import("sys").environment.read(u32, "TF_DSV41_SESSION_STAGING_MIB", o.staging_mib);
    o.skip_covered = try flag("TF_DSV41_SESSION_SKIP_COVERED");
    o.delta = try flag("TF_DSV41_SESSION_DELTA");
    o.several = try flag("TF_DSV41_SESSION_SLOTS");
    o.rewind = try flag("TF_DSV41_SESSION_REWIND");
    o.disk_thread = try flag("TF_DSV41_SESSION_DISK_THREAD");
    // the byte budget counts pages a park in flight still holds, so it would evict too much
    if (o.disk_thread and o.resident_bytes != null) {
        if (!quiet) std.log.scoped(.dsv41).err("TF_DSV41_SESSION_DISK_THREAD=1 does not go with TF_DSV41_SESSION_RESIDENT_GIB", .{});
        return error.InvalidEnvironment;
    }
    o.keep_reply = try @import("sys").environment.read(bool, "TF_DSV41_SESSION_KEEP_REPLY", o.keep_reply);
    o.stop_s = try @import("sys").environment.read(u32, "TF_DSV41_SESSION_STOP_S", o.stop_s);
    if (try @import("sys").environment.read(?f64, "TF_DSV41_SESSION_STOP_GIB", null)) |v| o.stop_bytes = @intFromFloat(v * (1 << 30));
    return o;
}

/// What the store is opened over: the live slots and the drafter's blocks (0: drafts off; for the RAM measure only).
pub const Shape = struct { slots: u32 = 1, ds_blocks: u32 = 0, checkpoint: ?[32]u8 = null };

/// One device role of the bounded state at its address when run; `stride`: unviewed stacked role, base + slot x stride.
pub const Piece = struct { role: []const u8, len: usize, stride: u64 = 0 };

pub const Sessions = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    f: *fwd.Forward,
    kx: *kvs.Kv,
    store: Store,
    disk: ?*sessions.Disk = null,
    pieces: []Piece,
    bounded_bytes: u64,
    /// each slot's committed ids (prefill and kept windows append): a saved entry's ids
    hist: []std.ArrayList(i32),
    /// each slot's prompt key words (empty: the committed ids are the key; an image prompt's
    /// rows are keyed by the pictures' content so two different pictures never share a state)
    keys: []std.ArrayList(u32),
    /// each slot's drafter context start (0 after a reset, pos - n after restoring n rows), for the measure
    ds_valid: []u64,
    measure: kv.sess.Measure,
    /// several slots: the operations run on the activated slot (checked)
    slot_set: ?*slots_mod.SlotSet = null,
    names: std.heap.ArenaAllocator,
    stats: struct { admits: u64 = 0, spills: u64 = 0, waits: u64 = 0, damaged: u64 = 0, rewinds: u64 = 0 } = .{},
    /// TF_DSV41_SESSION_REWIND in replay mode: a prompt that parts from a longer entry resumes there (`findInside`)
    rewind: bool = false,
    /// several ranks: a restore's verdict agreed (one rank's damaged file sends every rank to a fresh prefill)
    agreement: ?graphs.Agreement = null,
    /// full mode: the drafter's rings ride in the snapshot; a restore sets the pass's context start through `ds_set`
    ds_rings: bool = false,
    ds_set: ?DsSet = null,
    /// TF_DSV41_SESSION_DISK_THREAD: drive work on the store's thread, its end agreed (session_jobs.zig)
    disk_thread: bool = false,
    /// the restore `startRestore` began for the operation at hand
    restoring: ?*sessions.jobs.Job = null,
    /// a planned stop's limits (Options.stop_s, stop_bytes) and the files it parked or found, most recent first
    stop_s: u32 = 60,
    stop_bytes: ?u64 = null,
    stop_keys: std.ArrayList(sessions.prefix.Digest) = .empty,
    /// rank 0: the spills `poolPlan` named, by identity, until an admission applies them (`resumePlanned`)
    spill_plan: std.ArrayList(sessions.store.Planned) = .empty,
    spill_ids: std.ArrayList(u32) = .empty,

    pub const DsSet = struct { ctx: *anyopaque, set: *const fn (ctx: *anyopaque, slot: u32, valid: u64) void, get: ?*const fn (*anyopaque, u32) u64 = null };

    /// The store over the forward's pool (after Runner.bind: the bounded roles have addresses).
    pub fn init(gpa: std.mem.Allocator, io: std.Io, f: *fwd.Forward, plan: *const buffers.Plan, o: Options, shape: Shape) !*Sessions {
        const kx = f.kv orelse return error.NoPool;
        if (kx.slots.len != shape.slots) return error.SlotRange;
        const s = try gpa.create(Sessions);
        errdefer gpa.destroy(s);
        s.* = .{ .gpa = gpa, .io = io, .f = f, .kx = kx, .store = undefined, .pieces = &.{}, .bounded_bytes = 0, .hist = &.{}, .keys = &.{}, .ds_valid = &.{}, .measure = undefined, .names = std.heap.ArenaAllocator.init(gpa) };
        errdefer s.names.deinit();
        const na = s.names.allocator();
        s.hist = try na.alloc(std.ArrayList(i32), shape.slots);
        @memset(s.hist, .empty);
        s.keys = try na.alloc(std.ArrayList(u32), shape.slots);
        @memset(s.keys, .empty);
        s.ds_valid = try na.alloc(u64, shape.slots);
        @memset(s.ds_valid, 0);
        // the bounded roles in a fixed order (both ranks); in row mode a slot's bytes are the plan's / S
        var list: std.ArrayList(Piece) = .empty;
        var la = std.heap.ArenaAllocator.init(gpa);
        defer la.deinit();
        const layers = try f.backbone(la.allocator());
        for (layers) |L| {
            for ([_][]const u8{ "swa.v", "swa.s", "carry" }) |part| {
                const role = try std.fmt.allocPrint(na, "s.L{d}.{s}", .{ L, part });
                const size = plan.sizes.get(role) orelse continue;
                if (f.runner.addressOf(role) == null) return error.Unbound;
                const stacked = shape.slots > 1 and (rowmode.isRing(role) or rowmode.isCarry(role));
                if (stacked and size % shape.slots != 0) return error.Unbound;
                const len = if (stacked) size / shape.slots else size;
                try list.append(na, .{ .role = role, .len = len });
                s.bounded_bytes += len;
            }
        }
        // CED replay: the stash ring (planned in replay mode only; one ring: a prompt's prefill runs on one slot alone)
        for (ced.roles) |role| if (plan.sizes.get(role)) |len| {
            if (f.runner.addressOf(role) == null) return error.Unbound;
            try list.append(na, .{ .role = role, .len = len });
            s.bounded_bytes += len;
        };
        // full mode with drafts: the drafter's rings; replay mode: the decoder replay rewrites what the drafter reads
        const replay = pf.state(f).mode == .replay;
        if (!replay and shape.ds_blocks > 0) {
            const rr: u64 = @intCast(dspark_emit.ringRows(f.cfg));
            for (plan.sizes.keys(), plan.sizes.values()) |role, size| {
                if (!std.mem.startsWith(u8, role, "s.L")) continue;
                const v = std.mem.endsWith(u8, role, ".ring.v");
                if (!v and !std.mem.endsWith(u8, role, ".ring.s")) continue;
                const L = std.fmt.parseInt(u32, role["s.L".len .. std.mem.indexOfScalarPos(u8, role, 3, '.') orelse continue], 10) catch continue;
                if (L < f.cfg.layers) continue;
                const row: u64 = if (v) 576 else 8;
                if (size % (rr * row) != 0) return error.Unbound;
                const ring_slots = size / (rr * row);
                if (f.runner.addressOf(role) == null) return error.Unbound;
                const len = size / ring_slots;
                try list.append(na, .{ .role = try na.dupe(u8, role), .len = len, .stride = if (ring_slots > 1) len else 0 });
                s.bounded_bytes += len;
                s.ds_rings = true;
            }
        }
        s.pieces = list.items;
        // the snapshot as the RAM tier measures it (kv/sess.zig): replay keeps the rings below the decoder
        var rings: u64 = 0;
        var carries: u64 = 0;
        const d = if (replay) try ced.decoderStart(f.cfg) else f.cfg.layers;
        for (layers) |L| {
            if (L < d) rings += 1;
            if (f.cfg.isKvSource(L) and f.cfg.compressRatio(L) == 2) carries += 1;
        }
        s.measure = .{ .rings = rings, .window = f.cfg.window, .carries = carries, .head_dim = f.cfg.head_dim, .hidden = f.cfg.hidden, .hc = f.cfg.hc_mult, .ds_blocks = shape.ds_blocks, .replay = replay };
        if (o.disk) |root| {
            // the tier's compat ident: the families' layout, the split and this rank (a file is one rank's rows)
            var h = std.crypto.hash.sha2.Sha256.init(.{});
            for (kx.layout.families()) |fam| h.update(std.mem.asBytes(&[_]u32{ fam.ratio, fam.row_bytes, @intFromBool(fam.split) }));
            h.update(std.mem.asBytes(&[_]u32{ kx.world, kx.rank, kx.pool.page }));
            const checkpoint = shape.checkpoint orelse return error.MissingCheckpointIdentity;
            const identity = @import("session_identity.zig");
            const semantics = identity.semantics(.{ .config = f.cfg.*, .options = f.opts, .mode = pf.state(f).mode, .ds_blocks = shape.ds_blocks, .images = f.images, .image_bias = f.image_bias });
            identity.bind(&h, checkpoint, layers, s.pieces, &semantics);
            var full: [32]u8 = undefined;
            h.final(&full);
            // the staging set (TF_DSV41_SESSION_STAGING_MIB) in 8 MiB chunks: a park's or restore's host transient
            s.disk = try sessions.Disk.open(gpa, io, .{ .root = root, .compat = full[0..16].*, .rank = kx.rank, .world = kx.world, .budget = o.disk_budget, .fresh_start = false, .min_tokens = o.disk_min_tokens, .staging = @max(2, o.staging_mib / 8), .chunk = 8 << 20, .uring = o.uring });
        }
        errdefer if (s.disk) |dd| dd.close();
        s.store = try Store.init(gpa, io, &kx.pool, kx.dev.store(), s.disk, policy(o));
        errdefer s.store.deinit();
        s.disk_thread = o.disk_thread and s.disk != null;
        s.stop_s = o.stop_s;
        s.stop_bytes = o.stop_bytes;
        if (f.comm.world() > 1) s.agreement = try graphs.Agreement.init(f.runner.d, f.comm, f.runner.stream);
        if (s.disk != null) {
            const kept = if (s.agreement) |*a| try s.store.reconcileSplit(a.peer()) else try s.store.reconcile();
            if (!quiet and kept > 0 and f.comm.rank() == 0) std.log.scoped(.dsv41).info("sessions: reconciled {d} saved conversations from NVMe", .{kept});
        }
        f.sess = .{ .ptr = s, .reserve = reserveFn, .commit = commitFn, .save = saveFn, .restore = restoreFn, .reset = resetFn, .prompt = promptFn, .admit = admitFn, .rewind = rewindFn, .park = parkFn };
        return s;
    }

    fn reserveFn(ptr: *anyopaque, ids: []const u32) !void {
        const s: *Sessions = @ptrCast(@alignCast(ptr));
        try s.reserveAt(s.cur(), ids);
    }
    fn commitFn(ptr: *anyopaque, ids: []const u32) anyerror!void {
        const s: *Sessions = @ptrCast(@alignCast(ptr));
        try s.commitAt(s.cur(), ids);
    }

    fn saveFn(ptr: *anyopaque) anyerror!void {
        const s: *Sessions = @ptrCast(@alignCast(ptr));
        _ = try s.save();
    }

    fn promptFn(ptr: *anyopaque) anyerror!void {
        const s: *Sessions = @ptrCast(@alignCast(ptr));
        _ = try s.savePrompt();
    }

    fn resetFn(ptr: *anyopaque) anyerror!void {
        const s: *Sessions = @ptrCast(@alignCast(ptr));
        try s.reset();
    }

    fn restoreFn(ptr: *anyopaque, id: u32, want: fwd.Forward.Want, ids: []const i64) anyerror!void {
        const s: *Sessions = @ptrCast(@alignCast(ptr));
        const p = try s.gpa.alloc(u32, ids.len);
        defer s.gpa.free(p);
        for (ids, p) |t, *y| y.* = @intCast(t);
        _ = try s.restoreAs(id, want, if (ids.len > 0) p else null);
    }

    fn rewindFn(ptr: *anyopaque, id: u32, want: fwd.Forward.Want, ids: []const i64) anyerror!void {
        const s: *Sessions = @ptrCast(@alignCast(ptr));
        const p = try s.gpa.alloc(u32, ids.len);
        defer s.gpa.free(p);
        for (ids, p) |t, *y| y.* = @intCast(t);
        _ = try s.rewindAs(id, want, p);
    }

    /// A follower: the leader's admission (forward.zig op_sess_admit: [op, need, n, key_len, key..., spilled ids...]).
    fn admitFn(ptr: *anyopaque, msg: []const i64) anyerror!void {
        const s: *Sessions = @ptrCast(@alignCast(ptr));
        if (msg.len < 4 or msg[1] < 0 or msg[2] < 0 or msg[3] < 0) return error.BadPlan;
        const n: usize = @intCast(msg[2]);
        const kn: usize = @intCast(msg[3]);
        if (kn > msg.len or n > msg.len or msg.len != 4 + kn + n) return error.BadPlan;
        if (msg[1] > std.math.maxInt(u32)) return error.BadPlan;
        try s.setKeyMsg(msg[4 .. 4 + kn]);
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(s.gpa);
        for (msg[4 + kn ..]) |x| {
            if (x < 0 or x > std.math.maxInt(u32)) return error.BadPlan;
            try ids.append(s.gpa, @intCast(x));
        }
        try s.applyAdmit(@intCast(msg[1]), ids.items);
    }

    fn parkFn(ptr: *anyopaque, id: ?u32) anyerror!void {
        const s: *Sessions = @ptrCast(@alignCast(ptr));
        if (id) |x| try s.parkIdle(x) else s.stampParked();
    }

    pub const StopPark = struct { idle: u32 = 0, parked: u32 = 0, bytes: u64 = 0, ns: u64 = 0, cut: ?[]const u8 = null };

    /// Rank 0 at a planned stop, after the drain: idle chats parked to NVMe, most recently used first, within the
    /// time and byte limits, every rank in the leader's order. A chat a file already holds costs nothing.
    pub fn parkOnStop(s: *Sessions) !StopPark {
        var r: StopPark = .{};
        const d = s.disk orelse return r;
        if (s.stop_s == 0) return r;
        var leaves: std.ArrayList(u32) = .empty;
        defer leaves.deinit(s.gpa);
        try s.store.idleLeavesNewestFirst(&leaves);
        r.idle = @intCast(leaves.items.len);
        const cap = s.stop_bytes orelse d.opts.budget / 10 * 9;
        const t0 = @import("phases.zig").nowNs();
        const deadline = t0 + @as(u64, s.stop_s) * std.time.ns_per_s;
        for (leaves.items) |id| {
            if (@import("phases.zig").nowNs() >= deadline) {
                r.cut = "TF_DSV41_SESSION_STOP_S";
                break;
            }
            if (r.bytes >= cap) {
                r.cut = "TF_DSV41_SESSION_STOP_GIB";
                break;
            }
            const before = d.stats.bytes_written;
            try s.f.sendSessPark(id);
            try s.parkIdle(id);
            r.bytes += d.stats.bytes_written - before;
            r.parked += 1;
        }
        try s.f.sendSessPark(null);
        s.stampParked();
        r.ns = @import("phases.zig").nowNs() - t0;
        return r;
    }

    /// One idle entry to the NVMe tier (every rank): parked, or dropped when the tier refuses it or a rank's write fails.
    fn parkIdle(s: *Sessions, id: u32) !void {
        const d = s.disk orelse return error.NoDisk;
        if (!s.store.index.has(id) or !s.store.entry(id).ram) return error.BadPlan;
        const key = s.store.entry(id).key;
        _ = try s.store.evict(id);
        try s.settleParks();
        if (d.get(key) != null) try s.stop_keys.append(s.gpa, key);
    }

    /// The stop's files restamped so a restart's scan orders them as they were used: the most recent newest.
    fn stampParked(s: *Sessions) void {
        const d = s.disk orelse return;
        _ = d.stampNewestFirst(s.stop_keys.items);
        s.stop_keys.clearRetainingCapacity();
    }

    pub fn drain(s: *Sessions) !void {
        try s.f.runner.stream.synchronize();
        try s.kx.dev.io.synchronize();
        try s.store.settleAll();
    }
    pub fn close(s: *Sessions) !void {
        try s.drain();
        s.deinitAfterDrain();
    }
    pub fn deinitAfterDrain(s: *Sessions) void {
        s.f.sess = null;
        if (s.agreement) |*a| a.deinit();
        s.store.deinit();
        if (s.disk) |d| d.close();
        for (s.hist) |*h| h.deinit(s.gpa);
        for (s.keys) |*k| k.deinit(s.gpa);
        s.stop_keys.deinit(s.gpa);
        s.spill_plan.deinit(s.gpa);
        s.spill_ids.deinit(s.gpa);
        s.names.deinit();
        s.gpa.destroy(s);
    }

    /// The slot the one-slot operations run on (the pool's current slot: slots.zig `activate`).
    pub fn cur(s: *const Sessions) u32 {
        return s.kx.slot.id;
    }

    /// Several slots: the slot's views must be the bound ones (its rings, carries and `Forward.Slot`).
    fn active(s: *const Sessions) !void {
        const ss = s.slot_set orelse return;
        if (ss.active != s.cur()) return error.SlotNotActive;
    }

    /// The active slot's prompt key words (empty: the committed ids are the key). One copy per slot.
    pub fn setKey(s: *Sessions, key: ?[]const u32) !void {
        const k = &s.keys[s.cur()];
        k.clearRetainingCapacity();
        const src = key orelse return;
        try k.ensureUnusedCapacity(s.gpa, src.len);
        for (src) |w| {
            if (w > std.math.maxInt(i32)) return error.BadToken;
            k.appendAssumeCapacity(@intCast(w));
        }
    }

    /// A follower's key words from the leader's admission message.
    fn setKeyMsg(s: *Sessions, words: []const i64) !void {
        const k = &s.keys[s.cur()];
        k.clearRetainingCapacity();
        try k.ensureUnusedCapacity(s.gpa, words.len);
        for (words) |x| {
            if (x < 0 or x > std.math.maxInt(i32)) return error.BadToken;
            k.appendAssumeCapacity(@intCast(x));
        }
    }

    /// Slot `slot` committed `ids` (prefill segments and kept windows on the active slot; row windows by slot).
    /// Rows inside the active prompt key commit as its key words; rows past it as their ids.
    pub fn commitAt(s: *Sessions, slot: u32, ids: []const u32) !void {
        try s.reserveAt(slot, ids);
        const h = &s.hist[slot];
        const base = h.items.len;
        const key = s.keys[slot].items;
        for (ids, 0..) |t, i| s.hist[slot].appendAssumeCapacity(@intCast(kv.vision_pieces.commitWord(key, base + i, t)));
    }

    pub fn reserveAt(s: *Sessions, slot: u32, ids: []const u32) !void {
        if (slot >= s.hist.len) return error.SlotRange;
        for (ids) |t| if (t > std.math.maxInt(i32)) return error.BadToken;
        try s.hist[slot].ensureUnusedCapacity(s.gpa, ids.len);
    }
    // -- the bounded state (store.Bounded) ----

    pub const Snap = @import("session_snapshot.zig").Snap;

    /// The "slot" blob: position, tail length, tail; then (CED) the stash's from / hi and ids; then the drafter's rows.
    pub const ced_at: usize = 16 + 4 * eh.max_ngram;
    pub const ds_at: usize = ced_at + 16 + 4 * ced.ring;
    pub const slot_bytes: usize = ds_at + 8;

    pub fn validStart(s: *const Sessions) u64 {
        if (s.ds_set) |ds| if (ds.get) |get| return get(ds.ctx, s.cur());
        return s.ds_valid[s.cur()];
    }
    /// The active slot's bounded state now (device to host, after the stream's work).
    pub fn snapshot(s: *Sessions) !*Snap {
        try s.active();
        const r = s.f.runner;
        var activity: @import("round_progress.zig").Progress.Scope = if (r.progress) |progress| progress.begin(.snapshot) else .{ .owner = null };
        defer activity.end();
        try r.stream.synchronize();
        const p = try s.gpa.create(Snap);
        errdefer s.gpa.destroy(p);
        const sl = &s.f.slot;
        const ds = if (s.measure.ds_blocks > 0) kv.sess.dsRows(sl.pos, s.validStart(), s.measure.window) else 0;
        const stash = if (s.measure.replay) kv.sess.stashRows(sl.pos, sl.ced.from) else 0;
        p.* = .{ .owner = s, .bytes = try s.gpa.alloc(u8, s.bounded_bytes), .pos = sl.pos, .tail = sl.tail, .tail_len = sl.tail_len, .stash = sl.ced, .ds_rows = ds, .measure = s.measure.bytes(sl.pos, stash, ds) };
        errdefer s.gpa.free(p.bytes);
        var at: usize = 0;
        for (s.pieces) |pc| {
            const addr = (r.addressOf(pc.role) orelse return error.Unbound) + s.cur() * pc.stride;
            try cuda.DeviceBuffer.download(.{ .d = r.d, .ptr = addr, .len = pc.len }, 0, p.bytes[at..][0..pc.len]);
            at += pc.len;
        }
        return p;
    }

    pub fn uploadSnap(s: *Sessions, p: *const Snap) !void {
        const r = s.f.runner;
        var at: usize = 0;
        for (s.pieces) |pc| {
            const addr = (r.addressOf(pc.role) orelse return error.Unbound) + s.cur() * pc.stride;
            try s.f.upload(addr, p.bytes[at..][0..pc.len]);
            at += pc.len;
        }
        s.f.slot.pos = p.pos;
        s.f.slot.tail = p.tail;
        s.f.slot.tail_len = p.tail_len;
        s.f.slot.ced = p.stash;
        s.ds_valid[s.cur()] = p.pos - p.ds_rows;
        s.dsRestored();
    }

    /// The drafter's rings came back with the entry: its context starts at pos - rows.
    fn dsRestored(s: *Sessions) void {
        if (!s.ds_rings) return;
        const h = s.ds_set orelse return;
        h.set(h.ctx, s.cur(), s.ds_valid[s.cur()]);
    }

    pub fn uploadBlobs(s: *Sessions, bs: []const Blob) !void {
        const m = try @import("session_codec.zig").validate(s, bs);
        const r = s.f.runner;
        for (s.pieces) |pc| {
            const blob = for (bs) |b| {
                if (std.mem.eql(u8, b.name, pc.role)) break b;
            } else unreachable;
            const addr = (r.addressOf(pc.role) orelse return error.Unbound) + s.cur() * pc.stride;
            try s.f.upload(addr, blob.bytes);
        }
        s.f.slot.pos = m.pos;
        s.f.slot.tail = m.tail;
        s.f.slot.tail_len = m.tail_len;
        s.f.slot.ced = m.stash;
        s.ds_valid[s.cur()] = m.pos - m.ds;
        s.dsRestored();
    }

    // -- the operations (every rank, the leader's order) ----

    /// An entry for the slot's committed ids (null: a duplicate), then the slot's pages go back (the entry holds them).
    pub fn save(s: *Sessions) !?u32 {
        const h = &s.hist[s.cur()];
        if (h.items.len != s.f.slot.pos or s.f.slot.pending != null) return error.BadWindow;
        try s.f.sendSess(.save, 0);
        if (h.items.len == 0) return null;
        const snap = try s.snapshot();
        var bounded = snap.bounded();
        bounded.logical_bytes = snap.measure;
        const id = s.store.save(s.kx.slot, bounded, h.items, s.tag(), 0) catch |e| {
            Snap.release(snap);
            return e;
        };
        try s.reset();
        // the residency budget past the save: the least recently used chats parked (streamed) or dropped
        try s.settleParks();
        return id;
    }

    /// The served shape's prompt snapshot at its replay point; the slot keeps its pages and goes on prefilling.
    pub fn savePrompt(s: *Sessions) !?u32 {
        const h = &s.hist[s.cur()];
        if (h.items.len != s.f.slot.pos or s.f.slot.pending != null) return error.BadWindow;
        if (pf.state(s.f).mode == .replay and s.f.slot.ced.hi != s.f.slot.pos) return error.BadWindow;
        // a stash shorter than the tail leans on decoder rings an NVMe entry does not describe: no snapshot
        const st = &s.f.slot.ced;
        if (pf.state(s.f).mode == .replay and st.dec != null and st.from > 0 and st.hi - st.from < ced.keep) return null;
        try s.f.sendSess(.prompt, 0);
        if (h.items.len == 0) return null;
        const snap = try s.snapshot();
        var bounded = snap.bounded();
        bounded.logical_bytes = snap.measure;
        const id = s.store.save(s.kx.slot, bounded, h.items, s.tag(), prompt_kind) catch |e| {
            Snap.release(snap);
            return e;
        };
        try s.settleParks();
        return id;
    }

    fn agreeing(s: *Sessions) ?lockstep.Agree {
        const x = (if (s.agreement) |*a| a else return null).agree();
        return .{ .ctx = x.ctx, .all = x.all };
    }

    /// The files this operation parked: written already, or waited for together with the other ranks.
    fn settleParks(s: *Sessions) !void {
        if (!s.disk_thread) return s.store.settleAll();
        try @import("session_jobs.zig").settle(&s.store, s.agreeing(), s.io, s.f.comm.rank());
    }

    /// A restore's or rewind's file read begun, and every rank's waited for; what this rank could not begin is its verdict.
    fn startRestore(s: *Sessions, id: u32, want: ?fwd.Forward.Want) !void {
        const begun: anyerror!void = s.beginRestore(id, want);
        try @import("session_jobs.zig").wait(&s.store, s.agreeing(), s.io);
        return begun;
    }

    fn beginRestore(s: *Sessions, id: u32, want: ?fwd.Forward.Want) !void {
        if (want) |w| try w.check(&s.store.index, id);
        if (!s.store.entry(id).ram) s.restoring = try s.store.beginRestore(id, s.kx.slot);
    }

    /// A begun restore the operation did not take (it was refused first): settled, its rows dropped with the slot's.
    fn dropRestoring(s: *Sessions) !void {
        const j = s.restoring orelse return;
        s.restoring = null;
        var r = (s.store.settle(j) catch |e| return if (lockstep.isFatal(e)) e else {}) orelse return;
        r.deinit(s.gpa);
    }

    /// sessions.Entry.kind: a prompt's replay point (a turn's end is 0)
    const prompt_kind: u32 = 1;

    /// The entries' tag (sessions.Tag's CED field): replay entries never resume full ones, nor full ones replay's.
    fn tag(s: *const Sessions) u32 {
        return if (pf.state(s.f).mode == .replay) ced.tag else ced.tag_fast;
    }

    /// The slot empty, its pages back (a session entry may hold them), its reservation gone.
    pub fn reset(s: *Sessions) !void {
        try s.kx.release();
        s.f.slot = .{};
        s.hist[s.cur()].clearRetainingCapacity();
        s.keys[s.cur()].clearRetainingCapacity();
        s.ds_valid[s.cur()] = 0;
    }

    /// Admits the request, then restores the longest entry strictly prefixing `prompt`; its position (0: none).
    pub fn resume_(s: *Sessions, prompt: []const u32, max_new: ?u64) !u64 {
        if (s.f.slot.pos != 0 or s.kx.slot.len != 0) return error.SlotNotEmpty;
        return (try @import("request_admission.zig").resumeRequest(s, prompt, &.{}, max_new orelse 0)).at;
    }

    /// The longest saved entry that strictly prefixes `prompt` (a row must remain to prefill) and ends outside every
    /// image of `spans` (the prompt's, kv/vision_pieces.zig `findOutside`), null: none.
    pub fn find(s: *Sessions, prompt: []const u32, spans: []const [2]u64) !?sessions.store.Hit {
        const ids = try s.gpa.alloc(i32, prompt.len);
        defer s.gpa.free(ids);
        for (ids, prompt) |*d, t| d.* = @intCast(t);
        const h = try kv.vision_pieces.findOutside(&s.store, s.tag(), ids, spans);
        const whole: ?sessions.store.Hit = if (h) |x| (if (x.pos >= prompt.len) null else x) else null;
        return (try s.findInside(ids, spans, if (whole) |x| x.pos else 0)) orelse whole;
    }

    /// TF_DSV41_SESSION_REWIND: where the prompt parts from a longer entry (`pos` below the entry's own), when that saves
    /// more rows past `at` (the longest whole entry's end) than the rewind runs again; no image row among those.
    fn findInside(s: *Sessions, ids: []const i32, spans: []const [2]u64, at: u64) !?sessions.store.Hit {
        if (!s.rewind or ids.len == 0) return null;
        const rows: u64 = try ced.rewindRows(s.f.cfg);
        var end: u64 = ids.len - 1; // a row must remain to prefill
        const hit = while (true) {
            const x = (try s.store.findInside(s.tag(), ids, end, at + 2 * rows)) orelse return null;
            end = for (spans) |sp| {
                if (sp[0] < x.pos and sp[1] > x.pos - rows - eh.max_ngram) break sp[0];
            } else break x;
        };
        s.store.last.resumed = @intCast(hit.pos);
        return hit;
    }

    /// The pool decision for a request (kv/sess.zig `admit`; the round planner's: kv/sched.zig).
    pub fn poolPlan(s: *Sessions, n: u64, max_new: u64, hit: ?sessions.store.Hit, held: []const u32, extra: u32, spills: *std.ArrayList(u32)) !kv.sess.Plan {
        const p = try kv.sess.admit(&s.store, hit, n, max_new, s.kx.slot.capacity, held, extra, spills);
        // one record an id (a pass plans again for every waiting request): bounded by the entries
        for (spills.items) |id| {
            const now = s.store.planned(id);
            for (s.spill_plan.items) |*x| {
                if (x.id == id) {
                    x.* = now;
                    break;
                }
            } else try s.spill_plan.append(s.gpa, now);
        }
        return p;
    }

    /// The planned spills that are still the planned RAM entries; the followers get this list, so every rank agrees.
    fn livePlanned(s: *Sessions, spills: []const u32) ![]const u32 {
        if (spills.len == 0) {
            s.spill_plan.clearRetainingCapacity();
            return spills;
        }
        var plan: std.ArrayList(sessions.store.Planned) = .empty;
        defer plan.deinit(s.gpa);
        for (spills) |id| {
            var known: ?sessions.store.Planned = null;
            for (s.spill_plan.items) |x| {
                if (x.id == id) known = x;
            }
            // an id never planned here is checked as it stands (live and in RAM)
            if (known orelse if (s.store.index.has(id)) s.store.planned(id) else null) |p| try plan.append(s.gpa, p);
        }
        s.spill_plan.clearRetainingCapacity();
        try s.store.stillPlanned(plan.items, &s.spill_ids);
        if (s.spill_ids.items.len != spills.len) std.log.scoped(.dsv41).info("sessions: {d} of {d} planned spills left RAM before the admission; it spills the rest", .{ spills.len - s.spill_ids.items.len, spills.len });
        return s.spill_ids.items;
    }

    pub const Resumed = struct { at: u64 = 0, damaged: bool = false, miss: sessions.store.Miss = .{} };

    /// The round planner's admission into the empty slot: `spills` evicted, `hit` restored, `miss` the account (#3686).
    pub fn resumePlanned(s: *Sessions, prompt: []const u32, need: u32, hit: ?sessions.store.Hit, spills: []const u32, miss: sessions.store.Miss) !Resumed {
        if (s.f.slot.pos != 0 or s.kx.slot.len != 0) return error.SlotNotEmpty;
        s.stats.admits += 1;
        const live = try s.livePlanned(spills);
        try s.f.sendSessAdmit(need, live, s.keys[s.cur()].items);
        try s.applyAdmit(need, live);
        s.ds_valid[s.cur()] = 0;
        var r = try s.resumeHit(prompt, hit);
        r.miss = miss;
        return r;
    }

    fn resumeHit(s: *Sessions, prompt: []const u32, hit: ?sessions.store.Hit) !Resumed {
        const h = hit orelse return .{};
        const n = prompt.len;
        if (h.pos < s.store.entry(h.id).pos) {
            const e = s.store.entry(h.id);
            const inside: fwd.Forward.Want = .{ .pos = e.pos, .key = e.key };
            const to = prompt[0..@intCast(h.pos)];
            try s.f.sendRewind(h.id, inside, to);
            if (!try s.rewindAs(h.id, inside, to)) return .{ .damaged = true };
            s.stats.rewinds += 1;
            std.log.scoped(.dsv41).info("sessions: slot {d} resumed {d} of {d} prompt tokens inside an entry of {d} from {s}", .{ s.cur(), h.pos, n, inside.pos, if (h.ram) "RAM" else "NVMe" });
            return .{ .at = h.pos };
        }
        // out of RAM no tokens are indexed: the history is the prompt's prefix
        const ids: ?[]const u32 = if (s.store.entry(h.id).ram) null else prompt[0..@intCast(h.pos)];
        const want: fwd.Forward.Want = .{ .pos = h.pos, .key = s.store.entry(h.id).key };
        try s.f.sendRestore(h.id, want, ids);
        if (!try s.restoreAs(h.id, want, ids)) return .{ .damaged = true };
        std.log.scoped(.dsv41).info("sessions: slot {d} resumed {d} of {d} prompt tokens from {s}", .{ s.cur(), h.pos, n, if (h.ram) "RAM" else "NVMe" });
        return .{ .at = h.pos };
    }

    fn applyAdmit(s: *Sessions, need: u32, spills: []const u32) !void {
        // two admissions of one round may plan the same coldest entries: one that left already is skipped on every rank
        for (spills) |id| if (s.store.index.has(id)) {
            _ = try s.store.evict(id);
        };
        if (spills.len > 0) try s.settleParks();
        s.stats.spills += spills.len;
        s.kx.slot.reserve(need);
    }

    /// Entry `id` into the empty slot, agreed (lockstep.zig); false: not back on some rank, so a miss everywhere.
    pub fn restore(s: *Sessions, id: u32, ids: ?[]const u32) !bool {
        return s.restoreAs(id, null, ids);
    }

    pub fn restoreAs(s: *Sessions, id: u32, want: ?fwd.Forward.Want, ids: ?[]const u32) !bool {
        if (s.f.slot.pos != 0 or s.kx.slot.len != 0) return error.SlotNotEmpty;
        try s.active();
        const pos = if (want) |w| w.pos else s.store.entry(id).pos;
        const begun: anyerror!void = if (s.disk_thread) s.startRestore(id, want) else {};
        const got: anyerror!void = if (begun) |_| s.restoreOn(id, want, ids) else |e| e;
        if (!try lockstep.agreed(s.agreeing(), got, "a session restore", s.f.comm.rank())) {
            try s.dropRestoring();
            try s.kx.truncate(0);
            s.f.slot = .{};
            s.hist[s.cur()].clearRetainingCapacity();
            s.ds_valid[s.cur()] = 0;
            // a cache miss from here: the entry out of RAM and its file deleted, on every rank alike
            try s.store.forgetDamaged(id, want);
            s.stats.damaged += 1;
            if (!quiet) std.log.scoped(.dsv41).warn("sessions: slot {d}: the entry of {d} tokens did not come back; its prompt prefills from 0", .{ s.cur(), pos });
            return false;
        }
        try s.kx.dev.syncTables();
        return true;
    }

    /// The first `ids.len` rows of the longer entry `id` into the empty slot, then the passes that rebuild the state a
    /// snapshot there would hold (every rank, in lockstep); false: not back on some rank, so a miss everywhere.
    pub fn rewindAs(s: *Sessions, id: u32, want: fwd.Forward.Want, ids: []const u32) !bool {
        if (s.f.slot.pos != 0 or s.kx.slot.len != 0) return error.SlotNotEmpty;
        try s.active();
        const begun: anyerror!void = if (s.disk_thread) s.startRestore(id, want) else {};
        const got: anyerror!void = if (begun) |_| s.rewindOn(id, want, ids) else |e| e;
        if (!try lockstep.agreed(s.agreeing(), got, "a session rewind", s.f.comm.rank())) {
            try s.dropRestoring();
            try s.kx.truncate(0);
            s.f.slot = .{};
            s.hist[s.cur()].clearRetainingCapacity();
            s.ds_valid[s.cur()] = 0;
            // as restoreAs: a cache miss from here, the entry gone on every rank alike
            try s.store.forgetDamaged(id, want);
            s.stats.damaged += 1;
            if (!quiet) std.log.scoped(.dsv41).warn("sessions: slot {d}: no resume at {d} inside the entry of {d} tokens; its prompt prefills from 0", .{ s.cur(), ids.len, want.pos });
            return false;
        }
        try s.kx.dev.syncTables();
        try pf.rewind(s.f, ids[@intCast(s.f.slot.pos)..]);
        if (s.f.slot.pos != ids.len) return error.RestoredPosition;
        return true;
    }

    /// This rank's pages for `rewindAs`; the slot stands where the passes start, its history up to there.
    fn rewindOn(s: *Sessions, id: u32, want: fwd.Forward.Want, ids: []const u32) !void {
        try want.check(&s.store.index, id);
        const rows = try ced.rewindRows(s.f.cfg);
        if (ids.len <= rows + eh.max_ngram) return error.BadLength;
        const from = ids.len - rows;
        const words = try s.gpa.alloc(i32, ids.len);
        defer s.gpa.free(words);
        for (ids, words) |t, *w| w.* = @intCast(t);
        if (!try s.store.sharesPages(id, words)) return error.NotTheEntry;
        if (s.store.entry(id).ram) try s.store.adoptRam(id, s.kx.slot, ids.len) else {
            try s.restoreDisk(id);
            try s.kx.truncate(ids.len);
        }
        const h = &s.hist[s.cur()];
        try h.resize(s.gpa, from);
        @memcpy(h.items, words[0..from]);
        s.f.slot = .{ .pos = from };
        if (s.f.engram) |e| pf.tailOf(&s.f.slot, ids[0..from], e.max_ngram - 1);
        s.ds_valid[s.cur()] = 0;
    }

    /// This rank's restore of `id`: pages and bounded state (RAM or NVMe), the position, the slot's history.
    fn restoreOn(s: *Sessions, id: u32, want: ?fwd.Forward.Want, ids: ?[]const u32) !void {
        if (want) |w| try w.check(&s.store.index, id);
        const e = s.store.entry(id);
        const pos = e.pos;
        if (e.ram) {
            const b = try s.store.restoreRam(id, s.kx.slot);
            try s.uploadSnap(@ptrCast(@alignCast(b.ptr)));
        } else try s.restoreDisk(id);
        if (s.f.slot.pos != pos) return error.RestoredPosition;
        const h = &s.hist[s.cur()];
        try h.resize(s.gpa, pos);
        // RAM: the path's indexed tokens; NVMe: the ids the leader sent (its prompt's prefix)
        const given: ?[]i32 = if (ids) |x| try s.gpa.alloc(i32, x.len) else null;
        defer if (given) |gv| s.gpa.free(gv);
        if (given) |gv| for (ids.?, gv) |t, *y| {
            y.* = @intCast(t);
        };
        try s.store.historyOf(id, given, h.items);
    }

    fn restoreDisk(s: *Sessions, id: u32) !void {
        const j = s.restoring orelse try s.store.beginRestore(id, s.kx.slot);
        s.restoring = null;
        var restored = (try s.store.settle(j)) orelse return error.BadBlob;
        defer restored.deinit(s.gpa);
        try s.uploadBlobs(restored.blobs);
    }

    /// Every RAM entry parked to the NVMe tier now (a server parks through the budget).
    pub fn parkAll(s: *Sessions) !u32 {
        var n: u32 = 0;
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(s.gpa);
        var id = s.store.oldest;
        while (id != sessions.store.none) : (id = s.store.entry(id).extra.newer) try ids.append(s.gpa, id);
        for (ids.items) |e| if (try s.store.beginPark(e)) |j| {
            _ = try s.store.settle(j);
            n += 1;
        };
        return n;
    }
};
