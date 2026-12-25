//! The store's parks while its own thread writes them (Policy.async_io): how far they are, what they came to, and
//! letting go of them all. A caller with several ranks agrees each step with the others before it settles.
const sm = @import("store.zig");
const Store = sm.Store;

/// The parks in flight: how many, and the bounded bytes that leave RAM when they are settled.
pub const Leaving = struct { count: u32 = 0, bytes: u64 = 0 };

pub fn leaving(s: *Store) Leaving {
    var n: Leaving = .{};
    for (s.pending.items) |j| if (j.kind == .park) {
        n.count += 1;
        if (s.index.get(j.entry).extra.bounded) |b| n.bytes += b.vtable.nbytes(b.ptr);
    };
    return n;
}

/// Every submitted job has run (well or not): settling them waits for nothing.
pub fn done(s: *Store) bool {
    for (s.pending.items) |j| if (!j.done()) return false;
    return true;
}

/// The first failed park of the finished ones.
pub fn result(s: *Store) anyerror!void {
    for (s.pending.items) |j| if (j.kind == .park) if (j.err) |e| return e;
}

/// Every park in flight taken back: its file, if this rank wrote one, deleted, and its entry gone. The same entries
/// leave on every rank whatever each rank's own drive did.
pub fn abandon(s: *Store) !void {
    while (s.pending.items.len > 0) {
        const j = s.pending.items[0];
        if (j.kind != .park) return error.RestorePending;
        s.runner.?.wait(j);
        if (j.err == null) {
            s.disk.?.discard(j.src.key);
            j.err = error.ParkAbandoned;
        }
        const id = j.entry;
        const why = j.err.?;
        _ = s.settle(j) catch |e| if (e == why) null else return e;
        s.index.get(id).extra.file = false;
        try s.drop(id);
    }
}
