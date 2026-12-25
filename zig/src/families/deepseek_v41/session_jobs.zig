//! TF_DSV41_SESSION_DISK_THREAD=1: the sessions' drive work on the store's own thread, its end agreed by every rank.
//!
//! Without it each rank writes (and reads back) a kept conversation on the thread that launches its work, and goes on
//! when its own drive is done. The rank with the faster drive then enters the next exchange alone, the pool's 16-byte
//! page vote, and gives the pair up when the other's drive takes longer than the link's timeout (120 s): PeerFailed
//! with every send completed and the slower rank one exchange short, MiaAI-Lab 2x #295. A drive only one rank finds
//! full ended the pair the same way.
//! Here a rank whose drive still works says so: the wait is a row of short votes, each begun and finished by every
//! rank, so no exchange is ever as long as a drive.

const std = @import("std");
const sessions = @import("kv").sessions;
const lockstep = @import("lockstep.zig");
const parks = sessions.parks;

/// Between two votes: short beside any write, long beside a vote.
const pause: std.Io.Duration = .fromMilliseconds(1);

/// Returns when every rank's submitted jobs have run. Every rank calls it at the same point of the leader's order.
pub fn wait(store: *sessions.Store, agree: ?lockstep.Agree, io: std.Io) !void {
    const g = agree orelse {
        for (store.pending.items) |j| store.runner.?.wait(j);
        return;
    };
    while (!try g.all(g.ctx, parks.done(store))) try io.sleep(pause, .awake);
}

/// The parks an operation started, settled on every rank or, when one rank could not write its part, on none.
pub fn settle(store: *sessions.Store, agree: ?lockstep.Agree, io: std.Io, rank: u32) !void {
    try wait(store, agree, io);
    if (try lockstep.agreed(agree, parks.result(store), "a kept conversation's write", rank)) return store.settleAll();
    try parks.abandon(store);
}
