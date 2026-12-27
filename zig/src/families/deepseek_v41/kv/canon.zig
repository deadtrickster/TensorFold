//! TF_DSV41_CANON_ROWS (0: off): prompt snapshots, marks and pieces only at multiples of this many rows.
//! A prompt's logits depend on where its reading is cut, so a resume is exact only at a cut a cold read also makes:
//! with canonical cuts a resumed prompt reads its rows in the pieces a cold read of it does.

/// Set once at startup (kv/sched.zig `Settings.fromEnv`), read by the planner, the save point and the marks.
pub var rows: u64 = 0;

/// `g`, or the canonical rows when they are on.
pub fn grid(g: u64) u64 {
    return if (rows > 0) rows else g;
}
