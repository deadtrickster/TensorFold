//! TF_DSV41_ATTN_WRITE: a written round's attention with chosen keys on attn_wr.cuh (image dsv41_attn), split_kernel's bytes: a block
//! for each (row, piece of 128 keys) with all 32 heads. 3 to 8 rows: a row's five blocks are one cluster (8 of them fit a GB10 at
//! once); 9 to 32: single blocks, the partials through global memory. Every other launch stays on split_kernel.

const std = @import("std");
const cuda = @import("cuda");
const ops = @import("kernels_ops.zig");
const attn = @import("kernels_shapes.zig").attn;
const fitShared = cuda.qlinear.block.experts.fitShared;

pub const name: [:0]const u8 = "TF_DSV41_ATTN_WRITE";
/// one chat, several chats (slots given)
pub const cl_symbols = [2][:0]const u8{ "tf_dsv41_attn_wr_cl", "tf_dsv41_attn_wr_cl_rows" };
pub const one_symbols = [2][:0]const u8{ "tf_dsv41_attn_wr", "tf_dsv41_attn_wr_rows" };
pub const NT: u32 = 256;
pub const smem: u32 = 90240; // PF_SMEM of attn_pf.cuh (sm_121 allows 101,376 a block)
pub const cluster: u32 = attn.NCH;

pub fn knob(raw: ?[]const u8) !bool {
    return @import("sys").environment.value(bool, name, raw, false);
}

pub const Form = enum { split, cluster, single };

/// The faster form at each row count, MEASURED on a GB10 (attn/write/kit): split_kernel up to 2 rows; past 32 not measured.
pub fn form(rows: c_int) Form {
    return switch (rows) {
        3...8 => .cluster,
        9...32 => .single,
        else => .split,
    };
}

/// The launches the kernel is built for: 32 heads, 4 bits of k, chosen keys, no window ends, q un-rotated.
fn fits(a: attn.Args, kw: u32, has_hi: bool, split: u32) bool {
    return split > 0 and kw == 4 and !has_hi and a.H == 32 and a.has_comp != 0 and a.qrope != 0 and a.ts <= 512;
}

pub fn takes(a: attn.Args, kw: u32, has_hi: bool, split: u32) bool {
    return fits(a, kw, has_hi, split) and form(a.R) != .split;
}

pub const Set = struct {
    cl: [2]cuda.Function,
    one: [2]cuda.Function,

    pub fn resolve(m_attn: cuda.Module, optin: u32) !Set {
        var s: Set = undefined;
        inline for (.{ &s.cl, &s.one }, .{ cl_symbols, one_symbols }) |fs, names| for (fs, names) |*f, n| {
            f.* = try m_attn.function(n);
            if (!try fitShared(f.*, n, smem, optin)) return error.SharedMemoryTooSmall;
        };
        return s;
    }

    pub fn launch(s: Set, o: ops.Ops, a: attn.Args, rows: bool) !void {
        var args: cuda.Args = .{};
        args.add(a);
        const grid: [3]usize = .{ attn.NCH, 1, @intCast(a.R) };
        const i = @intFromBool(rows);
        return switch (form(a.R)) {
            .cluster => o.go(s.cl[i], grid, NT, smem, .{ .x = cluster }, &args),
            .single => o.go(s.one[i], grid, NT, smem, null, &args),
            .split => error.Unsupported,
        };
    }
};

/// TF_DSV41_ATTN_WRITE_FEW: 1 to 4 rows on attn_wh.cuh, 16 heads a block, a row's blocks in clusters of five, the same bytes.
/// MEASURED on a GB10 (attn/write/kit2): four clusters a row win at 1 and 2 rows, two at 3 and 4 (eight clusters fit at once).
pub const few = struct {
    pub const name: [:0]const u8 = "TF_DSV41_ATTN_WRITE_FEW";
    pub const four_symbols = [2][:0]const u8{ "tf_dsv41_attn_wh_4", "tf_dsv41_attn_wh_4_rows" };
    pub const two_symbols = [2][:0]const u8{ "tf_dsv41_attn_wh_2", "tf_dsv41_attn_wh_2_rows" };
    pub const smem: u32 = 87680; // WH_SMEM of attn_wh.cuh
    pub const max_rows = 4;

    pub fn knob(raw: ?[]const u8) !bool {
        return @import("sys").environment.value(bool, few.name, raw, false);
    }

    pub fn takes(a: attn.Args, kw: u32, has_hi: bool, split: u32) bool {
        return fits(a, kw, has_hi, split) and a.R <= max_rows;
    }

    pub const Set = struct {
        four: [2]cuda.Function,
        two: [2]cuda.Function,

        pub fn resolve(m_attn: cuda.Module, optin: u32) !few.Set {
            var s: few.Set = undefined;
            inline for (.{ &s.four, &s.two }, .{ four_symbols, two_symbols }) |fs, names| for (fs, names) |*f, n| {
                f.* = try m_attn.function(n);
                if (!try fitShared(f.*, n, few.smem, optin)) return error.SharedMemoryTooSmall;
            };
            return s;
        }

        pub fn launch(s: few.Set, o: ops.Ops, a: attn.Args, rows: bool) !void {
            var args: cuda.Args = .{};
            args.add(a);
            const i = @intFromBool(rows);
            const clusters: usize = if (a.R <= 2) 4 else 2;
            try o.go(if (clusters == 4) s.four[i] else s.two[i], .{ attn.NCH, clusters, @intCast(a.R) }, NT, few.smem, .{ .x = cluster }, &args);
        }
    };
};
