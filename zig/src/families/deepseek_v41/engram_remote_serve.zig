//! A small service to engram_link.zig's handshake for tests: the packed tables of a folder in memory, one address, one
//! client after another. The service that runs is the one in memory-service/; this one shows the reader against real cards.
const std = @import("std");
const tp = @import("tp");
const abi = tp.verbs_abi;
const sock = tp.sock;
const link = @import("engram_link.zig");
const er = @import("engram_rows.zig");
const manifest = @import("engram_manifest.zig");

/// spoil: one byte of table 2's last record changed. mute: `after_ms` after a client came its queues are gone and its line stays,
/// as when the cable is out. loading: the answer of a service that is not ready.
pub const Fault = enum { none, spoil, mute, loading };

/// Serves `dir`'s tables at `host:port` until the process ends.
pub fn run(a: std.mem.Allocator, io: std.Io, dir: []const u8, host: []const u8, port: u16, fault: Fault, after_ms: u64) !void {
    const text = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dir, manifest.filename }), a, .limited(1 << 20));
    const m = try manifest.Manifest.parse(a, text);
    var v = try tp.Verbs.open(null);
    var ports: [16]tp.roce_verbs.Port = undefined;
    const card = for (ports[0..tp.roce_verbs.scanPorts(&v, &ports)]) |p| {
        var nb: [32]u8 = undefined;
        const ip = p.ipv4 orelse continue;
        if (std.mem.eql(u8, host, try std.fmt.bufPrint(&nb, "{d}.{d}.{d}.{d}", .{ ip[0], ip[1], ip[2], ip[3] }))) break p;
    } else return error.NoHca;
    const ctx = try v.openDevice(card.spec.name[0..card.spec.name_len]);
    const pd = v.api.ibv_alloc_pd(ctx) orelse return error.VerbsFailed;
    const cq = v.api.ibv_create_cq(ctx, 16, null, null, 0) orelse return error.VerbsFailed;
    const gid = try v.gid(ctx, 1, card.spec.gid.?);
    const attr = try v.port(ctx, 1);
    var held: [link.max_tables]link.Held = @splat(.{});
    for (m.tables, 0..) |t, i| {
        const mem = try std.Io.Dir.cwd().readFileAllocOptions(io, try std.fs.path.join(a, &.{ dir, t.file }), a, .limited(1 << 40), .fromByteUnits(4096), null);
        if (fault == .spoil and i == 1) mem[mem.len - 1] ^= 1;
        const mr = v.api.ibv_reg_mr(pd, mem.ptr, mem.len, abi.access_remote_read) orelse return error.VerbsFailed;
        held[i] = .{ .addr = @intFromPtr(mem.ptr), .len = mem.len, .rkey = mr.rkey };
    }
    const ls = try sock.listen(host, port);
    std.debug.print("serving {d} tables at {s}:{d}\n", .{ m.tables.len, host, port });
    while (true) {
        const fd = try sock.accept(ls, sock.nowNs() + 3600 * std.time.ns_per_s);
        var h: link.Hello = undefined;
        sock.recvExact(fd, std.mem.asBytes(&h), sock.nowNs() + 2 * std.time.ns_per_s) catch {
            sock.close(fd);
            continue;
        };
        var w: link.Welcome = .{ .queues = h.queues, .reads = h.reads, .gid = gid.raw, .mtu = @min(h.mtu, @as(u32, @intCast(attr.active_mtu))) };
        if (fault == .loading) w.status = .loading;
        for (0..h.tables) |i| {
            const want = h.get(i);
            const at = for (m.tables, 0..) |t, k| {
                if (std.meta.eql(want, link.Table{ .layer = t.layer, .lo = t.lo, .hi = t.hi, .total = t.total, .size = t.size, .sha = t.sha })) break k;
            } else {
                w.status = .identity;
                _ = try std.fmt.bufPrint(&w.text, "layer {d} is not one I hold", .{want.layer});
                break;
            };
            w.table[i] = held[at];
        }
        var qps: [link.max_queues]*abi.Qp = undefined;
        var made: usize = 0;
        if (w.status == .ready) for (h.queue[0..h.queues], w.queue[0..h.queues]) |theirs, *mine| {
            const k = abi.mask;
            var init: abi.QpInitAttr = .{ .send_cq = cq, .recv_cq = cq, .cap = .{ .max_send_wr = 1, .max_recv_wr = 1, .max_send_sge = 1, .max_recv_sge = 1, .max_inline_data = 0 }, .qp_type = abi.qpt_rc };
            const q = v.api.ibv_create_qp(pd, &init) orelse return error.VerbsFailed;
            qps[made] = q;
            made += 1;
            var x: abi.QpAttr = .{ .qp_state = abi.qps_init, .port_num = 1, .qp_access_flags = abi.access_remote_read };
            if (v.api.ibv_modify_qp(q, &x, k.state | k.pkey_index | k.port | k.access_flags) != 0) return error.VerbsFailed;
            x = .{ .qp_state = abi.qps_rtr, .path_mtu = @intCast(w.mtu), .dest_qp_num = theirs.qpn, .rq_psn = theirs.psn, .min_rnr_timer = 12, .max_dest_rd_atomic = @intCast(h.reads) };
            x.ah_attr = .{ .grh = .{ .dgid = .{ .raw = h.gid }, .sgid_index = card.spec.gid.?, .hop_limit = 64 }, .is_global = 1, .port_num = 1 };
            if (v.api.ibv_modify_qp(q, &x, k.state | k.av | k.path_mtu | k.dest_qpn | k.rq_psn | k.max_dest_rd_atomic | k.min_rnr_timer) != 0) return error.VerbsFailed;
            mine.* = .{ .qpn = q.qp_num, .psn = 77 };
        };
        sock.sendAll(fd, std.mem.asBytes(&w)) catch {};
        std.debug.print("rank {d}: {t}\n", .{ h.rank, w.status });
        // until the client's end of the line
        var b: [1]u8 = undefined;
        if (fault == .mute) {
            sock.sleepNs(after_ms * std.time.ns_per_ms);
            for (qps[0..made]) |q| _ = v.api.ibv_destroy_qp(q);
            made = 0;
        }
        sock.recvExact(fd, &b, null) catch {};
        for (qps[0..made]) |q| _ = v.api.ibv_destroy_qp(q);
        sock.close(fd);
    }
}
