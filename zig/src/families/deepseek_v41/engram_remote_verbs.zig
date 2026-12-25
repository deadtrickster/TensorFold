//! TF_DSV41_ENGRAM_REMOTE's network card side: the handshake with the service on the other machine (engram_link.zig) and
//! one-sided RDMA reads of single records from its memory. No program over there runs for a row.
//!
//! Sixteen queues: eight for the small batches of a written word, eight for a prompt piece's thousands of records, so a
//! round's few rows never wait behind a piece that is being read ahead. A queue has at most 16 reads on the wire; what is
//! posted beyond that the card sends as answers come in, without this program.
const std = @import("std");
const quiet = @import("builtin").is_test;
const tp = @import("tp");
const abi = tp.verbs_abi;
const sock = tp.sock;
const link = @import("engram_link.zig");
const format = @import("engram_rows.zig");
const c = std.c;
const page = format.page;
const row_bytes = format.row_bytes;
const log = std.log.scoped(.dsv41);

const queues = link.max_queues;
const small_queues = 8;
/// A batch of more records than this is a prompt piece's (a round's widest window is 128 tokens, 1,536 records).
const small_rows = 1536;
/// Records posted at a time; the last of them reports.
const stretch = 64;
const depth = 4096; // records a queue holds: two tables of a piece and the piece read ahead fit
const cq_depth = 8192;
const reads_in_flight = 16;
/// 4.096 us << 10: an answer that is lost is asked for again after 4 ms (up to four times that), inside the 50 ms limit.
const ack_timeout = 10;
const start_ns = 2 * std.time.ns_per_s;
const wr_rdma_read = 4;

const Buf = struct { mem: []align(page) u8, mr: *abi.Mr, used: bool };

pub const Remote = struct {
    gpa: std.mem.Allocator,
    v: tp.Verbs,
    fd: sock.Fd,
    ctx: *abi.Context,
    pd: *abi.Pd,
    cq: *abi.Cq,
    qp: [queues]?*abi.Qp = @splat(null),
    held: [link.max_tables]link.Held,
    /// records a queue still has room for, and completions not yet taken
    room: [queues]u32 = @splat(depth),
    owed: u32 = 0,
    next: [2]u32 = .{ 0, 0 },
    bufs: std.ArrayList(Buf) = .empty,
    last_status: c_int = 0,

    fn of(p: *anyopaque) *Remote {
        return @ptrCast(@alignCast(p));
    }

    pub fn asLink(m: *Remote) link.Link {
        return .{ .ptr = m, .vtable = &.{ .take = take, .give = give, .post = post, .poll = poll, .there = there, .cut = cut, .close = close } };
    }

    fn take(p: *anyopaque, n: usize) anyerror![]align(page) u8 {
        const m = of(p);
        var best: ?*Buf = null;
        for (m.bufs.items) |*b| if (!b.used and b.mem.len >= n and (best == null or b.mem.len < best.?.mem.len)) {
            best = b;
        };
        const b = best orelse try m.grow(n);
        b.used = true;
        return b.mem;
    }

    /// One more registered buffer of the next power of two from 64 KiB.
    fn grow(m: *Remote, n: usize) !*Buf {
        const size = try std.math.ceilPowerOfTwo(usize, @max(n, 64 << 10));
        const mem = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(page), size);
        errdefer std.heap.page_allocator.free(mem);
        @memset(mem, 0);
        try m.bufs.ensureUnusedCapacity(m.gpa, 1);
        const mr = m.v.api.ibv_reg_mr(m.pd, mem.ptr, mem.len, abi.access_local_write) orelse return error.VerbsFailed;
        m.bufs.appendAssumeCapacity(.{ .mem = mem, .mr = mr, .used = false });
        return &m.bufs.items[m.bufs.items.len - 1];
    }

    fn give(p: *anyopaque, buf: []align(page) u8) void {
        for (of(p).bufs.items) |*b| if (b.mem.ptr == buf.ptr) {
            b.used = false;
            return;
        };
        unreachable;
    }

    fn post(p: *anyopaque, tag: u32, ti: u32, lo: u64, buf: []align(page) u8, rows: []const u64, from: usize) link.Failure!link.Posted {
        const m = of(p);
        const lkey = for (m.bufs.items) |b| {
            if (b.mem.ptr == buf.ptr) break b.mr.lkey;
        } else unreachable;
        const bulk = rows.len > small_rows;
        const first: u32 = if (bulk) small_queues else 0;
        const count: u32 = if (bulk) queues - small_queues else small_queues;
        // a small batch is spread so that every queue has as few on it as can be
        const part: usize = if (bulk) stretch else std.math.clamp(std.math.divCeil(usize, rows.len, count) catch unreachable, 1, stretch);
        const base = m.held[ti].addr + format.header_bytes;
        const rkey = m.held[ti].rkey;
        var wr: [stretch]abi.SendWr = undefined;
        var sge: [stretch]abi.Sge = undefined;
        var at = from;
        var owed: u32 = 0;
        var full: u32 = 0;
        while (at < rows.len and full < count and m.owed < cq_depth - 1) {
            const q = first + m.next[@intFromBool(bulk)];
            m.next[@intFromBool(bulk)] = (m.next[@intFromBool(bulk)] + 1) % count;
            const n = @min(part, rows.len - at);
            if (m.room[q] < n) {
                full += 1;
                continue;
            }
            full = 0;
            for (rows[at..][0..n], at.., 0..) |row, k, i| {
                sge[i] = .{ .addr = @intFromPtr(buf.ptr) + k * row_bytes, .length = row_bytes, .lkey = lkey };
                wr[i] = .{
                    .wr_id = 0,
                    .next = if (i + 1 < n) &wr[i + 1] else null,
                    .sg_list = @ptrCast(&sge[i]),
                    .num_sge = 1,
                    .opcode = wr_rdma_read,
                    .send_flags = if (i + 1 == n) abi.send_signaled else 0,
                    .remote_addr = base + (row - lo) * row_bytes,
                    .rkey = rkey,
                };
            }
            wr[n - 1].wr_id = @as(u64, tag) << 32 | q << 16 | @as(u32, @intCast(n));
            var bad: ?*abi.SendWr = null;
            if (m.ctx.ops.post_send(m.qp[q].?, &wr[0], &bad) != 0) return error.EngramRemoteFailed;
            m.room[q] -= @intCast(n);
            m.owed += 1;
            owed += 1;
            at += n;
        }
        return .{ .records = at - from, .owed = owed };
    }

    fn poll(p: *anyopaque, tags: []u32) link.Failure!usize {
        const m = of(p);
        if (m.owed == 0) return 0;
        var wc: [64]abi.Wc = undefined;
        const n = m.ctx.ops.poll_cq(m.cq, @intCast(@min(tags.len, wc.len)), &wc);
        if (n < 0) return error.EngramRemoteFailed;
        for (wc[0..@intCast(n)], tags[0..@intCast(n)]) |w, *tag| {
            if (w.status != abi.wc_success) {
                m.last_status = w.status;
                if (!quiet) log.err("engram: a read from the other machine failed: {s} (status {d}, vendor {d})", .{ m.v.statusText(w.status), w.status, w.vendor_err });
                return error.EngramRemoteFailed;
            }
            tag.* = @intCast(w.wr_id >> 32);
            m.room[@as(u16, @truncate(w.wr_id >> 16))] += @as(u16, @truncate(w.wr_id));
            m.owed -= 1;
        }
        return @intCast(n);
    }

    /// The service sends nothing after its one answer: a byte, an end or an error is the end of the line.
    fn there(p: *anyopaque) bool {
        var b: [1]u8 = undefined;
        const n = c.recv(of(p).fd, &b, 1, std.posix.MSG.PEEK | std.posix.MSG.DONTWAIT);
        return n < 0 and (std.posix.errno(n) == .AGAIN or std.posix.errno(n) == .INTR);
    }

    fn cut(p: *anyopaque) void {
        const m = of(p);
        for (&m.qp) |*q| if (q.*) |x| {
            _ = m.v.api.ibv_destroy_qp(x);
            q.* = null;
        };
        if (m.fd >= 0) sock.close(m.fd);
        m.fd = -1;
    }

    fn close(p: *anyopaque) void {
        const m = of(p);
        cut(p); // before the memory goes
        for (m.bufs.items) |b| {
            _ = m.v.api.ibv_dereg_mr(b.mr);
            std.heap.page_allocator.free(b.mem);
        }
        m.bufs.deinit(m.gpa);
        _ = m.v.api.ibv_destroy_cq(m.cq);
        _ = m.v.api.ibv_dealloc_pd(m.pd);
        _ = m.v.api.ibv_close_device(m.ctx);
        m.v.close();
        m.gpa.destroy(m);
    }

    fn modify(m: *Remote, q: *abi.Qp, a: abi.QpAttr, bits: c_int) !void {
        var x = a;
        if (m.v.api.ibv_modify_qp(q, &x, bits) != 0) return error.VerbsFailed;
    }
};

pub const Opened = union(enum) { link: link.Link, no: link.Why };

/// Connects to the service at `s` for this rank's `tables`. Not there, still loading, other tables, no card: `no`.
pub fn open(gpa: std.mem.Allocator, s: link.Settings, rank: u32, world: u32, tables: []const link.Table) !Opened {
    if (tables.len == 0 or tables.len > link.max_tables) return error.BadEngramRemote;
    const until = sock.nowNs() + start_ns; // the connect, the question and the answer together
    const fd = sock.connect(s.host, s.port, until) catch return .{ .no = .absent };
    var keep_fd = false;
    defer if (!keep_fd) sock.close(fd);

    var v = tp.Verbs.open(null) catch return .{ .no = .device };
    var keep = false;
    defer if (!keep) v.close();
    const port = cardOf(&v, fd) orelse return .{ .no = .device };
    const ctx = v.openDevice(port.spec.name[0..port.spec.name_len]) catch return .{ .no = .device };
    defer if (!keep) {
        _ = v.api.ibv_close_device(ctx);
    };
    const attr = v.port(ctx, 1) catch return .{ .no = .device };
    const gid = v.gid(ctx, 1, port.spec.gid.?) catch return .{ .no = .device };
    const pd = v.api.ibv_alloc_pd(ctx) orelse return .{ .no = .device };
    defer if (!keep) {
        _ = v.api.ibv_dealloc_pd(pd);
    };
    const cq = v.api.ibv_create_cq(ctx, cq_depth, null, null, 0) orelse return .{ .no = .device };
    defer if (!keep) {
        _ = v.api.ibv_destroy_cq(cq);
    };
    const m = try gpa.create(Remote);
    defer if (!keep) gpa.destroy(m);
    m.* = .{ .gpa = gpa, .v = v, .fd = fd, .ctx = ctx, .pd = pd, .cq = cq, .held = @splat(.{}) };
    defer if (!keep) for (m.qp) |q| if (q) |x| {
        _ = v.api.ibv_destroy_qp(x);
    };

    var hello: link.Hello = .{ .rank = rank, .world = world, .tables = @intCast(tables.len), .queues = queues, .reads = reads_in_flight, .gid = gid.raw, .mtu = @intCast(attr.active_mtu) };
    hello.set(tables);
    const k = abi.mask;
    for (&m.qp, &hello.queue) |*slot, *q| {
        var init: abi.QpInitAttr = .{ .send_cq = cq, .recv_cq = cq, .cap = .{ .max_send_wr = depth, .max_recv_wr = 1, .max_send_sge = 1, .max_recv_sge = 1, .max_inline_data = 0 }, .qp_type = abi.qpt_rc };
        const x = v.api.ibv_create_qp(pd, &init) orelse return .{ .no = .device };
        slot.* = x;
        q.* = .{ .qpn = x.qp_num, .psn = (x.qp_num *% 2654435761) & 0xffffff };
        m.modify(x, .{ .qp_state = abi.qps_init, .port_num = 1, .qp_access_flags = abi.access_local_write }, k.state | k.pkey_index | k.port | k.access_flags) catch return .{ .no = .device };
    }
    sock.sendBefore(fd, std.mem.asBytes(&hello), until) catch return .{ .no = .absent };
    var w: link.Welcome = undefined;
    sock.recvExact(fd, std.mem.asBytes(&w), until) catch return .{ .no = .absent };
    if (w.check(&hello)) |why| {
        if (!quiet) log.err("engram: the service at {s}:{d} says no ({s}): \"{s}\"", .{ s.host, s.port, why.text(), w.reason() });
        return .{ .no = why };
    }
    for (m.qp, w.queue, hello.queue) |q, theirs, mine| {
        var a: abi.QpAttr = .{ .qp_state = abi.qps_rtr, .path_mtu = @intCast(w.mtu), .dest_qp_num = theirs.qpn, .rq_psn = theirs.psn, .min_rnr_timer = 12, .max_dest_rd_atomic = 1 };
        a.ah_attr = .{ .grh = .{ .dgid = .{ .raw = w.gid }, .sgid_index = port.spec.gid.?, .hop_limit = 64 }, .is_global = 1, .port_num = 1 };
        m.modify(q.?, a, k.state | k.av | k.path_mtu | k.dest_qpn | k.rq_psn | k.max_dest_rd_atomic | k.min_rnr_timer) catch return .{ .no = .device };
        a = .{ .qp_state = abi.qps_rts, .sq_psn = mine.psn, .timeout = ack_timeout, .retry_cnt = 7, .rnr_retry = 7, .max_rd_atomic = @intCast(w.reads) };
        m.modify(q.?, a, k.state | k.sq_psn | k.timeout | k.retry_cnt | k.rnr_retry | k.max_qp_rd_atomic) catch return .{ .no = .device };
    }
    m.held = w.table;
    // a round's sizes and a piece's, two tables each, now and read ahead: registered here, not in the first round
    for ([_]usize{ 64 << 10, 512 << 10, 8 << 20 }) |size| for (0..4) |_| {
        _ = m.grow(size) catch {
            for (m.bufs.items) |b| {
                _ = v.api.ibv_dereg_mr(b.mr);
                std.heap.page_allocator.free(b.mem);
            }
            m.bufs.deinit(gpa);
            return .{ .no = .memory };
        };
    };
    keep = true;
    keep_fd = true;
    if (!quiet) log.info("engram: rows from {s}:{d} over {s} ({d} queues, {d} reads each on the wire, packets of {d}, retransmit after {d} us, a batch late after {d} ms): {s}", .{
        s.host,                                 s.port,                          port.spec.name[0..port.spec.name_len], queues, w.reads, @as(u32, 128) << @intCast(w.mtu),
        (@as(u64, 4096) << ack_timeout) / 1000, s.limit_ns / std.time.ns_per_ms, w.reason(),
    });
    return .{ .link = m.asLink() };
}

/// The card whose RoCE v2 address is this end of `fd`: the link the service is on, and never another.
fn cardOf(v: *const tp.Verbs, fd: sock.Fd) ?tp.roce_verbs.Port {
    var addr: std.posix.sockaddr.in = undefined;
    var len: std.posix.socklen_t = @sizeOf(std.posix.sockaddr.in);
    if (c.getsockname(fd, @ptrCast(&addr), &len) != 0) return null;
    const mine = std.mem.toBytes(addr.addr);
    var ports: [16]tp.roce_verbs.Port = undefined;
    for (ports[0..tp.roce_verbs.scanPorts(v, &ports)]) |p| if (p.active and p.ipv4 != null and std.mem.eql(u8, &p.ipv4.?, &mine)) return p;
    return null;
}
