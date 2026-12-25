// Helpers for pfdense_fp8: E4M3 packing and interleaved 32-bit EXL3 (mul1) unpack steppers.
// From jayleaton/deepseek-v41-tensorfold-spark (Copyright 2026 Jay Leaton, Apache-2.0); changed here: widths 8, 10 and 12 only.
#pragma once

namespace dsv41_pfd {

// Two half2 of codebook values (low half first) as 4 e4m3 bytes, lowest byte first.
__device__ __forceinline__ uint32_t e4m3x4(uint32_t h01, uint32_t h23) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t out;
    asm("{\n\t.reg .b16 lo, hi;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 lo, %1;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 hi, %2;\n\t"
        "mov.b32 %0, {lo, hi};\n\t}\n"
        : "=r"(out)
        : "r"(h01), "r"(h23));
    return out;
#else
    (void)h01; (void)h23; __trap(); return 0u;
#endif
}

__device__ __forceinline__ uint32_t e4m3x4_f32(float v0, float v1, float v2, float v3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t out;
    asm("{\n\t.reg .b16 lo, hi;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n\t"
        "mov.b32 %0, {lo, hi};\n\t}\n"
        : "=r"(out)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
    return out;
#else
    return (uint32_t)__nv_cvt_float_to_fp8(v0, __NV_SATFINITE, __NV_E4M3) |
           ((uint32_t)__nv_cvt_float_to_fp8(v1, __NV_SATFINITE, __NV_E4M3) << 8) |
           ((uint32_t)__nv_cvt_float_to_fp8(v2, __NV_SATFINITE, __NV_E4M3) << 16) |
           ((uint32_t)__nv_cvt_float_to_fp8(v3, __NV_SATFINITE, __NV_E4M3) << 24);
#endif
}

__device__ __forceinline__ uint32_t decode2_mul1(uint32_t s0, uint32_t s1) {
    const uint32_t h0 = __dp4a(s0 * 0x83DCD12Du, 0x01010101u, 0x6400u);
    const uint32_t h1 = __dp4a(s1 * 0x83DCD12Du, 0x01010101u, 0x6400u);
    const uint32_t hh = __byte_perm(h0, h1, 0x5410);
    const half2 r = __hfma2(*reinterpret_cast<const half2*>(&hh), __half2half2(__ushort_as_half(0x1eee)),
                            __half2half2(__ushort_as_half(0xc931)));
    return *reinterpret_cast<const uint32_t*>(&r);
}

template <int K2>
struct FastLanes {
    uint32_t u_off;
    uint32_t off;
    uint32_t bo16;
    __device__ __forceinline__ FastLanes() : u_off(0u), off(0u), bo16(0u) {}
    __device__ __forceinline__ FastLanes(int ti0, int lane) {
        const int kk = ti0 >> 3, j = ti0 & 7;
        const int p = ((kk & 1) * 8 + j) * (4 * K2), wi = p >> 5, c0 = wi >> 2;
        u_off = (uint32_t)((kk >> 1) * (64 * K2) + (c0 * 32 + lane) * 4) * 4u;
        off = (uint32_t)(wi & 3);
        bo16 = (uint32_t)((p & 31) != 0);
    }
};

template <int K2>
struct FastStrip {
    static constexpr int TW = 4 * K2;
    uint32_t w0, w1, w2, off;
    __device__ __forceinline__ FastStrip() : w0(0u), w1(0u), w2(0u), off(0u) {}
    __device__ __forceinline__ explicit FastStrip(int lane) {
        const int first = 4 * lane * K2 + K2 / 2 - 16 + 128 * K2;
        const int b = (first >> 5) % TW;
        w0 = (uint32_t)b;
        w1 = (uint32_t)(b + 1 >= TW ? b + 1 - TW : b + 1);
        w2 = (uint32_t)(b + 2 >= TW ? b + 2 - TW : b + 2);
        off = (uint32_t)(first & 31);
    }
};

template <int K2>
__device__ __forceinline__ void load_lanes_words(const unsigned char* Wb, const FastLanes<K2>& fl, uint32_t& x0,
                                                 uint32_t& x1, uint32_t& x2) {
    const uint4 u = *reinterpret_cast<const uint4*>(Wb + fl.u_off);
    if constexpr (K2 == 8) {   // a word a tile: a pair is the chunk's first two or last two
        x0 = fl.off ? u.z : u.x; x1 = fl.off ? u.w : u.y; x2 = 0u;
        return;
    }
    if (fl.off < 2u) {
        if (fl.off == 0u) { x0 = u.x; x1 = u.y; x2 = u.z; }
        else { x0 = u.y; x1 = u.z; x2 = u.w; }
    } else {
        const uint2 v = *reinterpret_cast<const uint2*>(Wb + fl.u_off + 512u);
        if (fl.off == 2u) { x0 = u.z; x1 = u.w; x2 = v.x; }
        else { x0 = u.w; x1 = v.x; x2 = v.y; }
    }
}

template <int K2>
__device__ __forceinline__ uint32_t lanes_lo(uint32_t hi, uint32_t p0) {
    if constexpr (K2 == 8) {
        (void)hi;
        return e4m3x4(decode2_mul1((p0 >> 12) & 0xffffu, (p0 >> 8) & 0xffffu),
                      decode2_mul1((p0 >> 4) & 0xffffu, p0 & 0xffffu));
    } else if constexpr (K2 == 10) {
        return e4m3x4(decode2_mul1((p0 >> 11) & 0xffffu, (p0 >> 6) & 0xffffu),
                      decode2_mul1((p0 >> 1) & 0xffffu, (hi >> 12) & 0xffffu));
    } else {
        return e4m3x4(decode2_mul1((p0 >> 10) & 0xffffu, (p0 >> 4) & 0xffffu),
                      decode2_mul1((hi >> 14) & 0xffffu, __byte_perm(hi, 0u, 0x4421)));
    }
}

template <int K2>
__device__ __forceinline__ uint32_t lanes_hi(uint32_t hi, uint32_t lo) {
    if constexpr (K2 == 8) {
        (void)hi;
        return e4m3x4(decode2_mul1((lo >> 12) & 0xffffu, (lo >> 8) & 0xffffu),
                      decode2_mul1((lo >> 4) & 0xffffu, lo & 0xffffu));
    } else if constexpr (K2 == 10) {
        (void)hi;
        return e4m3x4(decode2_mul1((lo >> 15) & 0xffffu, (lo >> 10) & 0xffffu),
                      decode2_mul1((lo >> 5) & 0xffffu, lo & 0xffffu));
    } else {
        return e4m3x4(decode2_mul1((hi >> 2) & 0xffffu, (lo >> 12) & 0xffffu),
                      decode2_mul1((lo >> 6) & 0xffffu, lo & 0xffffu));
    }
}

template <int K2>
__device__ __forceinline__ uint32_t strip_lo(uint32_t hi, uint32_t m2) {
    if constexpr (K2 == 8) {
        (void)m2;
        return e4m3x4(decode2_mul1(hi >> 16, (hi >> 12) & 0xffffu),
                      decode2_mul1((hi >> 8) & 0xffffu, (hi >> 4) & 0xffffu));
    } else if constexpr (K2 == 10) {
        (void)m2;
        return e4m3x4(decode2_mul1(hi >> 16, (hi >> 11) & 0xffffu),
                      decode2_mul1((hi >> 6) & 0xffffu, (hi >> 1) & 0xffffu));
    } else {
        return e4m3x4(decode2_mul1(hi >> 16, (hi >> 10) & 0xffffu),
                      decode2_mul1((hi >> 4) & 0xffffu, m2 >> 16));
    }
}

template <int K2>
__device__ __forceinline__ uint32_t strip_hi(uint32_t m2, uint32_t mid) {
    if constexpr (K2 == 8) {
        (void)mid;
        return e4m3x4(decode2_mul1(m2 >> 16, (m2 >> 12) & 0xffffu),
                      decode2_mul1((m2 >> 8) & 0xffffu, (m2 >> 4) & 0xffffu));
    } else if constexpr (K2 == 10) {
        (void)mid;
        return e4m3x4(decode2_mul1(m2 >> 16, (m2 >> 11) & 0xffffu),
                      decode2_mul1((m2 >> 6) & 0xffffu, (m2 >> 1) & 0xffffu));
    } else {
        return e4m3x4(decode2_mul1((m2 >> 10) & 0xffffu, (m2 >> 4) & 0xffffu),
                      decode2_mul1((mid >> 12) & 0xffffu, (mid >> 6) & 0xffffu));
    }
}

// Where a strip's second half begins, in bits past its first state.
template <int K2>
constexpr int STRIP_M2 = K2 == 8 ? 16 : K2 == 10 ? 20 : 18;

// Warp's tile pair ti0, ti0 + 1 of raw stage W as e4m3 B fragments (used in prologue and BM=128).
template <int K2, bool LANES>
__device__ __forceinline__ void e4m3_pair(const unsigned char* Wb, int ti0, const FastLanes<K2>& fl,
                                          const FastStrip<K2>& fs, int lane, uint2& f0, uint2& f1) {
    static_assert(K2 == 8 || K2 == 10 || K2 == 12, "the interleaved unpack's widths");
    constexpr int TW = 4 * K2;
    if constexpr (!LANES) {
        (void)fl; (void)lane;
        const uint32_t* t0 = reinterpret_cast<const uint32_t*>(Wb) + ti0 * TW;
        const uint32_t r0 = t0[fs.w0], r1 = t0[fs.w1], r2 = t0[fs.w2];
        const uint32_t hi0 = __funnelshift_l(r1, r0, fs.off), mid0 = __funnelshift_l(r2, r1, fs.off);
        const uint32_t m20 = __funnelshift_l(mid0, hi0, STRIP_M2<K2>);
        f0 = make_uint2(strip_lo<K2>(hi0, m20), strip_hi<K2>(m20, mid0));
        const uint32_t* t1 = t0 + TW;
        const uint32_t q0 = t1[fs.w0], q1 = t1[fs.w1], q2 = t1[fs.w2];
        const uint32_t hi1 = __funnelshift_l(q1, q0, fs.off), mid1 = __funnelshift_l(q2, q1, fs.off);
        const uint32_t m21 = __funnelshift_l(mid1, hi1, STRIP_M2<K2>);
        f1 = make_uint2(strip_lo<K2>(hi1, m21), strip_hi<K2>(m21, mid1));
    } else {
        (void)ti0; (void)fs;
        uint32_t x0, x1, x2, hi0, lo0, hi1, lo1;
        load_lanes_words<K2>(Wb, fl, x0, x1, x2);
        if constexpr (K2 == 8) {
            hi0 = lo0 = x0; hi1 = lo1 = x1;
        } else if constexpr (K2 == 10) {
            const uint32_t sl = fl.bo16 ? 0x4321u : 0x6543u;
            hi0 = __byte_perm(x1, x0, sl + 0x1111u); lo0 = __byte_perm(x1, x0, sl);
            hi1 = __byte_perm(x2, x1, sl); lo1 = __byte_perm(x2, x1, sl - 0x1111u);
        } else {
            hi0 = x0; lo0 = __byte_perm(x1, x0, 0x5432);
            hi1 = __byte_perm(x2, x1, 0x5432); lo1 = x2;
        }
        const uint32_t pre = __shfl_sync(0xffffffffu, __byte_perm(lo0, lo1, 0x5410), (lane + 31) & 31);
        f0 = make_uint2(lanes_lo<K2>(hi0, __byte_perm(hi0, pre, 0x5432)), lanes_hi<K2>(hi0, lo0));
        f1 = make_uint2(lanes_lo<K2>(hi1, __byte_perm(hi1, pre, 0x7632)), lanes_hi<K2>(hi1, lo1));
    }
}

// Six-phase stepper interleaving one tile-pair decode across BM=256's eight MMA nt groups.
template <int K2, bool LANES>
struct DecStep {
    uint32_t a, b, c, d, e, fx;
    __device__ __forceinline__ void load(const unsigned char* Wb, int ti0, const FastLanes<K2>& fl,
                                         const FastStrip<K2>& fs) {
        if constexpr (LANES) {
            (void)ti0; (void)fs;
            load_lanes_words<K2>(Wb, fl, a, b, c);
        } else {
            (void)fl;
            const uint32_t* t0 = reinterpret_cast<const uint32_t*>(Wb) + ti0 * (4 * K2);
            a = t0[fs.w0]; b = t0[fs.w1]; c = t0[fs.w2];
        }
    }
    __device__ __forceinline__ void prep(const FastLanes<K2>& fl, const FastStrip<K2>& fs, int lane) {
        if constexpr (LANES) {
            (void)fs;
            uint32_t hi0, lo0, hi1, lo1;
            if constexpr (K2 == 8) {
                (void)fl;
                hi0 = lo0 = a; hi1 = lo1 = b;
            } else if constexpr (K2 == 10) {
                const uint32_t sl = fl.bo16 ? 0x4321u : 0x6543u;
                hi0 = __byte_perm(b, a, sl + 0x1111u); lo0 = __byte_perm(b, a, sl);
                hi1 = __byte_perm(c, b, sl); lo1 = __byte_perm(c, b, sl - 0x1111u);
            } else {
                (void)fl;
                hi0 = a; lo0 = __byte_perm(b, a, 0x5432);
                hi1 = __byte_perm(c, b, 0x5432); lo1 = c;
            }
            e = __shfl_sync(0xffffffffu, __byte_perm(lo0, lo1, 0x5410), (lane + 31) & 31);
            a = hi0; b = lo0; c = hi1; d = lo1;
        } else {
            (void)fl; (void)lane;
            const uint32_t hi = __funnelshift_l(b, a, fs.off), mid = __funnelshift_l(c, b, fs.off);
            a = hi; b = __funnelshift_l(mid, hi, STRIP_M2<K2>); c = mid;
        }
    }
    __device__ __forceinline__ void t0_lo() {
        fx = LANES ? lanes_lo<K2>(a, __byte_perm(a, e, 0x5432)) : strip_lo<K2>(a, b);
    }
    __device__ __forceinline__ void t0_hi(uint2* Dn) {
        Dn[0] = make_uint2(fx, LANES ? lanes_hi<K2>(a, b) : strip_hi<K2>(b, c));
    }
    __device__ __forceinline__ void t1_a(const unsigned char* Wb, int ti0, const FastStrip<K2>& fs) {
        if constexpr (LANES) {
            (void)Wb; (void)ti0; (void)fs;
            fx = lanes_lo<K2>(c, __byte_perm(c, e, 0x7632));
        } else {
            const uint32_t* t1 = reinterpret_cast<const uint32_t*>(Wb) + (ti0 + 1) * (4 * K2);
            a = t1[fs.w0]; b = t1[fs.w1]; c = t1[fs.w2];
        }
    }
    __device__ __forceinline__ void t1_b(const FastStrip<K2>& fs, uint2* Dn) {
        if constexpr (LANES) {
            (void)fs;
            Dn[32] = make_uint2(fx, lanes_hi<K2>(c, d));
        } else {
            (void)Dn;
            const uint32_t hi = __funnelshift_l(b, a, fs.off), mid = __funnelshift_l(c, b, fs.off);
            a = hi; b = __funnelshift_l(mid, hi, STRIP_M2<K2>); c = mid;
        }
    }
    __device__ __forceinline__ void t1_c() {
        if constexpr (!LANES) fx = strip_lo<K2>(a, b);
    }
    __device__ __forceinline__ void t1_d(uint2* Dn) {
        if constexpr (!LANES) Dn[32] = make_uint2(fx, strip_hi<K2>(b, c));
        else (void)Dn;
    }
};

}  // namespace dsv41_pfd
