#pragma once

// Fork patch: AMX-BF16 GEMMs for the tiled flash-attention path (ggml_compute_forward_flash_attn_ext_tiled).
// The upstream tile loop does Q*K^T and softmax(KQ)*V with an F32 SIMD GEMM and repacks the K/V tile for every
// Q tile. Here Q (pre-scaled), K, softmax(KQ) and V go to bf16 and both products run on AMX tiles with F32
// accumulation; K and V are packed into the AMX VNNI layout once per head and reused by all Q tiles of that head.
// On by default where the CPU has AMX-BF16 (CPUID and the kernel's tile permission, checked at run time; the same
// check as engine/framework/core/amx.h); GGML_FA_AMX=0 or AUDIOCPP_AMX=0 turns it off. Needs DK and DV divisible by 32.
//
// Tile registers: only tmm4..tmm7, configured 16 rows x 64 bytes, exactly as ggml_tile_config_init() in
// amx/mmq.cpp configures them, so this code and the AMX matmul can share a thread's tile config in any order.

#if defined(__AMX_TILE__) && defined(__AMX_BF16__) && defined(__AVX512BF16__) && defined(__linux__)
#define GGML_FA_AMX 1

#include <cpuid.h>
#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace fa_amx {

constexpr int QT = 64;  // GGML_FA_TILE_Q
constexpr int KT = 64;  // GGML_FA_TILE_KV

// unset -> default; "", "0", "off", "false", "no", "none" -> off; anything else -> on
inline bool switched_off(const char * name) {
    const char * e = std::getenv(name);
    if (e == nullptr) {
        return false;
    }
    for (const char * off : {"", "0", "off", "false", "no", "none", "OFF", "FALSE", "NO", "NONE"}) {
        if (std::strcmp(e, off) == 0) {
            return true;
        }
    }
    return false;
}

inline bool enabled() {
    static const bool on = [] {
        if (switched_off("GGML_FA_AMX") || switched_off("AUDIOCPP_AMX")) {
            return false;
        }
        // AMX-BF16 and AMX-TILE (leaf 7 EDX bits 22, 24) and AVX512-BF16 (leaf 7.1 EAX bit 5)
        unsigned a = 0, b = 0, c = 0, d = 0;
        if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || !((d >> 22) & 1) || !((d >> 24) & 1)) {
            return false;
        }
        if (!__get_cpuid_count(7, 1, &a, &b, &c, &d) || !((a >> 5) & 1)) {
            return false;
        }
        // ARCH_REQ_XCOMP_PERM for XFEATURE_XTILEDATA (also requested by the AMX buffer type; idempotent)
        return syscall(SYS_arch_prctl, 0x1023, 18) == 0;
    }();
    return on;
}

struct alignas(64) tile_cfg {
    uint8_t  palette_id;
    uint8_t  start_row;
    uint8_t  reserved[14];
    uint16_t colsb[16];
    uint8_t  rows[16];
};

// same layout as ggml_tile_config_init() in amx/mmq.cpp
inline void load_tile_config() {
    tile_cfg tc = {};
    tc.palette_id = 1;
    tc.rows[0] = 8;   tc.colsb[0] = 64;
    tc.rows[1] = 8;   tc.colsb[1] = 64;
    tc.rows[2] = 16;  tc.colsb[2] = 32;
    tc.rows[3] = 16;  tc.colsb[3] = 32;
    for (int i = 4; i < 8; ++i) {
        tc.rows[i] = 16;
        tc.colsb[i] = 64;
    }
    _tile_loadconfig(&tc);
}

// 32 floats -> 32 bf16 (round to nearest even), times s
inline void cvt32(const float * src, uint16_t * dst, float s) {
    const __m512 vs = _mm512_set1_ps(s);
    const __m512 lo = _mm512_mul_ps(_mm512_loadu_ps(src), vs);
    const __m512 hi = _mm512_mul_ps(_mm512_loadu_ps(src + 16), vs);
    _mm512_storeu_si512(dst, (__m512i) _mm512_cvtne2ps_pbh(hi, lo));
}

// ggml_v_expf() for the scores, with +0 where that returns a denormal: the CPU takes a microcode assist of a hundred
// cycles or more for every vector that produces one, and a softmax row has many scores below -87. cvt32 turns denormals
// into zeros anyway (VCVTNE2PS2BF16 ignores MXCSR), so softmax(KQ) in bf16 is the same. For x <= 0 (a score less
// the maximum) and NaN every other result has the bits of ggml_v_expf(), whose steps up to the scaling these are; a huge
// positive x, for which that returns inf, is not handled. MXCSR is not touched.
inline __m512 expf_nodenorm(__m512 x) {
    const __m512 r = _mm512_set1_ps(0x1.8p23f);
    const __m512 z = _mm512_fmadd_ps(x, _mm512_set1_ps(0x1.715476p+0f), r);
    const __m512 n = _mm512_sub_ps(z, r);
    const __m512 b = _mm512_fnmadd_ps(n, _mm512_set1_ps(0x1.7f7d1cp-20f), _mm512_fnmadd_ps(n, _mm512_set1_ps(0x1.62e4p-1f), x));
    const __m512 u = _mm512_mul_ps(b, b);
    __m512 j = _mm512_fmadd_ps(
        _mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_set1_ps(0x1.0e4020p-7f), b, _mm512_set1_ps(0x1.573e2ep-5f)), u,
                        _mm512_fmadd_ps(_mm512_set1_ps(0x1.555e66p-3f), b, _mm512_set1_ps(0x1.fffdb6p-2f))),
        u, _mm512_fmadd_ps(_mm512_set1_ps(0x1.ffffecp-1f), b, _mm512_set1_ps(1.0f)));
    // j is in [0.70, 1.42]: j * 2^n is normal for n >= -125 and denormal or zero for n <= -127
    const __mmask16 low = _mm512_cmp_ps_mask(n, _mm512_set1_ps(-125.0f), _CMP_LT_OQ);
    if (_mm512_kortestz(low, low)) {
        return _mm512_scalef_ps(j, n);
    }
    // n = -126: normal for j >= 1, and 1 - 2^-24 rounds up to 2^-126
    const __mmask16 edge = _mm512_cmp_ps_mask(n, _mm512_set1_ps(-126.0f), _CMP_EQ_OQ) &
                           _mm512_cmp_ps_mask(j, _mm512_set1_ps(0x1.fffffep-1f), _CMP_GE_OQ);
    const __mmask16 keep = (__mmask16) (~low | edge);
    j = _mm512_mask_max_ps(j, edge, j, _mm512_set1_ps(1.0f));
    return _mm512_maskz_scalef_ps(keep, j, _mm512_maskz_mov_ps(keep, n));
}

// ggml_vec_soft_max_f32() of one row of a tile: q = exp(q - max), returns the sum, added up in the same order
inline double soft_max_row(float * q, float max) {
    const __m512 vmax = _mm512_set1_ps(max);
    double sum = 0;
    for (int i = 0; i < KT; i += 16) {
        const __m512 val = expf_nodenorm(_mm512_sub_ps(_mm512_loadu_ps(q + i), vmax));
        _mm512_storeu_ps(q + i, val);
        sum += (double) _mm512_reduce_add_ps(val);
    }
    return sum;
}

// GGML_FA_SOFTMAX_NODENORM=0 returns ggml_vec_soft_max_f32()
inline bool softmax_nodenorm() {
    static const bool on = !switched_off("GGML_FA_SOFTMAX_NODENORM");
    return on;
}

// per-thread cache of the packed K/V of one head, valid within one FLASH_ATTN_EXT op execution
struct head_cache {
    uint64_t     gen = 0;
    const void * k = nullptr;
    const void * v = nullptr;
    int64_t      ik2 = -1, ik3 = -1, iv2 = -1, iv3 = -1;
};

inline uint64_t & op_gen() {
    static thread_local uint64_t gen = 1;
    return gen;
}

inline head_cache & cache() {
    static thread_local head_cache c;
    return c;
}

// call once per thread at the start of every FLASH_ATTN_EXT op: tensor addresses repeat across layers
inline void new_op() {
    ++op_gen();
}

inline size_t pad64(size_t n) {
    return (n + 63) & ~size_t(63);
}

// per-thread scratch: Qb [QT][DK], Pb [QT][KT], Kp [n_kv_pad][DK], Vp [n_kv_pad][DV] (bf16), then a packing row:
// tmp max(DK,DV) f32 + rb max(DK,DV) bf16; +64 for alignment. ggml-cpu.c sizes the work buffer with the same formula.
inline size_t thread_bytes(int64_t DK, int64_t DV, int64_t n_kv) {
    const int64_t D = DK > DV ? DK : DV;
    return pad64(2 * (QT * DK + QT * KT + pad64(n_kv) * (DK + DV)) + 6 * D) + 64;
}

// K rows -> VNNI B tiles for Q*K^T: tile (key block b of 16, dk chunk c of 32) holds, for pair p in 0..15 and key n,
// the bf16 pair (K[16b+n][32c+2p], K[16b+n][32c+2p+1]) at 32-bit word p*16+n; tiles stored at ((b*KC)+c)*256 words
template <typename row_fn>
inline void pack_k(uint32_t * Kp, int64_t n_kv, int64_t DK, row_fn row, float * tmp, uint16_t * rb) {
    const int64_t KC = DK / 32;
    const int64_t n_pad = pad64(n_kv);
    for (int64_t kv = 0; kv < n_pad; ++kv) {
        if (kv < n_kv) {
            row(kv, tmp);
        } else {
            std::memset(tmp, 0, DK * sizeof(float));
        }
        for (int64_t c = 0; c < KC; ++c) {
            cvt32(tmp + 32 * c, rb + 32 * c, 1.0f);
        }
        const uint32_t * r32 = (const uint32_t *) rb;
        const int64_t b = kv / 16, n = kv % 16;
        for (int64_t c = 0; c < KC; ++c) {
            uint32_t * t = Kp + (b * KC + c) * 256;
            for (int p = 0; p < 16; ++p) {
                t[p * 16 + n] = r32[c * 16 + p];
            }
        }
    }
}

// V rows -> VNNI B tiles for P*V: tile (kv chunk g of 32, dv block j of 16) holds, for pair p and column n,
// the bf16 pair (V[32g+2p][16j+n], V[32g+2p+1][16j+n]); tiles stored at ((g*NB)+j)*512 bf16
template <typename row_fn>
inline void pack_v(uint16_t * Vp, int64_t n_kv, int64_t DV, row_fn row, float * tmp, uint16_t * rb) {
    const int64_t NB = DV / 16;
    const int64_t n_pad = pad64(n_kv);
    for (int64_t kv = 0; kv < n_pad; ++kv) {
        if (kv < n_kv) {
            row(kv, tmp);
        } else {
            std::memset(tmp, 0, DV * sizeof(float));
        }
        for (int64_t c = 0; c < DV / 32; ++c) {
            cvt32(tmp + 32 * c, rb + 32 * c, 1.0f);
        }
        const int64_t g = kv / 32, p = (kv % 32) / 2, odd = kv % 2;
        for (int64_t d = 0; d < DV; ++d) {
            Vp[((g * NB + d / 16) * 16 + p) * 32 + (d % 16) * 2 + odd] = rb[d];
        }
    }
}

// KQ[QT][KT] (f32, row stride KT) = Qb[QT][DK] * K^T for keys [ic, ic+KT)
inline void qk(float * KQ, const uint16_t * Qb, const uint32_t * Kp, int64_t DK, int64_t ic) {
    const int64_t KC = DK / 32;
    const int64_t b0 = ic / 16;
    for (int mi = 0; mi < QT / 16; ++mi) {
        for (int ni = 0; ni < KT / 16; ni += 2) {
            _tile_zero(4);
            _tile_zero(5);
            for (int64_t c = 0; c < KC; ++c) {
                _tile_loadd(6, Qb + mi * 16 * DK + c * 32, DK * 2);
                _tile_loadd(7, Kp + ((b0 + ni) * KC + c) * 256, 64);
                _tile_dpbf16ps(4, 6, 7);
                _tile_loadd(7, Kp + ((b0 + ni + 1) * KC + c) * 256, 64);
                _tile_dpbf16ps(5, 6, 7);
            }
            _tile_stored(4, KQ + mi * 16 * KT + ni * 16, KT * 4);
            _tile_stored(5, KQ + mi * 16 * KT + (ni + 1) * 16, KT * 4);
        }
    }
}

// VKQ[QT][DV] (f32) += Pb[QT][KT] * V[ic, ic+KT)
inline void pv(float * VKQ, const uint16_t * Pb, const uint16_t * Vp, int64_t DV, int64_t ic) {
    const int64_t NB = DV / 16;
    const int64_t g0 = ic / 32;
    for (int mi = 0; mi < QT / 16; ++mi) {
        for (int64_t j = 0; j < NB; j += 2) {
            _tile_loadd(4, VKQ + mi * 16 * DV + j * 16, DV * 4);
            _tile_loadd(5, VKQ + mi * 16 * DV + (j + 1) * 16, DV * 4);
            for (int c = 0; c < KT / 32; ++c) {
                _tile_loadd(6, Pb + mi * 16 * KT + c * 32, KT * 2);
                _tile_loadd(7, Vp + ((g0 + c) * NB + j) * 512, 64);
                _tile_dpbf16ps(4, 6, 7);
                _tile_loadd(7, Vp + ((g0 + c) * NB + j + 1) * 512, 64);
                _tile_dpbf16ps(5, 6, 7);
            }
            _tile_stored(4, VKQ + mi * 16 * DV + j * 16, DV * 4);
            _tile_stored(5, VKQ + mi * 16 * DV + (j + 1) * 16, DV * 4);
        }
    }
}

}  // namespace fa_amx

#endif
