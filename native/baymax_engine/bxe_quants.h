#ifndef BXE_QUANTS_H
#define BXE_QUANTS_H

#include <stdint.h>
#include <string.h>
#ifdef __AVX2__
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include "bxe_gguf.h"

/* Standard GGML block layouts (clean-room C11 implementations):
 *   Q8_0 : 32 elems  -> 34 B  (fp16 d + int8 qs[32])
 *   Q4_K : 256 elems -> 144 B (fp16 d + fp16 dmin + u8 scales[12] + u8 qs[128])
 *   Q6_K : 256 elems -> 210 B (u8 ql[128] + u8 qh[64] + i8 scales[16] + fp16 d)
 */
#define BXE_QK_K 256

typedef struct {
    uint16_t d;
    int8_t qs[32];
} bxe_block_q8_0;

typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
} bxe_block_q4_k;

typedef struct {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
} bxe_block_q6_k;

/* Signed int8 block for fast AVX-VNNI / AVX2 dot products (32 elems per block). */
typedef struct {
    float d;
    int32_t sum;
    int32_t sum_lo;
    int32_t sum_hi;
    int8_t q[32];
} bxe_act_q8;

static inline float bxe_fp16_to_f32(uint16_t h) {
#ifdef __F16C__
    return _cvtsh_ss(h);
#else
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
#endif
}

static inline float bxe_bf16_to_f32(uint16_t b) {
    uint32_t f = (uint32_t)b << 16;
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static inline void bxe_q4k_scale_min(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static inline size_t bxe_row_bytes(uint32_t type, uint64_t cols) {
    switch (type) {
        case BXE_TYPE_F32:      return (size_t)cols * 4u;
        case BXE_TYPE_F16:      return (size_t)cols * 2u;
        case BXE_TYPE_BF16:     return (size_t)cols * 2u;
        case BXE_TYPE_Q8_0:     return (size_t)(cols / 32u) * 34u;
        case BXE_TYPE_Q2_K:     return (size_t)(cols / 256u) * 84u;
        case BXE_TYPE_Q2_0:     return (size_t)(cols / 64u) * 18u;
        case BXE_TYPE_Q4_K:     return (size_t)(cols / 256u) * 144u;
        case BXE_TYPE_Q6_K:     return (size_t)(cols / 256u) * 210u;
        case BXE_TYPE_RAW_SLAB: return (size_t)cols;
        default:                return 0u;
    }
}

static inline void bxe_dequant_q8_0(const uint8_t *src, uint64_t cols, float *dst) {
    uint64_t nb = cols / 32u;
    for (uint64_t b = 0; b < nb; b++) {
        const uint8_t *bp = src + b * 34u;
        uint16_t dh = 0;
        memcpy(&dh, bp, 2);
        float d = bxe_fp16_to_f32(dh);
        const int8_t *qs = (const int8_t *)(bp + 2);
        for (int i = 0; i < 32; i++) dst[b * 32u + (uint64_t)i] = d * (float)qs[i];
    }
}

static inline void bxe_dequant_q4_k(const uint8_t *src, uint64_t cols, float *dst) {
    uint64_t nb = cols / 256u;
    for (uint64_t b = 0; b < nb; b++) {
        const uint8_t *bp = src + b * 144u;
        uint16_t dh = 0, dmh = 0;
        memcpy(&dh, bp, 2);
        memcpy(&dmh, bp + 2, 2);
        float d = bxe_fp16_to_f32(dh);
        float dmin = bxe_fp16_to_f32(dmh);
        const uint8_t *sc = bp + 4;
        const uint8_t *q = bp + 16;
        float *y = dst + b * 256u;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
            bxe_q4k_scale_min(is + 0, sc, &sc1, &m1);
            bxe_q4k_scale_min(is + 1, sc, &sc2, &m2);
            float d1 = d * (float)sc1, mn1 = dmin * (float)m1;
            float d2 = d * (float)sc2, mn2 = dmin * (float)m2;
            for (int l = 0; l < 32; l++) y[j + l]      = d1 * (float)(q[l] & 0x0Fu) - mn1;
            for (int l = 0; l < 32; l++) y[j + 32 + l] = d2 * (float)(q[l] >> 4)    - mn2;
            q += 32;
            is += 2;
        }
    }
}

static inline void bxe_dequant_q6_k(const uint8_t *src, uint64_t cols, float *dst) {
    uint64_t nb = cols / 256u;
    for (uint64_t b = 0; b < nb; b++) {
        const uint8_t *bp = src + b * 210u;
        const uint8_t *ql = bp;
        const uint8_t *qh = bp + 128;
        const int8_t  *sc = (const int8_t *)(bp + 192);
        uint16_t dh = 0;
        memcpy(&dh, bp + 208, 2);
        float d = bxe_fp16_to_f32(dh);
        float *y = dst + b * 256u;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int8_t q1 = (int8_t)((ql[l +  0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                int8_t q2 = (int8_t)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                int8_t q3 = (int8_t)((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                int8_t q4 = (int8_t)((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                y[l +  0] = d * (float)sc[is + 0] * (float)q1;
                y[l + 32] = d * (float)sc[is + 2] * (float)q2;
                y[l + 64] = d * (float)sc[is + 4] * (float)q3;
                y[l + 96] = d * (float)sc[is + 6] * (float)q4;
            }
            y  += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

static inline int bxe_dequant_row(const bxe_tensor *t, uint64_t row, float *dst) {
    uint64_t cols = t->ne[0];
    size_t rb = bxe_row_bytes(t->type, cols);
    if (rb == 0) return -1;
    const uint8_t *src = t->data + row * rb;
    switch (t->type) {
        case BXE_TYPE_F32:
            memcpy(dst, src, rb);
            return 0;
        case BXE_TYPE_F16: {
            const uint16_t *s = (const uint16_t *)src;
            for (uint64_t i = 0; i < cols; i++) dst[i] = bxe_fp16_to_f32(s[i]);
            return 0;
        }
        case BXE_TYPE_BF16: {
            const uint16_t *s = (const uint16_t *)src;
            for (uint64_t i = 0; i < cols; i++) dst[i] = bxe_bf16_to_f32(s[i]);
            return 0;
        }
        case BXE_TYPE_Q8_0:
            bxe_dequant_q8_0(src, cols, dst);
            return 0;
        case BXE_TYPE_Q4_K:
            bxe_dequant_q4_k(src, cols, dst);
            return 0;
        case BXE_TYPE_Q6_K:
            bxe_dequant_q6_k(src, cols, dst);
            return 0;
        default:
            return -1;
    }
}

/* ---------- Quantized activation helper & fast AVX-VNNI/AVX2 dots ---------- */
static inline void bxe_quant_act_q8(const float *x, int n, bxe_act_q8 *out) {
    int nb = n / 32;
    for (int b = 0; b < nb; b++) {
        const float *v = x + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            float a = v[i] < 0.0f ? -v[i] : v[i];
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        out[b].d = d;
        int32_t sum_lo = 0, sum_hi = 0;
        for (int i = 0; i < 32; i++) {
            int q = (int)(v[i] * id + (v[i] >= 0.0f ? 0.5f : -0.5f));
            if (q < -127) q = -127;
            if (q > 127) q = 127;
            out[b].q[i] = (int8_t)q;
            if (i < 16) sum_lo += q; else sum_hi += q;
        }
        out[b].sum_lo = sum_lo;
        out[b].sum_hi = sum_hi;
        out[b].sum = sum_lo + sum_hi;
    }
}

#ifdef __AVX2__
static inline float _bxe_hsum_ps(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

static inline int32_t _bxe_hsum_i32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

static inline __m128i _bxe_hsum4_i32(__m256i v0, __m256i v1, __m256i v2, __m256i v3) {
    /* Horizontal-sum 4 x 8-lane int32 vectors into 1 x 4-lane int32 vector [s0, s1, s2, s3]. */
    __m256i s01 = _mm256_hadd_epi32(v0, v1);
    __m256i s23 = _mm256_hadd_epi32(v2, v3);
    __m256i s = _mm256_hadd_epi32(s01, s23);
    return _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
}

/* 1 KiB L1 lookup table: byte b -> 4 packed u8 values [(b>>0)&3, (b>>2)&3, (b>>4)&3, (b>>6)&3]. */
static inline const uint32_t *_bxe_q2_lut(void) {
    static uint32_t lut[256];
    static int init = 0;
    if (!init) {
        for (uint32_t b = 0; b < 256u; b++) {
            lut[b] = ((b >> 0) & 3u) | (((b >> 2) & 3u) << 8) |
                     (((b >> 4) & 3u) << 16) | (((b >> 6) & 3u) << 24);
        }
        init = 1;
    }
    return lut;
}

static inline __m256i _bxe_q2_unpack8(const uint8_t *qs, const uint32_t *lut) {
    return _mm256_setr_epi32(
        (int)lut[qs[0]], (int)lut[qs[1]], (int)lut[qs[2]], (int)lut[qs[3]],
        (int)lut[qs[4]], (int)lut[qs[5]], (int)lut[qs[6]], (int)lut[qs[7]]);
}

static inline __m256i _bxe_dpbusd(__m256i acc, __m256i u8_w, __m256i i8_x) {
#ifdef __AVXVNNI__
    return _mm256_dpbusd_avx_epi32(acc, u8_w, i8_x);
#else
    __m256i prod = _mm256_maddubs_epi16(u8_w, i8_x);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(prod, _mm256_set1_epi16(1)));
#endif
}
#endif

/* Exact scalar dot product for any supported row type (used for Phase 1 parity checks). */
static inline float bxe_dot_row_scalar(uint32_t type, const uint8_t *row_ptr, const float *x, int cols) {
    float acc = 0.0f;
    switch (type) {
        case BXE_TYPE_F32: {
            const float *w = (const float *)row_ptr;
            for (int i = 0; i < cols; i++) acc += w[i] * x[i];
            return acc;
        }
        case BXE_TYPE_Q8_0: {
            int nb = cols / 32;
            for (int b = 0; b < nb; b++) {
                const uint8_t *bp = row_ptr + (size_t)b * 34u;
                uint16_t dh = 0; memcpy(&dh, bp, 2);
                float d = bxe_fp16_to_f32(dh);
                const int8_t *qs = (const int8_t *)(bp + 2);
                float s = 0.0f;
                for (int i = 0; i < 32; i++) s += (float)qs[i] * x[b * 32 + i];
                acc += d * s;
            }
            return acc;
        }
        case BXE_TYPE_Q2_0: {
            /* 64 elems -> 18 B: fp16 d (2B) + 16B packed 2-bit codes ((q - 1) * d). */
            int nb = cols / 64;
            for (int b = 0; b < nb; b++) {
                const uint8_t *bp = row_ptr + (size_t)b * 18u;
                uint16_t dh = 0; memcpy(&dh, bp, 2);
                float d = bxe_fp16_to_f32(dh);
                const uint8_t *qs = bp + 2;
                const float *xb = x + b * 64;
                float s = 0.0f;
                for (int i = 0; i < 16; i++) {
                    uint8_t byte = qs[i];
                    s += (float)((int)((byte >> 0) & 3u) - 1) * xb[i * 4 + 0];
                    s += (float)((int)((byte >> 2) & 3u) - 1) * xb[i * 4 + 1];
                    s += (float)((int)((byte >> 4) & 3u) - 1) * xb[i * 4 + 2];
                    s += (float)((int)((byte >> 6) & 3u) - 1) * xb[i * 4 + 3];
                }
                acc += d * s;
            }
            return acc;
        }
        case BXE_TYPE_Q2_K: {
            /* 256 elems -> 84 B: scales[16] + qs[64] + fp16 d + fp16 dmin. */
            int nb = cols / 256;
            for (int b = 0; b < nb; b++) {
                const uint8_t *bp = row_ptr + (size_t)b * 84u;
                const uint8_t *sc = bp;
                const uint8_t *qs = bp + 16;
                uint16_t dh = 0, dmh = 0;
                memcpy(&dh, bp + 80, 2);
                memcpy(&dmh, bp + 82, 2);
                float d = bxe_fp16_to_f32(dh);
                float dmin = bxe_fp16_to_f32(dmh);
                const float *xb = x + b * 256;
                int is = 0;
                for (int n = 0; n < 256; n += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; j++) {
                        uint8_t s0 = sc[is++];
                        float dl0 = d * (float)(s0 & 0x0Fu);
                        float ml0 = dmin * (float)(s0 >> 4);
                        for (int l = 0; l < 16; l++) {
                            int q = (int)((qs[l] >> shift) & 3u);
                            acc += (dl0 * (float)q - ml0) * xb[n + j * 32 + l];
                        }
                        uint8_t s1 = sc[is++];
                        float dl1 = d * (float)(s1 & 0x0Fu);
                        float ml1 = dmin * (float)(s1 >> 4);
                        for (int l = 0; l < 16; l++) {
                            int q = (int)((qs[l + 16] >> shift) & 3u);
                            acc += (dl1 * (float)q - ml1) * xb[n + j * 32 + 16 + l];
                        }
                        shift += 2;
                    }
                    qs += 32;
                }
            }
            return acc;
        }
        case BXE_TYPE_Q4_K: {
            int nb = cols / 256;
            for (int b = 0; b < nb; b++) {
                const uint8_t *bp = row_ptr + (size_t)b * 144u;
                uint16_t dh = 0, dmh = 0; memcpy(&dh, bp, 2); memcpy(&dmh, bp + 2, 2);
                float d = bxe_fp16_to_f32(dh), dmin = bxe_fp16_to_f32(dmh);
                const uint8_t *sc = bp + 4, *q = bp + 16;
                const float *xb = x + b * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t s1 = 0, m1 = 0, s2 = 0, m2 = 0;
                    bxe_q4k_scale_min(is, sc, &s1, &m1);
                    bxe_q4k_scale_min(is + 1, sc, &s2, &m2);
                    float d1 = d * (float)s1, mn1 = dmin * (float)m1;
                    float d2 = d * (float)s2, mn2 = dmin * (float)m2;
                    for (int l = 0; l < 32; l++) {
                        acc += (d1 * (float)(q[l] & 0x0Fu) - mn1) * xb[j + l];
                        acc += (d2 * (float)(q[l] >> 4) - mn2) * xb[j + 32 + l];
                    }
                    q += 32; is += 2;
                }
            }
            return acc;
        }
        case BXE_TYPE_Q6_K: {
            int nb = cols / 256;
            for (int b = 0; b < nb; b++) {
                const uint8_t *bp = row_ptr + (size_t)b * 210u;
                const uint8_t *ql = bp, *qh = bp + 128;
                const int8_t *sc = (const int8_t *)(bp + 192);
                uint16_t dh = 0; memcpy(&dh, bp + 208, 2);
                float d = bxe_fp16_to_f32(dh);
                const float *xb = x + b * 256;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; l++) {
                        int is = l / 16;
                        int q1 = (int)((ql[l +  0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                        int q2 = (int)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                        int q3 = (int)((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                        int q4 = (int)((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                        acc += d * ((float)sc[is + 0] * (float)q1 * xb[l +  0] +
                                    (float)sc[is + 2] * (float)q2 * xb[l + 32] +
                                    (float)sc[is + 4] * (float)q3 * xb[l + 64] +
                                    (float)sc[is + 6] * (float)q4 * xb[l + 96]);
                    }
                    xb += 128; ql += 64; qh += 32; sc += 8;
                }
            }
            return acc;
        }
        default:
            return 0.0f;
    }
}

/* Fast AVX-VNNI / AVX2 dot product against signed int8 activations (falls back to scalar). */
static inline float bxe_dot_row_q8act(uint32_t type, const uint8_t *row_ptr, const float *x_f32, const bxe_act_q8 *aq, int cols) {
#ifdef __AVX2__
    if (type == BXE_TYPE_F32) {
        const float *w = (const float *)row_ptr;
        __m256 acc = _mm256_setzero_ps();
        int i = 0;
        for (; i + 8 <= cols; i += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x_f32 + i), acc);
        float s = _bxe_hsum_ps(acc);
        for (; i < cols; i++) s += w[i] * x_f32[i];
        return s;
    }
    if (type == BXE_TYPE_Q8_0) {
        int nb = cols / 32;
        float acc = 0.0f;
#ifdef __AVXVNNI__
        const __m256i bias128 = _mm256_set1_epi8((char)0x80);
        for (int b = 0; b < nb; b++) {
            const uint8_t *bp = row_ptr + (size_t)b * 34u;
            uint16_t dh = 0; memcpy(&dh, bp, 2);
            __m256i uw = _mm256_add_epi8(_mm256_loadu_si256((const __m256i *)(bp + 2)), bias128);
            __m256i ix = _mm256_loadu_si256((const __m256i *)aq[b].q);
            int32_t dot = _bxe_hsum_i32(_bxe_dpbusd(_mm256_setzero_si256(), uw, ix)) - 128 * aq[b].sum;
            acc += bxe_fp16_to_f32(dh) * aq[b].d * (float)dot;
        }
#else
        /* Overflow-proof AVX2 signed-int8 dot: |w| <= 127, sign(w)*x in [-127,127] => max pair 32258 < 32767. */
        const __m256i ones = _mm256_set1_epi16(1);
        for (int b = 0; b < nb; b++) {
            const uint8_t *bp = row_ptr + (size_t)b * 34u;
            uint16_t dh = 0; memcpy(&dh, bp, 2);
            __m256i iw = _mm256_loadu_si256((const __m256i *)(bp + 2));
            __m256i ix = _mm256_loadu_si256((const __m256i *)aq[b].q);
            __m256i aw = _mm256_sign_epi8(iw, iw);
            __m256i sx = _mm256_sign_epi8(ix, iw);
            int32_t dot = _bxe_hsum_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones));
            acc += bxe_fp16_to_f32(dh) * aq[b].d * (float)dot;
        }
#endif
        return acc;
    }
    if (type == BXE_TYPE_Q2_0) {
        int nb = cols / 64;
        const uint32_t *lut = _bxe_q2_lut();
        const __m256i zero = _mm256_setzero_si256();
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *bp = row_ptr + (size_t)b * 18u;
            uint16_t dh = 0; memcpy(&dh, bp, 2);
            const uint8_t *qs = bp + 2;
            const bxe_act_q8 *a0 = &aq[b * 2];
            const bxe_act_q8 *a1 = &aq[b * 2 + 1];
            __m256i u0 = _bxe_q2_unpack8(qs, lut);
            __m256i u1 = _bxe_q2_unpack8(qs + 8, lut);
            int32_t dot0 = _bxe_hsum_i32(_bxe_dpbusd(zero, u0, _mm256_loadu_si256((const __m256i *)a0->q))) - a0->sum;
            int32_t dot1 = _bxe_hsum_i32(_bxe_dpbusd(zero, u1, _mm256_loadu_si256((const __m256i *)a1->q))) - a1->sum;
            acc += bxe_fp16_to_f32(dh) * (a0->d * (float)dot0 + a1->d * (float)dot1);
        }
        return acc;
    }
    if (type == BXE_TYPE_Q2_K) {
        int nb = cols / 256;
        const __m256i mask2 = _mm256_set1_epi8(0x03);
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *bp = row_ptr + (size_t)b * 84u;
            const uint8_t *sc = bp;
            const uint8_t *qs = bp + 16;
            uint16_t dh = 0, dmh = 0;
            memcpy(&dh, bp + 80, 2);
            memcpy(&dmh, bp + 82, 2);
            float d = bxe_fp16_to_f32(dh), dmin = bxe_fp16_to_f32(dmh);
            const bxe_act_q8 *ab = aq + b * 8;
            int is = 0;
            for (int n = 0; n < 2; n++) {
                __m256i qv = _mm256_loadu_si256((const __m256i *)qs);
                for (int j = 0; j < 4; j++) {
                    const bxe_act_q8 *ak = &ab[n * 4 + j];
                    uint8_t s0 = sc[is++], s1 = sc[is++];
                    __m256i w = _mm256_and_si256(_mm256_srli_epi16(qv, j * 2), mask2);
                    __m256i prod = _mm256_maddubs_epi16(w, _mm256_loadu_si256((const __m256i *)ak->q));
                    __m256i scv = _mm256_set_m128i(_mm_set1_epi16((short)(s1 & 0x0Fu)), _mm_set1_epi16((short)(s0 & 0x0Fu)));
                    int32_t sd = _bxe_hsum_i32(_mm256_madd_epi16(prod, scv));
                    acc += ak->d * (d * (float)sd - dmin * ((float)(s0 >> 4) * (float)ak->sum_lo + (float)(s1 >> 4) * (float)ak->sum_hi));
                }
                qs += 32;
            }
        }
        return acc;
    }
    if (type == BXE_TYPE_Q4_K) {
        int nb = cols / 256;
        const __m256i mask_lo = _mm256_set1_epi8(0x0F);
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *bp = row_ptr + (size_t)b * 144u;
            uint16_t dh = 0, dmh = 0; memcpy(&dh, bp, 2); memcpy(&dmh, bp + 2, 2);
            float d = bxe_fp16_to_f32(dh), dmin = bxe_fp16_to_f32(dmh);
            const uint8_t *sc = bp + 4, *q = bp + 16;
            const bxe_act_q8 *ab = aq + b * 8;
            for (int g = 0; g < 4; g++) {
                uint8_t s1 = 0, m1 = 0, s2 = 0, m2 = 0;
                bxe_q4k_scale_min(g * 2, sc, &s1, &m1);
                bxe_q4k_scale_min(g * 2 + 1, sc, &s2, &m2);
                __m256i qv = _mm256_loadu_si256((const __m256i *)(q + g * 32));
                __m256i lo = _mm256_and_si256(qv, mask_lo);
                __m256i hi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask_lo);
                int32_t dot1 = _bxe_hsum_i32(_bxe_dpbusd(_mm256_setzero_si256(), lo, _mm256_loadu_si256((const __m256i *)ab[g * 2].q)));
                int32_t dot2 = _bxe_hsum_i32(_bxe_dpbusd(_mm256_setzero_si256(), hi, _mm256_loadu_si256((const __m256i *)ab[g * 2 + 1].q)));
                acc += ab[g * 2].d * (d * (float)s1 * (float)dot1 - dmin * (float)m1 * (float)ab[g * 2].sum);
                acc += ab[g * 2 + 1].d * (d * (float)s2 * (float)dot2 - dmin * (float)m2 * (float)ab[g * 2 + 1].sum);
            }
        }
        return acc;
    }
    if (type == BXE_TYPE_Q6_K) {
        int nb = cols / 256;
        const __m256i mask4 = _mm256_set1_epi8(0x0F);
        const __m256i mask2 = _mm256_set1_epi8(0x03);
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *bp = row_ptr + (size_t)b * 210u;
            const uint8_t *ql = bp, *qh = bp + 128;
            const int8_t *sc = (const int8_t *)(bp + 192);
            uint16_t dh = 0; memcpy(&dh, bp + 208, 2);
            float d = bxe_fp16_to_f32(dh);
            const bxe_act_q8 *ab = aq + b * 8;
            for (int n = 0; n < 2; n++) {
                __m256i ql0 = _mm256_loadu_si256((const __m256i *)(ql));
                __m256i ql1 = _mm256_loadu_si256((const __m256i *)(ql + 32));
                __m256i qhv = _mm256_loadu_si256((const __m256i *)(qh));
                __m256i w[4];
                w[0] = _mm256_or_si256(_mm256_and_si256(ql0, mask4), _mm256_slli_epi16(_mm256_and_si256(qhv, mask2), 4));
                w[1] = _mm256_or_si256(_mm256_and_si256(ql1, mask4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask2), 4));
                w[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), mask2), 4));
                w[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), mask2), 4));
                for (int k = 0; k < 4; k++) {
                    const bxe_act_q8 *ak = &ab[n * 4 + k];
                    __m256i prod = _mm256_maddubs_epi16(w[k], _mm256_loadu_si256((const __m256i *)ak->q));
                    int32_t sc0 = sc[k * 2], sc1 = sc[k * 2 + 1];
                    __m256i scv = _mm256_set_m128i(_mm_set1_epi16((short)sc1), _mm_set1_epi16((short)sc0));
                    int32_t sd = _bxe_hsum_i32(_mm256_madd_epi16(prod, scv));
                    acc += d * ak->d * (float)(sd - 32 * (sc0 * ak->sum_lo + sc1 * ak->sum_hi));
                }
                ql += 64; qh += 32; sc += 8;
            }
        }
        return acc;
    }
#elif defined(__ARM_NEON)
    if (type == BXE_TYPE_Q8_0) {
        int nb = cols / 32;
        float sum = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *bp = row_ptr + (size_t)b * 34u;
            uint16_t dh;
            memcpy(&dh, bp, 2);
            const int8_t *w = (const int8_t *)(bp + 2);
            const int8_t *x = aq[b].q;
#ifdef __ARM_FEATURE_DOTPROD
            int32x4_t acc = vdupq_n_s32(0);
            acc = vdotq_s32(acc, vld1q_s8(w), vld1q_s8(x));
            acc = vdotq_s32(acc, vld1q_s8(w + 16), vld1q_s8(x + 16));
            int32_t dot = vaddvq_s32(acc);
#else
            int32x4_t acc = vdupq_n_s32(0);
            acc = vpadalq_s16(acc, vmull_s8(vld1_s8(w), vld1_s8(x)));
            acc = vpadalq_s16(acc, vmull_s8(vld1_s8(w + 8), vld1_s8(x + 8)));
            acc = vpadalq_s16(acc, vmull_s8(vld1_s8(w + 16), vld1_s8(x + 16)));
            acc = vpadalq_s16(acc, vmull_s8(vld1_s8(w + 24), vld1_s8(x + 24)));
            int32_t dot = vaddvq_s32(acc);
#endif
            sum += bxe_fp16_to_f32(dh) * aq[b].d * (float)dot;
        }
        return sum;
    }
    return bxe_dot_row_scalar(type, row_ptr, x_f32, cols);
#else
    (void)aq;
#endif
    return bxe_dot_row_scalar(type, row_ptr, x_f32, cols);
}

/* 4-row register-blocked AVX-VNNI/AVX2 matvec: loads each activation block ONCE
 * and reuses it across 4 independent weight rows for higher IPC and bandwidth use. */
static inline void bxe_dot4_rows_q8act(
    uint32_t type,
    const uint8_t *base,
    size_t rb,
    const float *x_f32,
    const bxe_act_q8 *aq,
    int cols,
    float out[4]
) {
#ifdef __AVX2__
    const uint8_t *p0 = base;
    const uint8_t *p1 = base + rb;
    const uint8_t *p2 = base + rb * 2;
    const uint8_t *p3 = base + rb * 3;
    if (type == BXE_TYPE_Q8_0) {
        int nb = cols / 32;
#ifdef __AVXVNNI__
        const __m256i bias128 = _mm256_set1_epi8((char)0x80);
        const __m256i zero = _mm256_setzero_si256();
        __m128 acc = _mm_setzero_ps();
        for (int b = 0; b < nb; b++) {
            __m256i ix = _mm256_loadu_si256((const __m256i *)aq[b].q);
            __m128i xs = _mm_set1_epi32(128 * aq[b].sum);
            uint16_t d0, d1, d2, d3;
            const uint8_t *b0 = p0 + (size_t)b * 34u, *b1 = p1 + (size_t)b * 34u;
            const uint8_t *b2 = p2 + (size_t)b * 34u, *b3 = p3 + (size_t)b * 34u;
            memcpy(&d0, b0, 2); memcpy(&d1, b1, 2); memcpy(&d2, b2, 2); memcpy(&d3, b3, 2);
            __m256i v0 = _bxe_dpbusd(zero, _mm256_add_epi8(_mm256_loadu_si256((const __m256i *)(b0 + 2)), bias128), ix);
            __m256i v1 = _bxe_dpbusd(zero, _mm256_add_epi8(_mm256_loadu_si256((const __m256i *)(b1 + 2)), bias128), ix);
            __m256i v2 = _bxe_dpbusd(zero, _mm256_add_epi8(_mm256_loadu_si256((const __m256i *)(b2 + 2)), bias128), ix);
            __m256i v3 = _bxe_dpbusd(zero, _mm256_add_epi8(_mm256_loadu_si256((const __m256i *)(b3 + 2)), bias128), ix);
            __m128i dots = _mm_sub_epi32(_bxe_hsum4_i32(v0, v1, v2, v3), xs);
            __m128 dv = _mm_setr_ps(bxe_fp16_to_f32(d0), bxe_fp16_to_f32(d1), bxe_fp16_to_f32(d2), bxe_fp16_to_f32(d3));
            acc = _mm_fmadd_ps(_mm_mul_ps(dv, _mm_set1_ps(aq[b].d)), _mm_cvtepi32_ps(dots), acc);
        }
        _mm_storeu_ps(out, acc);
        return;
#else
        (void)nb;
#endif
    }
    if (type == BXE_TYPE_Q2_0) {
        int nb = cols / 64;
        const uint32_t *lut = _bxe_q2_lut();
        const __m256i zero = _mm256_setzero_si256();
        __m128 acc = _mm_setzero_ps();
        for (int b = 0; b < nb; b++) {
            const bxe_act_q8 *ax = &aq[b * 2];
            const bxe_act_q8 *ay = &aq[b * 2 + 1];
            __m256i ix = _mm256_loadu_si256((const __m256i *)ax->q);
            __m256i iy = _mm256_loadu_si256((const __m256i *)ay->q);
            const uint8_t *b0 = p0 + (size_t)b * 18u, *b1 = p1 + (size_t)b * 18u;
            const uint8_t *b2 = p2 + (size_t)b * 18u, *b3 = p3 + (size_t)b * 18u;
            uint16_t d0, d1, d2, d3;
            memcpy(&d0, b0, 2); memcpy(&d1, b1, 2); memcpy(&d2, b2, 2); memcpy(&d3, b3, 2);
            __m256i x0 = _bxe_dpbusd(zero, _bxe_q2_unpack8(b0 + 2, lut), ix);
            __m256i x1 = _bxe_dpbusd(zero, _bxe_q2_unpack8(b1 + 2, lut), ix);
            __m256i x2 = _bxe_dpbusd(zero, _bxe_q2_unpack8(b2 + 2, lut), ix);
            __m256i x3 = _bxe_dpbusd(zero, _bxe_q2_unpack8(b3 + 2, lut), ix);
            __m256i y0 = _bxe_dpbusd(zero, _bxe_q2_unpack8(b0 + 10, lut), iy);
            __m256i y1 = _bxe_dpbusd(zero, _bxe_q2_unpack8(b1 + 10, lut), iy);
            __m256i y2 = _bxe_dpbusd(zero, _bxe_q2_unpack8(b2 + 10, lut), iy);
            __m256i y3 = _bxe_dpbusd(zero, _bxe_q2_unpack8(b3 + 10, lut), iy);
            __m128i sx = _mm_sub_epi32(_bxe_hsum4_i32(x0, x1, x2, x3), _mm_set1_epi32(ax->sum));
            __m128i sy = _mm_sub_epi32(_bxe_hsum4_i32(y0, y1, y2, y3), _mm_set1_epi32(ay->sum));
            __m128 dv = _mm_setr_ps(bxe_fp16_to_f32(d0), bxe_fp16_to_f32(d1), bxe_fp16_to_f32(d2), bxe_fp16_to_f32(d3));
            __m128 sum = _mm_fmadd_ps(_mm_set1_ps(ax->d), _mm_cvtepi32_ps(sx),
                                      _mm_mul_ps(_mm_set1_ps(ay->d), _mm_cvtepi32_ps(sy)));
            acc = _mm_fmadd_ps(dv, sum, acc);
        }
        _mm_storeu_ps(out, acc);
        return;
    }
    if (type == BXE_TYPE_Q2_K) {
        int nb = cols / 256;
        const __m256i mask2 = _mm256_set1_epi8(0x03);
        __m128 acc = _mm_setzero_ps();
        const uint8_t *rp[4] = { p0, p1, p2, p3 };
        for (int b = 0; b < nb; b++) {
            const bxe_act_q8 *ab = aq + b * 8;
            __m256i ix[8];
            for (int g = 0; g < 8; g++) ix[g] = _mm256_loadu_si256((const __m256i *)ab[g].q);
            uint16_t dh[4], dmh[4];
            float d[4], dm[4];
            for (int r = 0; r < 4; r++) {
                memcpy(&dh[r], rp[r] + (size_t)b * 84u + 80, 2);
                memcpy(&dmh[r], rp[r] + (size_t)b * 84u + 82, 2);
                d[r] = bxe_fp16_to_f32(dh[r]);
                dm[r] = bxe_fp16_to_f32(dmh[r]);
            }
            __m128 vd = _mm_loadu_ps(d), vdm = _mm_loadu_ps(dm);
            for (int n = 0; n < 2; n++) {
                __m256i qv[4];
                for (int r = 0; r < 4; r++)
                    qv[r] = _mm256_loadu_si256((const __m256i *)(rp[r] + (size_t)b * 84u + 16 + n * 32));
                for (int j = 0; j < 4; j++) {
                    const bxe_act_q8 *ak = &ab[n * 4 + j];
                    int is = n * 8 + j * 2;
                    __m256i vv[4];
                    float ms[4];
                    for (int r = 0; r < 4; r++) {
                        const uint8_t *sc = rp[r] + (size_t)b * 84u;
                        uint8_t s0 = sc[is], s1 = sc[is + 1];
                        __m256i w = _mm256_and_si256(_mm256_srli_epi16(qv[r], j * 2), mask2);
                        __m256i prod = _mm256_maddubs_epi16(w, ix[n * 4 + j]);
                        __m256i scv = _mm256_set_m128i(_mm_set1_epi16((short)(s1 & 0x0Fu)), _mm_set1_epi16((short)(s0 & 0x0Fu)));
                        vv[r] = _mm256_madd_epi16(prod, scv);
                        ms[r] = (float)(s0 >> 4) * (float)ak->sum_lo + (float)(s1 >> 4) * (float)ak->sum_hi;
                    }
                    __m128 sd = _mm_cvtepi32_ps(_bxe_hsum4_i32(vv[0], vv[1], vv[2], vv[3]));
                    __m128 term = _mm_fmsub_ps(vd, sd, _mm_mul_ps(vdm, _mm_loadu_ps(ms)));
                    acc = _mm_fmadd_ps(_mm_set1_ps(ak->d), term, acc);
                }
            }
        }
        _mm_storeu_ps(out, acc);
        return;
    }
    if (type == BXE_TYPE_Q4_K) {
        int nb = cols / 256;
        const __m256i mask_lo = _mm256_set1_epi8(0x0F);
        const __m256i zero = _mm256_setzero_si256();
        __m128 acc = _mm_setzero_ps();
        const uint8_t *rp[4] = { p0, p1, p2, p3 };
        for (int b = 0; b < nb; b++) {
            const bxe_act_q8 *ab = aq + b * 8;
            __m256i ix[8];
            for (int g = 0; g < 8; g++) ix[g] = _mm256_loadu_si256((const __m256i *)ab[g].q);
            float d[4], dm[4];
            const uint8_t *sc[4], *q[4];
            for (int r = 0; r < 4; r++) {
                const uint8_t *bp = rp[r] + (size_t)b * 144u;
                uint16_t dh = 0, dmh = 0; memcpy(&dh, bp, 2); memcpy(&dmh, bp + 2, 2);
                d[r] = bxe_fp16_to_f32(dh); dm[r] = bxe_fp16_to_f32(dmh);
                sc[r] = bp + 4; q[r] = bp + 16;
            }
            __m128 vd = _mm_loadu_ps(d), vdm = _mm_loadu_ps(dm);
            for (int g = 0; g < 4; g++) {
                __m256i lo_v[4], hi_v[4];
                float s1[4], m1[4], s2[4], m2[4];
                for (int r = 0; r < 4; r++) {
                    uint8_t a1, b1, a2, b2;
                    bxe_q4k_scale_min(g * 2, sc[r], &a1, &b1);
                    bxe_q4k_scale_min(g * 2 + 1, sc[r], &a2, &b2);
                    s1[r] = (float)a1; m1[r] = (float)b1; s2[r] = (float)a2; m2[r] = (float)b2;
                    __m256i qv = _mm256_loadu_si256((const __m256i *)(q[r] + g * 32));
                    lo_v[r] = _bxe_dpbusd(zero, _mm256_and_si256(qv, mask_lo), ix[g * 2]);
                    hi_v[r] = _bxe_dpbusd(zero, _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask_lo), ix[g * 2 + 1]);
                }
                __m128 d1 = _mm_cvtepi32_ps(_bxe_hsum4_i32(lo_v[0], lo_v[1], lo_v[2], lo_v[3]));
                __m128 d2 = _mm_cvtepi32_ps(_bxe_hsum4_i32(hi_v[0], hi_v[1], hi_v[2], hi_v[3]));
                __m128 t1 = _mm_fmsub_ps(_mm_mul_ps(vd, _mm_loadu_ps(s1)), d1,
                                         _mm_mul_ps(_mm_mul_ps(vdm, _mm_loadu_ps(m1)), _mm_set1_ps((float)ab[g * 2].sum)));
                __m128 t2 = _mm_fmsub_ps(_mm_mul_ps(vd, _mm_loadu_ps(s2)), d2,
                                         _mm_mul_ps(_mm_mul_ps(vdm, _mm_loadu_ps(m2)), _mm_set1_ps((float)ab[g * 2 + 1].sum)));
                acc = _mm_fmadd_ps(_mm_set1_ps(ab[g * 2].d), t1, acc);
                acc = _mm_fmadd_ps(_mm_set1_ps(ab[g * 2 + 1].d), t2, acc);
            }
        }
        _mm_storeu_ps(out, acc);
        return;
    }
    if (type == BXE_TYPE_Q6_K) {
        int nb = cols / 256;
        const __m256i mask4 = _mm256_set1_epi8(0x0F);
        const __m256i mask2 = _mm256_set1_epi8(0x03);
        __m128 acc = _mm_setzero_ps();
        const uint8_t *rp[4] = { p0, p1, p2, p3 };
        for (int b = 0; b < nb; b++) {
            const bxe_act_q8 *ab = aq + b * 8;
            __m256i ix[8];
            for (int k = 0; k < 8; k++) ix[k] = _mm256_loadu_si256((const __m256i *)ab[k].q);
            float d[4];
            for (int r = 0; r < 4; r++) {
                uint16_t dh = 0; memcpy(&dh, rp[r] + (size_t)b * 210u + 208, 2);
                d[r] = bxe_fp16_to_f32(dh);
            }
            __m128 vd = _mm_loadu_ps(d);
            for (int n = 0; n < 2; n++) {
                __m256i w[4][4];
                const int8_t *sc[4];
                for (int r = 0; r < 4; r++) {
                    const uint8_t *bp = rp[r] + (size_t)b * 210u;
                    const uint8_t *ql = bp + n * 64, *qh = bp + 128 + n * 32;
                    sc[r] = (const int8_t *)(bp + 192 + n * 8);
                    __m256i ql0 = _mm256_loadu_si256((const __m256i *)ql);
                    __m256i ql1 = _mm256_loadu_si256((const __m256i *)(ql + 32));
                    __m256i qhv = _mm256_loadu_si256((const __m256i *)qh);
                    w[r][0] = _mm256_or_si256(_mm256_and_si256(ql0, mask4), _mm256_slli_epi16(_mm256_and_si256(qhv, mask2), 4));
                    w[r][1] = _mm256_or_si256(_mm256_and_si256(ql1, mask4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask2), 4));
                    w[r][2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), mask2), 4));
                    w[r][3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), mask2), 4));
                }
                for (int k = 0; k < 4; k++) {
                    const bxe_act_q8 *ak = &ab[n * 4 + k];
                    __m256i vv[4];
                    int32_t bias[4];
                    for (int r = 0; r < 4; r++) {
                        int32_t sc0 = sc[r][k * 2], sc1 = sc[r][k * 2 + 1];
                        __m256i prod = _mm256_maddubs_epi16(w[r][k], ix[n * 4 + k]);
                        __m256i scv = _mm256_set_m128i(_mm_set1_epi16((short)sc1), _mm_set1_epi16((short)sc0));
                        vv[r] = _mm256_madd_epi16(prod, scv);
                        bias[r] = 32 * (sc0 * ak->sum_lo + sc1 * ak->sum_hi);
                    }
                    __m128i sd = _mm_sub_epi32(_bxe_hsum4_i32(vv[0], vv[1], vv[2], vv[3]), _mm_loadu_si128((const __m128i *)bias));
                    acc = _mm_fmadd_ps(_mm_mul_ps(vd, _mm_set1_ps(ak->d)), _mm_cvtepi32_ps(sd), acc);
                }
            }
        }
        _mm_storeu_ps(out, acc);
        return;
    }
#endif
    for (int r = 0; r < 4; r++) {
        out[r] = bxe_dot_row_q8act(type, base + (size_t)r * rb, x_f32, aq, cols);
    }
}

#endif /* BXE_QUANTS_H */
