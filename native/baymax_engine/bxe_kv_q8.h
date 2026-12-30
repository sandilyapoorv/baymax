#ifndef BXE_KV_Q8_H
#define BXE_KV_Q8_H

/* Clean-room symmetric per-row int8 KV cache for Qwen3.6-35B-A3B full-attention layers.
 * Row layout: [float scale (4B)] [int8_t q[head_dim]].
 * For head_dim=256: 260 B/row vs 512 B FP16 (~0.63 GiB for 64K ctx across 10 layers, 2 KV heads).
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

typedef struct {
    int n_layers;    /* number of full-attention layers (10) */
    int n_kv_heads;  /* 2 */
    int head_dim;    /* 256 */
    int max_ctx;     /* e.g. 65536 */
    size_t row_bytes;
    size_t slot_stride; /* n_kv_heads * row_bytes */
    size_t layer_bytes; /* max_ctx * slot_stride */
    uint8_t *k_data;
    uint8_t *v_data;
} bxe_kv_q8;

static inline size_t bxe_kvq8_row_bytes(int head_dim) {
    return sizeof(float) + (size_t)head_dim;
}

static inline int bxe_kvq8_init(bxe_kv_q8 *kv, int n_layers, int n_kv_heads, int head_dim, int max_ctx) {
    memset(kv, 0, sizeof(*kv));
    kv->n_layers = n_layers;
    kv->n_kv_heads = n_kv_heads;
    kv->head_dim = head_dim;
    kv->max_ctx = max_ctx;
    kv->row_bytes = bxe_kvq8_row_bytes(head_dim);
    kv->slot_stride = (size_t)n_kv_heads * kv->row_bytes;
    kv->layer_bytes = (size_t)max_ctx * kv->slot_stride;
    size_t total = (size_t)n_layers * kv->layer_bytes;
    kv->k_data = (uint8_t *)calloc(1, total);
    kv->v_data = (uint8_t *)calloc(1, total);
    if (!kv->k_data || !kv->v_data) {
        free(kv->k_data);
        free(kv->v_data);
        memset(kv, 0, sizeof(*kv));
        return -1;
    }
    return 0;
}

static inline void bxe_kvq8_free(bxe_kv_q8 *kv) {
    free(kv->k_data);
    free(kv->v_data);
    memset(kv, 0, sizeof(*kv));
}

static inline void bxe_kvq8_quant_row(const float *src, int dim, uint8_t *dst) {
    float amax = 0.0f;
    for (int i = 0; i < dim; i++) {
        float a = fabsf(src[i]);
        if (a > amax) amax = a;
    }
    float scale = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
    float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    memcpy(dst, &scale, 4);
    int8_t *q = (int8_t *)(dst + 4);
    for (int i = 0; i < dim; i++) {
        int v = (int)lrintf(src[i] * inv);
        if (v < -127) v = -127;
        if (v > 127) v = 127;
        q[i] = (int8_t)v;
    }
}

static inline float bxe_kvq8_dot_row(const float *q_f32, const uint8_t *kv_row, int dim) {
    float scale = 0.0f;
    memcpy(&scale, kv_row, 4);
    if (scale == 0.0f) return 0.0f;
    const int8_t *k = (const int8_t *)(kv_row + 4);
#ifdef __AVX2__
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m128i b8 = _mm_loadl_epi64((const __m128i *)(k + i));
        __m256 kf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8));
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(q_f32 + i), kf, acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    float dot = _mm_cvtss_f32(s);
    for (; i < dim; i++) dot += q_f32[i] * (float)k[i];
    return dot * scale;
#else
    float dot = 0.0f;
    for (int i = 0; i < dim; i++) dot += q_f32[i] * (float)k[i];
    return dot * scale;
#endif
}

static inline void bxe_kvq8_axpy_row(float weight, const uint8_t *v_row, int dim, float *out) {
    float scale = 0.0f;
    memcpy(&scale, v_row, 4);
    float w = weight * scale;
    if (w == 0.0f) return;
    const int8_t *v = (const int8_t *)(v_row + 4);
#ifdef __AVX2__
    __m256 vw = _mm256_set1_ps(w);
    int i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m128i b8 = _mm_loadl_epi64((const __m128i *)(v + i));
        __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8));
        _mm256_storeu_ps(out + i, _mm256_fmadd_ps(vw, vf, _mm256_loadu_ps(out + i)));
    }
    for (; i < dim; i++) out[i] += w * (float)v[i];
#else
    for (int i = 0; i < dim; i++) out[i] += w * (float)v[i];
#endif
}

static inline uint8_t *bxe_kvq8_ptr(const bxe_kv_q8 *kv, int is_v, int attn_idx, int pos, int kvh) {
    uint8_t *base = is_v ? kv->v_data : kv->k_data;
    return base + (size_t)attn_idx * kv->layer_bytes + (size_t)pos * kv->slot_stride + (size_t)kvh * kv->row_bytes;
}

static inline void bxe_kvq8_store(bxe_kv_q8 *kv, int attn_idx, int pos, const float *k_all, const float *v_all) {
    for (int h = 0; h < kv->n_kv_heads; h++) {
        bxe_kvq8_quant_row(k_all + (size_t)h * kv->head_dim, kv->head_dim, bxe_kvq8_ptr(kv, 0, attn_idx, pos, h));
        bxe_kvq8_quant_row(v_all + (size_t)h * kv->head_dim, kv->head_dim, bxe_kvq8_ptr(kv, 1, attn_idx, pos, h));
    }
}

#endif /* BXE_KV_Q8_H */
