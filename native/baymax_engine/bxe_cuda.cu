/* Clean-room NVIDIA CUDA compute backend for `baymax_engine`.
 * Build: make -C native/baymax_engine CUDA=1 [CUDA_ARCH=native|sm_XX]
 *
 * Implements the `bxe_gpu.h` C ABI with warp-per-row (32 threads/row) kernels for all
 * 8 tensor formats used by Qwen3.6-35B-A3B: F32, F16, BF16, Q8_0, Q2_0, Q2_K, Q4_K, Q6_K.
 */
#include "bxe_gpu.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BXE_CUDA_MAX_WEIGHTS 4096

typedef struct {
    void *d_ptr;
    size_t nbytes;
    uint32_t type;
    int rows;
    int cols;
    size_t row_bytes;
} bxe_cuda_weight;

struct bxe_gpu_ctx {
    int device_id;
    char dev_name[128];
    uint64_t budget_b;
    uint64_t used_b;
    int n_weights;
    bxe_cuda_weight weights[BXE_CUDA_MAX_WEIGHTS];
    float *d_x;
    size_t d_x_cap;
    float *d_out;
    size_t d_out_cap;
};

__device__ __forceinline__ float _bxe_fp16_to_f32(uint16_t h) {
    __half hh = *reinterpret_cast<const __half *>(&h);
    return __half2float(hh);
}

__device__ __forceinline__ float _bxe_bf16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}

__device__ __forceinline__ float _bxe_warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__global__ void _bxe_mv_f32(const float *w, const float *x, float *out, int rows, int cols) {
    int r = blockIdx.x;
    int t = blockIdx.y;
    if (r >= rows) return;
    const float *wr = w + (size_t)r * (size_t)cols;
    const float *xt = x + (size_t)t * (size_t)cols;
    float acc = 0.0f;
    for (int c = threadIdx.x; c < cols; c += 32) {
        acc += wr[c] * xt[c];
    }
    acc = _bxe_warp_sum(acc);
    if (threadIdx.x == 0) out[(size_t)t * (size_t)rows + r] = acc;
}

__global__ void _bxe_mv_f16(const uint16_t *w, const float *x, float *out, int rows, int cols) {
    int r = blockIdx.x;
    int t = blockIdx.y;
    if (r >= rows) return;
    const uint16_t *wr = w + (size_t)r * (size_t)cols;
    const float *xt = x + (size_t)t * (size_t)cols;
    float acc = 0.0f;
    for (int c = threadIdx.x; c < cols; c += 32) {
        acc += _bxe_fp16_to_f32(wr[c]) * xt[c];
    }
    acc = _bxe_warp_sum(acc);
    if (threadIdx.x == 0) out[(size_t)t * (size_t)rows + r] = acc;
}

__global__ void _bxe_mv_bf16(const uint16_t *w, const float *x, float *out, int rows, int cols) {
    int r = blockIdx.x;
    int t = blockIdx.y;
    if (r >= rows) return;
    const uint16_t *wr = w + (size_t)r * (size_t)cols;
    const float *xt = x + (size_t)t * (size_t)cols;
    float acc = 0.0f;
    for (int c = threadIdx.x; c < cols; c += 32) {
        acc += _bxe_bf16_to_f32(wr[c]) * xt[c];
    }
    acc = _bxe_warp_sum(acc);
    if (threadIdx.x == 0) out[(size_t)t * (size_t)rows + r] = acc;
}

__global__ void _bxe_mv_q8_0(const uint8_t *w, size_t row_bytes, const float *x, float *out, int rows, int cols) {
    int r = blockIdx.x;
    int t = blockIdx.y;
    if (r >= rows) return;
    int nb = cols / 32;
    const uint8_t *wr = w + (size_t)r * row_bytes;
    const float *xt = x + (size_t)t * (size_t)cols;
    int lane = threadIdx.x;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *bp = wr + (size_t)b * 34u;
        uint16_t dh = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        float d = _bxe_fp16_to_f32(dh);
        int8_t q = (int8_t)bp[2 + lane];
        acc += (d * (float)q) * xt[b * 32 + lane];
    }
    acc = _bxe_warp_sum(acc);
    if (lane == 0) out[(size_t)t * (size_t)rows + r] = acc;
}

__global__ void _bxe_mv_q2_0(const uint8_t *w, size_t row_bytes, const float *x, float *out, int rows, int cols) {
    int r = blockIdx.x;
    int t = blockIdx.y;
    if (r >= rows) return;
    int nb = cols / 64;
    const uint8_t *wr = w + (size_t)r * row_bytes;
    const float *xt = x + (size_t)t * (size_t)cols;
    int lane = threadIdx.x;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *bp = wr + (size_t)b * 18u;
        uint16_t dh = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        float d = _bxe_fp16_to_f32(dh);
        const uint8_t *qs = bp + 2;
        int i0 = lane;
        int i1 = lane + 32;
        int q0 = (int)((qs[i0 >> 2] >> ((i0 & 3) * 2)) & 3u) - 2;
        int q1 = (int)((qs[i1 >> 2] >> ((i1 & 3) * 2)) & 3u) - 2;
        acc += d * ((float)q0 * xt[b * 64 + i0] + (float)q1 * xt[b * 64 + i1]);
    }
    acc = _bxe_warp_sum(acc);
    if (lane == 0) out[(size_t)t * (size_t)rows + r] = acc;
}

__global__ void _bxe_mv_q2_k(const uint8_t *w, size_t row_bytes, const float *x, float *out, int rows, int cols) {
    int r = blockIdx.x;
    int t = blockIdx.y;
    if (r >= rows) return;
    int nb = cols / 256;
    const uint8_t *wr = w + (size_t)r * row_bytes;
    const float *xt = x + (size_t)t * (size_t)cols;
    int lane = threadIdx.x;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *bp = wr + (size_t)b * 84u;
        const uint8_t *sc = bp;
        const uint8_t *qs = bp + 16;
        uint16_t dh = (uint16_t)bp[80] | ((uint16_t)bp[81] << 8);
        uint16_t dmh = (uint16_t)bp[82] | ((uint16_t)bp[83] << 8);
        float d = _bxe_fp16_to_f32(dh);
        float dmin = _bxe_fp16_to_f32(dmh);
        const float *xb = xt + b * 256;
        for (int n = 0; n < 2; n++) {
            const uint8_t *q = qs + n * 32;
            const uint8_t *s = sc + n * 8;
            const float *xn = xb + n * 128;
            for (int shift = 0; shift < 4; shift++) {
                int l = lane;
                int is = shift * 2 + (l >> 4);
                float dl = d * (float)(s[is] & 0xFu);
                float ml = dmin * (float)(s[is] >> 4);
                int qv = (int)((q[l] >> (shift * 2)) & 3u);
                acc += (dl * (float)qv - ml) * xn[shift * 32 + l];
            }
        }
    }
    acc = _bxe_warp_sum(acc);
    if (lane == 0) out[(size_t)t * (size_t)rows + r] = acc;
}

__device__ __forceinline__ void _bxe_q4k_scale_min(int j, const uint8_t *sc, float *d_out, float *m_out) {
    if (j < 4) {
        *d_out = (float)(sc[j] & 63u);
        *m_out = (float)(sc[j + 4] & 63u);
    } else {
        *d_out = (float)((sc[j + 4] & 0xFu) | ((sc[j - 4] >> 6) << 4));
        *m_out = (float)((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
    }
}

__global__ void _bxe_mv_q4_k(const uint8_t *w, size_t row_bytes, const float *x, float *out, int rows, int cols) {
    int r = blockIdx.x;
    int t = blockIdx.y;
    if (r >= rows) return;
    int nb = cols / 256;
    const uint8_t *wr = w + (size_t)r * row_bytes;
    const float *xt = x + (size_t)t * (size_t)cols;
    int lane = threadIdx.x;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *bp = wr + (size_t)b * 144u;
        uint16_t dh = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        uint16_t dmh = (uint16_t)bp[2] | ((uint16_t)bp[3] << 8);
        float d = _bxe_fp16_to_f32(dh);
        float dmin = _bxe_fp16_to_f32(dmh);
        const uint8_t *sc = bp + 4;
        const uint8_t *qs = bp + 16;
        const float *xb = xt + b * 256;
        for (int j = 0; j < 4; j++) {
            float sc0, m0, sc1, m1;
            _bxe_q4k_scale_min(j * 2, sc, &sc0, &m0);
            _bxe_q4k_scale_min(j * 2 + 1, sc, &sc1, &m1);
            uint8_t byte = qs[j * 32 + lane];
            float v0 = d * sc0 * (float)(byte & 0xFu) - dmin * m0;
            float v1 = d * sc1 * (float)(byte >> 4) - dmin * m1;
            acc += v0 * xb[j * 64 + lane] + v1 * xb[j * 64 + 32 + lane];
        }
    }
    acc = _bxe_warp_sum(acc);
    if (lane == 0) out[(size_t)t * (size_t)rows + r] = acc;
}

__global__ void _bxe_mv_q6_k(const uint8_t *w, size_t row_bytes, const float *x, float *out, int rows, int cols) {
    int r = blockIdx.x;
    int t = blockIdx.y;
    if (r >= rows) return;
    int nb = cols / 256;
    const uint8_t *wr = w + (size_t)r * row_bytes;
    const float *xt = x + (size_t)t * (size_t)cols;
    int lane = threadIdx.x;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *bp = wr + (size_t)b * 210u;
        const uint8_t *ql = bp;
        const uint8_t *qh = bp + 128;
        const int8_t *sc = (const int8_t *)(bp + 192);
        uint16_t dh = (uint16_t)bp[208] | ((uint16_t)bp[209] << 8);
        float d = _bxe_fp16_to_f32(dh);
        const float *xb = xt + b * 256;
        for (int n = 0; n < 2; n++) {
            const uint8_t *qln = ql + n * 64;
            const uint8_t *qhn = qh + n * 32;
            const int8_t *scn = sc + n * 8;
            const float *xn = xb + n * 128;
            int is = lane >> 4;
            uint8_t h = qhn[lane];
            int q1 = (int)((qln[lane] & 0xFu) | (((h >> 0) & 3u) << 4)) - 32;
            int q2 = (int)((qln[lane + 32] & 0xFu) | (((h >> 2) & 3u) << 4)) - 32;
            int q3 = (int)((qln[lane] >> 4) | (((h >> 4) & 3u) << 4)) - 32;
            int q4 = (int)((qln[lane + 32] >> 4) | (((h >> 6) & 3u) << 4)) - 32;
            acc += d * ((float)(scn[is + 0] * q1) * xn[lane]
                      + (float)(scn[is + 2] * q2) * xn[lane + 32]
                      + (float)(scn[is + 4] * q3) * xn[lane + 64]
                      + (float)(scn[is + 6] * q4) * xn[lane + 96]);
        }
    }
    acc = _bxe_warp_sum(acc);
    if (lane == 0) out[(size_t)t * (size_t)rows + r] = acc;
}

extern "C" int bxe_gpu_available(void) {
    int count = 0;
    return (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) ? 1 : 0;
}

extern "C" const char *bxe_gpu_backend_name(void) {
    return "cuda";
}

extern "C" bxe_gpu_ctx *bxe_gpu_init(int device_id, double vram_budget_gib) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return NULL;
    if (device_id < 0 || device_id >= count) device_id = 0;
    if (cudaSetDevice(device_id) != cudaSuccess) return NULL;

    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) return NULL;

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return NULL;

    const uint64_t reserve_b = (uint64_t)(0.8 * 1024.0 * 1024.0 * 1024.0);
    uint64_t safe_b = (free_b > reserve_b) ? (uint64_t)(free_b - reserve_b) : 0;
    uint64_t budget = safe_b;
    if (vram_budget_gib > 0.0) {
        uint64_t req = (uint64_t)(vram_budget_gib * 1024.0 * 1024.0 * 1024.0);
        if (req < budget) budget = req;
    }

    bxe_gpu_ctx *ctx = (bxe_gpu_ctx *)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->device_id = device_id;
    strncpy(ctx->dev_name, prop.name, sizeof(ctx->dev_name) - 1);
    ctx->budget_b = budget;
    return ctx;
}

extern "C" void bxe_gpu_free(bxe_gpu_ctx *ctx) {
    if (!ctx) return;
    for (int i = 0; i < ctx->n_weights; i++) {
        if (ctx->weights[i].d_ptr) cudaFree(ctx->weights[i].d_ptr);
    }
    if (ctx->d_x) cudaFree(ctx->d_x);
    if (ctx->d_out) cudaFree(ctx->d_out);
    free(ctx);
}

extern "C" int bxe_gpu_register_weight(
    bxe_gpu_ctx *ctx,
    const void *host_ptr,
    size_t nbytes,
    uint32_t ggml_type,
    int rows,
    int cols
) {
    if (!ctx || !host_ptr || nbytes == 0 || rows <= 0 || cols <= 0) return -1;
    if (ctx->n_weights >= BXE_CUDA_MAX_WEIGHTS) return -1;
    if (ctx->used_b + nbytes > ctx->budget_b) return -1;
    switch (ggml_type) {
        case BXE_TYPE_F32: case BXE_TYPE_F16: case BXE_TYPE_BF16:
        case BXE_TYPE_Q8_0: case BXE_TYPE_Q2_0: case BXE_TYPE_Q2_K:
        case BXE_TYPE_Q4_K: case BXE_TYPE_Q6_K:
            break;
        default:
            return -1;
    }
    void *d_ptr = NULL;
    if (cudaMalloc(&d_ptr, nbytes) != cudaSuccess) return -1;
    if (cudaMemcpy(d_ptr, host_ptr, nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_ptr);
        return -1;
    }
    int idx = ctx->n_weights++;
    ctx->weights[idx].d_ptr = d_ptr;
    ctx->weights[idx].nbytes = nbytes;
    ctx->weights[idx].type = ggml_type;
    ctx->weights[idx].rows = rows;
    ctx->weights[idx].cols = cols;
    ctx->weights[idx].row_bytes = nbytes / (size_t)rows;
    ctx->used_b += nbytes;
    return idx;
}

extern "C" int bxe_gpu_matvec(
    bxe_gpu_ctx *ctx,
    int handle,
    const float *x,
    float *out,
    int n_tok
) {
    if (!ctx || handle < 0 || handle >= ctx->n_weights || !x || !out || n_tok <= 0) return -1;
    const bxe_cuda_weight *w = &ctx->weights[handle];
    size_t x_bytes = (size_t)n_tok * (size_t)w->cols * sizeof(float);
    size_t o_bytes = (size_t)n_tok * (size_t)w->rows * sizeof(float);

    if (x_bytes > ctx->d_x_cap) {
        if (ctx->d_x) cudaFree(ctx->d_x);
        if (cudaMalloc(&ctx->d_x, x_bytes) != cudaSuccess) { ctx->d_x = NULL; ctx->d_x_cap = 0; return -1; }
        ctx->d_x_cap = x_bytes;
    }
    if (o_bytes > ctx->d_out_cap) {
        if (ctx->d_out) cudaFree(ctx->d_out);
        if (cudaMalloc(&ctx->d_out, o_bytes) != cudaSuccess) { ctx->d_out = NULL; ctx->d_out_cap = 0; return -1; }
        ctx->d_out_cap = o_bytes;
    }
    if (cudaMemcpy(ctx->d_x, x, x_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return -1;

    dim3 grid((unsigned)w->rows, (unsigned)n_tok, 1);
    dim3 block(32, 1, 1);
    switch (w->type) {
        case BXE_TYPE_F32:  _bxe_mv_f32 <<<grid, block>>>((const float *)w->d_ptr, ctx->d_x, ctx->d_out, w->rows, w->cols); break;
        case BXE_TYPE_F16:  _bxe_mv_f16 <<<grid, block>>>((const uint16_t *)w->d_ptr, ctx->d_x, ctx->d_out, w->rows, w->cols); break;
        case BXE_TYPE_BF16: _bxe_mv_bf16<<<grid, block>>>((const uint16_t *)w->d_ptr, ctx->d_x, ctx->d_out, w->rows, w->cols); break;
        case BXE_TYPE_Q8_0: _bxe_mv_q8_0<<<grid, block>>>((const uint8_t *)w->d_ptr, w->row_bytes, ctx->d_x, ctx->d_out, w->rows, w->cols); break;
        case BXE_TYPE_Q2_0: _bxe_mv_q2_0<<<grid, block>>>((const uint8_t *)w->d_ptr, w->row_bytes, ctx->d_x, ctx->d_out, w->rows, w->cols); break;
        case BXE_TYPE_Q2_K: _bxe_mv_q2_k<<<grid, block>>>((const uint8_t *)w->d_ptr, w->row_bytes, ctx->d_x, ctx->d_out, w->rows, w->cols); break;
        case BXE_TYPE_Q4_K: _bxe_mv_q4_k<<<grid, block>>>((const uint8_t *)w->d_ptr, w->row_bytes, ctx->d_x, ctx->d_out, w->rows, w->cols); break;
        case BXE_TYPE_Q6_K: _bxe_mv_q6_k<<<grid, block>>>((const uint8_t *)w->d_ptr, w->row_bytes, ctx->d_x, ctx->d_out, w->rows, w->cols); break;
        default: return -1;
    }
    if (cudaGetLastError() != cudaSuccess) return -1;
    if (cudaMemcpy(out, ctx->d_out, o_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    return 0;
}

extern "C" void bxe_gpu_stats(
    const bxe_gpu_ctx *ctx,
    uint64_t *used_b,
    uint64_t *budget_b,
    int *n_pinned,
    char *name_out,
    size_t name_cap
) {
    if (!ctx) {
        if (used_b) *used_b = 0;
        if (budget_b) *budget_b = 0;
        if (n_pinned) *n_pinned = 0;
        if (name_out && name_cap > 0) name_out[0] = '\0';
        return;
    }
    if (used_b) *used_b = ctx->used_b;
    if (budget_b) *budget_b = ctx->budget_b;
    if (n_pinned) *n_pinned = ctx->n_weights;
    if (name_out && name_cap > 0) {
        strncpy(name_out, ctx->dev_name, name_cap - 1);
        name_out[name_cap - 1] = '\0';
    }
}
