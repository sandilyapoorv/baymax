/* Clean-room Apple Silicon Metal compute backend for `baymax_engine`.
 * Build (macOS): make -C native/baymax_engine METAL=1
 *
 * Uses unified memory (`MTLResourceStorageModeShared`) with zero host<->GPU copies
 * and embedded MSL compute shaders using `simd_sum` for F32/F16/BF16/Q8_0/Q2_0/Q2_K/Q4_K/Q6_K.
 */
#include "bxe_gpu.h"

#ifdef __APPLE__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#define BXE_METAL_MAX_WEIGHTS 4096

static const char *kBxeMetalShaderSrc =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"inline float bxe_f16(uint16_t h) { return float(as_type<half>(h)); }\n"
"inline float bxe_bf16(uint16_t h) { return as_type<float>(uint(h) << 16); }\n"
"struct Args { int rows; int cols; int row_bytes; };\n"
"kernel void mv_f32(device const float *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *out [[buffer(2)]], constant Args &a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {\n"
"  int r = int(tg.x), t = int(tg.y); if (r >= a.rows) return;\n"
"  float acc = 0.0f; for (int c = int(lane); c < a.cols; c += 32) acc += w[size_t(r)*a.cols + c] * x[size_t(t)*a.cols + c];\n"
"  acc = simd_sum(acc); if (lane == 0) out[size_t(t)*a.rows + r] = acc;\n"
"}\n"
"kernel void mv_f16(device const uint16_t *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *out [[buffer(2)]], constant Args &a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {\n"
"  int r = int(tg.x), t = int(tg.y); if (r >= a.rows) return;\n"
"  float acc = 0.0f; for (int c = int(lane); c < a.cols; c += 32) acc += bxe_f16(w[size_t(r)*a.cols + c]) * x[size_t(t)*a.cols + c];\n"
"  acc = simd_sum(acc); if (lane == 0) out[size_t(t)*a.rows + r] = acc;\n"
"}\n"
"kernel void mv_bf16(device const uint16_t *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *out [[buffer(2)]], constant Args &a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {\n"
"  int r = int(tg.x), t = int(tg.y); if (r >= a.rows) return;\n"
"  float acc = 0.0f; for (int c = int(lane); c < a.cols; c += 32) acc += bxe_bf16(w[size_t(r)*a.cols + c]) * x[size_t(t)*a.cols + c];\n"
"  acc = simd_sum(acc); if (lane == 0) out[size_t(t)*a.rows + r] = acc;\n"
"}\n"
"kernel void mv_q8_0(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *out [[buffer(2)]], constant Args &a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {\n"
"  int r = int(tg.x), t = int(tg.y); if (r >= a.rows) return; int nb = a.cols / 32;\n"
"  device const uchar *wr = w + size_t(r) * a.row_bytes; device const float *xt = x + size_t(t) * a.cols; float acc = 0.0f;\n"
"  for (int b = 0; b < nb; b++) { device const uchar *bp = wr + size_t(b) * 34; uint16_t dh = uint16_t(bp[0]) | (uint16_t(bp[1]) << 8); acc += (bxe_f16(dh) * float(char(bp[2 + lane]))) * xt[b * 32 + lane]; }\n"
"  acc = simd_sum(acc); if (lane == 0) out[size_t(t)*a.rows + r] = acc;\n"
"}\n"
"kernel void mv_q2_0(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *out [[buffer(2)]], constant Args &a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {\n"
"  int r = int(tg.x), t = int(tg.y); if (r >= a.rows) return; int nb = a.cols / 64;\n"
"  device const uchar *wr = w + size_t(r) * a.row_bytes; device const float *xt = x + size_t(t) * a.cols; float acc = 0.0f;\n"
"  for (int b = 0; b < nb; b++) { device const uchar *bp = wr + size_t(b) * 18; uint16_t dh = uint16_t(bp[0]) | (uint16_t(bp[1]) << 8); float d = bxe_f16(dh); device const uchar *qs = bp + 2;\n"
"    int i0 = int(lane), i1 = int(lane) + 32; int q0 = int((qs[i0>>2] >> ((i0&3)*2)) & 3) - 2; int q1 = int((qs[i1>>2] >> ((i1&3)*2)) & 3) - 2;\n"
"    acc += d * (float(q0)*xt[b*64+i0] + float(q1)*xt[b*64+i1]); }\n"
"  acc = simd_sum(acc); if (lane == 0) out[size_t(t)*a.rows + r] = acc;\n"
"}\n"
"kernel void mv_q2_k(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *out [[buffer(2)]], constant Args &a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {\n"
"  int r = int(tg.x), t = int(tg.y); if (r >= a.rows) return; int nb = a.cols / 256;\n"
"  device const uchar *wr = w + size_t(r) * a.row_bytes; device const float *xt = x + size_t(t) * a.cols; float acc = 0.0f;\n"
"  for (int b = 0; b < nb; b++) { device const uchar *bp = wr + size_t(b) * 84; float d = bxe_f16(uint16_t(bp[80])|(uint16_t(bp[81])<<8)); float dm = bxe_f16(uint16_t(bp[82])|(uint16_t(bp[83])<<8));\n"
"    for (int n = 0; n < 2; n++) { device const uchar *q = bp + 16 + n*32; device const uchar *s = bp + n*8; device const float *xn = xt + b*256 + n*128;\n"
"      for (int sh = 0; sh < 4; sh++) { int is = sh*2 + int(lane>>4); float dl = d*float(s[is]&0xF), ml = dm*float(s[is]>>4); int qv = int((q[lane]>>(sh*2))&3); acc += (dl*float(qv)-ml)*xn[sh*32+lane]; } } }\n"
"  acc = simd_sum(acc); if (lane == 0) out[size_t(t)*a.rows + r] = acc;\n"
"}\n"
"inline void q4k_sm(int j, device const uchar *sc, thread float &d, thread float &m) {\n"
"  if (j < 4) { d = float(sc[j]&63); m = float(sc[j+4]&63); }\n"
"  else { d = float((sc[j+4]&0xF)|((sc[j-4]>>6)<<4)); m = float((sc[j+4]>>4)|((sc[j]>>6)<<4)); }\n"
"}\n"
"kernel void mv_q4_k(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *out [[buffer(2)]], constant Args &a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {\n"
"  int r = int(tg.x), t = int(tg.y); if (r >= a.rows) return; int nb = a.cols / 256;\n"
"  device const uchar *wr = w + size_t(r) * a.row_bytes; device const float *xt = x + size_t(t) * a.cols; float acc = 0.0f;\n"
"  for (int b = 0; b < nb; b++) { device const uchar *bp = wr + size_t(b) * 144; float d = bxe_f16(uint16_t(bp[0])|(uint16_t(bp[1])<<8)); float dm = bxe_f16(uint16_t(bp[2])|(uint16_t(bp[3])<<8));\n"
"    device const uchar *sc = bp + 4; device const uchar *qs = bp + 16; device const float *xb = xt + b*256;\n"
"    for (int j = 0; j < 4; j++) { float s0, m0, s1, m1; q4k_sm(j*2, sc, s0, m0); q4k_sm(j*2+1, sc, s1, m1); uchar by = qs[j*32+lane];\n"
"      acc += (d*s0*float(by&0xF)-dm*m0)*xb[j*64+lane] + (d*s1*float(by>>4)-dm*m1)*xb[j*64+32+lane]; } }\n"
"  acc = simd_sum(acc); if (lane == 0) out[size_t(t)*a.rows + r] = acc;\n"
"}\n"
"kernel void mv_q6_k(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *out [[buffer(2)]], constant Args &a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {\n"
"  int r = int(tg.x), t = int(tg.y); if (r >= a.rows) return; int nb = a.cols / 256;\n"
"  device const uchar *wr = w + size_t(r) * a.row_bytes; device const float *xt = x + size_t(t) * a.cols; float acc = 0.0f;\n"
"  for (int b = 0; b < nb; b++) { device const uchar *bp = wr + size_t(b) * 210; float d = bxe_f16(uint16_t(bp[208])|(uint16_t(bp[209])<<8));\n"
"    for (int n = 0; n < 2; n++) { device const uchar *ql = bp + n*64; device const uchar *qh = bp + 128 + n*32; device const char *sc = (device const char *)(bp + 192) + n*8; device const float *xn = xt + b*256 + n*128;\n"
"      int is = int(lane>>4); uchar h = qh[lane]; int q1 = int((ql[lane]&0xF)|(((h>>0)&3)<<4))-32; int q2 = int((ql[lane+32]&0xF)|(((h>>2)&3)<<4))-32; int q3 = int((ql[lane]>>4)|(((h>>4)&3)<<4))-32; int q4 = int((ql[lane+32]>>4)|(((h>>6)&3)<<4))-32;\n"
"      acc += d * (float(sc[is]*q1)*xn[lane] + float(sc[is+2]*q2)*xn[lane+32] + float(sc[is+4]*q3)*xn[lane+64] + float(sc[is+6]*q4)*xn[lane+96]); } }\n"
"  acc = simd_sum(acc); if (lane == 0) out[size_t(t)*a.rows + r] = acc;\n"
"}\n";

typedef struct {
    id<MTLBuffer> buf;
    size_t nbytes;
    uint32_t type;
    int rows;
    int cols;
    int row_bytes;
} bxe_mtl_weight;

typedef struct {
    int rows;
    int cols;
    int row_bytes;
} bxe_mtl_args;

struct bxe_gpu_ctx {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pso_f32, pso_f16, pso_bf16, pso_q8_0, pso_q2_0, pso_q2_k, pso_q4_k, pso_q6_k;
    id<MTLBuffer> buf_x;
    size_t buf_x_cap;
    id<MTLBuffer> buf_out;
    size_t buf_out_cap;
    char dev_name[128];
    uint64_t budget_b;
    uint64_t used_b;
    int n_weights;
    bxe_mtl_weight weights[BXE_METAL_MAX_WEIGHTS];
};

static id<MTLComputePipelineState> _make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) return nil;
    NSError *err = nil;
    return [dev newComputePipelineStateWithFunction:fn error:&err];
}

extern "C" int bxe_gpu_available(void) {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    return dev != nil ? 1 : 0;
}

extern "C" const char *bxe_gpu_backend_name(void) {
    return "metal";
}

extern "C" bxe_gpu_ctx *bxe_gpu_init(int device_id, double vram_budget_gib) {
    (void)device_id;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return NULL;
    NSError *err = nil;
    NSString *src = [NSString stringWithUTF8String:kBxeMetalShaderSrc];
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
    if (!lib) return NULL;

    bxe_gpu_ctx *ctx = (bxe_gpu_ctx *)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->dev = dev;
    ctx->queue = [dev newCommandQueue];
    ctx->pso_f32  = _make_pso(dev, lib, @"mv_f32");
    ctx->pso_f16  = _make_pso(dev, lib, @"mv_f16");
    ctx->pso_bf16 = _make_pso(dev, lib, @"mv_bf16");
    ctx->pso_q8_0 = _make_pso(dev, lib, @"mv_q8_0");
    ctx->pso_q2_0 = _make_pso(dev, lib, @"mv_q2_0");
    ctx->pso_q2_k = _make_pso(dev, lib, @"mv_q2_k");
    ctx->pso_q4_k = _make_pso(dev, lib, @"mv_q4_k");
    ctx->pso_q6_k = _make_pso(dev, lib, @"mv_q6_k");

    uint64_t max_ws = (uint64_t)[dev recommendedMaxWorkingSetSize];
    uint64_t budget = max_ws;
    if (vram_budget_gib > 0.0) {
        uint64_t req = (uint64_t)(vram_budget_gib * 1024.0 * 1024.0 * 1024.0);
        if (budget == 0 || req < budget) budget = req;
    }
    ctx->budget_b = budget;
    const char *nm = [[dev name] UTF8String];
    if (nm) strncpy(ctx->dev_name, nm, sizeof(ctx->dev_name) - 1);
    return ctx;
}

extern "C" void bxe_gpu_free(bxe_gpu_ctx *ctx) {
    if (!ctx) return;
    free(ctx);
}

extern "C" int bxe_gpu_register_weight(
    bxe_gpu_ctx *ctx, const void *host_ptr, size_t nbytes, uint32_t ggml_type, int rows, int cols
) {
    if (!ctx || !host_ptr || nbytes == 0 || rows <= 0 || cols <= 0) return -1;
    if (ctx->n_weights >= BXE_METAL_MAX_WEIGHTS || ctx->used_b + nbytes > ctx->budget_b) return -1;
    id<MTLBuffer> buf = [ctx->dev newBufferWithBytes:host_ptr length:nbytes options:MTLResourceStorageModeShared];
    if (!buf) return -1;
    int idx = ctx->n_weights++;
    ctx->weights[idx].buf = buf;
    ctx->weights[idx].nbytes = nbytes;
    ctx->weights[idx].type = ggml_type;
    ctx->weights[idx].rows = rows;
    ctx->weights[idx].cols = cols;
    ctx->weights[idx].row_bytes = (int)(nbytes / (size_t)rows);
    ctx->used_b += nbytes;
    return idx;
}

extern "C" int bxe_gpu_matvec(bxe_gpu_ctx *ctx, int handle, const float *x, float *out, int n_tok) {
    if (!ctx || handle < 0 || handle >= ctx->n_weights || !x || !out || n_tok <= 0) return -1;
    const bxe_mtl_weight *w = &ctx->weights[handle];
    id<MTLComputePipelineState> pso = nil;
    switch (w->type) {
        case BXE_TYPE_F32:  pso = ctx->pso_f32;  break;
        case BXE_TYPE_F16:  pso = ctx->pso_f16;  break;
        case BXE_TYPE_BF16: pso = ctx->pso_bf16; break;
        case BXE_TYPE_Q8_0: pso = ctx->pso_q8_0; break;
        case BXE_TYPE_Q2_0: pso = ctx->pso_q2_0; break;
        case BXE_TYPE_Q2_K: pso = ctx->pso_q2_k; break;
        case BXE_TYPE_Q4_K: pso = ctx->pso_q4_k; break;
        case BXE_TYPE_Q6_K: pso = ctx->pso_q6_k; break;
        default: return -1;
    }
    if (!pso) return -1;
    size_t x_b = (size_t)n_tok * (size_t)w->cols * sizeof(float);
    size_t o_b = (size_t)n_tok * (size_t)w->rows * sizeof(float);
    if (x_b > ctx->buf_x_cap) {
        ctx->buf_x = [ctx->dev newBufferWithLength:x_b options:MTLResourceStorageModeShared];
        ctx->buf_x_cap = x_b;
    }
    if (o_b > ctx->buf_out_cap) {
        ctx->buf_out = [ctx->dev newBufferWithLength:o_b options:MTLResourceStorageModeShared];
        ctx->buf_out_cap = o_b;
    }
    memcpy([ctx->buf_x contents], x, x_b);
    bxe_mtl_args args = { w->rows, w->cols, w->row_bytes };
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:w->buf offset:0 atIndex:0];
    [enc setBuffer:ctx->buf_x offset:0 atIndex:1];
    [enc setBuffer:ctx->buf_out offset:0 atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)w->rows, (NSUInteger)n_tok, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(out, [ctx->buf_out contents], o_b);
    return 0;
}

extern "C" void bxe_gpu_stats(
    const bxe_gpu_ctx *ctx, uint64_t *used_b, uint64_t *budget_b, int *n_pinned, char *name_out, size_t name_cap
) {
    if (!ctx) {
        if (used_b) *used_b = 0; if (budget_b) *budget_b = 0; if (n_pinned) *n_pinned = 0;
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
#endif /* __APPLE__ */
