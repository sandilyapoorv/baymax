#ifndef BXE_GPU_H
#define BXE_GPU_H

/* Clean-room GPU compute backend ABI for `baymax_engine`.
 *   - Default CPU build: zero-overhead inline stubs (no extra files or libraries).
 *   - NVIDIA CUDA (`-DBXE_USE_CUDA`): implemented in `bxe_cuda.cu`.
 *   - Apple Silicon Metal (`-DBXE_USE_METAL`): implemented in `bxe_metal.m`.
 */
#include <stddef.h>
#include <stdint.h>

#ifndef BXE_TYPE_F32
#define BXE_TYPE_F32      0u
#define BXE_TYPE_F16      1u
#define BXE_TYPE_Q4_0     2u
#define BXE_TYPE_Q8_0     8u
#define BXE_TYPE_Q2_K     10u
#define BXE_TYPE_Q4_K     12u
#define BXE_TYPE_Q6_K     14u
#define BXE_TYPE_RAW_SLAB 24u
#define BXE_TYPE_BF16     30u
#define BXE_TYPE_Q2_0     42u
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bxe_gpu_ctx bxe_gpu_ctx;

#if defined(BXE_USE_CUDA) || defined(BXE_USE_METAL)

int bxe_gpu_available(void);
const char *bxe_gpu_backend_name(void);
bxe_gpu_ctx *bxe_gpu_init(int device_id, double vram_budget_gib);
void bxe_gpu_free(bxe_gpu_ctx *ctx);
int bxe_gpu_register_weight(
    bxe_gpu_ctx *ctx,
    const void *host_ptr,
    size_t nbytes,
    uint32_t ggml_type,
    int rows,
    int cols
);
int bxe_gpu_matvec(
    bxe_gpu_ctx *ctx,
    int handle,
    const float *x,
    float *out,
    int n_tok
);
void bxe_gpu_stats(
    const bxe_gpu_ctx *ctx,
    uint64_t *used_b,
    uint64_t *budget_b,
    int *n_pinned,
    char *name_out,
    size_t name_cap
);

#else

static inline int bxe_gpu_available(void) { return 0; }
static inline const char *bxe_gpu_backend_name(void) { return "none"; }
static inline bxe_gpu_ctx *bxe_gpu_init(int device_id, double vram_budget_gib) {
    (void)device_id;
    (void)vram_budget_gib;
    return NULL;
}
static inline void bxe_gpu_free(bxe_gpu_ctx *ctx) { (void)ctx; }
static inline int bxe_gpu_register_weight(
    bxe_gpu_ctx *ctx,
    const void *host_ptr,
    size_t nbytes,
    uint32_t ggml_type,
    int rows,
    int cols
) {
    (void)ctx; (void)host_ptr; (void)nbytes; (void)ggml_type; (void)rows; (void)cols;
    return -1;
}
static inline int bxe_gpu_matvec(
    bxe_gpu_ctx *ctx,
    int handle,
    const float *x,
    float *out,
    int n_tok
) {
    (void)ctx; (void)handle; (void)x; (void)out; (void)n_tok;
    return -1;
}
static inline void bxe_gpu_stats(
    const bxe_gpu_ctx *ctx,
    uint64_t *used_b,
    uint64_t *budget_b,
    int *n_pinned,
    char *name_out,
    size_t name_cap
) {
    (void)ctx;
    if (used_b) *used_b = 0;
    if (budget_b) *budget_b = 0;
    if (n_pinned) *n_pinned = 0;
    if (name_out && name_cap > 0) name_out[0] = '\0';
}

#endif

#ifdef __cplusplus
}
#endif

#endif /* BXE_GPU_H */
