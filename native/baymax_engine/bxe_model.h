#ifndef BXE_MODEL_H
#define BXE_MODEL_H

/* Clean-room C11 Qwen3.6-35B-A3B (`qwen35moe`) forward pass:
 *   - 40 main layers: 3 x Gated DeltaNet + 1 x Full Gated Attention (x10)
 *   - 1 native MTP / NextN layer (blk.40) for 3-draft speculative decoding
 *   - 256 MoE experts (top-8 softmax renormalized) + sigmoid-gated shared expert
 *   - Dedicated P-core (0-7) thread pool & E-core (8-11) O_DIRECT expert cache
 *   - Symmetric Q8 KV cache (64K ctx in ~0.63 GiB) + DeltaNet/conv rollback snapshots
 */
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "bxe_cache.h"
#include "bxe_gbnf.h"
#include "bxe_gguf.h"
#include "bxe_gpu.h"
#include "bxe_head.h"
#include "bxe_kv_q8.h"
#include "bxe_pool.h"
#include "bxe_quants.h"

#define BXE_MAX_FULL_ATTN 16
#define BXE_MAX_LINEAR    48
#define BXE_MTP_MAX_DRAFT 3
#define BXE_TOPK_MAX      16
#define BXE_BATCH_MAX     64
#define BXE_SNAP_MAGIC    0x425845534E415031ULL /* "BXESNAP1" */

typedef struct {
    int is_attn;
    int attn_slot; /* index in 0..9 if is_attn==1 */
    int ssm_slot;  /* index in 0..29 if is_attn==0 */

    const bxe_tensor *attn_norm;
    const bxe_tensor *post_norm;

    /* Full Attention */
    const bxe_tensor *attn_q;      /* [n_embd, n_head * hd * 2] ([Q, gate] per head) */
    const bxe_tensor *attn_k;      /* [n_embd, n_kv * hd] */
    const bxe_tensor *attn_v;      /* [n_embd, n_kv * hd] */
    const bxe_tensor *attn_q_norm; /* [hd] */
    const bxe_tensor *attn_k_norm; /* [hd] */
    const bxe_tensor *attn_out;    /* [n_head * hd, n_embd] */

    /* Gated DeltaNet */
    const bxe_tensor *dn_qkv;      /* [n_embd, 8192] */
    const bxe_tensor *dn_gate;     /* [n_embd, 4096] */
    const bxe_tensor *dn_alpha;    /* [n_embd, 32] */
    const bxe_tensor *dn_beta;     /* [n_embd, 32] */
    const bxe_tensor *dn_conv1d;   /* [4, 8192] */
    const bxe_tensor *dn_a;        /* [32] (-exp(A_log)) */
    const bxe_tensor *dn_dt;       /* [32] */
    const bxe_tensor *dn_norm;     /* [128] */
    const bxe_tensor *dn_out;      /* [4096, n_embd] */

    /* MoE Router & Shared Expert */
    const bxe_tensor *router_w;    /* [n_embd, 256] */
    const bxe_tensor *sh_gate_inp; /* [n_embd] */
    const bxe_tensor *sh_gate;     /* [n_embd, 512] */
    const bxe_tensor *sh_up;       /* [n_embd, 512] */
    const bxe_tensor *sh_down;     /* [512, n_embd] */
} bxe_layer_ref;

typedef struct {
    int present;
    const bxe_tensor *eh_proj;          /* [4096, 2048] */
    const bxe_tensor *enorm;            /* [2048] */
    const bxe_tensor *hnorm;            /* [2048] */
    const bxe_tensor *shared_head_norm; /* [2048] */
    bxe_layer_ref layer;
    const bxe_tensor *gate_exps;        /* [2048, 512, 256] */
    const bxe_tensor *up_exps;          /* [2048, 512, 256] */
    const bxe_tensor *down_exps;        /* [512, 2048, 256] */
} bxe_mtp_ref;

typedef struct {
    bxe_gguf gg;
    bxe_hparams hp;
    bxe_pool pool;
    bxe_exp_cache cache;
    bxe_kv_q8 kv;
    bxe_kv_q8 mtp_kv;
    bxe_gpu_ctx *gpu;
    double gpu_vram_gib;

    int max_ctx;
    int n_full_attn;
    int n_linear;
    int use_scalar_ref; /* 1 = exact scalar reference for Phase 1 parity verification */
    int use_odirect;
    int mtp_enabled;
    int mtp_drafts;
    int gbnf_enabled;

    const bxe_tensor *tok_embd;
    const bxe_tensor *output_w;
    const bxe_tensor *output_norm;
    bxe_layer_ref layers[BXE_MAX_LAYERS];
    bxe_mtp_ref mtp;
    bxe_decision_head head;

    /* Optional token byte table for active <tool_call> GBNF masking */
    char **tok_bytes;
    uint16_t *tok_lens;
    uint32_t tok_bytes_cap;

    /* Recurrent DeltaNet states */
    float *ssm_state;  /* [n_linear][32][128][128] */
    float *conv_state; /* [n_linear][3][8192] */

    /* Speculative rollback snapshots (up to BXE_MTP_MAX_DRAFT steps) */
    float *snap_ssm[BXE_MTP_MAX_DRAFT + 1];
    float *snap_conv[BXE_MTP_MAX_DRAFT + 1];
    float *h_final;    /* [d_model] last main-model hidden state for MTP & gate head */
    float *h_norm_last;/* [d_model] last RMS-normed hidden state for gate head */

    /* Prefix tracking */
    int32_t *cached_tokens;
    int cached_len;
    char snap_path[512];
    int snap_target_len;

    /* Batch prefill scratch (up to BXE_BATCH_MAX tokens) */
    bxe_act_q8 *batch_aq; /* [BXE_BATCH_MAX * 256] */
    float *b_out;         /* [BXE_BATCH_MAX * 8192] */

    /* Scratch buffers (single-token decode + verify) */
    float *x, *xn, *q_buf, *k_buf, *v_buf, *attn_o, *gate_buf, *attn_scores;
    float *dn_qkv_buf, *dn_z_buf, *dn_a_buf, *dn_b_buf, *dn_conv_out;
    float *router_logits, *moe_acc, *exp_g, *exp_u, *exp_h, *exp_d;
    float *exp_g_t[BXE_MAX_THREADS], *exp_u_t[BXE_MAX_THREADS], *exp_h_t[BXE_MAX_THREADS], *exp_d_t[BXE_MAX_THREADS];
    bxe_act_q8 *act_q8_t[BXE_MAX_THREADS];
    float *logits;
    bxe_act_q8 *act_q8;

    /* Telemetry */
    uint64_t last_prefill_toks;
    double last_prefill_s;
    double last_decode_s;
    uint64_t last_decode_toks;
    double tm_dn, tm_attn, tm_moe, tm_head;
} bxe_model;

/* ---------- Core math primitives ---------- */
static inline float _bxe_silu(float x) {
    return x / (1.0f + expf(-x));
}

static inline float _bxe_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float _bxe_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

static inline void bxe_rmsnorm(const float *x, const float *w, float *out, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double)n) + eps);
    if (w) {
        for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
    } else {
        for (int i = 0; i < n; i++) out[i] = x[i] * inv;
    }
}

static inline void bxe_l2_norm(float *v, int n, float scale, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)v[i] * (double)v[i];
    float inv = scale / sqrtf((float)ss + eps);
    for (int i = 0; i < n; i++) v[i] *= inv;
}

static inline void bxe_softmax(float *x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    double s = 0.0;
    for (int i = 0; i < n; i++) {
        float e = expf(x[i] - mx);
        x[i] = e;
        s += (double)e;
    }
    float inv = (s > 0.0) ? (float)(1.0 / s) : 0.0f;
    for (int i = 0; i < n; i++) x[i] *= inv;
}

static inline void bxe_rope_partial(float *v, int head_dim, int rope_dim, int pos, float theta) {
    int half = rope_dim / 2;
    (void)head_dim;
    for (int j = 0; j < half; j++) {
        float freq = powf(theta, -((float)(2 * j) / (float)rope_dim));
        float ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        float x0 = v[j];
        float x1 = v[j + half];
        v[j] = x0 * c - x1 * s;
        v[j + half] = x0 * s + x1 * c;
    }
}

/* ---------- Parallel matvec over P-core pool ---------- */
typedef struct {
    uint32_t type;
    const uint8_t *base;
    size_t row_bytes;
    int rows;
    int cols;
    const float *x;
    const bxe_act_q8 *aq;
    int use_scalar;
    float *out;
    atomic_int next_row;
} _bxe_mv_arg;

static inline void _bxe_mv_job(int tid, int nth, void *p) {
    (void)tid; (void)nth;
    _bxe_mv_arg *a = (_bxe_mv_arg *)p;
    const int chunk = 32;
    for (;;) {
        int r0 = atomic_fetch_add_explicit(&a->next_row, chunk, memory_order_relaxed);
        if (r0 >= a->rows) break;
        int r1 = r0 + chunk;
        if (r1 > a->rows) r1 = a->rows;
        int r = r0;
        if (!a->use_scalar && a->type != BXE_TYPE_F32) {
            for (; r + 4 <= r1; r += 4) {
                bxe_dot4_rows_q8act(a->type, a->base + (size_t)r * a->row_bytes, a->row_bytes,
                                    a->x, a->aq, a->cols, a->out + r);
            }
        }
        for (; r < r1; r++) {
            const uint8_t *rp = a->base + (size_t)r * a->row_bytes;
            a->out[r] = a->use_scalar
                            ? bxe_dot_row_scalar(a->type, rp, a->x, a->cols)
                            : bxe_dot_row_q8act(a->type, rp, a->x, a->aq, a->cols);
        }
    }
}

static inline void bxe_matvec_raw(
    bxe_model *m,
    uint32_t type,
    const uint8_t *base,
    int rows,
    int cols,
    const float *x,
    float *out
) {
    /* Batch prefill helper: dequantizes each weight row? No, keeps quantized blocks in L1 while
     * processing up to n_tok tokens together (reduces weight memory traffic by up to 64x). */
    size_t rb = bxe_row_bytes(type, (uint64_t)cols);
    if (!m->use_scalar_ref && type != BXE_TYPE_F32) bxe_quant_act_q8(x, cols, m->act_q8);
    _bxe_mv_arg arg = { type, base, rb, rows, cols, x, m->act_q8, m->use_scalar_ref, out, 0 };
    if (rows >= 64 && m->pool.n_threads > 1) {
        bxe_pool_run(&m->pool, m->pool.n_threads, _bxe_mv_job, &arg);
    } else {
        _bxe_mv_job(0, 1, &arg);
    }
}

static inline void bxe_matvec(bxe_model *m, const bxe_tensor *t, const float *x, float *out) {
    if (m->gpu && t->gpu_handle >= 0 && bxe_gpu_matvec(m->gpu, t->gpu_handle, x, out, 1) == 0) {
        return;
    }
    bxe_matvec_raw(m, t->type, t->data, (int)t->ne[1], (int)t->ne[0], x, out);
}

/* Batch-tiled dense matmul: reads each weight row ONCE across all n_tok tokens (L1-friendly). */
typedef struct {
    uint32_t type;
    const uint8_t *base;
    size_t row_bytes;
    int rows;
    int cols;
    const float *x_batch;
    int x_stride;
    const bxe_act_q8 *aq_batch;
    int aq_stride;
    int n_tok;
    int use_scalar;
    float *out_batch;
    int out_stride;
    atomic_int next_row;
} _bxe_mm_arg;

static inline void _bxe_mm_job(int tid, int nth, void *p) {
    (void)tid; (void)nth;
    _bxe_mm_arg *a = (_bxe_mm_arg *)p;
    const int chunk = 16;
    for (;;) {
        int r0 = atomic_fetch_add_explicit(&a->next_row, chunk, memory_order_relaxed);
        if (r0 >= a->rows) break;
        int r1 = r0 + chunk;
        if (r1 > a->rows) r1 = a->rows;
        for (int r = r0; r < r1; r++) {
            const uint8_t *rp = a->base + (size_t)r * a->row_bytes;
            for (int t = 0; t < a->n_tok; t++) {
                float v = a->use_scalar
                              ? bxe_dot_row_scalar(a->type, rp, a->x_batch + (size_t)t * a->x_stride, a->cols)
                              : bxe_dot_row_q8act(a->type, rp, a->x_batch + (size_t)t * a->x_stride,
                                                  a->aq_batch + (size_t)t * a->aq_stride, a->cols);
                a->out_batch[(size_t)t * a->out_stride + r] = v;
            }
        }
    }
}

static inline void bxe_matmul_batch_raw(
    bxe_pool *pool,
    uint32_t type,
    const uint8_t *base,
    int rows,
    int cols,
    const float *x_batch,
    int x_stride,
    bxe_act_q8 *aq_batch,
    int n_tok,
    int use_scalar,
    float *out_batch,
    int out_stride
) {
    /* Batch prefill helper: dequantizes each weight row? No, keeps quantized blocks in L1 while
     * processing up to n_tok tokens together (reduces weight memory traffic by up to 64x). */
    size_t rb = bxe_row_bytes(type, (uint64_t)cols);
    int nb = cols / 32;
    if (!use_scalar && type != BXE_TYPE_F32 && aq_batch) {
        for (int t = 0; t < n_tok; t++) {
            bxe_quant_act_q8(x_batch + (size_t)t * x_stride, cols, aq_batch + (size_t)t * nb);
        }
    }
    _bxe_mm_arg arg = { type, base, rb, rows, cols, x_batch, x_stride, aq_batch, nb, n_tok, use_scalar, out_batch, out_stride, 0 };
    if (pool && rows >= 64 && pool->n_threads > 1) {
        bxe_pool_run(pool, pool->n_threads, _bxe_mm_job, &arg);
    } else {
        _bxe_mm_job(0, 1, &arg);
    }
}

/* ---------- Layer loader ---------- */
static inline int _bxe_bind_layer(const bxe_gguf *g, int l, int is_attn, int slot, bxe_layer_ref *lr) {
    memset(lr, 0, sizeof(*lr));
    lr->is_attn = is_attn;
    if (is_attn) lr->attn_slot = slot; else lr->ssm_slot = slot;
    char nm[96];
#define REQ(dst, fmt) do { snprintf(nm, sizeof(nm), fmt, l); dst = bxe_gguf_find(g, nm); if (!(dst)) { fprintf(stderr, "[baymax_engine] missing %s\n", nm); return -1; } } while (0)
    REQ(lr->attn_norm,   "blk.%d.attn_norm.weight");
    REQ(lr->post_norm,   "blk.%d.post_attention_norm.weight");
    REQ(lr->router_w,    "blk.%d.ffn_gate_inp.weight");
    REQ(lr->sh_gate_inp, "blk.%d.ffn_gate_inp_shexp.weight");
    REQ(lr->sh_gate,     "blk.%d.ffn_gate_shexp.weight");
    REQ(lr->sh_up,       "blk.%d.ffn_up_shexp.weight");
    REQ(lr->sh_down,     "blk.%d.ffn_down_shexp.weight");
    if (is_attn) {
        REQ(lr->attn_q,      "blk.%d.attn_q.weight");
        REQ(lr->attn_k,      "blk.%d.attn_k.weight");
        REQ(lr->attn_v,      "blk.%d.attn_v.weight");
        REQ(lr->attn_q_norm, "blk.%d.attn_q_norm.weight");
        REQ(lr->attn_k_norm, "blk.%d.attn_k_norm.weight");
        REQ(lr->attn_out,    "blk.%d.attn_output.weight");
    } else {
        REQ(lr->dn_qkv,    "blk.%d.attn_qkv.weight");
        REQ(lr->dn_gate,   "blk.%d.attn_gate.weight");
        REQ(lr->dn_alpha,  "blk.%d.ssm_alpha.weight");
        REQ(lr->dn_beta,   "blk.%d.ssm_beta.weight");
        REQ(lr->dn_conv1d, "blk.%d.ssm_conv1d.weight");
        REQ(lr->dn_a,      "blk.%d.ssm_a");
        REQ(lr->dn_dt,     "blk.%d.ssm_dt.bias");
        REQ(lr->dn_norm,   "blk.%d.ssm_norm.weight");
        REQ(lr->dn_out,    "blk.%d.ssm_out.weight");
    }
#undef REQ
    return 0;
}

static inline void _bxe_try_pin_gpu(bxe_model *m, const bxe_tensor *t) {
    if (!m->gpu || !t || !t->data || t->n_dims != 2 || t->gpu_handle >= 0) return;
    size_t nbytes = bxe_row_bytes(t->type, t->ne[0]) * (size_t)t->ne[1];
    int h = bxe_gpu_register_weight(m->gpu, t->data, nbytes, t->type, (int)t->ne[1], (int)t->ne[0]);
    if (h >= 0) ((bxe_tensor *)t)->gpu_handle = h;
}

static inline int bxe_model_load(bxe_model *m, const char *gguf_path, double ram_cap_gib, int max_ctx, int use_scalar_ref, double gpu_vram_gib) {
    memset(m, 0, sizeof(*m));
    m->use_scalar_ref = use_scalar_ref;
    m->use_odirect = 1;
    m->mtp_drafts = BXE_MTP_MAX_DRAFT;
    m->gbnf_enabled = 1;
    m->max_ctx = max_ctx;
    m->gpu_vram_gib = gpu_vram_gib;

    if (bxe_gguf_open(&m->gg, gguf_path) != 0) return -1;
    m->hp = m->gg.hp;
    if (!m->gg.has_uniform_slabs && !m->gg.has_mixed_slabs) {
        fprintf(stderr, "[baymax_engine] pack %s lacks uniform or mixed expert slabs\n", gguf_path);
        bxe_gpu_free(m->gpu);
    m->gpu = NULL;
    bxe_gguf_close(&m->gg);
        return -1;
    }

    int p_cpus[BXE_MAX_THREADS];
    int n_th = bxe_select_p_cores(p_cpus, 8);
    if (bxe_pool_init(&m->pool, p_cpus, n_th) != 0) return -1;

    m->tok_embd = bxe_gguf_find(&m->gg, "token_embd.weight");
    m->output_w = bxe_gguf_find(&m->gg, "output.weight");
    m->output_norm = bxe_gguf_find(&m->gg, "output_norm.weight");
    if (!m->tok_embd || !m->output_w || !m->output_norm) return -1;

    int a_cnt = 0, s_cnt = 0;
    for (uint32_t l = 0; l < m->hp.main_layers; l++) {
        int is_attn = (((l + 1u) % m->hp.full_attn_interval) == 0u);
        if (_bxe_bind_layer(&m->gg, (int)l, is_attn, is_attn ? a_cnt++ : s_cnt++, &m->layers[l]) != 0) return -1;
    }
    m->n_full_attn = a_cnt;
    m->n_linear = s_cnt;

    if (m->hp.nextn_layers > 0) {
        int ml = (int)m->hp.main_layers;
        char nm[96];
        snprintf(nm, sizeof(nm), "blk.%d.nextn.eh_proj.weight", ml);
        m->mtp.eh_proj = bxe_gguf_find(&m->gg, nm);
        snprintf(nm, sizeof(nm), "blk.%d.nextn.enorm.weight", ml);
        m->mtp.enorm = bxe_gguf_find(&m->gg, nm);
        snprintf(nm, sizeof(nm), "blk.%d.nextn.hnorm.weight", ml);
        m->mtp.hnorm = bxe_gguf_find(&m->gg, nm);
        snprintf(nm, sizeof(nm), "blk.%d.nextn.shared_head_norm.weight", ml);
        m->mtp.shared_head_norm = bxe_gguf_find(&m->gg, nm);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_exps.weight", ml);
        m->mtp.gate_exps = bxe_gguf_find(&m->gg, nm);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up_exps.weight", ml);
        m->mtp.up_exps = bxe_gguf_find(&m->gg, nm);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down_exps.weight", ml);
        m->mtp.down_exps = bxe_gguf_find(&m->gg, nm);
        if (m->mtp.eh_proj && m->mtp.enorm && m->mtp.hnorm && m->mtp.shared_head_norm &&
            m->mtp.gate_exps && m->mtp.up_exps && m->mtp.down_exps &&
            _bxe_bind_layer(&m->gg, ml, 1, 0, &m->mtp.layer) == 0) {
            m->mtp.present = 1;
        }
    }

    if (bxe_kvq8_init(&m->kv, m->n_full_attn, (int)m->hp.n_head_kv, (int)m->hp.head_dim_k, max_ctx) != 0) return -1;
    if (m->mtp.present && bxe_kvq8_init(&m->mtp_kv, 1, (int)m->hp.n_head_kv, (int)m->hp.head_dim_k, max_ctx) != 0) return -1;

    size_t ssm_elems = (size_t)m->n_linear * m->hp.ssm_dt_rank * m->hp.ssm_d_state * m->hp.ssm_d_state;
    size_t conv_elems = (size_t)m->n_linear * 3u * m->hp.ssm_d_inner * 2u; /* 3 * 8192 */
    m->ssm_state = (float *)calloc(ssm_elems, sizeof(float));
    m->conv_state = (float *)calloc(conv_elems, sizeof(float));
    for (int s = 0; s <= BXE_MTP_MAX_DRAFT; s++) {
        m->snap_ssm[s] = (float *)calloc(ssm_elems, sizeof(float));
        m->snap_conv[s] = (float *)calloc(conv_elems, sizeof(float));
    }
    m->h_final = (float *)calloc(m->hp.n_embd, sizeof(float));
    m->h_norm_last = (float *)calloc(m->hp.n_embd, sizeof(float));
    m->batch_aq = (bxe_act_q8 *)calloc((size_t)BXE_BATCH_MAX * 256u, sizeof(bxe_act_q8));
    m->b_out = (float *)calloc((size_t)BXE_BATCH_MAX * 8192u, sizeof(float));

    /* Optional BMHD v1 decision head beside model GGUF (`baymax_gate.bin`) */
    const char *env_head = getenv("BAYMAX_GATE_HEAD");
    char head_path[600];
    if (env_head && *env_head) {
        (void)bxe_head_load(&m->head, env_head, (int)m->hp.n_embd);
    } else {
        const char *slash = strrchr(gguf_path, '/');
        if (slash) {
            int dlen = (int)(slash - gguf_path);
            snprintf(head_path, sizeof(head_path), "%.*s/baymax_gate.bin", dlen, gguf_path);
            (void)bxe_head_load(&m->head, head_path, (int)m->hp.n_embd);
        }
    }

    /* Compute expert pool budget inside 12.5 GiB cap (leaving 0.8 GiB OS headroom) */
    const double gib = 1024.0 * 1024.0 * 1024.0;
    double ssm_all = (double)(BXE_MTP_MAX_DRAFT + 2) * (double)(ssm_elems + conv_elems) * sizeof(float);
    double fixed = 2.27 * gib + ssm_all + 0.16 * gib +
                   (double)m->n_full_attn * (double)max_ctx * 2.0 *
                       (double)m->hp.n_head_kv * (double)(m->hp.head_dim_k + 4u);
    double eff_cap = ram_cap_gib;
    uint64_t avail_b = bxe_read_mem_avail_bytes();
    if (avail_b > 0) {
        double safe = (double)avail_b / gib - 0.8;
        if (safe < eff_cap && safe > 2.5) eff_cap = safe;
    }
    size_t exp_budget = (eff_cap * gib > fixed) ? (size_t)(eff_cap * gib - fixed) : (size_t)(256ULL * 1024 * 1024);
    if (bxe_cache_init(&m->cache, gguf_path, &m->gg, exp_budget, m->use_odirect, 1) != 0) return -1;

    /* Load mapped ram12 weights into real anonymous RAM (RssAnon -> "Used" in free -h & KDE
     * System Monitor, matching colibri) while preserving MemAvailable - 0.8 GiB OS headroom.
     * Opt out with BXE_ANON_RAM=0 (file-backed mmap) or BXE_PRELOAD=0 (lazy mmap). */
    const char *env_pl = getenv("BXE_PRELOAD");
    const char *env_anon = getenv("BXE_ANON_RAM");
    int use_anon = !(env_anon && atoi(env_anon) == 0);
    if (m->cache.use_mmap_direct && m->gg.map && !(env_pl && atoi(env_pl) == 0)) {
        double active_reserve = (double)(ssm_elems + conv_elems) * sizeof(float) + 0.30 * gib;
        double pl_gib = (eff_cap * gib > active_reserve) ? (eff_cap * gib - active_reserve) / gib : 2.0;
        size_t pl_bytes = (size_t)(pl_gib * gib) & ~4095ULL;
        if (pl_bytes > m->gg.file_size) pl_bytes = m->gg.file_size;
        double pt0 = bxe_compat_now_s();
        int did_anon = 0;
#ifndef _WIN32
        if (use_anon && pl_bytes > 0) {
            uint8_t *old_map = m->gg.map;
            uint8_t *anon_map = (uint8_t *)mmap(NULL, m->gg.file_size, PROT_READ | PROT_WRITE,
                                                MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (anon_map != MAP_FAILED) {
                const size_t chunk = 256ULL * 1024 * 1024;
                size_t done = 0;
                int ok = 1;
                while (done < pl_bytes) {
                    size_t want = pl_bytes - done;
                    if (want > chunk) want = chunk;
                    size_t got = 0;
                    while (got < want) {
                        ssize_t r = pread(m->gg.fd, anon_map + done + got, want - got, (off_t)(done + got));
                        if (r < 0) { if (errno == EINTR) continue; ok = 0; break; }
                        if (r == 0) { ok = 0; break; }
                        got += (size_t)r;
                    }
                    if (!ok) break;
                    /* Drop duplicate page-cache copy immediately so peak RAM stays flat. */
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
                    (void)posix_fadvise(m->gg.fd, (off_t)done, (off_t)want, POSIX_FADV_DONTNEED);
#endif
                    done += got;
                }
                if (ok && pl_bytes < m->gg.file_size) {
                    void *tail = mmap(anon_map + pl_bytes, m->gg.file_size - pl_bytes, PROT_READ,
                                      MAP_PRIVATE | MAP_FIXED, m->gg.fd, (off_t)pl_bytes);
                    if (tail == MAP_FAILED) ok = 0;
                }
                if (ok) {
                    (void)mprotect(anon_map, pl_bytes, PROT_READ);
                    m->gg.map = anon_map;
                    m->cache.mmap_base = anon_map;
                    for (uint64_t ti = 0; ti < m->gg.n_tensors; ti++) {
                        m->gg.tensors[ti].data = anon_map + m->gg.data_base + m->gg.tensors[ti].offset;
                    }
                    munmap(old_map, m->gg.file_size);
                    did_anon = 1;
                } else {
                    munmap(anon_map, m->gg.file_size);
                }
            }
        }
#else
        (void)use_anon;
#endif
        if (!did_anon) {
#ifdef MADV_WILLNEED
            (void)madvise(m->gg.map, pl_bytes, MADV_WILLNEED);
#endif
            volatile uint64_t sink = 0;
            const uint8_t *base = m->gg.map;
            for (size_t off = 0; off < pl_bytes; off += 4096u) sink += base[off];
            (void)sink;
        }
        double dt = bxe_compat_now_s() - pt0;
        fprintf(stderr, "[baymax_engine] loaded %.2f / %.2f GiB into %s RAM in %.2fs (cap=%.2f GiB)\n",
                (double)pl_bytes / gib, (double)m->gg.file_size / gib,
                did_anon ? "anonymous" : "mapped", dt, eff_cap);
        fflush(stderr);
    }

    uint32_t d = m->hp.n_embd;
    m->cached_tokens = (int32_t *)calloc((size_t)max_ctx + 64, sizeof(int32_t));
    m->x = (float *)calloc(d, sizeof(float));
    m->xn = (float *)calloc(d, sizeof(float));
    m->q_buf = (float *)calloc((size_t)m->hp.n_head * m->hp.head_dim_k * 2u, sizeof(float));
    m->k_buf = (float *)calloc((size_t)m->hp.n_head_kv * m->hp.head_dim_k, sizeof(float));
    m->v_buf = (float *)calloc((size_t)m->hp.n_head_kv * m->hp.head_dim_v, sizeof(float));
    m->attn_o = (float *)calloc((size_t)m->hp.n_head * m->hp.head_dim_v, sizeof(float));
    m->attn_scores = (float *)calloc((size_t)max_ctx + 8u, sizeof(float));
    m->gate_buf = (float *)calloc(d * 2u, sizeof(float));
    m->dn_qkv_buf = (float *)calloc(m->hp.ssm_d_inner * 2u, sizeof(float));
    m->dn_z_buf = (float *)calloc(m->hp.ssm_d_inner, sizeof(float));
    m->dn_a_buf = (float *)calloc(m->hp.ssm_dt_rank, sizeof(float));
    m->dn_b_buf = (float *)calloc(m->hp.ssm_dt_rank, sizeof(float));
    m->dn_conv_out = (float *)calloc(m->hp.ssm_d_inner * 2u, sizeof(float));
    m->router_logits = (float *)calloc(m->hp.expert_count, sizeof(float));
    m->moe_acc = (float *)calloc(d, sizeof(float));
    m->exp_g = (float *)calloc(m->hp.expert_ff, sizeof(float));
    m->exp_u = (float *)calloc(m->hp.expert_ff, sizeof(float));
    m->exp_h = (float *)calloc(m->hp.expert_ff, sizeof(float));
    m->exp_d = (float *)calloc(d, sizeof(float));
    for (int t = 0; t < BXE_MAX_THREADS; t++) {
        m->exp_g_t[t] = (float *)calloc(m->hp.expert_ff, sizeof(float));
        m->exp_u_t[t] = (float *)calloc(m->hp.expert_ff, sizeof(float));
        m->exp_h_t[t] = (float *)calloc(m->hp.expert_ff, sizeof(float));
        m->exp_d_t[t] = (float *)calloc(d, sizeof(float));
        m->act_q8_t[t] = (bxe_act_q8 *)calloc(256, sizeof(bxe_act_q8));
    }
    m->logits = (float *)calloc(m->hp.vocab_size, sizeof(float));
    m->act_q8 = (bxe_act_q8 *)calloc(256, sizeof(bxe_act_q8));

    if (bxe_gpu_available() && m->gpu_vram_gib != 0.0) {
        m->gpu = bxe_gpu_init(0, m->gpu_vram_gib);
        if (m->gpu) {
            _bxe_try_pin_gpu(m, m->output_w);
            for (uint32_t l = 0; l < m->hp.main_layers; l++) {
                const bxe_layer_ref *lr = &m->layers[l];
                if (lr->is_attn) {
                    _bxe_try_pin_gpu(m, lr->attn_q);
                    _bxe_try_pin_gpu(m, lr->attn_k);
                    _bxe_try_pin_gpu(m, lr->attn_v);
                    _bxe_try_pin_gpu(m, lr->attn_out);
                } else {
                    _bxe_try_pin_gpu(m, lr->dn_qkv);
                    _bxe_try_pin_gpu(m, lr->dn_gate);
                    _bxe_try_pin_gpu(m, lr->dn_alpha);
                    _bxe_try_pin_gpu(m, lr->dn_beta);
                    _bxe_try_pin_gpu(m, lr->dn_out);
                }
                _bxe_try_pin_gpu(m, lr->router_w);
                _bxe_try_pin_gpu(m, lr->sh_gate);
                _bxe_try_pin_gpu(m, lr->sh_up);
                _bxe_try_pin_gpu(m, lr->sh_down);
            }
            uint64_t gused = 0, gbud = 0;
            int gpin = 0;
            char gname[128] = {0};
            bxe_gpu_stats(m->gpu, &gused, &gbud, &gpin, gname, sizeof(gname));
            fprintf(stderr, "[baymax_engine] GPU %s (%s): pinned %d dense tensors (%.2f / %.2f GiB VRAM)\n",
                    bxe_gpu_backend_name(), gname, gpin, (double)gused / gib, (double)gbud / gib);
        }
    }
    return 0;
}

static inline void bxe_model_reset(bxe_model *m) {
    size_t ssm_elems = (size_t)m->n_linear * m->hp.ssm_dt_rank * m->hp.ssm_d_state * m->hp.ssm_d_state;
    size_t conv_elems = (size_t)m->n_linear * 3u * m->hp.ssm_d_inner * 2u;
    memset(m->ssm_state, 0, ssm_elems * sizeof(float));
    memset(m->conv_state, 0, conv_elems * sizeof(float));
    m->cached_len = 0;
}

typedef struct {
    bxe_model *m;
    int layer_idx;
    const int *top_idx;
    int K;
    const float *xn;
    const bxe_act_q8 *aq_xn;
    int d;
    int I;
} _bxe_moe_exp_arg;

static inline void _bxe_moe_exp_job(int tid, int nth, void *p) {
    _bxe_moe_exp_arg *a = (_bxe_moe_exp_arg *)p;
    bxe_model *m = a->m;
    int d = a->d, I = a->I;
    float *eg = m->exp_g_t[tid];
    float *eu = m->exp_u_t[tid];
    float *eh = m->exp_h_t[tid];
    bxe_act_q8 *aqh = m->act_q8_t[tid];
    const bxe_slab_info *si = (a->layer_idx >= 0 && !m->cache.is_mixed) ? &m->cache.slabs[a->layer_idx] : NULL;
    for (int k = tid; k < a->K; k += nth) {
        int e = a->top_idx[k];
        float *ed = m->exp_d_t[k];
        const uint8_t *pg = NULL, *pu = NULL, *pd = NULL;
        uint32_t tg = 0, tu = 0, td = 0;
        int held_slot = -1;
        if (a->layer_idx >= 0 && m->cache.is_mixed) {
            const uint8_t *blob = bxe_cache_acquire(&m->cache, a->layer_idx, e, 0, &held_slot);
            if (!blob) { memset(ed, 0, (size_t)d * sizeof(float)); continue; }
            uint32_t ebs[3] = {0, 0, 0};
            tg = blob[0]; tu = blob[1]; td = blob[2];
            memcpy(ebs, blob + 4, 12);
            pg = blob + 16; pu = pg + ebs[0]; pd = pu + ebs[1];
        } else if (si && si->present) {
            const uint8_t *blob = bxe_cache_acquire(&m->cache, a->layer_idx, e, 0, &held_slot);
            if (!blob) { memset(ed, 0, (size_t)d * sizeof(float)); continue; }
            tg = si->tg; tu = si->tu; td = si->td;
            pg = blob; pu = blob + si->eb_g; pd = pu + si->eb_u;
        } else if (m->mtp.present) {
            tg = m->mtp.gate_exps->type; tu = m->mtp.up_exps->type; td = m->mtp.down_exps->type;
            pg = m->mtp.gate_exps->data + (size_t)e * (size_t)I * bxe_row_bytes(tg, (uint64_t)d);
            pu = m->mtp.up_exps->data   + (size_t)e * (size_t)I * bxe_row_bytes(tu, (uint64_t)d);
            pd = m->mtp.down_exps->data + (size_t)e * (size_t)d * bxe_row_bytes(td, (uint64_t)I);
        } else {
            continue;
        }
        size_t rbg = bxe_row_bytes(tg, (uint64_t)d);
        size_t rbu = bxe_row_bytes(tu, (uint64_t)d);
        size_t rbd = bxe_row_bytes(td, (uint64_t)I);
        if (m->use_scalar_ref) {
            for (int r = 0; r < I; r++) {
                eg[r] = bxe_dot_row_scalar(tg, pg + (size_t)r * rbg, a->xn, d);
                eu[r] = bxe_dot_row_scalar(tu, pu + (size_t)r * rbu, a->xn, d);
                eh[r] = _bxe_silu(eg[r]) * eu[r];
            }
            for (int r = 0; r < d; r++) {
                ed[r] = bxe_dot_row_scalar(td, pd + (size_t)r * rbd, eh, I);
            }
        } else {
            int r = 0;
            for (; r + 4 <= I; r += 4) {
                bxe_dot4_rows_q8act(tg, pg + (size_t)r * rbg, rbg, a->xn, a->aq_xn, d, eg + r);
                bxe_dot4_rows_q8act(tu, pu + (size_t)r * rbu, rbu, a->xn, a->aq_xn, d, eu + r);
                for (int j = 0; j < 4; j++) eh[r + j] = _bxe_silu(eg[r + j]) * eu[r + j];
            }
            for (; r < I; r++) {
                eg[r] = bxe_dot_row_q8act(tg, pg + (size_t)r * rbg, a->xn, a->aq_xn, d);
                eu[r] = bxe_dot_row_q8act(tu, pu + (size_t)r * rbu, a->xn, a->aq_xn, d);
                eh[r] = _bxe_silu(eg[r]) * eu[r];
            }
            bxe_quant_act_q8(eh, I, aqh);
            r = 0;
            for (; r + 4 <= d; r += 4) {
                bxe_dot4_rows_q8act(td, pd + (size_t)r * rbd, rbd, eh, aqh, I, ed + r);
            }
            for (; r < d; r++) {
                ed[r] = bxe_dot_row_q8act(td, pd + (size_t)r * rbd, eh, aqh, I);
            }
        }
        if (held_slot >= 0) bxe_cache_release(&m->cache, held_slot);
    }
}

static inline void _bxe_run_moe_ffn(bxe_model *m, int layer_idx, const bxe_layer_ref *lr, const float *xn) {
    int d = (int)m->hp.n_embd;
    int E = (int)m->hp.expert_count;
    int K = (int)m->hp.expert_used;
    int I = (int)m->hp.expert_ff;

    /* Router top-K selection + renormalization */
    bxe_matvec(m, lr->router_w, xn, m->router_logits);
    bxe_softmax(m->router_logits, E);
    int top_idx[BXE_TOPK_MAX];
    float top_w[BXE_TOPK_MAX];
    for (int k = 0; k < K; k++) {
        int best = 0;
        float bv = -1.0f;
        for (int e = 0; e < E; e++) {
            if (m->router_logits[e] > bv) { bv = m->router_logits[e]; best = e; }
        }
        top_idx[k] = best;
        top_w[k] = bv;
        m->router_logits[best] = -2.0f;
    }
    float wsum = 0.0f;
    for (int k = 0; k < K; k++) wsum += top_w[k];
    if (wsum > 0.0f) for (int k = 0; k < K; k++) top_w[k] /= wsum;

    memset(m->moe_acc, 0, (size_t)d * sizeof(float));
    if (!m->use_scalar_ref) bxe_quant_act_q8(xn, d, m->act_q8);

    /* Single pool barrier for all K=8 routed experts (1 expert per P-core thread!) */
    int nth = (K < m->pool.n_threads) ? K : m->pool.n_threads;
    if (K <= BXE_MAX_THREADS && nth > 1) {
        _bxe_moe_exp_arg arg = { m, layer_idx, top_idx, K, xn, m->act_q8, d, I };
        bxe_pool_run(&m->pool, nth, _bxe_moe_exp_job, &arg);
        for (int k = 0; k < K; k++) {
            float wt = top_w[k];
            const float *ed = m->exp_d_t[k];
            for (int i = 0; i < d; i++) m->moe_acc[i] += wt * ed[i];
        }
    } else {
        _bxe_moe_exp_arg arg = { m, layer_idx, top_idx, K, xn, m->act_q8, d, I };
        _bxe_moe_exp_job(0, 1, &arg);
        for (int k = 0; k < K; k++) {
            float wt = top_w[k];
            const float *ed = m->exp_d_t[k];
            for (int i = 0; i < d; i++) m->moe_acc[i] += wt * ed[i];
        }
    }

    /* Shared expert gated by sigmoid(dot(xn, ffn_gate_inp_shexp)) */
    float sh_logit = bxe_dot_row_scalar(lr->sh_gate_inp->type, lr->sh_gate_inp->data, xn, d);
    float sh_scale = _bxe_sigmoid(sh_logit);
    bxe_matvec(m, lr->sh_gate, xn, m->exp_g);
    bxe_matvec(m, lr->sh_up, xn, m->exp_u);
    for (int i = 0; i < (int)m->hp.shared_ff; i++) m->exp_h[i] = _bxe_silu(m->exp_g[i]) * m->exp_u[i];
    bxe_matvec(m, lr->sh_down, m->exp_h, m->exp_d);
    for (int i = 0; i < d; i++) m->moe_acc[i] += sh_scale * m->exp_d[i];
}

static inline void _bxe_run_full_attn(bxe_model *m, const bxe_layer_ref *lr, bxe_kv_q8 *kv, int pos) {
    int nh = (int)m->hp.n_head;
    int nkv = (int)m->hp.n_head_kv;
    int hd = (int)m->hp.head_dim_k;
    int rdim = (int)m->hp.rope_dim;
    float eps = m->hp.rms_eps;
    float scale = 1.0f / sqrtf((float)hd);

    bxe_matvec(m, lr->attn_q, m->xn, m->q_buf);
    bxe_matvec(m, lr->attn_k, m->xn, m->k_buf);
    bxe_matvec(m, lr->attn_v, m->xn, m->v_buf);

    for (int h = 0; h < nh; h++) {
        float *qh = m->q_buf + (size_t)h * (size_t)(hd * 2);
        bxe_rmsnorm(qh, (const float *)lr->attn_q_norm->data, qh, hd, eps);
        bxe_rope_partial(qh, hd, rdim, pos, m->hp.rope_freq_base);
    }
    for (int h = 0; h < nkv; h++) {
        float *kh = m->k_buf + (size_t)h * (size_t)hd;
        bxe_rmsnorm(kh, (const float *)lr->attn_k_norm->data, kh, hd, eps);
        bxe_rope_partial(kh, hd, rdim, pos, m->hp.rope_freq_base);
    }
    bxe_kvq8_store(kv, lr->attn_slot, pos, m->k_buf, m->v_buf);

    int len = pos + 1;
    float *scores = m->attn_scores;
    if (!scores) return;
    int gqa = nh / nkv;
    for (int h = 0; h < nh; h++) {
        int kvh = h / gqa;
        const float *qh = m->q_buf + (size_t)h * (size_t)(hd * 2);
        const float *gh = qh + hd; /* interleaved output gate */
        for (int s = 0; s < len; s++) {
            scores[s] = bxe_kvq8_dot_row(qh, bxe_kvq8_ptr(kv, 0, lr->attn_slot, s, kvh), hd) * scale;
        }
        bxe_softmax(scores, len);
        float *oh = m->attn_o + (size_t)h * (size_t)hd;
        memset(oh, 0, (size_t)hd * sizeof(float));
        for (int s = 0; s < len; s++) {
            bxe_kvq8_axpy_row(scores[s], bxe_kvq8_ptr(kv, 1, lr->attn_slot, s, kvh), hd, oh);
        }
        for (int i = 0; i < hd; i++) oh[i] *= _bxe_sigmoid(gh[i]);
    }
    bxe_matvec(m, lr->attn_out, m->attn_o, m->gate_buf);
    for (int i = 0; i < (int)m->hp.n_embd; i++) m->x[i] += m->gate_buf[i];
}

typedef struct {
    bxe_model *m;
    const bxe_layer_ref *lr;
    const float *q_all, *k_all, *v_all;
    float *state_base;
    int n_kh, n_vh, kd, vd;
    float eps;
} _bxe_dn_arg;

static inline void _bxe_dn_head_job(int tid, int nth, void *p) {
    _bxe_dn_arg *a = (_bxe_dn_arg *)p;
    bxe_model *m = a->m;
    const float *ssm_a = (const float *)a->lr->dn_a->data;
    const float *ssm_dt = (const float *)a->lr->dn_dt->data;
    const float *sn = (const float *)a->lr->dn_norm->data;
    int kd = a->kd, vd = a->vd, n_kh = a->n_kh;
    for (int h = tid; h < a->n_vh; h += nth) {
        int kh = h % n_kh;
        const float *kv = a->k_all + (size_t)kh * kd;
        const float *qv = a->q_all + (size_t)kh * kd;
        const float *vv = a->v_all + (size_t)h * vd;
        float decay = expf(_bxe_softplus(m->dn_a_buf[h] + ssm_dt[h]) * ssm_a[h]);
        float beta = _bxe_sigmoid(m->dn_b_buf[h]);
        float *Sh = a->state_base + (size_t)h * (size_t)vd * (size_t)kd;
        float *oh = m->attn_o + (size_t)h * (size_t)vd;
#ifdef __AVX2__
        __m256 vdec = _mm256_set1_ps(decay);
        for (int j = 0; j < vd; j++) {
            float *row = Sh + (size_t)j * kd;
            __m256 adk = _mm256_setzero_ps();
            int c = 0;
            for (; c + 8 <= kd; c += 8) {
                __m256 rv = _mm256_mul_ps(_mm256_loadu_ps(row + c), vdec);
                _mm256_storeu_ps(row + c, rv);
                adk = _mm256_fmadd_ps(rv, _mm256_loadu_ps(kv + c), adk);
            }
            float dot_k = _bxe_hsum_ps(adk);
            for (; c < kd; c++) { row[c] *= decay; dot_k += row[c] * kv[c]; }
            float delta = (vv[j] - dot_k) * beta;
            __m256 vdel = _mm256_set1_ps(delta);
            __m256 adq = _mm256_setzero_ps();
            c = 0;
            for (; c + 8 <= kd; c += 8) {
                __m256 rv = _mm256_fmadd_ps(vdel, _mm256_loadu_ps(kv + c), _mm256_loadu_ps(row + c));
                _mm256_storeu_ps(row + c, rv);
                adq = _mm256_fmadd_ps(rv, _mm256_loadu_ps(qv + c), adq);
            }
            float dot_q = _bxe_hsum_ps(adq);
            for (; c < kd; c++) { row[c] += delta * kv[c]; dot_q += row[c] * qv[c]; }
            oh[j] = dot_q;
        }
#else
        for (int j = 0; j < vd; j++) {
            float *row = Sh + (size_t)j * kd;
            float dot_k = 0.0f;
            for (int c = 0; c < kd; c++) {
                row[c] *= decay;
                dot_k += row[c] * kv[c];
            }
            float delta = (vv[j] - dot_k) * beta;
            float dot_q = 0.0f;
            for (int c = 0; c < kd; c++) {
                row[c] += delta * kv[c];
                dot_q += row[c] * qv[c];
            }
            oh[j] = dot_q;
        }
#endif
        bxe_rmsnorm(oh, sn, oh, vd, a->eps);
        const float *zh = m->dn_z_buf + (size_t)h * vd;
        for (int j = 0; j < vd; j++) oh[j] *= _bxe_silu(zh[j]);
    }
}

static inline void _bxe_run_deltanet(bxe_model *m, const bxe_layer_ref *lr) {
    int n_kh = (int)m->hp.ssm_n_group;   /* 16 */
    int n_vh = (int)m->hp.ssm_dt_rank;   /* 32 */
    int kd = (int)m->hp.ssm_d_state;     /* 128 */
    int vd = (int)m->hp.ssm_d_state;     /* 128 */
    int qkv_dim = (n_kh * kd) * 2 + n_vh * vd; /* 8192 */
    int sl = lr->ssm_slot;
    float eps = m->hp.rms_eps;

    bxe_matvec(m, lr->dn_qkv, m->xn, m->dn_qkv_buf);
    bxe_matvec(m, lr->dn_gate, m->xn, m->dn_z_buf);
    bxe_matvec(m, lr->dn_alpha, m->xn, m->dn_a_buf);
    bxe_matvec(m, lr->dn_beta, m->xn, m->dn_b_buf);

    /* Causal depthwise conv1d (kernel=4) + SiLU */
    float *h0 = m->conv_state + (size_t)sl * 3u * (size_t)qkv_dim;
    float *h1 = h0 + qkv_dim;
    float *h2 = h1 + qkv_dim;
    const float *cw = (const float *)lr->dn_conv1d->data; /* [qkv_dim][4] */
    for (int c = 0; c < qkv_dim; c++) {
        float s = h0[c] * cw[c * 4 + 0] + h1[c] * cw[c * 4 + 1] +
                  h2[c] * cw[c * 4 + 2] + m->dn_qkv_buf[c] * cw[c * 4 + 3];
        m->dn_conv_out[c] = _bxe_silu(s);
        h0[c] = h1[c];
        h1[c] = h2[c];
        h2[c] = m->dn_qkv_buf[c];
    }

    float *q_all = m->dn_conv_out;
    float *k_all = q_all + n_kh * kd;
    float *v_all = k_all + n_kh * kd;
    float q_scale = 1.0f / sqrtf((float)kd);
    for (int h = 0; h < n_kh; h++) {
        bxe_l2_norm(q_all + (size_t)h * kd, kd, q_scale, 1e-6f);
        bxe_l2_norm(k_all + (size_t)h * kd, kd, 1.0f, 1e-6f);
    }

    float *state_base = m->ssm_state + (size_t)sl * (size_t)n_vh * (size_t)vd * (size_t)kd;

    /* GGUF tiled mapping: value head h pairs with key head (h % n_kh), parallel across P-cores */
    _bxe_dn_arg arg = { m, lr, q_all, k_all, v_all, state_base, n_kh, n_vh, kd, vd, eps };
    if (m->pool.n_threads > 1) {
        bxe_pool_run(&m->pool, m->pool.n_threads, _bxe_dn_head_job, &arg);
    } else {
        _bxe_dn_head_job(0, 1, &arg);
    }
    bxe_matvec(m, lr->dn_out, m->attn_o, m->gate_buf);
    for (int i = 0; i < (int)m->hp.n_embd; i++) m->x[i] += m->gate_buf[i];
}

/* Single-token forward pass through all 40 main layers (+ optional lm_head logits). */
static inline int bxe_forward_one(bxe_model *m, int32_t token_id, int pos, int compute_logits) {
    if (token_id < 0 || (uint32_t)token_id >= m->hp.vocab_size || pos < 0 || pos >= m->max_ctx) return -1;
    int d = (int)m->hp.n_embd;
    float eps = m->hp.rms_eps;
    if (bxe_dequant_row(m->tok_embd, (uint64_t)token_id, m->x) != 0) return -1;

    struct timespec _ts0, _ts1;
    for (uint32_t l = 0; l < m->hp.main_layers; l++) {
        const bxe_layer_ref *lr = &m->layers[l];
        bxe_rmsnorm(m->x, (const float *)lr->attn_norm->data, m->xn, d, eps);
        clock_gettime(CLOCK_MONOTONIC, &_ts0);
        if (lr->is_attn) {
            _bxe_run_full_attn(m, lr, &m->kv, pos);
            clock_gettime(CLOCK_MONOTONIC, &_ts1);
            m->tm_attn += (double)(_ts1.tv_sec - _ts0.tv_sec) + (double)(_ts1.tv_nsec - _ts0.tv_nsec) * 1e-9;
        } else {
            _bxe_run_deltanet(m, lr);
            clock_gettime(CLOCK_MONOTONIC, &_ts1);
            m->tm_dn += (double)(_ts1.tv_sec - _ts0.tv_sec) + (double)(_ts1.tv_nsec - _ts0.tv_nsec) * 1e-9;
        }
        bxe_rmsnorm(m->x, (const float *)lr->post_norm->data, m->xn, d, eps);
        clock_gettime(CLOCK_MONOTONIC, &_ts0);
        _bxe_run_moe_ffn(m, (int)l, lr, m->xn);
        clock_gettime(CLOCK_MONOTONIC, &_ts1);
        m->tm_moe += (double)(_ts1.tv_sec - _ts0.tv_sec) + (double)(_ts1.tv_nsec - _ts0.tv_nsec) * 1e-9;
        for (int i = 0; i < d; i++) m->x[i] += m->moe_acc[i];
    }

    memcpy(m->h_final, m->x, (size_t)d * sizeof(float));
    if (compute_logits) {
        clock_gettime(CLOCK_MONOTONIC, &_ts0);
        bxe_rmsnorm(m->x, (const float *)m->output_norm->data, m->xn, d, eps);
        memcpy(m->h_norm_last, m->xn, (size_t)d * sizeof(float));
        bxe_matvec(m, m->output_w, m->xn, m->logits);
        clock_gettime(CLOCK_MONOTONIC, &_ts1);
        m->tm_head += (double)(_ts1.tv_sec - _ts0.tv_sec) + (double)(_ts1.tv_nsec - _ts0.tv_nsec) * 1e-9;
    }
    return 0;
}

/* Expert-grouped parallel MoE prefill across up to BXE_BATCH_MAX tokens (1 read per unique expert). */
typedef struct {
    bxe_model *m;
    int layer_idx;
    int n_tok;
    int K;
    int d;
    int I;
    const float *xnb;
    const bxe_act_q8 *aq_xnb;
    int aq_stride;
    int n_active;
    const int *act_exp;
    const int *act_head;
    const int *pair_next;
    const int *pair_tok;
    const int *pair_k;
    float *pair_out; /* [n_tok * K * d] */
} _bxe_moe_grp_arg;

static inline void _bxe_moe_grp_job(int tid, int nth, void *p) {
    _bxe_moe_grp_arg *a = (_bxe_moe_grp_arg *)p;
    bxe_model *m = a->m;
    int d = a->d, I = a->I;
    float *eg = m->exp_g_t[tid];
    float *eu = m->exp_u_t[tid];
    float *eh = m->exp_h_t[tid];
    bxe_act_q8 *aqh = m->act_q8_t[tid];
    const bxe_slab_info *si = (a->layer_idx >= 0 && !m->cache.is_mixed) ? &m->cache.slabs[a->layer_idx] : NULL;
    for (int ai = tid; ai < a->n_active; ai += nth) {
        int e = a->act_exp[ai];
        const uint8_t *pg = NULL, *pu = NULL, *pd = NULL;
        uint32_t tg = 0, tu = 0, td = 0;
        int held_slot = -1;
        if (a->layer_idx >= 0 && m->cache.is_mixed) {
            const uint8_t *blob = bxe_cache_acquire(&m->cache, a->layer_idx, e, 0, &held_slot);
            if (!blob) continue;
            uint32_t ebs[3] = {0, 0, 0};
            tg = blob[0]; tu = blob[1]; td = blob[2];
            memcpy(ebs, blob + 4, 12);
            pg = blob + 16; pu = pg + ebs[0]; pd = pu + ebs[1];
        } else if (si && si->present) {
            const uint8_t *blob = bxe_cache_acquire(&m->cache, a->layer_idx, e, 0, &held_slot);
            if (!blob) continue;
            tg = si->tg; tu = si->tu; td = si->td;
            pg = blob; pu = blob + si->eb_g; pd = pu + si->eb_u;
        } else {
            continue;
        }
        size_t rbg = bxe_row_bytes(tg, (uint64_t)d);
        size_t rbu = bxe_row_bytes(tu, (uint64_t)d);
        size_t rbd = bxe_row_bytes(td, (uint64_t)I);
        for (int pi = a->act_head[ai]; pi >= 0; pi = a->pair_next[pi]) {
            int t = a->pair_tok[pi];
            int k = a->pair_k[pi];
            const float *xt = a->xnb + (size_t)t * d;
            const bxe_act_q8 *aqt = a->aq_xnb + (size_t)t * a->aq_stride;
            float *ed = a->pair_out + ((size_t)t * (size_t)a->K + (size_t)k) * (size_t)d;
            if (m->use_scalar_ref) {
                for (int r = 0; r < I; r++) {
                    eg[r] = bxe_dot_row_scalar(tg, pg + (size_t)r * rbg, xt, d);
                    eu[r] = bxe_dot_row_scalar(tu, pu + (size_t)r * rbu, xt, d);
                    eh[r] = _bxe_silu(eg[r]) * eu[r];
                }
                for (int r = 0; r < d; r++) ed[r] = bxe_dot_row_scalar(td, pd + (size_t)r * rbd, eh, I);
            } else {
                int r = 0;
                for (; r + 4 <= I; r += 4) {
                    bxe_dot4_rows_q8act(tg, pg + (size_t)r * rbg, rbg, xt, aqt, d, eg + r);
                    bxe_dot4_rows_q8act(tu, pu + (size_t)r * rbu, rbu, xt, aqt, d, eu + r);
                    for (int j = 0; j < 4; j++) eh[r + j] = _bxe_silu(eg[r + j]) * eu[r + j];
                }
                for (; r < I; r++) {
                    eg[r] = bxe_dot_row_q8act(tg, pg + (size_t)r * rbg, xt, aqt, d);
                    eu[r] = bxe_dot_row_q8act(tu, pu + (size_t)r * rbu, xt, aqt, d);
                    eh[r] = _bxe_silu(eg[r]) * eu[r];
                }
                bxe_quant_act_q8(eh, I, aqh);
                r = 0;
                for (; r + 4 <= d; r += 4) bxe_dot4_rows_q8act(td, pd + (size_t)r * rbd, rbd, eh, aqh, I, ed + r);
                for (; r < d; r++) ed[r] = bxe_dot_row_q8act(td, pd + (size_t)r * rbd, eh, aqh, I);
            }
        }
        if (held_slot >= 0) bxe_cache_release(&m->cache, held_slot);
    }
}

/* Batch-tiled prefill: computes up to BXE_BATCH_MAX tokens per pass sharing dense weight sweeps
 * across FullAttn, DeltaNet projections, MoE router, shared expert, and expert-grouped routed MoE. */
static inline int bxe_forward_batch(bxe_model *m, const int32_t *tok_ids, int n_tok, int pos0, int compute_logits) {
    if (n_tok <= 1) return bxe_forward_one(m, tok_ids[0], pos0, compute_logits);
    int d = (int)m->hp.n_embd;
    int E = (int)m->hp.expert_count;
    int K = (int)m->hp.expert_used;
    int I = (int)m->hp.expert_ff;
    int sh_I = (int)m->hp.shared_ff;
    float eps = m->hp.rms_eps;
    int nb_d = d / 32;
    int n_kh = (int)m->hp.ssm_n_group, n_vh = (int)m->hp.ssm_dt_rank, kd = (int)m->hp.ssm_d_state, vd = kd;
    int qkv_dim = (n_kh * kd) * 2 + n_vh * vd;
    int z_dim = n_vh * vd;
    int qd = (int)m->hp.n_head * (int)m->hp.head_dim_k * 2;
    int kvd = (int)m->hp.n_head_kv * (int)m->hp.head_dim_k;

    float *xb = (float *)malloc((size_t)BXE_BATCH_MAX * d * sizeof(float));
    float *xnb = (float *)malloc((size_t)BXE_BATCH_MAX * d * sizeof(float));
    float *rb_buf = (float *)malloc((size_t)BXE_BATCH_MAX * E * sizeof(float));
    float *sh_g = (float *)malloc((size_t)BXE_BATCH_MAX * sh_I * sizeof(float));
    float *sh_u = (float *)malloc((size_t)BXE_BATCH_MAX * sh_I * sizeof(float));
    float *sh_d = (float *)malloc((size_t)BXE_BATCH_MAX * d * sizeof(float));
    float *pair_out = (float *)malloc((size_t)BXE_BATCH_MAX * K * d * sizeof(float));
    float *dn_qkv_b = (float *)malloc((size_t)BXE_BATCH_MAX * qkv_dim * sizeof(float));
    float *dn_z_b = (float *)malloc((size_t)BXE_BATCH_MAX * z_dim * sizeof(float));
    float *dn_a_b = (float *)malloc((size_t)BXE_BATCH_MAX * n_vh * sizeof(float));
    float *dn_b_b = (float *)malloc((size_t)BXE_BATCH_MAX * n_vh * sizeof(float));
    float *dn_o_b = (float *)malloc((size_t)BXE_BATCH_MAX * z_dim * sizeof(float));
    float *qb = (float *)malloc((size_t)BXE_BATCH_MAX * qd * sizeof(float));
    float *kb = (float *)malloc((size_t)BXE_BATCH_MAX * kvd * sizeof(float));
    float *vb = (float *)malloc((size_t)BXE_BATCH_MAX * kvd * sizeof(float));
    float *ob = (float *)malloc((size_t)BXE_BATCH_MAX * (qd / 2) * sizeof(float));
    bxe_act_q8 *aq_xnb = (bxe_act_q8 *)malloc((size_t)BXE_BATCH_MAX * nb_d * sizeof(bxe_act_q8));
    if (!xb || !xnb || !rb_buf || !sh_g || !sh_u || !sh_d || !pair_out ||
        !dn_qkv_b || !dn_z_b || !dn_a_b || !dn_b_b || !dn_o_b ||
        !qb || !kb || !vb || !ob || !aq_xnb) {
        free(xb); free(xnb); free(rb_buf); free(sh_g); free(sh_u); free(sh_d); free(pair_out);
        free(dn_qkv_b); free(dn_z_b); free(dn_a_b); free(dn_b_b); free(dn_o_b);
        free(qb); free(kb); free(vb); free(ob); free(aq_xnb);
        return -1;
    }

    struct timespec pf_t0;
    clock_gettime(CLOCK_MONOTONIC, &pf_t0);
    int rc = 0;
    for (int off = 0; off < n_tok; off += BXE_BATCH_MAX) {
        int cnt = n_tok - off;
        if (cnt > BXE_BATCH_MAX) cnt = BXE_BATCH_MAX;
        for (int t = 0; t < cnt; t++) {
            int tid = tok_ids[off + t];
            if (tid < 0 || (uint32_t)tid >= m->hp.vocab_size ||
                bxe_dequant_row(m->tok_embd, (uint64_t)tid, xb + (size_t)t * d) != 0) {
                rc = -1; goto done;
            }
        }
        for (uint32_t l = 0; l < m->hp.main_layers; l++) {
            const bxe_layer_ref *lr = &m->layers[l];
            for (int t = 0; t < cnt; t++) {
                bxe_rmsnorm(xb + (size_t)t * d, (const float *)lr->attn_norm->data, xnb + (size_t)t * d, d, eps);
            }
            if (lr->is_attn) {
                bxe_matmul_batch_raw(&m->pool, lr->attn_q->type, lr->attn_q->data, qd, d, xnb, d, m->batch_aq, cnt, m->use_scalar_ref, qb, qd);
                bxe_matmul_batch_raw(&m->pool, lr->attn_k->type, lr->attn_k->data, kvd, d, xnb, d, m->batch_aq, cnt, m->use_scalar_ref, kb, kvd);
                bxe_matmul_batch_raw(&m->pool, lr->attn_v->type, lr->attn_v->data, kvd, d, xnb, d, m->batch_aq, cnt, m->use_scalar_ref, vb, kvd);
                int nh = (int)m->hp.n_head, nkv = (int)m->hp.n_head_kv, hd = (int)m->hp.head_dim_k, gqa = nh / nkv;
                float sc = 1.0f / sqrtf((float)hd);
                float *sc_buf = m->attn_scores;
                for (int t = 0; t < cnt; t++) {
                    int pos = pos0 + off + t;
                    float *qt = qb + (size_t)t * qd, *kt = kb + (size_t)t * kvd, *vt = vb + (size_t)t * kvd;
                    for (int h = 0; h < nh; h++) {
                        float *qh = qt + (size_t)h * (hd * 2);
                        bxe_rmsnorm(qh, (const float *)lr->attn_q_norm->data, qh, hd, eps);
                        bxe_rope_partial(qh, hd, (int)m->hp.rope_dim, pos, m->hp.rope_freq_base);
                    }
                    for (int h = 0; h < nkv; h++) {
                        float *kh = kt + (size_t)h * hd;
                        bxe_rmsnorm(kh, (const float *)lr->attn_k_norm->data, kh, hd, eps);
                        bxe_rope_partial(kh, hd, (int)m->hp.rope_dim, pos, m->hp.rope_freq_base);
                    }
                    bxe_kvq8_store(&m->kv, lr->attn_slot, pos, kt, vt);
                    for (int h = 0; h < nh && sc_buf; h++) {
                        int kvh = h / gqa;
                        const float *qh = qt + (size_t)h * (hd * 2);
                        const float *gh = qh + hd;
                        for (int s = 0; s <= pos; s++) {
                            sc_buf[s] = bxe_kvq8_dot_row(qh, bxe_kvq8_ptr(&m->kv, 0, lr->attn_slot, s, kvh), hd) * sc;
                        }
                        bxe_softmax(sc_buf, pos + 1);
                        float *oh = ob + (size_t)t * (qd / 2) + (size_t)h * hd;
                        memset(oh, 0, (size_t)hd * sizeof(float));
                        for (int s = 0; s <= pos; s++) {
                            bxe_kvq8_axpy_row(sc_buf[s], bxe_kvq8_ptr(&m->kv, 1, lr->attn_slot, s, kvh), hd, oh);
                        }
                        for (int i = 0; i < hd; i++) oh[i] *= _bxe_sigmoid(gh[i]);
                    }
                }
                bxe_matmul_batch_raw(&m->pool, lr->attn_out->type, lr->attn_out->data, d, qd / 2, ob, qd / 2, m->batch_aq, cnt, m->use_scalar_ref, m->b_out, d);
                for (int t = 0; t < cnt; t++)
                    for (int i = 0; i < d; i++) xb[(size_t)t * d + i] += m->b_out[(size_t)t * d + i];
            } else {
                /* Batch all DeltaNet dense projections ONCE per chunk of up to 64 tokens */
                bxe_matmul_batch_raw(&m->pool, lr->dn_qkv->type, lr->dn_qkv->data, qkv_dim, d, xnb, d, m->batch_aq, cnt, m->use_scalar_ref, dn_qkv_b, qkv_dim);
                bxe_matmul_batch_raw(&m->pool, lr->dn_gate->type, lr->dn_gate->data, z_dim, d, xnb, d, m->batch_aq, cnt, m->use_scalar_ref, dn_z_b, z_dim);
                bxe_matmul_batch_raw(&m->pool, lr->dn_alpha->type, lr->dn_alpha->data, n_vh, d, xnb, d, m->batch_aq, cnt, m->use_scalar_ref, dn_a_b, n_vh);
                bxe_matmul_batch_raw(&m->pool, lr->dn_beta->type, lr->dn_beta->data, n_vh, d, xnb, d, m->batch_aq, cnt, m->use_scalar_ref, dn_b_b, n_vh);
                float *h0 = m->conv_state + (size_t)lr->ssm_slot * 3u * (size_t)qkv_dim;
                float *h1 = h0 + qkv_dim, *h2 = h1 + qkv_dim;
                const float *cw = (const float *)lr->dn_conv1d->data;
                float *state_base = m->ssm_state + (size_t)lr->ssm_slot * (size_t)n_vh * (size_t)vd * (size_t)kd;
                float q_scale = 1.0f / sqrtf((float)kd);
                for (int t = 0; t < cnt; t++) {
                    const float *qt = dn_qkv_b + (size_t)t * qkv_dim;
                    for (int c = 0; c < qkv_dim; c++) {
                        float s = h0[c] * cw[c * 4 + 0] + h1[c] * cw[c * 4 + 1] + h2[c] * cw[c * 4 + 2] + qt[c] * cw[c * 4 + 3];
                        m->dn_conv_out[c] = _bxe_silu(s);
                        h0[c] = h1[c]; h1[c] = h2[c]; h2[c] = qt[c];
                    }
                    float *q_all = m->dn_conv_out, *k_all = q_all + n_kh * kd, *v_all = k_all + n_kh * kd;
                    for (int h = 0; h < n_kh; h++) {
                        bxe_l2_norm(q_all + (size_t)h * kd, kd, q_scale, 1e-6f);
                        bxe_l2_norm(k_all + (size_t)h * kd, kd, 1.0f, 1e-6f);
                    }
                    memcpy(m->dn_a_buf, dn_a_b + (size_t)t * n_vh, (size_t)n_vh * sizeof(float));
                    memcpy(m->dn_b_buf, dn_b_b + (size_t)t * n_vh, (size_t)n_vh * sizeof(float));
                    memcpy(m->dn_z_buf, dn_z_b + (size_t)t * z_dim, (size_t)z_dim * sizeof(float));
                    _bxe_dn_arg arg = { m, lr, q_all, k_all, v_all, state_base, n_kh, n_vh, kd, vd, eps };
                    if (m->pool.n_threads > 1) bxe_pool_run(&m->pool, m->pool.n_threads, _bxe_dn_head_job, &arg);
                    else _bxe_dn_head_job(0, 1, &arg);
                    memcpy(dn_o_b + (size_t)t * z_dim, m->attn_o, (size_t)z_dim * sizeof(float));
                }
                bxe_matmul_batch_raw(&m->pool, lr->dn_out->type, lr->dn_out->data, d, z_dim, dn_o_b, z_dim, m->batch_aq, cnt, m->use_scalar_ref, m->b_out, d);
                for (int t = 0; t < cnt; t++)
                    for (int i = 0; i < d; i++) xb[(size_t)t * d + i] += m->b_out[(size_t)t * d + i];
            }

            /* Batched MoE: post-norm, batched router, grouped routed experts, batched shared expert */
            for (int t = 0; t < cnt; t++) {
                bxe_rmsnorm(xb + (size_t)t * d, (const float *)lr->post_norm->data, xnb + (size_t)t * d, d, eps);
                if (!m->use_scalar_ref) bxe_quant_act_q8(xnb + (size_t)t * d, d, aq_xnb + (size_t)t * nb_d);
            }
            bxe_matmul_batch_raw(&m->pool, lr->router_w->type, lr->router_w->data, E, d, xnb, d, m->batch_aq, cnt, m->use_scalar_ref, rb_buf, E);
            int exp_to_act[512];
            int act_exp[BXE_BATCH_MAX * BXE_TOPK_MAX];
            int act_head[BXE_BATCH_MAX * BXE_TOPK_MAX];
            int pair_next[BXE_BATCH_MAX * BXE_TOPK_MAX];
            int pair_tok[BXE_BATCH_MAX * BXE_TOPK_MAX];
            int pair_k[BXE_BATCH_MAX * BXE_TOPK_MAX];
            float top_w[BXE_BATCH_MAX][BXE_TOPK_MAX];
            for (int e = 0; e < E && e < 512; e++) exp_to_act[e] = -1;
            int n_act = 0, np = 0;
            for (int t = 0; t < cnt; t++) {
                float *rl = rb_buf + (size_t)t * E;
                bxe_softmax(rl, E);
                float ws = 0.0f;
                for (int k = 0; k < K; k++) {
                    int best = 0; float bv = -1.0f;
                    for (int e = 0; e < E; e++) if (rl[e] > bv) { bv = rl[e]; best = e; }
                    rl[best] = -2.0f;
                    top_w[t][k] = bv;
                    ws += bv;
                    int ai = (best < 512) ? exp_to_act[best] : -1;
                    if (ai < 0) {
                        ai = n_act++;
                        if (best < 512) exp_to_act[best] = ai;
                        act_exp[ai] = best;
                        act_head[ai] = -1;
                    }
                    pair_tok[np] = t; pair_k[np] = k;
                    pair_next[np] = act_head[ai];
                    act_head[ai] = np++;
                }
                if (ws > 0.0f) for (int k = 0; k < K; k++) top_w[t][k] /= ws;
            }
            memset(pair_out, 0, (size_t)cnt * (size_t)K * (size_t)d * sizeof(float));
            _bxe_moe_grp_arg garg = { m, (int)l, cnt, K, d, I, xnb, aq_xnb, nb_d, n_act, act_exp, act_head, pair_next, pair_tok, pair_k, pair_out };
            if (m->pool.n_threads > 1 && n_act > 1) bxe_pool_run(&m->pool, m->pool.n_threads, _bxe_moe_grp_job, &garg);
            else _bxe_moe_grp_job(0, 1, &garg);

            bxe_matmul_batch_raw(&m->pool, lr->sh_gate->type, lr->sh_gate->data, sh_I, d, xnb, d, m->batch_aq, cnt, m->use_scalar_ref, sh_g, sh_I);
            bxe_matmul_batch_raw(&m->pool, lr->sh_up->type, lr->sh_up->data, sh_I, d, xnb, d, m->batch_aq, cnt, m->use_scalar_ref, sh_u, sh_I);
            for (int i = 0; i < cnt * sh_I; i++) sh_g[i] = _bxe_silu(sh_g[i]) * sh_u[i];
            bxe_matmul_batch_raw(&m->pool, lr->sh_down->type, lr->sh_down->data, d, sh_I, sh_g, sh_I, m->batch_aq, cnt, m->use_scalar_ref, sh_d, d);
            for (int t = 0; t < cnt; t++) {
                float *xt = xb + (size_t)t * d;
                float sh_sc = _bxe_sigmoid(bxe_dot_row_scalar(lr->sh_gate_inp->type, lr->sh_gate_inp->data, xnb + (size_t)t * d, d));
                const float *sdt = sh_d + (size_t)t * d;
                for (int k = 0; k < K; k++) {
                    float wt = top_w[t][k];
                    const float *ed = pair_out + ((size_t)t * (size_t)K + (size_t)k) * (size_t)d;
                    for (int i = 0; i < d; i++) xt[i] += wt * ed[i];
                }
                for (int i = 0; i < d; i++) xt[i] += sh_sc * sdt[i];
            }
        }
        memcpy(m->x, xb + (size_t)(cnt - 1) * d, (size_t)d * sizeof(float));
        memcpy(m->h_final, m->x, (size_t)d * sizeof(float));
        if (n_tok >= 256 && ((off + cnt) % 512 == 0 || off + cnt == n_tok)) {
            struct timespec pt; clock_gettime(CLOCK_MONOTONIC, &pt);
            double el = (double)(pt.tv_sec - pf_t0.tv_sec) + (double)(pt.tv_nsec - pf_t0.tv_nsec) * 1e-9;
            fprintf(stderr, "[baymax_engine] prefill %d/%d (%.1f%%) in %.1fs (%.1f tok/s)\n",
                    off + cnt, n_tok, 100.0 * (off + cnt) / n_tok, el, el > 1e-4 ? (off + cnt) / el : 0.0);
            fflush(stderr);
        }
    }
    if (compute_logits) {
        bxe_rmsnorm(m->x, (const float *)m->output_norm->data, m->xn, d, eps);
        memcpy(m->h_norm_last, m->xn, (size_t)d * sizeof(float));
        bxe_matvec(m, m->output_w, m->xn, m->logits);
    }
done:
    free(xb); free(xnb); free(rb_buf); free(sh_g); free(sh_u); free(sh_d); free(pair_out);
    free(dn_qkv_b); free(dn_z_b); free(dn_a_b); free(dn_b_b); free(dn_o_b);
    free(qb); free(kb); free(vb); free(ob); free(aq_xnb);
    return rc;
}

static inline void bxe_save_snap(bxe_model *m, int slot) {
    if (slot < 0 || slot > BXE_MTP_MAX_DRAFT) return;
    size_t ssm_b = (size_t)m->n_linear * m->hp.ssm_dt_rank * m->hp.ssm_d_state * m->hp.ssm_d_state * sizeof(float);
    size_t conv_b = (size_t)m->n_linear * 3u * m->hp.ssm_d_inner * 2u * sizeof(float);
    memcpy(m->snap_ssm[slot], m->ssm_state, ssm_b);
    memcpy(m->snap_conv[slot], m->conv_state, conv_b);
}

static inline void bxe_restore_snap(bxe_model *m, int slot) {
    if (slot < 0 || slot > BXE_MTP_MAX_DRAFT) return;
    size_t ssm_b = (size_t)m->n_linear * m->hp.ssm_dt_rank * m->hp.ssm_d_state * m->hp.ssm_d_state * sizeof(float);
    size_t conv_b = (size_t)m->n_linear * 3u * m->hp.ssm_d_inner * 2u * sizeof(float);
    memcpy(m->ssm_state, m->snap_ssm[slot], ssm_b);
    memcpy(m->conv_state, m->snap_conv[slot], conv_b);
}

/* Prefix snapshot save/load (DeltaNet + conv + Q8 KV state) for instant Turn-1 / /new reuse. */
typedef struct {
    uint64_t magic;
    uint64_t gguf_size;
    uint32_t n_ids;
    uint64_t hash;
} bxe_snap_hdr;

static inline uint64_t _bxe_fnv(const int32_t *ids, int n) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < n; i++) { h ^= (uint64_t)(uint32_t)ids[i]; h *= 1099511628211ULL; }
    return h;
}

static inline int bxe_prefix_save(const bxe_model *m, const char *path, const int32_t *ids, int n_ids) {
    if (!path || !*path || n_ids <= 0 || n_ids >= m->max_ctx) return -1;
    char tmp[600];
    snprintf(tmp, sizeof(tmp), "%s.tmp.%d", path, (int)getpid());
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    bxe_snap_hdr h = { BXE_SNAP_MAGIC, (uint64_t)m->gg.file_size, (uint32_t)n_ids, _bxe_fnv(ids, n_ids) };
    size_t ssm_b = (size_t)m->n_linear * m->hp.ssm_dt_rank * m->hp.ssm_d_state * m->hp.ssm_d_state * sizeof(float);
    size_t conv_b = (size_t)m->n_linear * 3u * m->hp.ssm_d_inner * 2u * sizeof(float);
    size_t kv_row = (size_t)n_ids * m->kv.slot_stride;
    int ok = (fwrite(&h, sizeof(h), 1, f) == 1) &&
             (fwrite(ids, sizeof(int32_t), (size_t)n_ids, f) == (size_t)n_ids) &&
             (fwrite(m->ssm_state, 1, ssm_b, f) == ssm_b) &&
             (fwrite(m->conv_state, 1, conv_b, f) == conv_b);
    for (int l = 0; ok && l < m->n_full_attn; l++) {
        ok = (fwrite(m->kv.k_data + (size_t)l * m->kv.layer_bytes, 1, kv_row, f) == kv_row) &&
             (fwrite(m->kv.v_data + (size_t)l * m->kv.layer_bytes, 1, kv_row, f) == kv_row);
    }
    fclose(f);
    if (!ok) { unlink(tmp); return -1; }
    return rename(tmp, path);
}

static inline int bxe_prefix_load(bxe_model *m, const char *path, const int32_t *ids, int n_ids) {
    if (!path || !*path || n_ids <= 0 || n_ids >= m->max_ctx) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    bxe_snap_hdr h;
    if (fread(&h, sizeof(h), 1, f) != 1 || h.magic != BXE_SNAP_MAGIC ||
        h.gguf_size != (uint64_t)m->gg.file_size || h.n_ids != (uint32_t)n_ids ||
        h.hash != _bxe_fnv(ids, n_ids)) {
        fclose(f); return -1;
    }
    int32_t *stored = (int32_t *)malloc((size_t)n_ids * sizeof(int32_t));
    if (!stored || fread(stored, sizeof(int32_t), (size_t)n_ids, f) != (size_t)n_ids ||
        memcmp(stored, ids, (size_t)n_ids * sizeof(int32_t)) != 0) {
        free(stored); fclose(f); return -1;
    }
    free(stored);
    size_t ssm_b = (size_t)m->n_linear * m->hp.ssm_dt_rank * m->hp.ssm_d_state * m->hp.ssm_d_state * sizeof(float);
    size_t conv_b = (size_t)m->n_linear * 3u * m->hp.ssm_d_inner * 2u * sizeof(float);
    size_t kv_row = (size_t)n_ids * m->kv.slot_stride;
    int ok = (fread(m->ssm_state, 1, ssm_b, f) == ssm_b) &&
             (fread(m->conv_state, 1, conv_b, f) == conv_b);
    for (int l = 0; ok && l < m->n_full_attn; l++) {
        ok = (fread(m->kv.k_data + (size_t)l * m->kv.layer_bytes, 1, kv_row, f) == kv_row) &&
             (fread(m->kv.v_data + (size_t)l * m->kv.layer_bytes, 1, kv_row, f) == kv_row);
    }
    fclose(f);
    return ok ? 0 : -1;
}

/* Native MTP draft step (blk.40): predicts next draft token from (next_tok_emb, prev_hidden). */
static inline int bxe_mtp_draft_step(bxe_model *m, int32_t next_tok, const float *h_prev, int pos, int32_t *out_tok) {
    if (!m->mtp.present || pos < 0 || pos >= m->max_ctx) return -1;
    int d = (int)m->hp.n_embd;
    float eps = m->hp.rms_eps;
    if (bxe_dequant_row(m->tok_embd, (uint64_t)next_tok, m->gate_buf) != 0) return -1;
    bxe_rmsnorm(m->gate_buf, (const float *)m->mtp.enorm->data, m->gate_buf, d, eps);
    bxe_rmsnorm(h_prev, (const float *)m->mtp.hnorm->data, m->gate_buf + d, d, eps);
    bxe_matvec(m, m->mtp.eh_proj, m->gate_buf, m->x);

    bxe_rmsnorm(m->x, (const float *)m->mtp.layer.attn_norm->data, m->xn, d, eps);
    _bxe_run_full_attn(m, &m->mtp.layer, &m->mtp_kv, pos);
    bxe_rmsnorm(m->x, (const float *)m->mtp.layer.post_norm->data, m->xn, d, eps);
    _bxe_run_moe_ffn(m, -1, &m->mtp.layer, m->xn);
    for (int i = 0; i < d; i++) m->x[i] += m->moe_acc[i];

    bxe_rmsnorm(m->x, (const float *)m->mtp.shared_head_norm->data, m->xn, d, eps);
    bxe_matvec(m, m->output_w, m->xn, m->logits);
    int best = 0;
    float bv = m->logits[0];
    for (uint32_t v = 1; v < m->hp.vocab_size; v++) {
        if (m->logits[v] > bv) { bv = m->logits[v]; best = (int)v; }
    }
    *out_tok = best;
    return 0;
}

static inline int bxe_load_vocab_bin(bxe_model *m, const char *path) {
    if (!m || !path || !*path) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t count = 0;
    if (fread(&count, sizeof(uint32_t), 1, f) != 1 || count == 0 || count > 524288u) {
        fclose(f);
        return -1;
    }
    char **tb = (char **)calloc(count, sizeof(char *));
    uint16_t *tl = (uint16_t *)calloc(count, sizeof(uint16_t));
    if (!tb || !tl) { free(tb); free(tl); fclose(f); return -1; }
    for (uint32_t i = 0; i < count; i++) {
        uint16_t ln = 0;
        if (fread(&ln, sizeof(uint16_t), 1, f) != 1) {
            for (uint32_t j = 0; j < i; j++) free(tb[j]);
            free(tb); free(tl); fclose(f);
            return -1;
        }
        if (ln > 0) {
            tb[i] = (char *)malloc(ln);
            if (!tb[i] || fread(tb[i], 1, ln, f) != ln) {
                for (uint32_t j = 0; j <= i; j++) free(tb[j]);
                free(tb); free(tl); fclose(f);
                return -1;
            }
            tl[i] = ln;
        }
    }
    fclose(f);
    if (m->tok_bytes) {
        for (uint32_t i = 0; i < m->tok_bytes_cap; i++) free(m->tok_bytes[i]);
        free(m->tok_bytes);
        free(m->tok_lens);
    }
    m->tok_bytes = tb;
    m->tok_lens = tl;
    m->tok_bytes_cap = count;
    return 0;
}

static inline void bxe_model_free(bxe_model *m) {
    bxe_cache_free(&m->cache);
    bxe_pool_free(&m->pool);
    bxe_kvq8_free(&m->kv);
    bxe_kvq8_free(&m->mtp_kv);
    free(m->ssm_state);
    free(m->conv_state);
    for (int s = 0; s <= BXE_MTP_MAX_DRAFT; s++) {
        free(m->snap_ssm[s]);
        free(m->snap_conv[s]);
    }
    bxe_head_free(&m->head);
    if (m->tok_bytes) {
        for (uint32_t i = 0; i < m->tok_bytes_cap; i++) free(m->tok_bytes[i]);
        free(m->tok_bytes);
        free(m->tok_lens);
    }
    free(m->h_final);
    free(m->h_norm_last);
    free(m->batch_aq);
    free(m->b_out);
    free(m->cached_tokens);
    free(m->x); free(m->xn); free(m->q_buf); free(m->k_buf); free(m->v_buf);
    free(m->attn_o); free(m->attn_scores); free(m->gate_buf); free(m->dn_qkv_buf); free(m->dn_z_buf);
    free(m->dn_a_buf); free(m->dn_b_buf); free(m->dn_conv_out);
    free(m->router_logits); free(m->moe_acc); free(m->exp_g); free(m->exp_u);
    free(m->exp_h); free(m->exp_d); free(m->logits); free(m->act_q8);
    for (int t = 0; t < BXE_MAX_THREADS; t++) {
        free(m->exp_g_t[t]); free(m->exp_u_t[t]); free(m->exp_h_t[t]); free(m->exp_d_t[t]); free(m->act_q8_t[t]);
    }
    bxe_gpu_free(m->gpu);
    m->gpu = NULL;
    bxe_gguf_close(&m->gg);
    memset(m, 0, sizeof(*m));
}

#endif /* BXE_MODEL_H */
