#ifndef BXE_GGUF_H
#define BXE_GGUF_H

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "bxe_compat.h"

/* GGML tensor type codes used by Qwen3.6-35B-A3B GGUF files */
#define BXE_TYPE_F32   0u
#define BXE_TYPE_F16   1u
#define BXE_TYPE_Q4_0  2u
#define BXE_TYPE_Q8_0  8u
#define BXE_TYPE_Q2_K  10u
#define BXE_TYPE_Q4_K  12u
#define BXE_TYPE_Q6_K  14u
#define BXE_TYPE_RAW_SLAB 24u
#define BXE_TYPE_BF16  30u
#define BXE_TYPE_Q2_0  42u

#define BXE_MAX_LAYERS 64
#define BXE_MAX_KV_KEY 128
#define BXE_MAX_TNAME  128

typedef struct {
    char name[BXE_MAX_TNAME];
    uint32_t n_dims;
    uint64_t ne[4];
    uint32_t type;
    uint64_t offset;
    const uint8_t *data;
    int gpu_handle;
} bxe_tensor;

typedef struct {
    char arch[64];
    char name[128];
    uint32_t block_count;        /* 41 = 40 main + 1 MTP */
    uint32_t main_layers;        /* 40 */
    uint32_t nextn_layers;       /* 1 */
    uint32_t ctx_len;            /* 262144 */
    uint32_t n_embd;             /* 2048 */
    uint32_t n_head;             /* 16 */
    uint32_t n_head_kv;          /* 2 */
    uint32_t head_dim_k;         /* 256 */
    uint32_t head_dim_v;         /* 256 */
    uint32_t full_attn_interval; /* 4 */
    uint32_t rope_dim;           /* 64 */
    int32_t  rope_sections[4];   /* [11, 11, 10, 0] */
    float    rope_freq_base;     /* 1e7 */
    float    rms_eps;            /* 1e-6 */
    uint32_t expert_count;       /* 256 */
    uint32_t expert_used;        /* 8 */
    uint32_t expert_ff;          /* 512 */
    uint32_t shared_ff;          /* 512 */
    uint32_t ssm_conv_k;         /* 4 */
    uint32_t ssm_d_state;        /* 128 */
    uint32_t ssm_n_group;        /* 16 */
    uint32_t ssm_dt_rank;        /* 32 */
    uint32_t ssm_d_inner;        /* 4096 */
    uint32_t bos_id;             /* 248044 */
    uint32_t eos_id;             /* 248046 */
    uint32_t vocab_size;         /* 248320 (from output.weight) */
} bxe_hparams;

/* Uniform per-layer expert container layout (for 4 KiB-aligned O_DIRECT NVMe streaming). */
typedef struct {
    int present;
    uint32_t tg, tu, td;
    uint64_t eb_g, eb_u, eb_d;
    uint64_t stride;
    uint64_t file_off; /* absolute byte offset in GGUF file */
} bxe_slab_info;

typedef struct {
    int fd;
    size_t file_size;
    uint8_t *map;
    bxe_file_map fmap;
    uint32_t version;
    uint64_t data_base;
    uint64_t n_tensors;
    bxe_tensor *tensors;
    bxe_hparams hp;
    bxe_slab_info slabs[BXE_MAX_LAYERS];
    int has_uniform_slabs;
    int has_mixed_slabs;
    uint64_t *mixed_offsets; /* [main_layers * expert_count] relative to layer slab offset */
    uint64_t *mixed_bytes;   /* [main_layers * expert_count] exact packed byte length */
    uint64_t mixed_layer_file_off[BXE_MAX_LAYERS];
} bxe_gguf;

static inline const char *bxe_type_name(uint32_t t) {
    switch (t) {
        case BXE_TYPE_F32:      return "F32";
        case BXE_TYPE_F16:      return "F16";
        case BXE_TYPE_Q4_0:     return "Q4_0";
        case BXE_TYPE_Q8_0:     return "Q8_0";
        case BXE_TYPE_Q2_K:     return "Q2_K";
        case BXE_TYPE_Q4_K:     return "Q4_K";
        case BXE_TYPE_Q6_K:     return "Q6_K";
        case BXE_TYPE_RAW_SLAB: return "SLAB24";
        case BXE_TYPE_BF16:     return "BF16";
        case BXE_TYPE_Q2_0:     return "Q2_0";
        default:                return "OTHER";
    }
}

static inline size_t bxe_val_scalar_size(uint32_t vt) {
    static const uint8_t sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    return (vt < 13u) ? sz[vt] : 0u;
}

static inline int _bxe_need(const uint8_t *p, const uint8_t *end, size_t n) {
    return (size_t)(end - p) >= n;
}

static inline int _bxe_r_u32(const uint8_t **p, const uint8_t *end, uint32_t *out) {
    if (!_bxe_need(*p, end, 4)) return -1;
    memcpy(out, *p, 4);
    *p += 4;
    return 0;
}

static inline int _bxe_r_i32(const uint8_t **p, const uint8_t *end, int32_t *out) {
    if (!_bxe_need(*p, end, 4)) return -1;
    memcpy(out, *p, 4);
    *p += 4;
    return 0;
}

static inline int _bxe_r_f32(const uint8_t **p, const uint8_t *end, float *out) {
    if (!_bxe_need(*p, end, 4)) return -1;
    memcpy(out, *p, 4);
    *p += 4;
    return 0;
}

static inline int _bxe_r_u64(const uint8_t **p, const uint8_t *end, uint64_t *out) {
    if (!_bxe_need(*p, end, 8)) return -1;
    memcpy(out, *p, 8);
    *p += 8;
    return 0;
}

static inline int _bxe_r_str(const uint8_t **p, const uint8_t *end, char *out, size_t cap) {
    uint64_t len = 0;
    if (_bxe_r_u64(p, end, &len) != 0) return -1;
    if (!_bxe_need(*p, end, (size_t)len)) return -1;
    if (out && cap > 0) {
        size_t cp = ((size_t)len < cap - 1) ? (size_t)len : cap - 1;
        memcpy(out, *p, cp);
        out[cp] = '\0';
    }
    *p += len;
    return 0;
}

static inline int _bxe_skip_val(const uint8_t **p, const uint8_t *end, uint32_t vt) {
    size_t s = bxe_val_scalar_size(vt);
    if (s > 0) {
        if (!_bxe_need(*p, end, s)) return -1;
        *p += s;
        return 0;
    }
    if (vt == 8u) return _bxe_r_str(p, end, NULL, 0);
    if (vt == 9u) {
        uint32_t at = 0;
        uint64_t an = 0;
        if (_bxe_r_u32(p, end, &at) != 0 || _bxe_r_u64(p, end, &an) != 0) return -1;
        size_t asz = bxe_val_scalar_size(at);
        if (asz > 0) {
            if (an > (uint64_t)(end - *p) / asz) return -1;
            *p += (size_t)an * asz;
            return 0;
        }
        for (uint64_t i = 0; i < an; i++) {
            if (_bxe_skip_val(p, end, at) != 0) return -1;
        }
        return 0;
    }
    return -1;
}

static inline const bxe_tensor *bxe_gguf_find(const bxe_gguf *g, const char *name) {
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        if (strcmp(g->tensors[i].name, name) == 0) return &g->tensors[i];
    }
    return NULL;
}

static inline int bxe_gguf_open(bxe_gguf *g, const char *path) {
    memset(g, 0, sizeof(*g));
    g->fd = -1;
    if (bxe_mmap_readonly(path, &g->fmap) != 0) {
        fprintf(stderr, "[baymax_engine] mmap(%s) failed\n", path);
        return -1;
    }
    g->fd = g->fmap.fd;
    g->file_size = g->fmap.size;
    g->map = g->fmap.map;

    const uint8_t *p = g->map;
    const uint8_t *end = g->map + g->file_size;
    if (!_bxe_need(p, end, 24) || memcmp(p, "GGUF", 4) != 0) {
        fprintf(stderr, "[baymax_engine] invalid GGUF magic in %s\n", path);
        goto fail;
    }
    p += 4;
    if (_bxe_r_u32(&p, end, &g->version) != 0 || g->version < 2u || g->version > 3u) {
        fprintf(stderr, "[baymax_engine] unsupported GGUF version %u\n", g->version);
        goto fail;
    }
    uint64_t n_kv = 0;
    if (_bxe_r_u64(&p, end, &g->n_tensors) != 0 || _bxe_r_u64(&p, end, &n_kv) != 0) goto fail;

    g->hp.rms_eps = 1e-6f;
    g->hp.rope_freq_base = 10000000.0f;
    g->hp.full_attn_interval = 4;
    uint64_t alignment = 32;
    uint32_t *slab_types = NULL;  uint64_t n_slab_types = 0;
    uint64_t *slab_bytes = NULL;  uint64_t n_slab_bytes = 0;
    uint64_t *slab_stride = NULL; uint64_t n_slab_stride = 0;
    uint64_t *mix_off = NULL;     uint64_t n_mix_off = 0;
    uint64_t *mix_bytes = NULL;   uint64_t n_mix_bytes = 0;

    char key[BXE_MAX_KV_KEY];
    for (uint64_t i = 0; i < n_kv; i++) {
        uint32_t vt = 0;
        if (_bxe_r_str(&p, end, key, sizeof(key)) != 0 || _bxe_r_u32(&p, end, &vt) != 0) goto fail;
        if (strcmp(key, "general.alignment") == 0 && vt == 4u) {
            uint32_t a = 32;
            if (_bxe_r_u32(&p, end, &a) != 0) goto fail;
            if (a >= 1) alignment = a;
        } else if (strcmp(key, "general.architecture") == 0 && vt == 8u) {
            if (_bxe_r_str(&p, end, g->hp.arch, sizeof(g->hp.arch)) != 0) goto fail;
        } else if (strcmp(key, "general.name") == 0 && vt == 8u) {
            if (_bxe_r_str(&p, end, g->hp.name, sizeof(g->hp.name)) != 0) goto fail;
        } else if (strcmp(key, "qwen35moe.block_count") == 0 && vt == 4u) {
            if (_bxe_r_u32(&p, end, &g->hp.block_count) != 0) goto fail;
        } else if (strcmp(key, "qwen35moe.nextn_predict_layers") == 0 && vt == 4u) {
            if (_bxe_r_u32(&p, end, &g->hp.nextn_layers) != 0) goto fail;
        } else if (strcmp(key, "qwen35moe.context_length") == 0 && vt == 4u) {
            if (_bxe_r_u32(&p, end, &g->hp.ctx_len) != 0) goto fail;
        } else if (strcmp(key, "qwen35moe.embedding_length") == 0 && vt == 4u) {
            if (_bxe_r_u32(&p, end, &g->hp.n_embd) != 0) goto fail;
        } else if (strcmp(key, "qwen35moe.attention.head_count") == 0 && vt == 4u) {
            if (_bxe_r_u32(&p, end, &g->hp.n_head) != 0) goto fail;
        } else if (strcmp(key, "qwen35moe.attention.head_count_kv") == 0 && vt == 4u) {
            if (_bxe_r_u32(&p, end, &g->hp.n_head_kv) != 0) goto fail;
        } else if (strcmp(key, "qwen35moe.attention.key_length") == 0 && vt == 4u) {
            if (_bxe_r_u32(&p, end, &g->hp.head_dim_k) != 0) goto fail;
        } else if (strcmp(key, "qwen35moe.attention.value_length") == 0 && vt == 4u) {
            if (_bxe_r_u32(&p, end, &g->hp.head_dim_v) != 0) goto fail;
        } else if (strcmp(key, "qwen35moe.full_attention_interval") == 0 && vt == 4u) {
            if (_bxe_r_u32(&p, end, &g->hp.full_attn_interval) != 0) goto fail;
        } else if (strcmp(key, "qwen35moe.rope.dimension_count") == 0 && vt == 4u) {
            if (_bxe_r_u32(&p, end, &g->hp.rope_dim) != 0) goto fail;
        } else if (strcmp(key, "qwen35moe.rope.freq_base") == 0 && vt == 6u) {
            if (_bxe_r_f32(&p, end, &g->hp.rope_freq_base) != 0) goto fail;
        } else if (strcmp(key, "qwen35moe.attention.layer_norm_rms_epsilon") == 0 && vt == 6u) {
            if (_bxe_r_f32(&p, end, &g->hp.rms_eps) != 0) goto fail;
        } else if (strcmp(key, "qwen35moe.rope.dimension_sections") == 0 && vt == 9u) {
            uint32_t at = 0;
            uint64_t an = 0;
            if (_bxe_r_u32(&p, end, &at) != 0 || _bxe_r_u64(&p, end, &an) != 0 || at != 5u) goto fail;
            for (uint64_t j = 0; j < an; j++) {
                int32_t v = 0;
                if (_bxe_r_i32(&p, end, &v) != 0) goto fail;
                if (j < 4) g->hp.rope_sections[j] = v;
            }
        } else if (strcmp(key, "qwen35moe.expert_count") == 0 && vt == 4u) {
            if (_bxe_r_u32(&p, end, &g->hp.expert_count) != 0) goto fail;
        } else if (strcmp(key, "qwen35moe.expert_used_count") == 0 && vt == 4u) {
            if (_bxe_r_u32(&p, end, &g->hp.expert_used) != 0) goto fail;
        } else if (strcmp(key, "qwen35moe.expert_feed_forward_length") == 0 && vt == 4u) {
            if (_bxe_r_u32(&p, end, &g->hp.expert_ff) != 0) goto fail;
        } else if (strcmp(key, "qwen35moe.expert_shared_feed_forward_length") == 0 && vt == 4u) {
            if (_bxe_r_u32(&p, end, &g->hp.shared_ff) != 0) goto fail;
        } else if (strcmp(key, "qwen35moe.ssm.conv_kernel") == 0 && vt == 4u) {
            if (_bxe_r_u32(&p, end, &g->hp.ssm_conv_k) != 0) goto fail;
        } else if (strcmp(key, "qwen35moe.ssm.state_size") == 0 && vt == 4u) {
            if (_bxe_r_u32(&p, end, &g->hp.ssm_d_state) != 0) goto fail;
        } else if (strcmp(key, "qwen35moe.ssm.group_count") == 0 && vt == 4u) {
            if (_bxe_r_u32(&p, end, &g->hp.ssm_n_group) != 0) goto fail;
        } else if (strcmp(key, "qwen35moe.ssm.time_step_rank") == 0 && vt == 4u) {
            if (_bxe_r_u32(&p, end, &g->hp.ssm_dt_rank) != 0) goto fail;
        } else if (strcmp(key, "qwen35moe.ssm.inner_size") == 0 && vt == 4u) {
            if (_bxe_r_u32(&p, end, &g->hp.ssm_d_inner) != 0) goto fail;
        } else if (strcmp(key, "tokenizer.ggml.bos_token_id") == 0 && vt == 4u) {
            if (_bxe_r_u32(&p, end, &g->hp.bos_id) != 0) goto fail;
        } else if (strcmp(key, "tokenizer.ggml.eos_token_id") == 0 && vt == 4u) {
            if (_bxe_r_u32(&p, end, &g->hp.eos_id) != 0) goto fail;
        } else if (strcmp(key, "colibri.layout") == 0 && vt == 8u) {
            char layout[64];
            if (_bxe_r_str(&p, end, layout, sizeof(layout)) != 0) goto fail;
            if (strcmp(layout, "expert-mixed-v1") == 0) g->has_mixed_slabs = 1;
        } else if (strcmp(key, "colibri.expert_types") == 0 && vt == 9u) {
            uint32_t at = 0;
            if (_bxe_r_u32(&p, end, &at) != 0 || _bxe_r_u64(&p, end, &n_slab_types) != 0 || at != 4u) goto fail;
            if (n_slab_types > (uint64_t)(end - p) / 4u) goto fail;
            slab_types = (uint32_t *)malloc((size_t)n_slab_types * 4u);
            if (!slab_types) goto fail;
            memcpy(slab_types, p, (size_t)n_slab_types * 4u);
            p += (size_t)n_slab_types * 4u;
        } else if (strcmp(key, "colibri.expert_bytes") == 0 && vt == 9u) {
            uint32_t at = 0;
            if (_bxe_r_u32(&p, end, &at) != 0 || _bxe_r_u64(&p, end, &n_slab_bytes) != 0 || at != 10u) goto fail;
            if (n_slab_bytes > (uint64_t)(end - p) / 8u) goto fail;
            slab_bytes = (uint64_t *)malloc((size_t)n_slab_bytes * 8u);
            if (!slab_bytes) goto fail;
            memcpy(slab_bytes, p, (size_t)n_slab_bytes * 8u);
            p += (size_t)n_slab_bytes * 8u;
        } else if (strcmp(key, "colibri.expert_stride") == 0 && vt == 9u) {
            uint32_t at = 0;
            if (_bxe_r_u32(&p, end, &at) != 0 || _bxe_r_u64(&p, end, &n_slab_stride) != 0 || at != 10u) goto fail;
            if (n_slab_stride > (uint64_t)(end - p) / 8u) goto fail;
            slab_stride = (uint64_t *)malloc((size_t)n_slab_stride * 8u);
            if (!slab_stride) goto fail;
            memcpy(slab_stride, p, (size_t)n_slab_stride * 8u);
            p += (size_t)n_slab_stride * 8u;
        } else if (strcmp(key, "colibri.mixed_offsets") == 0 && vt == 9u) {
            uint32_t at = 0;
            if (_bxe_r_u32(&p, end, &at) != 0 || _bxe_r_u64(&p, end, &n_mix_off) != 0 || at != 10u) goto fail;
            if (n_mix_off > (uint64_t)(end - p) / 8u) goto fail;
            mix_off = (uint64_t *)malloc((size_t)n_mix_off * 8u);
            if (!mix_off) goto fail;
            memcpy(mix_off, p, (size_t)n_mix_off * 8u);
            p += (size_t)n_mix_off * 8u;
        } else if (strcmp(key, "colibri.mixed_bytes") == 0 && vt == 9u) {
            uint32_t at = 0;
            if (_bxe_r_u32(&p, end, &at) != 0 || _bxe_r_u64(&p, end, &n_mix_bytes) != 0 || at != 10u) goto fail;
            if (n_mix_bytes > (uint64_t)(end - p) / 8u) goto fail;
            mix_bytes = (uint64_t *)malloc((size_t)n_mix_bytes * 8u);
            if (!mix_bytes) goto fail;
            memcpy(mix_bytes, p, (size_t)n_mix_bytes * 8u);
            p += (size_t)n_mix_bytes * 8u;
        } else {
            if (_bxe_skip_val(&p, end, vt) != 0) goto fail;
        }
    }

    g->hp.main_layers = (g->hp.block_count > g->hp.nextn_layers)
                            ? (g->hp.block_count - g->hp.nextn_layers)
                            : g->hp.block_count;

    g->tensors = (bxe_tensor *)calloc((size_t)g->n_tensors, sizeof(bxe_tensor));
    if (!g->tensors) goto fail;

    for (uint64_t i = 0; i < g->n_tensors; i++) {
        bxe_tensor *t = &g->tensors[i];
        if (_bxe_r_str(&p, end, t->name, sizeof(t->name)) != 0) goto fail;
        if (_bxe_r_u32(&p, end, &t->n_dims) != 0 || t->n_dims > 4u) goto fail;
        for (uint32_t d = 0; d < 4u; d++) {
            t->ne[d] = 1;
            if (d < t->n_dims && _bxe_r_u64(&p, end, &t->ne[d]) != 0) goto fail;
        }
        if (_bxe_r_u32(&p, end, &t->type) != 0 || _bxe_r_u64(&p, end, &t->offset) != 0) goto fail;
        t->gpu_handle = -1;
    }

    uint64_t header_end = (uint64_t)(p - g->map);
    g->data_base = (header_end + alignment - 1ULL) & ~(alignment - 1ULL);
    if (g->data_base > g->file_size) goto fail;

    for (uint64_t i = 0; i < g->n_tensors; i++) {
        if (g->data_base + g->tensors[i].offset > g->file_size) goto fail;
        g->tensors[i].data = g->map + g->data_base + g->tensors[i].offset;
    }

    const bxe_tensor *out_w = bxe_gguf_find(g, "output.weight");
    if (out_w && out_w->n_dims >= 2) g->hp.vocab_size = (uint32_t)out_w->ne[1];

    if (!g->has_mixed_slabs && slab_types && slab_bytes && slab_stride &&
        n_slab_stride >= g->hp.main_layers &&
        n_slab_types >= (uint64_t)g->hp.main_layers * 3u &&
        n_slab_bytes >= (uint64_t)g->hp.main_layers * 3u &&
        g->hp.main_layers <= BXE_MAX_LAYERS) {
        int all_ok = 1;
        for (uint32_t l = 0; l < g->hp.main_layers; l++) {
            char nm[64];
            snprintf(nm, sizeof(nm), "blk.%u.ffn_exps_colibri", l);
            const bxe_tensor *st = bxe_gguf_find(g, nm);
            if (!st) { all_ok = 0; break; }
            bxe_slab_info *si = &g->slabs[l];
            si->present = 1;
            si->tg = slab_types[3u * l + 0];
            si->tu = slab_types[3u * l + 1];
            si->td = slab_types[3u * l + 2];
            si->eb_g = slab_bytes[3u * l + 0];
            si->eb_u = slab_bytes[3u * l + 1];
            si->eb_d = slab_bytes[3u * l + 2];
            si->stride = slab_stride[l];
            si->file_off = g->data_base + st->offset;
        }
        g->has_uniform_slabs = all_ok;
    } else if (g->has_mixed_slabs && mix_off && mix_bytes &&
               g->hp.main_layers <= BXE_MAX_LAYERS &&
               n_mix_off >= (uint64_t)g->hp.main_layers * g->hp.expert_count &&
               n_mix_bytes >= (uint64_t)g->hp.main_layers * g->hp.expert_count) {
        int all_ok = 1;
        for (uint32_t l = 0; l < g->hp.main_layers; l++) {
            char nm[64];
            snprintf(nm, sizeof(nm), "blk.%u.ffn_exps_colibri", l);
            const bxe_tensor *st = bxe_gguf_find(g, nm);
            if (!st) { all_ok = 0; break; }
            g->mixed_layer_file_off[l] = g->data_base + st->offset;
        }
        if (all_ok) {
            g->mixed_offsets = mix_off; mix_off = NULL;
            g->mixed_bytes = mix_bytes; mix_bytes = NULL;
        } else {
            g->has_mixed_slabs = 0;
        }
    }
    free(mix_off);
    free(mix_bytes);
    free(slab_types);
    free(slab_bytes);
    free(slab_stride);
    return 0;

fail:
    free(mix_off);
    free(mix_bytes);
    free(slab_types);
    free(slab_bytes);
    free(slab_stride);
    if (g->tensors) free(g->tensors);
    bxe_munmap_readonly(&g->fmap);
    memset(g, 0, sizeof(*g));
    g->fd = -1;
    return -1;
}

static inline void bxe_gguf_close(bxe_gguf *g) {
    free(g->mixed_offsets);
    free(g->mixed_bytes);
    if (g->tensors) free(g->tensors);
    bxe_munmap_readonly(&g->fmap);
    memset(g, 0, sizeof(*g));
    g->fd = -1;
}

#endif /* BXE_GGUF_H */
