/* baymax_engine -- 100% clean-room C11 inference engine for Qwen3.6-35B-A3B MoE.
 *
 * Modes:
 *   --inspect <model.gguf> [--ram-gb 12.5] [--ctx 65536]
 *   --self-test                  (tiny synthetic CPU smoke test; <50ms, <5 MiB RAM)
 *   --model <model.gguf> --serve-stdio [--ram-gb 12.5] [--ctx 65536] [--scalar-ref]
 *   --model <model.gguf> --serve-http [--host 127.0.0.1] [--port 8000]
 */
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "bxe_cache.h"
#include "bxe_gbnf.h"
#include "bxe_gguf.h"
#include "bxe_kv_q8.h"
#include "bxe_model.h"
#include "bxe_pool.h"
#include "bxe_quants.h"
#include "bxe_server.h"

static uint64_t read_mem_avail_bytes(void) {
    return bxe_read_mem_avail_bytes();
}

static int is_expert_slab_name(const char *name) {
    return strstr(name, ".ffn_exps_") != NULL;
}

static int is_mtp_layer_name(const char *name, uint32_t main_layers) {
    if (strncmp(name, "blk.", 4) != 0) return 0;
    char *end = NULL;
    unsigned long idx = strtoul(name + 4, &end, 10);
    return end != name + 4 && *end == '.' && idx >= main_layers;
}

static int cmd_inspect(const char *path, double ram_cap_gib, uint32_t ctx_tokens) {
    bxe_gguf g;
    if (bxe_gguf_open(&g, path) != 0) return 1;
    const bxe_hparams *hp = &g.hp;

    uint64_t dense_bytes = 0, mtp_bytes = 0, expert_slab_bytes = 0;
    uint32_t aligned_4k_slabs = 0, total_slabs = 0;
    uint64_t min_exp_b = UINT64_MAX, max_exp_b = 0;
    uint64_t type_counts[32] = {0};

    for (uint64_t i = 0; i < g.n_tensors; i++) {
        const bxe_tensor *t = &g.tensors[i];
        if (t->type < 32u) type_counts[t->type]++;
        uint64_t bytes = (t->type == BXE_TYPE_RAW_SLAB)
                             ? (t->ne[0] * t->ne[1])
                             : ((uint64_t)bxe_row_bytes(t->type, t->ne[0]) * t->ne[1] * t->ne[2] * t->ne[3]);
        if (is_expert_slab_name(t->name)) {
            expert_slab_bytes += bytes;
            total_slabs++;
            if (((g.data_base + t->offset) & 4095ULL) == 0 &&
                (t->ne[1] == 1 || (t->ne[0] & 4095ULL) == 0)) aligned_4k_slabs++;
            if (t->ne[1] > 1) {
                if (t->ne[0] < min_exp_b) min_exp_b = t->ne[0];
                if (t->ne[0] > max_exp_b) max_exp_b = t->ne[0];
            }
        } else if (is_mtp_layer_name(t->name, hp->main_layers)) {
            mtp_bytes += bytes;
        } else {
            dense_bytes += bytes;
        }
    }

    const double gib = 1024.0 * 1024.0 * 1024.0;
    uint64_t avail_b = read_mem_avail_bytes();
    double eff_cap_gib = ram_cap_gib;
    if (avail_b > 0) {
        double safe = (double)avail_b / gib - 0.8;
        if (safe < eff_cap_gib && safe > 2.0) eff_cap_gib = safe;
    }
    uint32_t n_full_attn = hp->full_attn_interval ? (hp->main_layers / hp->full_attn_interval) : 0;
    uint32_t n_linear = hp->main_layers - n_full_attn;
    double kv_bytes = (double)n_full_attn * (double)ctx_tokens * 2.0 * (double)hp->n_head_kv *
                      (double)(hp->head_dim_k + 4u);
    double ssm_state_bytes = (double)n_linear * (double)hp->ssm_dt_rank *
                             (double)hp->ssm_d_state * (double)hp->ssm_d_state * 4.0;
    double fixed_bytes = (double)dense_bytes + (double)mtp_bytes + kv_bytes + ssm_state_bytes + 160.0 * 1024.0 * 1024.0;
    double exp_pool_bytes = (eff_cap_gib * gib > fixed_bytes) ? (eff_cap_gib * gib - fixed_bytes) : 0.0;
    double avg_exp = (min_exp_b != UINT64_MAX && max_exp_b > 0)
                         ? 0.5 * (double)(min_exp_b + max_exp_b)
                         : (double)expert_slab_bytes / (double)(hp->main_layers * hp->expert_count + 1u);
    uint64_t est_slots = (avg_exp > 0.0) ? (uint64_t)(exp_pool_bytes / avg_exp) : 0;
    uint64_t total_experts = (uint64_t)hp->main_layers * (uint64_t)hp->expert_count;

    printf("baymax_engine (clean-room C11) GGUF inspection\n");
    printf("  file       : %s (%.3f GiB, GGUF v%u, %" PRIu64 " tensors)\n",
           path, (double)g.file_size / gib, g.version, g.n_tensors);
    printf("  model      : %s [%s]\n", hp->name[0] ? hp->name : "(unnamed)", hp->arch);
    printf("  layers     : %u main (%u DeltaNet + %u FullAttn) + %u MTP | embd=%u | vocab=%u\n",
           hp->main_layers, n_linear, n_full_attn, hp->nextn_layers, hp->n_embd, hp->vocab_size);
    printf("  slabs      : uniform=%d mixed=%d total=%u (4K-aligned=%u)\n",
           g.has_uniform_slabs, g.has_mixed_slabs, total_slabs, aligned_4k_slabs);
    printf("  types      :");
    for (uint32_t t = 0; t < 32u; t++) if (type_counts[t]) printf(" %s=%" PRIu64, bxe_type_name(t), type_counts[t]);
    printf("\n  bytes      : dense=%.2f GiB | mtp=%.2f GiB | experts=%.2f GiB\n",
           (double)dense_bytes / gib, (double)mtp_bytes / gib, (double)expert_slab_bytes / gib);
    printf("  ram plan   : cap=%.2f GiB (avail=%.2f GiB) | Q8_KV(%u)=%.2f GiB | ssm=%.1f MiB | pool=%.2f GiB (~%" PRIu64 "/%" PRIu64 ")\n",
           eff_cap_gib, (double)avail_b / gib, ctx_tokens, kv_bytes / gib,
           ssm_state_bytes / (1024.0 * 1024.0), exp_pool_bytes / gib, est_slots, total_experts);
    bxe_gguf_close(&g);
    return 0;
}

/* Lightweight synthetic CPU smoke test (zero model load, <5 MiB RAM, <50ms). */
static void _st_pool_fn(int tid, int nth, void *p) {
    (void)nth;
    atomic_int *sum = (atomic_int *)p;
    atomic_fetch_add_explicit(sum, tid + 1, memory_order_relaxed);
}

static int cmd_self_test(void) {
    int fail = 0;

    /* 1. Q8_0 / Q4_K / Q6_K SIMD vs exact scalar dot parity on quantized activations (<1e-3 exact math) */
    float x[256], xq[256];
    bxe_act_q8 aq[8];
    for (int i = 0; i < 256; i++) x[i] = sinf((float)i * 0.13f) * 0.5f;
    bxe_quant_act_q8(x, 256, aq);
    for (int b = 0; b < 8; b++)
        for (int i = 0; i < 32; i++) xq[b * 32 + i] = aq[b].d * (float)aq[b].q[i];

    uint8_t q8blk[8 * 34];
    for (int b = 0; b < 8; b++) {
        uint16_t dh = 0x3800; /* 0.5f in FP16 */
        memcpy(q8blk + b * 34, &dh, 2);
        for (int i = 0; i < 32; i++) q8blk[b * 34 + 2 + i] = (int8_t)((b * 7 + i * 3) % 63 - 31);
    }
    float ds8 = bxe_dot_row_scalar(BXE_TYPE_Q8_0, q8blk,
#if defined(__AVX2__) || defined(__ARM_NEON)
                                   xq,
#else
                                   x,
#endif
                                   256);
    float dv8 = bxe_dot_row_q8act(BXE_TYPE_Q8_0, q8blk, x, aq, 256);
    if (fabsf(ds8 - dv8) > 1e-3f) {
        fprintf(stderr, "[self-test] FAIL Q8_0 exact scalar=%.6f vec=%.6f\n", ds8, dv8);
        fail++;
    }

    uint8_t q4blk[144];
    memset(q4blk, 0x35, sizeof(q4blk));
    uint16_t d4 = 0x3000, dm4 = 0x2800;
    memcpy(q4blk, &d4, 2);
    memcpy(q4blk + 2, &dm4, 2);
    float ds4 = bxe_dot_row_scalar(BXE_TYPE_Q4_K, q4blk,
#ifdef __AVX2__
                                   xq,
#else
                                   x,
#endif
                                   256);
    float dv4 = bxe_dot_row_q8act(BXE_TYPE_Q4_K, q4blk, x, aq, 256);
    if (fabsf(ds4 - dv4) > 1e-3f) {
        fprintf(stderr, "[self-test] FAIL Q4_K exact scalar=%.6f vec=%.6f\n", ds4, dv4);
        fail++;
    }

    uint8_t q6blk[210];
    memset(q6blk, 0x24, sizeof(q6blk));
    memset(q6blk + 192, 3, 16);
    uint16_t d6 = 0x2C00;
    memcpy(q6blk + 208, &d6, 2);
    float ds6 = bxe_dot_row_scalar(BXE_TYPE_Q6_K, q6blk,
#ifdef __AVX2__
                                   xq,
#else
                                   x,
#endif
                                   256);
    float dv6 = bxe_dot_row_q8act(BXE_TYPE_Q6_K, q6blk, x, aq, 256);
    if (fabsf(ds6 - dv6) > 1e-3f) {
        fprintf(stderr, "[self-test] FAIL Q6_K exact scalar=%.6f vec=%.6f\n", ds6, dv6);
        fail++;
    }

    /* 2. Q8 KV cache roundtrip */
    bxe_kv_q8 kv;
    if (bxe_kvq8_init(&kv, 1, 2, 256, 8) != 0) { fprintf(stderr, "[self-test] FAIL kv init\n"); fail++; }
    else {
        float k[512], v[512], out[256];
        for (int i = 0; i < 512; i++) { k[i] = cosf((float)i * 0.05f); v[i] = sinf((float)i * 0.07f); }
        bxe_kvq8_store(&kv, 0, 0, k, v);
        float dot_ref = 0.0f;
        for (int i = 0; i < 256; i++) dot_ref += k[i] * k[i];
        float dot_kv = bxe_kvq8_dot_row(k, bxe_kvq8_ptr(&kv, 0, 0, 0, 0), 256);
        memset(out, 0, sizeof(out));
        bxe_kvq8_axpy_row(1.0f, bxe_kvq8_ptr(&kv, 1, 0, 0, 0), 256, out);
        if (fabsf(dot_ref - dot_kv) > 1.5f || fabsf(out[10] - v[10]) > 0.03f) {
            fprintf(stderr, "[self-test] FAIL kv dot ref=%.3f got=%.3f\n", dot_ref, dot_kv);
            fail++;
        }
        bxe_kvq8_free(&kv);
    }

    /* 3. Tool-call XML DFA state machine */
    bxe_tool_dfa dfa;
    bxe_tdfa_init(&dfa, 1);
    const char *seq = "plan</think><tool_call>\n<function=read_file>\n<parameter=path>\nREADME.md</parameter>\n</function>\n</tool_call>";
    for (const char *p = seq; *p; p++) {
        if (!bxe_tdfa_allow_byte(&dfa, (unsigned char)*p)) {
            fprintf(stderr, "[self-test] FAIL gbnf rejected '%c' in state %d\n", *p, (int)dfa.st);
            fail++;
            break;
        }
        bxe_tdfa_step(&dfa, (unsigned char)*p);
    }
    if (dfa.st != BXE_TG_PROSE) { fprintf(stderr, "[self-test] FAIL gbnf end state=%d\n", (int)dfa.st); fail++; }

    /* 4. P-core pool wakeup & sleep */
    int cpus[2] = {0, 2};
    bxe_pool pool;
    if (bxe_pool_init(&pool, cpus, 2) == 0) {
        atomic_int sum = 0;
        bxe_pool_set_idle(&pool, 0);
        bxe_pool_run(&pool, 2, _st_pool_fn, &sum);
        bxe_pool_set_idle(&pool, 1);
        if (atomic_load(&sum) != 3) { fprintf(stderr, "[self-test] FAIL pool sum=%d\n", atomic_load(&sum)); fail++; }
        bxe_pool_free(&pool);
    } else {
        fprintf(stderr, "[self-test] FAIL pool init\n");
        fail++;
    }

    /* 5. Partial RoPE norm preservation */
    float rv[64];
    for (int i = 0; i < 64; i++) rv[i] = cosf((float)i * 0.2f);
    double n0 = 0.0, n1 = 0.0;
    for (int i = 0; i < 64; i++) n0 += (double)rv[i] * (double)rv[i];
    bxe_rope_partial(rv, 256, 64, 42, 10000000.0f);
    for (int i = 0; i < 64; i++) n1 += (double)rv[i] * (double)rv[i];
    if (fabs(n0 - n1) > 1e-4) { fprintf(stderr, "[self-test] FAIL rope norm %.6f vs %.6f\n", n0, n1); fail++; }

    /* 6. Q2_0 & Q2_K SIMD vs exact scalar dot parity (for ram12 mixed-slab support) */
    uint8_t q20[4 * 18];
    memset(q20, 0x93, sizeof(q20));
    for (int b = 0; b < 4; b++) { uint16_t dh = 0x3400; memcpy(q20 + b * 18, &dh, 2); }
    float s20 = bxe_dot_row_scalar(BXE_TYPE_Q2_0, q20, xq, 256);
    float v20 = bxe_dot_row_q8act(BXE_TYPE_Q2_0, q20, x, aq, 256);
    if (fabsf(s20 - v20) > 1e-3f) { fprintf(stderr, "[self-test] FAIL Q2_0 %.6f vs %.6f\n", s20, v20); fail++; }

    uint8_t q2k[84];
    memset(q2k, 0x55, sizeof(q2k));
    memset(q2k, 0x23, 16);
    { uint16_t dh = 0x3000, dmh = 0x2800; memcpy(q2k + 80, &dh, 2); memcpy(q2k + 82, &dmh, 2); }
    float s2k = bxe_dot_row_scalar(BXE_TYPE_Q2_K, q2k,
#ifdef __AVX2__
                                   xq,
#else
                                   x,
#endif
                                   256);
    float v2k = bxe_dot_row_q8act(BXE_TYPE_Q2_K, q2k, x, aq, 256);
    if (fabsf(s2k - v2k) > 1e-3f) { fprintf(stderr, "[self-test] FAIL Q2_K %.6f vs %.6f\n", s2k, v2k); fail++; }

    /* 7. BMHD v1 decision head evaluation (synthetic 2-class, dim=4) */
    {
        float W[8] = {1, 0, 0, 0,  0, 1, 0, 0};
        bxe_decision_head hd;
        memset(&hd, 0, sizeof(hd));
        hd.loaded = 1; hd.hidden_dim = 4; hd.n_heads = 1;
        strncpy(hd.heads[0].name, "route", 31);
        hd.heads[0].n_classes = 2;
        hd.heads[0].temperature = 1.0f;
        hd.heads[0].q_hat = 0.6f;
        strncpy(hd.heads[0].labels[0], "chat", 31);
        strncpy(hd.heads[0].labels[1], "tool", 31);
        hd.heads[0].W = W;
        float hv[4] = {0.1f, 3.0f, 0.0f, 0.0f};
        char jbuf[256];
        bxe_head_eval_json(&hd, hv, jbuf, sizeof(jbuf));
        if (!strstr(jbuf, "\"label\":\"tool\"") || !strstr(jbuf, "\"accept\":true")) {
            fprintf(stderr, "[self-test] FAIL head json=%s\n", jbuf);
            fail++;
        }
    }

    /* 8. Batch-tiled matmul helper parity (n_tok=4 F32) */
    {
        float w[8 * 32], xb[4 * 32], ob[4 * 8];
        for (int i = 0; i < 8 * 32; i++) w[i] = sinf((float)i * 0.1f);
        for (int i = 0; i < 4 * 32; i++) xb[i] = cosf((float)i * 0.07f);
        bxe_matmul_batch_raw(NULL, BXE_TYPE_F32, (const uint8_t *)w, 8, 32, xb, 32, NULL, 4, 1, ob, 8);
        float ref = bxe_dot_row_scalar(BXE_TYPE_F32, (const uint8_t *)(w + 3 * 32), xb + 2 * 32, 32);
        if (fabsf(ob[2 * 8 + 3] - ref) > 1e-5f) {
            fprintf(stderr, "[self-test] FAIL batch_mm %.6f vs %.6f\n", ob[2 * 8 + 3], ref);
            fail++;
        }
    }

    /* 9. 4-row SIMD bxe_dot4_rows_q8act parity across Q8_0/Q2_0/Q2_K/Q4_K/Q6_K */
    {
        uint8_t blk8[4 * 8 * 34], blk20[4 * 4 * 18], blk2k[4 * 84], blk4k[4 * 144], blk6k[4 * 210];
        for (int i = 0; i < (int)sizeof(blk8); i++) blk8[i] = (uint8_t)((i * 37 + 11) & 0xFF);
        for (int i = 0; i < (int)sizeof(blk20); i++) blk20[i] = (uint8_t)((i * 53 + 7) & 0xFF);
        for (int i = 0; i < (int)sizeof(blk2k); i++) blk2k[i] = (uint8_t)((i * 29 + 3) & 0xFF);
        for (int i = 0; i < (int)sizeof(blk4k); i++) blk4k[i] = (uint8_t)((i * 41 + 19) & 0xFF);
        for (int i = 0; i < (int)sizeof(blk6k); i++) blk6k[i] = (uint8_t)((i * 61 + 5) & 0xFF);
        for (int r = 0; r < 4; r++) {
            uint16_t d = 0x2C00, dm = 0x2800;
            for (int b = 0; b < 8; b++) memcpy(blk8 + (r * 8 + b) * 34, &d, 2);
            for (int b = 0; b < 4; b++) memcpy(blk20 + (r * 4 + b) * 18, &d, 2);
            memcpy(blk2k + r * 84 + 80, &d, 2); memcpy(blk2k + r * 84 + 82, &dm, 2);
            memcpy(blk4k + r * 144, &d, 2); memcpy(blk4k + r * 144 + 2, &dm, 2);
            memcpy(blk6k + r * 210 + 208, &d, 2);
        }
        const struct { const char *nm; uint32_t t; const uint8_t *p; size_t rb; } cases[5] = {
            {"Q8_0", BXE_TYPE_Q8_0, blk8, 8 * 34},
            {"Q2_0", BXE_TYPE_Q2_0, blk20, 4 * 18},
            {"Q2_K", BXE_TYPE_Q2_K, blk2k, 84},
            {"Q4_K", BXE_TYPE_Q4_K, blk4k, 144},
            {"Q6_K", BXE_TYPE_Q6_K, blk6k, 210},
        };
        for (int c = 0; c < 5; c++) {
            float o4[4];
            bxe_dot4_rows_q8act(cases[c].t, cases[c].p, cases[c].rb, x, aq, 256, o4);
            for (int r = 0; r < 4; r++) {
                float sr = bxe_dot_row_scalar(cases[c].t, cases[c].p + (size_t)r * cases[c].rb,
#ifdef __AVX2__
                                              xq,
#else
                                              x,
#endif
                                              256);
                if (fabsf(o4[r] - sr) > 5e-3f) {
                    fprintf(stderr, "[self-test] FAIL dot4 %s row=%d vec=%.6f scalar=%.6f\n", cases[c].nm, r, o4[r], sr);
                    fail++;
                }
            }
        }
    }

    /* 10. Optional GPU backend smoke check (runs only when CUDA=1 or METAL=1 build detects a GPU) */
    if (bxe_gpu_available()) {
        bxe_gpu_ctx *gctx = bxe_gpu_init(0, 0.5);
        if (!gctx) { fprintf(stderr, "[self-test] FAIL gpu init\n"); fail++; }
        else {
            float gf32[4 * 32], go[4];
            for (int i = 0; i < 4 * 32; i++) gf32[i] = sinf((float)i * 0.09f);
            int h = bxe_gpu_register_weight(gctx, gf32, sizeof(gf32), BXE_TYPE_F32, 4, 32);
            if (h < 0 || bxe_gpu_matvec(gctx, h, x, go, 1) != 0) {
                fprintf(stderr, "[self-test] FAIL gpu matvec\n"); fail++;
            } else {
                float ref = bxe_dot_row_scalar(BXE_TYPE_F32, (const uint8_t *)gf32, x, 32);
                if (fabsf(go[0] - ref) > 1e-3f) {
                    fprintf(stderr, "[self-test] FAIL gpu parity %.6f vs %.6f\n", go[0], ref); fail++;
                }
            }
            bxe_gpu_free(gctx);
        }
    }

    if (fail == 0) {
        printf("baymax_engine --self-test: PASS (Q2_0/Q2_K/Q8_0/Q4_K/Q6_K, dot4, Q8 KV, GBNF DFA, BMHD head, batch MM, P-core pool, RoPE, gpu=%s)\n",
               bxe_gpu_backend_name());
        return 0;
    }
    return 1;
}

int main(int argc, char **argv) {
    const char *inspect_path = NULL;
    const char *model_path = NULL;
    const char *vocab_bin_path = NULL;
    const char *host = "127.0.0.1";
    double ram_cap_gib = 12.5;
    double gpu_vram_gib = -1.0;
    int ctx_tokens = 65536;
    int port = 8000;
    int self_test = 0;
    int serve_stdio = 0;
    int serve_http = 0;
    int scalar_ref = 0;
    int mtp_enabled = 0;
    int mtp_drafts = BXE_MTP_MAX_DRAFT;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--inspect") == 0 && i + 1 < argc) inspect_path = argv[++i];
        else if (strcmp(argv[i], "--gpu-vram-gb") == 0 && i + 1 < argc) gpu_vram_gib = atof(argv[++i]);
        else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--vocab-bin") == 0 && i + 1 < argc) vocab_bin_path = argv[++i];
        else if (strcmp(argv[i], "--ram-gb") == 0 && i + 1 < argc) ram_cap_gib = atof(argv[++i]);
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) ctx_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--self-test") == 0) self_test = 1;
        else if (strcmp(argv[i], "--serve-stdio") == 0) serve_stdio = 1;
        else if (strcmp(argv[i], "--serve-http") == 0) serve_http = 1;
        else if (strcmp(argv[i], "--scalar-ref") == 0) scalar_ref = 1;
        else if (strcmp(argv[i], "--mtp") == 0) mtp_enabled = 1;
        else if (strcmp(argv[i], "--mtp-drafts") == 0 && i + 1 < argc) mtp_drafts = atoi(argv[++i]);
        else {
            fprintf(stderr, "Usage: %s [--self-test | --inspect <gguf> | --model <gguf> --serve-stdio|--serve-http [--mtp]]\n", argv[0]);
            return 1;
        }
    }
    if (self_test) return cmd_self_test();
    if (inspect_path) return cmd_inspect(inspect_path, ram_cap_gib, (uint32_t)ctx_tokens);
    if (model_path && (serve_stdio || serve_http)) {
        static bxe_model m;
        if (bxe_model_load(&m, model_path, ram_cap_gib, ctx_tokens, scalar_ref, gpu_vram_gib) != 0) {
            fprintf(stderr, "[baymax_engine] failed to load %s\n", model_path);
            return 1;
        }
        m.mtp_enabled = mtp_enabled;
        m.mtp_drafts = (mtp_drafts >= 1 && mtp_drafts <= BXE_MTP_MAX_DRAFT) ? mtp_drafts : BXE_MTP_MAX_DRAFT;
        if (vocab_bin_path) {
            if (bxe_load_vocab_bin(&m, vocab_bin_path) == 0) {
                fprintf(stderr, "[baymax_engine] loaded GBNF vocab table (%u tokens)\n", m.tok_bytes_cap);
            } else {
                fprintf(stderr, "[baymax_engine] warning: failed to load vocab table %s\n", vocab_bin_path);
            }
        }
        int rc = serve_stdio ? (bxe_serve_stdio(&m), 0) : bxe_serve_http(&m, host, port);
        bxe_model_free(&m);
        return rc;
    }
    fprintf(stderr, "Usage: %s [--self-test | --inspect <gguf> | --model <gguf> --serve-stdio|--serve-http]\n", argv[0]);
    return 1;
}
