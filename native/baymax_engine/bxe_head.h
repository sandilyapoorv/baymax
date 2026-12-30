#ifndef BXE_HEAD_H
#define BXE_HEAD_H

/* Clean-room C11 loader & <0.1ms scorer for BMHD v1 decision head (`baymax_gate.bin`).
 * Format:
 *   Header (20 B): magic[4]="BMHD", version(u32)=1, hidden_dim(u32), flags(u32), n_heads(u32)
 *   Per head: name[32], n_classes(u32), temperature(f32), q_hat(f32),
 *             labels[16][32], bias[16](f32), W[n_classes * hidden_dim](f32)
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BXE_HEAD_MAGIC "BMHD"
#define BXE_HEAD_MAX_HEADS 8
#define BXE_HEAD_MAX_CLASSES 16
#define BXE_HEAD_NAME_CAP 32

typedef struct {
    char name[BXE_HEAD_NAME_CAP];
    int n_classes;
    float temperature;
    float q_hat;
    char labels[BXE_HEAD_MAX_CLASSES][BXE_HEAD_NAME_CAP];
    float bias[BXE_HEAD_MAX_CLASSES];
    float *W;
} bxe_head_layer;

typedef struct {
    int loaded;
    int hidden_dim;
    uint32_t flags; /* bit 0: L2-normalize hidden vector */
    int n_heads;
    bxe_head_layer heads[BXE_HEAD_MAX_HEADS];
} bxe_decision_head;

static inline void bxe_head_free(bxe_decision_head *h) {
    if (!h) return;
    for (int i = 0; i < h->n_heads; i++) free(h->heads[i].W);
    memset(h, 0, sizeof(*h));
}

static inline int bxe_head_load(bxe_decision_head *h, const char *path, int expected_hidden) {
    if (!h || !path || !*path) return 0;
    bxe_head_free(h);
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    char magic[4] = {0};
    uint32_t hdr[4] = {0};
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, BXE_HEAD_MAGIC, 4) != 0 ||
        fread(hdr, sizeof(uint32_t), 4, f) != 4) {
        fclose(f);
        return 0;
    }
    uint32_t ver = hdr[0], d = hdr[1], flags = hdr[2], nh = hdr[3];
    if (ver != 1u || (int)d != expected_hidden || nh < 1u || nh > BXE_HEAD_MAX_HEADS) {
        fclose(f);
        return 0;
    }
    h->hidden_dim = (int)d;
    h->flags = flags;
    h->n_heads = (int)nh;
    for (int i = 0; i < (int)nh; i++) {
        bxe_head_layer *l = &h->heads[i];
        uint32_t nc = 0;
        float params[2] = {1.0f, 0.7f};
        if (fread(l->name, 1, BXE_HEAD_NAME_CAP, f) != BXE_HEAD_NAME_CAP ||
            fread(&nc, sizeof(uint32_t), 1, f) != 1 ||
            fread(params, sizeof(float), 2, f) != 2 ||
            fread(l->labels, 1, BXE_HEAD_MAX_CLASSES * BXE_HEAD_NAME_CAP, f) != BXE_HEAD_MAX_CLASSES * BXE_HEAD_NAME_CAP ||
            fread(l->bias, sizeof(float), BXE_HEAD_MAX_CLASSES, f) != BXE_HEAD_MAX_CLASSES) {
            fclose(f);
            bxe_head_free(h);
            return 0;
        }
        l->name[BXE_HEAD_NAME_CAP - 1] = '\0';
        if (nc < 2u || nc > BXE_HEAD_MAX_CLASSES) {
            fclose(f);
            bxe_head_free(h);
            return 0;
        }
        l->n_classes = (int)nc;
        float t = params[0];
        if (t < 0.5f) t = 0.5f;
        if (t > 5.0f) t = 5.0f;
        l->temperature = t;
        l->q_hat = (params[1] > 0.05f && params[1] < 0.999f) ? params[1] : 0.70f;
        size_t wc = (size_t)l->n_classes * (size_t)d;
        l->W = (float *)malloc(wc * sizeof(float));
        if (!l->W || fread(l->W, sizeof(float), wc, f) != wc) {
            fclose(f);
            bxe_head_free(h);
            return 0;
        }
        for (int c = 0; c < BXE_HEAD_MAX_CLASSES; c++) l->labels[c][BXE_HEAD_NAME_CAP - 1] = '\0';
    }
    fclose(f);
    h->loaded = 1;
    return 1;
}

static inline int bxe_head_eval_json(const bxe_decision_head *h, const float *hidden, char *out, size_t cap) {
    if (!h || !h->loaded || !hidden || !out || cap < 32) {
        return snprintf(out, cap, "{\"head_loaded\":false,\"heads\":{}}");
    }
    int d = h->hidden_dim;
    float norm_inv = 1.0f;
    if (h->flags & 1u) {
        double ss = 0.0;
        for (int i = 0; i < d; i++) ss += (double)hidden[i] * (double)hidden[i];
        norm_inv = (ss > 1e-12) ? (float)(1.0 / sqrt(ss)) : 0.0f;
    }
    size_t pos = 0;
    pos += (size_t)snprintf(out + pos, cap - pos, "{\"head_loaded\":true,\"heads\":{");
    for (int i = 0; i < h->n_heads && pos + 64 < cap; i++) {
        const bxe_head_layer *l = &h->heads[i];
        float logits[BXE_HEAD_MAX_CLASSES] = {0};
        float probs[BXE_HEAD_MAX_CLASSES] = {0};
        float mx = -1e30f;
        for (int c = 0; c < l->n_classes; c++) {
            const float *wr = l->W + (size_t)c * (size_t)d;
            double dot = (double)l->bias[c];
            for (int j = 0; j < d; j++) dot += (double)wr[j] * (double)(hidden[j] * norm_inv);
            logits[c] = (float)dot / l->temperature;
            if (logits[c] > mx) mx = logits[c];
        }
        double s = 0.0;
        int best = 0;
        for (int c = 0; c < l->n_classes; c++) {
            probs[c] = expf(logits[c] - mx);
            s += (double)probs[c];
        }
        for (int c = 0; c < l->n_classes; c++) {
            probs[c] = (s > 0.0) ? (float)((double)probs[c] / s) : 0.0f;
            if (probs[c] > probs[best]) best = c;
        }
        int accept = (probs[best] >= l->q_hat) ? 1 : 0;
        pos += (size_t)snprintf(
            out + pos, cap - pos,
            "%s\"%s\":{\"label\":\"%s\",\"prob\":%.4f,\"q_hat\":%.4f,\"accept\":%s}",
            i ? "," : "", l->name, l->labels[best], probs[best], l->q_hat,
            accept ? "true" : "false"
        );
    }
    pos += (size_t)snprintf(out + pos, cap - pos, "}}");
    return (int)pos;
}

#endif /* BXE_HEAD_H */
