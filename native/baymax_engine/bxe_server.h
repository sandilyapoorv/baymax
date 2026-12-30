#ifndef BXE_SERVER_H
#define BXE_SERVER_H

/* Built-in lean C11 serving layer for `baymax_engine`:
 *   - `--serve-stdio`: zero-overhead line protocol for Python gateway / BaymaxTerminalApp
 *   - `--serve-http`: minimal E-core-pinned HTTP/1.1 server (`/health`, `/v1/models`, `/profile`)
 *   - Graceful SIGINT/SIGTERM handling and non-blocking `!` disconnect cancel
 */
#include "bxe_compat.h"
#ifndef _WIN32
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "bxe_model.h"

static volatile sig_atomic_t g_bxe_stop = 0;

static inline void _bxe_on_signal(int sig) {
    (void)sig;
    g_bxe_stop = 1;
}

static inline double bxe_now_s(void) {
    return bxe_compat_now_s();
}

static inline int bxe_sample_greedy(const float *logits, uint32_t vocab) {
    int best = 0;
    float bv = logits[0];
    for (uint32_t i = 1; i < vocab; i++) {
        if (logits[i] > bv) { bv = logits[i]; best = (int)i; }
    }
    return best;
}

static inline int bxe_sample_greedy_dfa(const bxe_model *m, const float *logits, const bxe_tool_dfa *dfa) {
    if (!m->gbnf_enabled || !m->tok_bytes || !dfa || !bxe_tdfa_in_tool(dfa)) {
        return bxe_sample_greedy(logits, m->hp.vocab_size);
    }
    int best = -1;
    float bv = -1e30f;
    for (uint32_t i = 0; i < m->hp.vocab_size; i++) {
        if (logits[i] <= bv) continue;
        if (i < m->tok_bytes_cap && m->tok_bytes[i] && m->tok_lens[i] > 0) {
            bxe_tool_dfa tmp = *dfa;
            int ok = 1;
            for (uint16_t j = 0; j < m->tok_lens[i]; j++) {
                unsigned char b = (unsigned char)m->tok_bytes[i][j];
                if (!bxe_tdfa_allow_byte(&tmp, b)) { ok = 0; break; }
                bxe_tdfa_step(&tmp, b);
            }
            if (!ok) continue;
        }
        bv = logits[i];
        best = (int)i;
    }
    return (best >= 0) ? best : bxe_sample_greedy(logits, m->hp.vocab_size);
}

static inline int bxe_poll_cancel_stdin(void) {
#ifdef _WIN32
    return bxe_compat_poll_cancel_stdin();
#else
    struct pollfd pfd = { .fd = STDIN_FILENO, .events = POLLIN, .revents = 0 };
    if (poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN)) {
        char buf[64];
        ssize_t n = read(STDIN_FILENO, buf, sizeof(buf));
        for (ssize_t i = 0; i < n; i++) if (buf[i] == '!') return 1;
    }
    return 0;
#endif
}

static inline void bxe_serve_stdio(bxe_model *m) {
    signal(SIGINT, _bxe_on_signal);
    signal(SIGTERM, _bxe_on_signal);
    const size_t line_cap = 4ULL * 1024 * 1024;
    char *line = (char *)malloc(line_cap);
    if (!line) return;

    printf("READY baymax_engine arch=qwen35moe ctx=%d layers=%u threads=%d odirect=%d mmap=%d cache_slots=%d gpu=%s\n",
           m->max_ctx, m->hp.main_layers, m->pool.n_threads, m->cache.use_odirect, m->cache.use_mmap_direct, m->cache.n_slots, bxe_gpu_backend_name());
    fflush(stdout);

    while (!g_bxe_stop && fgets(line, (int)line_cap, stdin)) {
        if (strncmp(line, "PING", 4) == 0) {
            printf("PONG hits=%" PRIu64 " misses=%" PRIu64 "\n",
                   (uint64_t)atomic_load(&m->cache.hits),
                   (uint64_t)atomic_load(&m->cache.misses));
            fflush(stdout);
            continue;
        }
        if (strncmp(line, "GATE", 4) == 0) {
            char jbuf[2048];
            bxe_head_eval_json(&m->head, m->h_norm_last, jbuf, sizeof(jbuf));
            printf("GATE %s\n", jbuf);
            fflush(stdout);
            continue;
        }
        if (strncmp(line, "PREFIX ", 7) == 0) {
            char *p = line + 7;
            int plen = (int)strtol(p, &p, 10);
            while (*p == ' ' || *p == '\t') p++;
            size_t slen = strlen(p);
            while (slen > 0 && (p[slen - 1] == '\n' || p[slen - 1] == '\r')) p[--slen] = '\0';
            if (plen > 0 && plen < m->max_ctx - 8 && slen > 0 && slen < sizeof(m->snap_path)) {
                m->snap_target_len = plen;
                memcpy(m->snap_path, p, slen + 1);
                printf("OK prefix=%d\n", plen);
            } else {
                m->snap_target_len = 0;
                m->snap_path[0] = '\0';
                printf("ERR bad prefix\n");
            }
            fflush(stdout);
            continue;
        }
        if (strncmp(line, "QUIT", 4) == 0) break;
        if (strncmp(line, "GEN ", 4) == 0) {
            char *p = line + 4;
            int max_new = (int)strtol(p, &p, 10);
            float temp = strtof(p, &p);
            int n_ids = (int)strtol(p, &p, 10);
            (void)temp;
            if (n_ids < 1 || n_ids >= m->max_ctx - 8) {
                m->snap_target_len = 0;
                printf("ERR bad n_ids=%d\n", n_ids);
                fflush(stdout);
                continue;
            }
            int32_t *ids = (int32_t *)malloc((size_t)(n_ids + max_new + 8) * sizeof(int32_t));
            if (!ids) { printf("ERR oom\n"); fflush(stdout); continue; }
            for (int i = 0; i < n_ids; i++) ids[i] = (int32_t)strtol(p, &p, 10);

            int snap_len = m->snap_target_len;
            m->snap_target_len = 0;
            int need_snap_save = 0;

            int reused = 0;
            if (m->cached_len > 0 && n_ids > m->cached_len) {
                int ok = 1;
                for (int i = 0; i < m->cached_len; i++) {
                    if (m->cached_tokens[i] != ids[i]) { ok = 0; break; }
                }
                if (ok) reused = m->cached_len;
            }
            if (reused == 0 && snap_len > 0 && n_ids > snap_len && m->snap_path[0]) {
                if (bxe_prefix_load(m, m->snap_path, ids, snap_len) == 0) {
                    reused = snap_len;
                } else {
                    need_snap_save = 1;
                }
            }
            if (reused == 0) bxe_model_reset(m);

            double t0 = bxe_now_s();
            bxe_pool_set_idle(&m->pool, 0);
            if (need_snap_save && reused < snap_len) {
                if (bxe_forward_batch(m, ids + reused, snap_len - reused, reused, 0) == 0) {
                    (void)bxe_prefix_save(m, m->snap_path, ids, snap_len);
                }
                reused = snap_len;
            }
            if (reused < n_ids) {
                (void)bxe_forward_batch(m, ids + reused, n_ids - reused, reused, 1);
            }
            memcpy(m->cached_tokens, ids, (size_t)n_ids * sizeof(int32_t));
            m->cached_len = n_ids;

            bxe_tool_dfa dfa;
            bxe_tdfa_init(&dfa, 1);
            m->tm_dn = 0.0; m->tm_attn = 0.0; m->tm_moe = 0.0; m->tm_head = 0.0;
            double t_first = 0.0;
            int gen = 0, total = n_ids, cancelled = 0;
            int mtp_d = 0, mtp_a = 0;
            int use_mtp = (m->mtp_enabled && m->mtp.present && m->mtp_drafts > 0 && temp <= 1e-4f);
            for (int step = 0; step < max_new && total < m->max_ctx - 2; step++) {
                if (g_bxe_stop || bxe_poll_cancel_stdin()) { cancelled = 1; break; }
                int next_tok = bxe_sample_greedy_dfa(m, m->logits, &dfa);
                if (next_tok >= 0 && (uint32_t)next_tok < m->tok_bytes_cap && m->tok_bytes && m->tok_bytes[next_tok]) {
                    for (uint16_t j = 0; j < m->tok_lens[next_tok]; j++) bxe_tdfa_step(&dfa, (unsigned char)m->tok_bytes[next_tok][j]);
                }
                if (step == 0) t_first = bxe_now_s();
                ids[total] = next_tok;
                m->cached_tokens[total] = next_tok;
                total++;
                m->cached_len = total;
                gen++;
                printf("TOK %d\n", next_tok);
                fflush(stdout);
                if ((uint32_t)next_tok == m->hp.eos_id) break;
                if (step + 1 >= max_new || total >= m->max_ctx - 2) break;

                if (use_mtp) {
                    int nd = m->mtp_drafts;
                    if (nd > BXE_MTP_MAX_DRAFT) nd = BXE_MTP_MAX_DRAFT;
                    if (step + 1 + nd > max_new) nd = max_new - step - 1;
                    if (total + nd >= m->max_ctx - 2) nd = m->max_ctx - 2 - total;
                    if (nd > 0) {
                        int32_t drafts[BXE_MTP_MAX_DRAFT];
                        float h_save[4096];
                        int d_dim = (int)m->hp.n_embd;
                        if (d_dim <= 4096) memcpy(h_save, m->h_final, (size_t)d_dim * sizeof(float));
                        int got = 0;
                        int32_t prev_t = next_tok;
                        for (int k = 0; k < nd; k++) {
                            int32_t dt = 0;
                            if (bxe_mtp_draft_step(m, prev_t, h_save, total - 1 + k, &dt) != 0) break;
                            drafts[got++] = dt;
                            prev_t = dt;
                        }
                        if (got > 0) {
                            /* Snapshot before verifying drafts so rejected suffix rolls back cleanly */
                            bxe_save_snap(m, 0);
                            int base_pos = total - 1;
                            int accepted = 0, hit_eos = 0;
                            if (bxe_forward_one(m, next_tok, base_pos, 1) == 0) {
                                bxe_save_snap(m, 1);
                                for (int k = 0; k < got; k++) {
                                    int pred = bxe_sample_greedy_dfa(m, m->logits, &dfa);
                                    if (pred != drafts[k]) {
                                        /* Restore DeltaNet state right after last accepted token */
                                        bxe_restore_snap(m, k + 1);
                                        break;
                                    }
                                    ids[total] = pred;
                                    m->cached_tokens[total] = pred;
                                    total++;
                                    m->cached_len = total;
                                    gen++;
                                    step++;
                                    accepted++;
                                    if (pred >= 0 && (uint32_t)pred < m->tok_bytes_cap && m->tok_bytes && m->tok_bytes[pred]) {
                                        for (uint16_t j = 0; j < m->tok_lens[pred]; j++) bxe_tdfa_step(&dfa, (unsigned char)m->tok_bytes[pred][j]);
                                    }
                                    printf("TOK %d\n", pred);
                                    fflush(stdout);
                                    if ((uint32_t)pred == m->hp.eos_id) { hit_eos = 1; break; }
                                    if (step + 1 < max_new && total < m->max_ctx - 2) {
                                        if (bxe_forward_one(m, pred, base_pos + 1 + k, 1) == 0) {
                                            bxe_save_snap(m, k + 2);
                                        }
                                    }
                                }
                            }
                            mtp_d += got;
                            mtp_a += accepted;
                            if (hit_eos) break;
                            continue;
                        }
                    }
                }
                if (bxe_forward_one(m, next_tok, total - 1, 1) != 0) break;
            }
            bxe_pool_set_idle(&m->pool, 1);
            double t_end = bxe_now_s();
            double ttft = (t_first > 0.0) ? (t_first - t0) : (t_end - t0);
            double dec_s = (t_end - t_first > 1e-4) ? (t_end - t_first) : 1e-4;
            m->last_prefill_toks = (uint64_t)(n_ids - reused);
            m->last_prefill_s = ttft;
            m->last_decode_toks = (uint64_t)gen;
            m->last_decode_s = dec_s;
            if (getenv("BXE_PROFILE") && atoi(getenv("BXE_PROFILE")) == 1) {
                fprintf(stderr, "[profile] decode gen=%d: dn=%.3fs attn=%.3fs moe=%.3fs head=%.3fs\n",
                        gen, m->tm_dn, m->tm_attn, m->tm_moe, m->tm_head);
            }
            printf("DONE prompt=%d reused=%d gen=%d mtp_d=%d mtp_a=%d cancelled=%d ttft=%.3f wall=%.3f tps=%.2f hits=%" PRIu64 " misses=%" PRIu64 "\n",
                   n_ids, reused, gen, mtp_d, mtp_a, cancelled, ttft, t_end - t0, (double)gen / dec_s,
                   (uint64_t)atomic_load(&m->cache.hits),
                   (uint64_t)atomic_load(&m->cache.misses));
            fflush(stdout);
            free(ids);
        }
    }
    free(line);
}

static inline void _bxe_http_send(int fd, int code, const char *reason, const char *json) {
    size_t blen = strlen(json);
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n"
                        "Connection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n",
                        code, reason, blen);
    if (hlen > 0) (void)write(fd, hdr, (size_t)hlen);
    (void)write(fd, json, blen);
}

static inline int bxe_serve_http(bxe_model *m, const char *host, int port) {
    signal(SIGINT, _bxe_on_signal);
    signal(SIGTERM, _bxe_on_signal);
    bxe_pin_e_cores();

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) return 1;
    int opt = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        close(sfd);
        return 1;
    }
    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(sfd, 16) != 0) {
        close(sfd);
        return 1;
    }
    fprintf(stderr, "[baymax_engine] HTTP listening on http://%s:%d (Phase 4 control endpoints ready)\n", host, port);

    while (!g_bxe_stop) {
        struct pollfd pfd = { .fd = sfd, .events = POLLIN, .revents = 0 };
        int pr = poll(&pfd, 1, 250);
        if (pr <= 0) continue;
        int cfd = accept(sfd, NULL, NULL);
        if (cfd < 0) continue;
        char req[4096];
        ssize_t n = read(cfd, req, sizeof(req) - 1);
        if (n > 0) {
            req[n] = '\0';
            char body[1024];
            if (strncmp(req, "GET /health", 11) == 0) {
                uint64_t h = (uint64_t)atomic_load(&m->cache.hits);
                uint64_t ms = (uint64_t)atomic_load(&m->cache.misses);
                snprintf(body, sizeof(body),
                         "{\"status\":\"ok\",\"engine\":\"baymax_engine\",\"arch\":\"qwen35moe\","
                         "\"context_tokens\":%d,\"odirect\":%s,\"cache_slots\":%d,\"gpu\":\"%s\","
                         "\"cache_hits\":%" PRIu64 ",\"cache_misses\":%" PRIu64 "}",
                         m->max_ctx, m->cache.use_odirect ? "true" : "false", m->cache.n_slots, bxe_gpu_backend_name(), h, ms);
                _bxe_http_send(cfd, 200, "OK", body);
            } else if (strncmp(req, "GET /v1/models", 14) == 0) {
                _bxe_http_send(cfd, 200, "OK",
                               "{\"object\":\"list\",\"data\":[{\"id\":\"baymax_v1_35b\",\"object\":\"model\",\"owned_by\":\"baymax_engine\"}]}");
            } else if (strncmp(req, "GET /profile", 12) == 0) {
                double tps = (m->last_decode_s > 1e-4) ? ((double)m->last_decode_toks / m->last_decode_s) : 0.0;
                snprintf(body, sizeof(body),
                         "{\"turns\":[{\"prefill_tokens\":%" PRIu64 ",\"prefill_s\":%.3f,"
                         "\"decode_tokens\":%" PRIu64 ",\"decode_tps\":%.2f}]}",
                         m->last_prefill_toks, m->last_prefill_s, m->last_decode_toks, tps);
                _bxe_http_send(cfd, 200, "OK", body);
            } else {
                _bxe_http_send(cfd, 501, "Not Implemented",
                               "{\"error\":\"use --serve-stdio for tokenized generation until Phase 4 tokenizer/SSE parity is completed\"}");
            }
        }
        close(cfd);
    }
    close(sfd);
    return 0;
}

#endif /* BXE_SERVER_H */
