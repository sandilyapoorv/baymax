#ifndef BXE_CACHE_H
#define BXE_CACHE_H

/* Clean-room 12.5 GiB RAM-capped MoE expert cache tier:
 *   - 4 KiB-aligned O_DIRECT slot pool (falls back cleanly to buffered pread if unsupported)
 *   - LFU-aging (frequency decay) eviction + pinned hot experts (.baymax_hot.pin)
 *   - Optional E-core (CPUs 8-11) async prefetch worker thread
 *   - Tracks hits, misses, and bytes read from NVMe for live /health & /profile telemetry
 */
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#ifdef __linux__
#include <linux/io_uring.h>
#include <sys/syscall.h>
#endif

#include "bxe_compat.h"
#include "bxe_gguf.h"
#include "bxe_pool.h"

#define BXE_PREFETCH_QCAP 256

#ifdef __linux__
/* Minimal raw Linux io_uring wrapper (zero liburing dependency). */
typedef struct {
    int ring_fd;
    int enabled;
    unsigned sq_mask;
    unsigned cq_mask;
    unsigned *sq_head;
    unsigned *sq_tail;
    unsigned *sq_array;
    struct io_uring_sqe *sqes;
    void *sq_ring_ptr;
    size_t sq_ring_sz;
    unsigned *cq_head;
    unsigned *cq_tail;
    struct io_uring_cqe *cqes;
    void *cq_ring_ptr;
    size_t cq_ring_sz;
    size_t sqes_sz;
} bxe_uring;

static inline int bxe_uring_init(bxe_uring *u, unsigned entries) {
    memset(u, 0, sizeof(*u));
    u->ring_fd = -1;
    struct io_uring_params p;
    memset(&p, 0, sizeof(p));
    int fd = (int)syscall(__NR_io_uring_setup, entries, &p);
    if (fd < 0) return -1;
    size_t sq_sz = (size_t)p.sq_off.array + (size_t)p.sq_entries * sizeof(unsigned);
    size_t cq_sz = (size_t)p.cq_off.cqes + (size_t)p.cq_entries * sizeof(struct io_uring_cqe);
    void *sq_ptr = mmap(NULL, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
    void *cq_ptr = mmap(NULL, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
    size_t sqes_sz = (size_t)p.sq_entries * sizeof(struct io_uring_sqe);
    void *sqes = mmap(NULL, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
    if (sq_ptr == MAP_FAILED || cq_ptr == MAP_FAILED || sqes == MAP_FAILED) {
        if (sq_ptr != MAP_FAILED) munmap(sq_ptr, sq_sz);
        if (cq_ptr != MAP_FAILED) munmap(cq_ptr, cq_sz);
        if (sqes != MAP_FAILED) munmap(sqes, sqes_sz);
        close(fd);
        return -1;
    }
    u->ring_fd = fd;
    u->enabled = 1;
    u->sq_ring_ptr = sq_ptr; u->sq_ring_sz = sq_sz;
    u->cq_ring_ptr = cq_ptr; u->cq_ring_sz = cq_sz;
    u->sqes = (struct io_uring_sqe *)sqes; u->sqes_sz = sqes_sz;
    u->sq_head = (unsigned *)((uint8_t *)sq_ptr + p.sq_off.head);
    u->sq_tail = (unsigned *)((uint8_t *)sq_ptr + p.sq_off.tail);
    u->sq_mask = *(unsigned *)((uint8_t *)sq_ptr + p.sq_off.ring_mask);
    u->sq_array = (unsigned *)((uint8_t *)sq_ptr + p.sq_off.array);
    u->cq_head = (unsigned *)((uint8_t *)cq_ptr + p.cq_off.head);
    u->cq_tail = (unsigned *)((uint8_t *)cq_ptr + p.cq_off.tail);
    u->cq_mask = *(unsigned *)((uint8_t *)cq_ptr + p.cq_off.ring_mask);
    u->cqes = (struct io_uring_cqe *)((uint8_t *)cq_ptr + p.cq_off.cqes);
    return 0;
}

static inline int bxe_uring_pread(bxe_uring *u, int fd, void *buf, size_t nbytes, off_t off) {
    if (!u || !u->enabled) return -1;
    unsigned tail = *u->sq_tail;
    unsigned idx = tail & u->sq_mask;
    struct io_uring_sqe *sqe = &u->sqes[idx];
    memset(sqe, 0, sizeof(*sqe));
    sqe->opcode = IORING_OP_READ;
    sqe->fd = fd;
    sqe->off = (uint64_t)off;
    sqe->addr = (uint64_t)(uintptr_t)buf;
    sqe->len = (uint32_t)nbytes;
    u->sq_array[idx] = idx;
    atomic_thread_fence(memory_order_release);
    *u->sq_tail = tail + 1u;
    int rc = (int)syscall(__NR_io_uring_enter, u->ring_fd, 1, 1, IORING_ENTER_GETEVENTS, NULL, 0);
    if (rc < 0) return -1;
    unsigned ch = *u->cq_head;
    if (ch == *u->cq_tail) return -1;
    int res = u->cqes[ch & u->cq_mask].res;
    atomic_thread_fence(memory_order_release);
    *u->cq_head = ch + 1u;
    return res;
}

static inline void bxe_uring_free(bxe_uring *u) {
    if (!u || !u->enabled) return;
    munmap(u->sqes, u->sqes_sz);
    munmap(u->cq_ring_ptr, u->cq_ring_sz);
    munmap(u->sq_ring_ptr, u->sq_ring_sz);
    close(u->ring_fd);
    memset(u, 0, sizeof(*u));
    u->ring_fd = -1;
}
#else
typedef struct {
    int ring_fd;
    int enabled;
} bxe_uring;

static inline int bxe_uring_init(bxe_uring *u, unsigned entries) {
    (void)entries;
    if (u) { u->ring_fd = -1; u->enabled = 0; }
    return -1;
}

static inline int bxe_uring_pread(bxe_uring *u, int fd, void *buf, size_t nbytes, off_t off) {
    (void)u; (void)fd; (void)buf; (void)nbytes; (void)off;
    return -1;
}

static inline void bxe_uring_free(bxe_uring *u) {
    (void)u;
}
#endif

typedef struct {
    int layer;
    int expert;
} bxe_exp_key;

typedef struct {
    int valid;
    int pinned;
    int loading;
    int active;   /* refcount while P-core thread is reading slot bytes */
    int layer;
    int expert;
    uint32_t freq;
    uint64_t last_use;
    uint8_t *buf; /* 4 KiB-aligned slab slot */
} bxe_cache_slot;

typedef struct {
    bxe_io_handle fd;    /* O_DIRECT / F_NOCACHE / FILE_FLAG_NO_BUFFERING handle */
    int use_odirect;
    int is_mixed;        /* 1 = variable-offset expert-mixed-v1 (ram12) */
    int use_mmap_direct; /* 1 = zero-copy mmap read for ram12 (no 2 MiB slot waste, no lock) */
    const uint8_t *mmap_base;
    size_t slot_bytes;   /* rounded up to 4096 */
    int n_slots;
    int n_layers;
    int n_experts;
    uint8_t *arena;      /* single 4 KiB-aligned arena for all slots */
    bxe_cache_slot *slots;
    int32_t *lookup;     /* [n_layers * n_experts] -> slot index or -1 */
    bxe_slab_info slabs[BXE_MAX_LAYERS];
    uint64_t mixed_layer_file_off[BXE_MAX_LAYERS];
    const uint64_t *mixed_offsets;
    const uint64_t *mixed_bytes;
    bxe_uring uring;
    int use_uring;
    pthread_mutex_t uring_mu;

    pthread_mutex_t mu;
    uint64_t clock;
    atomic_uint_fast64_t hits;
    atomic_uint_fast64_t misses;
    atomic_uint_fast64_t bytes_read;

    /* Async E-core prefetch ring */
    pthread_t pf_thread;
    int pf_started;
    int pf_stop;
    pthread_mutex_t pf_mu;
    pthread_cond_t pf_cv;
    bxe_exp_key pf_q[BXE_PREFETCH_QCAP];
    int pf_head, pf_tail, pf_count;
} bxe_exp_cache;

static inline size_t _bxe_align_4k(size_t n) {
    return (n + 4095ULL) & ~4095ULL;
}

static inline int _bxe_load_expert_into(bxe_exp_cache *c, int layer, int expert, uint8_t *dst) {
    off_t off = 0;
    size_t req_bytes = 0, nbytes = 0;
    if (c->is_mixed) {
        size_t idx = (size_t)layer * (size_t)c->n_experts + (size_t)expert;
        off = (off_t)(c->mixed_layer_file_off[layer] + c->mixed_offsets[idx]);
        req_bytes = (size_t)c->mixed_bytes[idx];
        nbytes = req_bytes;
    } else {
        const bxe_slab_info *si = &c->slabs[layer];
        if (!si->present) return -1;
        off = (off_t)(si->file_off + (uint64_t)expert * si->stride);
        req_bytes = (size_t)si->stride;
        nbytes = c->use_odirect ? (size_t)_bxe_align_4k(req_bytes) : req_bytes;
    }
    if (nbytes > c->slot_bytes) return -1;
    if (c->use_uring && !c->is_mixed) {
        pthread_mutex_lock(&c->uring_mu);
        int res = bxe_uring_pread(&c->uring, c->fd, dst, nbytes, off);
        pthread_mutex_unlock(&c->uring_mu);
        if (res >= (int)req_bytes) {
            atomic_fetch_add_explicit(&c->bytes_read, (uint64_t)res, memory_order_relaxed);
            return 0;
        }
    }
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = pread(c->fd, dst + done, nbytes - done, off + (off_t)done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) break;
        done += (size_t)r;
    }
    if (done < req_bytes) return -1;
    atomic_fetch_add_explicit(&c->bytes_read, (uint64_t)done, memory_order_relaxed);
    return 0;
}

static inline int _bxe_evict_pick_locked(bxe_exp_cache *c) {
    int best = -1;
    uint32_t best_freq = UINT32_MAX;
    uint64_t best_clk = UINT64_MAX;
    for (int i = 0; i < c->n_slots; i++) {
        if (!c->slots[i].valid && !c->slots[i].loading && c->slots[i].active == 0) return i;
        if (c->slots[i].pinned || c->slots[i].loading || c->slots[i].active > 0) continue;
        if (c->slots[i].freq < best_freq ||
            (c->slots[i].freq == best_freq && c->slots[i].last_use < best_clk)) {
            best = i;
            best_freq = c->slots[i].freq;
            best_clk = c->slots[i].last_use;
        }
    }
    return best;
}

/* Fetch expert bytes; caller MUST call bxe_cache_release(c, slot_out) when done. */
static inline const uint8_t *bxe_cache_acquire(bxe_exp_cache *c, int layer, int expert, int pin_flag, int *slot_out) {
    if (slot_out) *slot_out = -1;
    if (!c || layer < 0 || layer >= c->n_layers || expert < 0 || expert >= c->n_experts) return NULL;
    size_t lidx = (size_t)layer * (size_t)c->n_experts + (size_t)expert;
    if (c->use_mmap_direct && c->mmap_base) {
        (void)pin_flag;
        atomic_fetch_add_explicit(&c->hits, 1, memory_order_relaxed);
        return c->mmap_base + c->mixed_layer_file_off[layer] + c->mixed_offsets[lidx];
    }

    pthread_mutex_lock(&c->mu);
    c->clock++;
    int si = c->lookup[lidx];
    if (si >= 0) {
        bxe_cache_slot *s = &c->slots[si];
        s->freq++;
        s->last_use = c->clock;
        if (pin_flag) s->pinned = 1;
        s->active++;
        if (slot_out) *slot_out = si;
        pthread_mutex_unlock(&c->mu);
        atomic_fetch_add_explicit(&c->hits, 1, memory_order_relaxed);
        return s->buf;
    }

    int victim = _bxe_evict_pick_locked(c);
    if (victim < 0) {
        pthread_mutex_unlock(&c->mu);
        return NULL;
    }
    bxe_cache_slot *s = &c->slots[victim];
    if (s->valid) {
        c->lookup[(size_t)s->layer * (size_t)c->n_experts + (size_t)s->expert] = -1;
    }
    /* Periodic frequency aging every 4096 misses so old bursts don't monopolize cache. */
    if ((c->clock & 4095ULL) == 0) {
        for (int i = 0; i < c->n_slots; i++) {
            if (!c->slots[i].pinned) c->slots[i].freq >>= 1;
        }
    }
    s->valid = 0;
    s->loading = 1;
    s->active++;
    s->layer = layer;
    s->expert = expert;
    s->pinned = pin_flag ? 1 : 0;
    s->freq = 1;
    s->last_use = c->clock;
    uint8_t *dst = s->buf;
    pthread_mutex_unlock(&c->mu);

    atomic_fetch_add_explicit(&c->misses, 1, memory_order_relaxed);
    if (_bxe_load_expert_into(c, layer, expert, dst) != 0) {
        pthread_mutex_lock(&c->mu);
        s->loading = 0;
        s->active--;
        pthread_mutex_unlock(&c->mu);
        return NULL;
    }

    pthread_mutex_lock(&c->mu);
    s->loading = 0;
    s->valid = 1;
    c->lookup[lidx] = victim;
    if (slot_out) *slot_out = victim;
    pthread_mutex_unlock(&c->mu);
    return dst;
}

static inline void bxe_cache_release(bxe_exp_cache *c, int slot) {
    if (!c || slot < 0 || slot >= c->n_slots) return;
    pthread_mutex_lock(&c->mu);
    if (c->slots[slot].active > 0) c->slots[slot].active--;
    pthread_mutex_unlock(&c->mu);
}

static inline const uint8_t *bxe_cache_get(bxe_exp_cache *c, int layer, int expert, int pin_flag) {
    int slot = -1;
    const uint8_t *ptr = bxe_cache_acquire(c, layer, expert, pin_flag, &slot);
    if (slot >= 0) bxe_cache_release(c, slot);
    return ptr;
}

static inline void *_bxe_prefetch_main(void *p) {
    bxe_exp_cache *c = (bxe_exp_cache *)p;
    bxe_pin_e_cores();
    for (;;) {
        pthread_mutex_lock(&c->pf_mu);
        while (c->pf_count == 0 && !c->pf_stop) {
            pthread_cond_wait(&c->pf_cv, &c->pf_mu);
        }
        if (c->pf_stop) {
            pthread_mutex_unlock(&c->pf_mu);
            return NULL;
        }
        bxe_exp_key k = c->pf_q[c->pf_head];
        c->pf_head = (c->pf_head + 1) % BXE_PREFETCH_QCAP;
        c->pf_count--;
        pthread_mutex_unlock(&c->pf_mu);

        (void)bxe_cache_get(c, k.layer, k.expert, 0);
    }
}

static inline void bxe_cache_prefetch(bxe_exp_cache *c, int layer, int expert) {
    if (!c || !c->pf_started) return;
    pthread_mutex_lock(&c->pf_mu);
    if (c->pf_count < BXE_PREFETCH_QCAP) {
        c->pf_q[c->pf_tail].layer = layer;
        c->pf_q[c->pf_tail].expert = expert;
        c->pf_tail = (c->pf_tail + 1) % BXE_PREFETCH_QCAP;
        c->pf_count++;
        pthread_cond_signal(&c->pf_cv);
    }
    pthread_mutex_unlock(&c->pf_mu);
}

static inline int bxe_cache_init(
    bxe_exp_cache *c,
    const char *gguf_path,
    const bxe_gguf *g,
    size_t budget_bytes,
    int enable_odirect,
    int enable_prefetch
) {
    memset(c, 0, sizeof(*c));
    c->fd = -1;
    c->n_layers = (int)g->hp.main_layers;
    c->n_experts = (int)g->hp.expert_count;
    c->is_mixed = g->has_mixed_slabs ? 1 : 0;

    size_t max_stride = 0;
    if (c->is_mixed) {
        c->mixed_offsets = g->mixed_offsets;
        c->mixed_bytes = g->mixed_bytes;
        for (int l = 0; l < c->n_layers; l++) c->mixed_layer_file_off[l] = g->mixed_layer_file_off[l];
        size_t total_e = (size_t)c->n_layers * (size_t)c->n_experts;
        for (size_t i = 0; i < total_e; i++) {
            if ((size_t)c->mixed_bytes[i] > max_stride) max_stride = (size_t)c->mixed_bytes[i];
        }
    } else {
        for (int l = 0; l < c->n_layers; l++) {
            c->slabs[l] = g->slabs[l];
            if (g->slabs[l].present && g->slabs[l].stride > max_stride) {
                max_stride = (size_t)g->slabs[l].stride;
            }
        }
    }
    if (max_stride == 0) return -1;
    c->slot_bytes = _bxe_align_4k(max_stride);

    /* Zero-copy mmap fast path for mixed packs (ram12): avoids 2 MiB slot waste,
     * eliminates pread copies and cache mutex contention, and lets Linux keep all
     * 9.6 GiB of experts hot while reclaiming cleanly under OS memory pressure. */
    const char *env_mm = getenv("BXE_MMAP_EXPERTS");
    if (c->is_mixed && g->map && !(env_mm && atoi(env_mm) == 0)) {
        c->use_mmap_direct = 1;
        c->mmap_base = g->map;
        c->n_slots = (int)(c->n_layers * c->n_experts);
        pthread_mutex_init(&c->mu, NULL);
        pthread_mutex_init(&c->uring_mu, NULL);
        pthread_mutex_init(&c->pf_mu, NULL);
        pthread_cond_init(&c->pf_cv, NULL);
        atomic_init(&c->hits, 0);
        atomic_init(&c->misses, 0);
        atomic_init(&c->bytes_read, 0);
        return 0;
    }

    c->n_slots = (int)(budget_bytes / c->slot_bytes);
    if (c->n_slots < 8) c->n_slots = 8;

    c->fd = bxe_open_direct(gguf_path, enable_odirect && !c->is_mixed, &c->use_odirect);
    if (c->fd == BXE_INVALID_IO) return -1;
    const char *env_ur = getenv("BXE_IO_URING");
    if (env_ur && atoi(env_ur) == 1 && !c->is_mixed && bxe_uring_init(&c->uring, 16) == 0) {
        c->use_uring = 1;
    }

    size_t arena_bytes = (size_t)c->n_slots * c->slot_bytes;
    c->arena = (uint8_t *)bxe_aligned_alloc(4096, arena_bytes);
    if (!c->arena) {
        if (c->use_uring) bxe_uring_free(&c->uring);
        bxe_close_handle(c->fd);
        c->fd = BXE_INVALID_IO;
        return -1;
    }
    c->slots = (bxe_cache_slot *)calloc((size_t)c->n_slots, sizeof(bxe_cache_slot));
    size_t lcap = (size_t)c->n_layers * (size_t)c->n_experts;
    c->lookup = (int32_t *)malloc(lcap * sizeof(int32_t));
    if (!c->slots || !c->lookup) {
        free(c->lookup);
        free(c->slots);
        bxe_aligned_free(c->arena);
        if (c->use_uring) bxe_uring_free(&c->uring);
        bxe_close_handle(c->fd);
        memset(c, 0, sizeof(*c));
        c->fd = BXE_INVALID_IO;
        return -1;
    }
    for (int i = 0; i < c->n_slots; i++) c->slots[i].buf = c->arena + (size_t)i * c->slot_bytes;
    for (size_t i = 0; i < lcap; i++) c->lookup[i] = -1;

    pthread_mutex_init(&c->mu, NULL);
    pthread_mutex_init(&c->uring_mu, NULL);
    pthread_mutex_init(&c->pf_mu, NULL);
    pthread_cond_init(&c->pf_cv, NULL);
    atomic_init(&c->hits, 0);
    atomic_init(&c->misses, 0);
    atomic_init(&c->bytes_read, 0);

    if (enable_prefetch && pthread_create(&c->pf_thread, NULL, _bxe_prefetch_main, c) == 0) {
        c->pf_started = 1;
    }
    return 0;
}

static inline void bxe_cache_free(bxe_exp_cache *c) {
    if (c->pf_started) {
        pthread_mutex_lock(&c->pf_mu);
        c->pf_stop = 1;
        pthread_cond_broadcast(&c->pf_cv);
        pthread_mutex_unlock(&c->pf_mu);
        pthread_join(c->pf_thread, NULL);
        c->pf_started = 0;
    }
    pthread_cond_destroy(&c->pf_cv);
    pthread_mutex_destroy(&c->pf_mu);
    pthread_mutex_destroy(&c->uring_mu);
    pthread_mutex_destroy(&c->mu);
    free(c->lookup);
    free(c->slots);
    bxe_aligned_free(c->arena);
    if (c->use_uring) bxe_uring_free(&c->uring);
    bxe_close_handle(c->fd);
    memset(c, 0, sizeof(*c));
    c->fd = BXE_INVALID_IO;
}

#endif /* BXE_CACHE_H */
