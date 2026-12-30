#ifndef BXE_POOL_H
#define BXE_POOL_H

/* Dedicated 4P compute thread pool (CPUs 0,2,4,6 first, HT 1,3,5,7 second)
 * with lock-free seq_cst Dekker wakeup while active and 0.00% CPU sleep when idle.
 * Plus E-core (8-11) affinity helper for O_DIRECT prefetchers & HTTP/SSE I/O.
 */
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#endif
#include <inttypes.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "bxe_compat.h"
#ifdef __APPLE__
#include <mach/mach.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif

static inline void bxe_cpu_pause(void) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    (void)0;
#endif
}

static inline uint64_t bxe_read_mem_avail_bytes(void) {
#ifdef _WIN32
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) return (uint64_t)ms.ullAvailPhys;
    return 0;
#elif defined(__linux__)
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    uint64_t kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "MemAvailable: %" SCNu64 " kB", &kb) == 1) break;
    }
    fclose(f);
    return kb * 1024ULL;
#elif defined(__APPLE__)
    vm_size_t page_size = 0;
    mach_port_t host = mach_host_self();
    if (host_page_size(host, &page_size) == KERN_SUCCESS) {
        vm_statistics64_data_t vm;
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        if (host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm, &count) == KERN_SUCCESS) {
            return (uint64_t)(vm.free_count + vm.inactive_count + vm.speculative_count) * (uint64_t)page_size;
        }
    }
    uint64_t memsize = 0;
    size_t sz = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &sz, NULL, 0) == 0) return memsize;
    return 0;
#else
    long pages = sysconf(_SC_AVPHYS_PAGES);
    long psize = sysconf(_SC_PAGESIZE);
    if (pages > 0 && psize > 0) return (uint64_t)pages * (uint64_t)psize;
    return 0;
#endif
}

#define BXE_MAX_THREADS 16

typedef void (*bxe_job_fn)(int tid, int nth, void *arg);

typedef struct {
    int n_threads;
    int cpus[BXE_MAX_THREADS];
    pthread_t th[BXE_MAX_THREADS];
    pthread_mutex_t mu;
    pthread_cond_t cv;
    atomic_int gen;
    atomic_int done;
    atomic_int stop;
    atomic_int idle;
    atomic_int sleeping;
    bxe_job_fn fn;
    void *arg;
    int active_nth;
} bxe_pool;

typedef struct {
    bxe_pool *pool;
    int tid;
} _bxe_worker_ctx;

static inline int bxe_pin_cpus(const int *cpus, int n_cpus) {
#ifdef _WIN32
    DWORD_PTR mask = 0;
    for (int i = 0; i < n_cpus; i++) {
        if (cpus[i] >= 0 && cpus[i] < (int)(sizeof(DWORD_PTR) * 8)) mask |= ((DWORD_PTR)1 << cpus[i]);
    }
    return (mask && SetThreadAffinityMask(GetCurrentThread(), mask)) ? 0 : -1;
#elif defined(__linux__)
    if (n_cpus <= 0) return 0;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    for (int i = 0; i < n_cpus; i++) {
        if (cpus[i] >= 0 && cpus[i] < CPU_SETSIZE) CPU_SET(cpus[i], &cs);
    }
    return pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
#elif defined(__APPLE__)
    (void)cpus;
    (void)n_cpus;
    return pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#else
    (void)cpus;
    (void)n_cpus;
    return 0;
#endif
}

static inline int bxe_pin_e_cores(void) {
#ifdef __linux__
    int n_online = bxe_num_cpus();
    if (n_online >= 12) {
        int e_cpus[4] = {8, 9, 10, 11};
        return bxe_pin_cpus(e_cpus, 4);
    }
    return 0;
#elif defined(__APPLE__)
    return pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
#else
    return 0;
#endif
}

static inline int bxe_select_p_cores(int *out_cpus, int max_threads) {
    int n_online = bxe_num_cpus();
    if (n_online < 1) n_online = 1;
    int cap = (max_threads > 0 && max_threads <= BXE_MAX_THREADS) ? max_threads : 8;
#ifdef __APPLE__
    int perf_n = 0;
    size_t sz = sizeof(perf_n);
    if (sysctlbyname("hw.perflevel0.logicalcpu", &perf_n, &sz, NULL, 0) != 0 || perf_n <= 0) {
        sz = sizeof(perf_n);
        if (sysctlbyname("hw.perflevel0.physicalcpu", &perf_n, &sz, NULL, 0) != 0 || perf_n <= 0) {
            perf_n = n_online;
        }
    }
    int n = (perf_n < cap) ? perf_n : cap;
    const char *env = getenv("BAYMAX_THREADS");
    if (env && atoi(env) > 0) {
        n = atoi(env);
        if (n > cap) n = cap;
    }
    for (int i = 0; i < n; i++) out_cpus[i] = i;
    return n;
#else
    if (n_online >= 12) {
        static const int pref[8] = {0, 2, 4, 6, 1, 3, 5, 7};
        int n = (cap < 8) ? cap : 8;
        const char *env = getenv("BAYMAX_THREADS");
        if (env && atoi(env) > 0) {
            n = atoi(env);
            if (n > 8) n = 8;
        }
        for (int i = 0; i < n; i++) out_cpus[i] = pref[i];
        return n;
    }
    int n = (n_online < cap) ? n_online : cap;
    for (int i = 0; i < n; i++) out_cpus[i] = i;
    return n;
#endif
}

static inline void *_bxe_worker_main(void *p) {
    _bxe_worker_ctx *ctx = (_bxe_worker_ctx *)p;
    bxe_pool *pool = ctx->pool;
    int tid = ctx->tid;
    free(ctx);

    int my_cpu = pool->cpus[tid];
    bxe_pin_cpus(&my_cpu, 1);

    int seen = 0;
    for (;;) {
        int spin = 0;
        while (atomic_load_explicit(&pool->gen, memory_order_acquire) == seen) {
            if (atomic_load_explicit(&pool->stop, memory_order_relaxed)) return NULL;
            if (atomic_load_explicit(&pool->idle, memory_order_acquire) || ++spin >= 200000) {
                pthread_mutex_lock(&pool->mu);
                atomic_fetch_add_explicit(&pool->sleeping, 1, memory_order_seq_cst);
                while (atomic_load_explicit(&pool->gen, memory_order_seq_cst) == seen &&
                       !atomic_load_explicit(&pool->stop, memory_order_relaxed)) {
                    pthread_cond_wait(&pool->cv, &pool->mu);
                }
                atomic_fetch_sub_explicit(&pool->sleeping, 1, memory_order_relaxed);
                pthread_mutex_unlock(&pool->mu);
                if (atomic_load_explicit(&pool->stop, memory_order_relaxed)) return NULL;
                break;
            }
            bxe_cpu_pause();
        }
        seen = atomic_load_explicit(&pool->gen, memory_order_acquire);
        if (atomic_load_explicit(&pool->stop, memory_order_relaxed)) return NULL;
        int nth = pool->active_nth;
        if (tid < nth) {
            pool->fn(tid, nth, pool->arg);
            atomic_fetch_add_explicit(&pool->done, 1, memory_order_release);
        }
    }
}

static inline int bxe_pool_init(bxe_pool *pool, const int *cpus, int n_threads) {
    memset(pool, 0, sizeof(*pool));
    if (n_threads < 1) n_threads = 1;
    if (n_threads > BXE_MAX_THREADS) n_threads = BXE_MAX_THREADS;
    pool->n_threads = n_threads;
    for (int i = 0; i < n_threads; i++) pool->cpus[i] = cpus ? cpus[i] : i;

    if (pthread_mutex_init(&pool->mu, NULL) != 0) return -1;
    if (pthread_cond_init(&pool->cv, NULL) != 0) {
        pthread_mutex_destroy(&pool->mu);
        return -1;
    }
    atomic_init(&pool->gen, 0);
    atomic_init(&pool->done, 0);
    atomic_init(&pool->stop, 0);
    atomic_init(&pool->idle, 1);
    atomic_init(&pool->sleeping, 0);

    if (cpus && n_threads > 0) bxe_pin_cpus(&pool->cpus[0], 1);
    for (int i = 1; i < n_threads; i++) {
        _bxe_worker_ctx *ctx = (_bxe_worker_ctx *)malloc(sizeof(*ctx));
        if (!ctx) return -1;
        ctx->pool = pool;
        ctx->tid = i;
        if (pthread_create(&pool->th[i], NULL, _bxe_worker_main, ctx) != 0) {
            free(ctx);
            pool->n_threads = i;
            break;
        }
    }
    return 0;
}

static inline void bxe_pool_set_idle(bxe_pool *pool, int idle) {
    atomic_store_explicit(&pool->idle, idle ? 1 : 0, memory_order_seq_cst);
    if (!idle && atomic_load_explicit(&pool->sleeping, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&pool->mu);
        pthread_cond_broadcast(&pool->cv);
        pthread_mutex_unlock(&pool->mu);
    }
}

static inline void bxe_pool_run(bxe_pool *pool, int nth, bxe_job_fn fn, void *arg) {
    if (nth > pool->n_threads) nth = pool->n_threads;
    if (nth <= 1) {
        fn(0, 1, arg);
        return;
    }
    pool->fn = fn;
    pool->arg = arg;
    pool->active_nth = nth;
    atomic_store_explicit(&pool->done, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&pool->gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&pool->sleeping, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&pool->mu);
        pthread_cond_broadcast(&pool->cv);
        pthread_mutex_unlock(&pool->mu);
    }
    fn(0, nth, arg);
    while (atomic_load_explicit(&pool->done, memory_order_acquire) < nth - 1) {
        bxe_cpu_pause();
    }
}

static inline void bxe_pool_free(bxe_pool *pool) {
    if (pool->n_threads <= 0) return;
    pthread_mutex_lock(&pool->mu);
    atomic_store_explicit(&pool->stop, 1, memory_order_release);
    atomic_fetch_add_explicit(&pool->gen, 1, memory_order_release);
    pthread_cond_broadcast(&pool->cv);
    pthread_mutex_unlock(&pool->mu);
    for (int i = 1; i < pool->n_threads; i++) pthread_join(pool->th[i], NULL);
    pthread_cond_destroy(&pool->cv);
    pthread_mutex_destroy(&pool->mu);
    memset(pool, 0, sizeof(*pool));
}

#endif /* BXE_POOL_H */
