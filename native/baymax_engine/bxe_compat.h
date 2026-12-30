#ifndef BXE_COMPAT_H
#define BXE_COMPAT_H

/* Cross-platform OS compatibility layer for clean-room `baymax_engine` (C11).
 * Supports Linux (x86-64/ARM64), macOS (Apple Silicon ARM64/x86-64), and Windows (Win32/MinGW/MSVC).
 */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <conio.h>
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>

typedef HANDLE bxe_io_handle;
#define BXE_INVALID_IO INVALID_HANDLE_VALUE
typedef SOCKET bxe_sock_t;
#define BXE_INVALID_SOCK INVALID_SOCKET

typedef struct {
    void *hfile;
    void *hmap;
    uint8_t *map;
    size_t size;
    int fd;
} bxe_file_map;

static inline void *bxe_aligned_alloc(size_t align, size_t size) {
    return _aligned_malloc(size, align);
}

static inline void bxe_aligned_free(void *p) {
    if (p) _aligned_free(p);
}

static inline int bxe_num_cpus(void) {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return (si.dwNumberOfProcessors > 0) ? (int)si.dwNumberOfProcessors : 1;
}

static inline double bxe_compat_now_s(void) {
    LARGE_INTEGER freq, ctr;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&ctr);
    return (double)ctr.QuadPart / (double)freq.QuadPart;
}

static inline int bxe_mmap_readonly(const char *path, bxe_file_map *out) {
    memset(out, 0, sizeof(*out));
    out->fd = -1;
    HANDLE hf = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hf == INVALID_HANDLE_VALUE) return -1;
    LARGE_INTEGER li;
    if (!GetFileSizeEx(hf, &li) || li.QuadPart < 24) {
        CloseHandle(hf);
        return -1;
    }
    HANDLE hm = CreateFileMappingA(hf, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hm) {
        CloseHandle(hf);
        return -1;
    }
    void *view = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        CloseHandle(hm);
        CloseHandle(hf);
        return -1;
    }
    out->hfile = hf;
    out->hmap = hm;
    out->map = (uint8_t *)view;
    out->size = (size_t)li.QuadPart;
    return 0;
}

static inline void bxe_munmap_readonly(bxe_file_map *m) {
    if (!m) return;
    if (m->map) UnmapViewOfFile(m->map);
    if (m->hmap) CloseHandle((HANDLE)m->hmap);
    if (m->hfile) CloseHandle((HANDLE)m->hfile);
    memset(m, 0, sizeof(*m));
    m->fd = -1;
}

static inline bxe_io_handle bxe_open_direct(const char *path, int want_direct, int *used_direct) {
    if (used_direct) *used_direct = 0;
    DWORD flags = FILE_ATTRIBUTE_NORMAL | (want_direct ? FILE_FLAG_NO_BUFFERING : 0);
    HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, flags, NULL);
    if (h != INVALID_HANDLE_VALUE && want_direct) {
        if (used_direct) *used_direct = 1;
        return h;
    }
    if (h == INVALID_HANDLE_VALUE && want_direct) {
        h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    }
    return h;
}

static inline void bxe_close_handle(bxe_io_handle h) {
    if (h != BXE_INVALID_IO) CloseHandle(h);
}

static inline int64_t bxe_pread_handle(bxe_io_handle h, void *buf, size_t nbytes, uint64_t off) {
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    ov.Offset = (DWORD)(off & 0xFFFFFFFFULL);
    ov.OffsetHigh = (DWORD)(off >> 32);
    DWORD got = 0;
    if (!ReadFile(h, buf, (DWORD)nbytes, &got, &ov)) return -1;
    return (int64_t)got;
}

static inline int bxe_sock_init(void) {
    WSADATA wd;
    return (WSAStartup(MAKEWORD(2, 2), &wd) == 0) ? 0 : -1;
}

static inline void bxe_sock_close(bxe_sock_t s) {
    if (s != BXE_INVALID_SOCK) closesocket(s);
}

static inline int bxe_compat_poll_cancel_stdin(void) {
    HANDLE hi = GetStdHandle(STD_INPUT_HANDLE);
    DWORD avail = 0;
    if (hi && PeekNamedPipe(hi, NULL, 0, NULL, &avail, NULL) && avail > 0) {
        char buf[64];
        DWORD got = 0;
        if (ReadFile(hi, buf, (avail < sizeof(buf)) ? avail : (DWORD)sizeof(buf), &got, NULL)) {
            for (DWORD i = 0; i < got; i++) if (buf[i] == '!') return 1;
        }
    }
    return 0;
}

/* Minimal Win32 pthread shim (used when compiling without winpthreads / MSVC). */
#if defined(_MSC_VER) || !defined(__MINGW32__)
typedef HANDLE pthread_t;
typedef CRITICAL_SECTION pthread_mutex_t;
typedef CONDITION_VARIABLE pthread_cond_t;

static inline int pthread_mutex_init(pthread_mutex_t *m, const void *attr) {
    (void)attr; InitializeCriticalSection(m); return 0;
}
static inline int pthread_mutex_destroy(pthread_mutex_t *m) {
    DeleteCriticalSection(m); return 0;
}
static inline int pthread_mutex_lock(pthread_mutex_t *m) {
    EnterCriticalSection(m); return 0;
}
static inline int pthread_mutex_unlock(pthread_mutex_t *m) {
    LeaveCriticalSection(m); return 0;
}
static inline int pthread_cond_init(pthread_cond_t *c, const void *attr) {
    (void)attr; InitializeConditionVariable(c); return 0;
}
static inline int pthread_cond_destroy(pthread_cond_t *c) {
    (void)c; return 0;
}
static inline int pthread_cond_wait(pthread_cond_t *c, pthread_mutex_t *m) {
    return SleepConditionVariableCS(c, m, INFINITE) ? 0 : -1;
}
static inline int pthread_cond_broadcast(pthread_cond_t *c) {
    WakeAllConditionVariable(c); return 0;
}
typedef struct {
    void *(*fn)(void *);
    void *arg;
} _bxe_win_th_ctx;
static inline DWORD WINAPI _bxe_win_th_tramp(LPVOID p) {
    _bxe_win_th_ctx *c = (_bxe_win_th_ctx *)p;
    void *(*fn)(void *) = c->fn;
    void *arg = c->arg;
    free(c);
    (void)fn(arg);
    return 0;
}
static inline int pthread_create(pthread_t *t, const void *attr, void *(*fn)(void *), void *arg) {
    (void)attr;
    _bxe_win_th_ctx *c = (_bxe_win_th_ctx *)malloc(sizeof(*c));
    if (!c) return -1;
    c->fn = fn;
    c->arg = arg;
    HANDLE h = CreateThread(NULL, 0, _bxe_win_th_tramp, c, 0, NULL);
    if (!h) { free(c); return -1; }
    *t = h;
    return 0;
}
static inline int pthread_join(pthread_t t, void **ret) {
    (void)ret;
    WaitForSingleObject(t, INFINITE);
    CloseHandle(t);
    return 0;
}
#endif

#else /* POSIX (Linux / macOS) */

#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef int bxe_io_handle;
#define BXE_INVALID_IO (-1)
typedef int bxe_sock_t;
#define BXE_INVALID_SOCK (-1)

typedef struct {
    void *hfile;
    void *hmap;
    uint8_t *map;
    size_t size;
    int fd;
} bxe_file_map;

static inline void *bxe_aligned_alloc(size_t align, size_t size) {
    void *p = NULL;
    if (posix_memalign(&p, align, size) != 0) return NULL;
    return p;
}

static inline void bxe_aligned_free(void *p) {
    free(p);
}

static inline int bxe_num_cpus(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return (n > 0) ? (int)n : 1;
}

static inline double bxe_compat_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline int bxe_mmap_readonly(const char *path, bxe_file_map *out) {
    memset(out, 0, sizeof(*out));
    out->fd = open(path, O_RDONLY);
    if (out->fd < 0) return -1;
    struct stat st;
    if (fstat(out->fd, &st) != 0 || st.st_size < 24) {
        close(out->fd);
        out->fd = -1;
        return -1;
    }
    size_t sz = (size_t)st.st_size;
    void *view = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, out->fd, 0);
    if (view == MAP_FAILED) {
        close(out->fd);
        out->fd = -1;
        return -1;
    }
    out->map = (uint8_t *)view;
    out->size = sz;
    return 0;
}

static inline void bxe_munmap_readonly(bxe_file_map *m) {
    if (!m) return;
    if (m->map) munmap(m->map, m->size);
    if (m->fd >= 0) close(m->fd);
    memset(m, 0, sizeof(*m));
    m->fd = -1;
}

static inline bxe_io_handle bxe_open_direct(const char *path, int want_direct, int *used_direct) {
    if (used_direct) *used_direct = 0;
    int flags = O_RDONLY;
#ifdef O_DIRECT
    if (want_direct) {
        int fd = open(path, flags | O_DIRECT);
        if (fd >= 0) {
            if (used_direct) *used_direct = 1;
            return fd;
        }
    }
#endif
    int fd = open(path, flags);
#if !defined(O_DIRECT) && defined(F_NOCACHE)
    if (fd >= 0 && want_direct && fcntl(fd, F_NOCACHE, 1) == 0) {
        if (used_direct) *used_direct = 1;
    }
#endif
    return fd;
}

static inline void bxe_close_handle(bxe_io_handle h) {
    if (h >= 0) close(h);
}

static inline int64_t bxe_pread_handle(bxe_io_handle h, void *buf, size_t nbytes, uint64_t off) {
    return (int64_t)pread(h, buf, nbytes, (off_t)off);
}

static inline int bxe_sock_init(void) { return 0; }

static inline void bxe_sock_close(bxe_sock_t s) {
    if (s >= 0) close(s);
}

#endif /* _WIN32 */

#endif /* BXE_COMPAT_H */
