// SPDX-License-Identifier: MIT
/*
 * Live test of nvidia_rs's dma-buf export by CUDA device pointer (tools/nv_rs_dmabuf.h), which bypasses
 * libcuda's DMA_BUF_SUPPORTED gate.
 *
 *   1. cuMemAlloc 4 MiB, fill pattern A with cuMemcpyHtoD
 *   2. export the whole allocation (mmap allowed); fd size == 4 MiB
 *   3. mmap the dma-buf: it must read pattern A (proves the fd is that VRAM)
 *   4. write pattern B through the mmap; cuMemcpyDtoH must read pattern B
 *   5. export a 1 MiB sub-range at +1 MiB; its mmap must match the same bytes
 *   6. an unmapped GPU address and an unaligned size must be refused, and so must a MAP_PRIVATE mmap
 *   7. revocation reaches CPU mappings: a cuMemCreate/cuMemMap allocation is exported and mmap()ed, then
 *      unmapped and released (an RM free); touching the old mapping must fault (SIGBUS), not reach VRAM
 *      that may already belong to another allocation
 *
 * Build: gcc -O2 -Wall -Wextra -o target/cuda_dmabuf_uvm_export_test tools/cuda_dmabuf_uvm_export_test.c -ldl
 * Run:   cuda_dmabuf_uvm_export_test /path/to/libcuda.so.1
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "nv_rs_dmabuf.h"

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef uint64_t CUdeviceptr;

static CUresult (*p_cuInit)(unsigned);
static CUresult (*p_cuDeviceGet)(CUdevice *, int);
static CUresult (*p_cuCtxCreate_v2)(CUcontext *, unsigned, CUdevice);
static CUresult (*p_cuCtxSynchronize)(void);
static CUresult (*p_cuMemAlloc_v2)(CUdeviceptr *, size_t);
static CUresult (*p_cuMemFree_v2)(CUdeviceptr);
static CUresult (*p_cuMemcpyHtoD_v2)(CUdeviceptr, const void *, size_t);
static CUresult (*p_cuMemcpyDtoH_v2)(void *, CUdeviceptr, size_t);
static CUresult (*p_cuCtxDestroy_v2)(CUcontext);

/* cuMem* VMM: releasing the handle is always an RM free (no CUDA pool in between) */
typedef struct { int type; int id; } CUmemLocation;
typedef struct {
    int type;
    int requestedHandleTypes;
    CUmemLocation location;
    void *win32HandleMetaData;
    struct { unsigned char compressionType, gpuDirectRDMACapable; unsigned short usage; unsigned char reserved[4]; } allocFlags;
} CUmemAllocationProp;
typedef struct { CUmemLocation location; int flags; } CUmemAccessDesc;
static CUresult (*p_cuMemGetAllocationGranularity)(size_t *, const CUmemAllocationProp *, int);
static CUresult (*p_cuMemCreate)(uint64_t *, size_t, const CUmemAllocationProp *, unsigned long long);
static CUresult (*p_cuMemAddressReserve)(CUdeviceptr *, size_t, size_t, CUdeviceptr, unsigned long long);
static CUresult (*p_cuMemMap)(CUdeviceptr, size_t, size_t, uint64_t, unsigned long long);
static CUresult (*p_cuMemSetAccess)(CUdeviceptr, size_t, const CUmemAccessDesc *, size_t);
static CUresult (*p_cuMemUnmap)(CUdeviceptr, size_t);
static CUresult (*p_cuMemRelease)(uint64_t);
static CUresult (*p_cuMemAddressFree)(CUdeviceptr, size_t);

static sigjmp_buf fault_jmp;
static void on_fault(int sig)
{
    siglongjmp(fault_jmp, sig);
}

/* 0 when reading the byte faulted with SIGBUS/SIGSEGV, 1 when it read fine */
static int readable(volatile const uint8_t *p, uint8_t *out)
{
    struct sigaction sa = { .sa_handler = on_fault }, old_bus, old_segv;
    int sig, ok;

    sigemptyset(&sa.sa_mask);
    sigaction(SIGBUS, &sa, &old_bus);
    sigaction(SIGSEGV, &sa, &old_segv);
    sig = sigsetjmp(fault_jmp, 1);
    if (sig == 0) {
        *out = *p;
        ok = 1;
    } else {
        ok = 0;
    }
    sigaction(SIGBUS, &old_bus, NULL);
    sigaction(SIGSEGV, &old_segv, NULL);
    return ok;
}

#define SZ (4u << 20)
#define SUB_OFF (1u << 20)
#define SUB_SZ (1u << 20)

#define LOAD(lib, n) do { p_##n = dlsym(lib, #n); if (!p_##n) { fprintf(stderr, "dlsym %s\n", #n); return 1; } } while (0)
#define CK(e) do { CUresult r_ = (e); if (r_) { fprintf(stderr, "FAIL: %s -> CUresult=%d\n", #e, r_); return 1; } } while (0)

static int fails;
static void result(const char *name, int ok, const char *detail)
{
    printf("%s: %s%s%s\n", ok ? "PASS" : "FAIL", name, detail ? " - " : "", detail ? detail : "");
    if (!ok)
        fails++;
}

static size_t first_diff(const uint8_t *a, const uint8_t *b, size_t n)
{
    for (size_t i = 0; i < n; i++)
        if (a[i] != b[i])
            return i;
    return n;
}

int main(int argc, char **argv)
{
    const char *libpath = argc > 1 ? argv[1] : "libcuda.so.1";
    void *lib = dlopen(libpath, RTLD_NOW);
    CUdevice dev;
    CUcontext ctx;
    CUdeviceptr d = 0;
    uint8_t *a = malloc(SZ), *b = malloc(SZ), *back = malloc(SZ);
    uint32_t st = 0;
    char msg[256];
    int fd, fd2;

    if (!lib) { fprintf(stderr, "dlopen %s: %s\n", libpath, dlerror()); return 1; }
    if (!a || !b || !back) return 1;
    LOAD(lib, cuInit); LOAD(lib, cuDeviceGet); LOAD(lib, cuCtxCreate_v2); LOAD(lib, cuCtxSynchronize);
    LOAD(lib, cuMemAlloc_v2); LOAD(lib, cuMemFree_v2); LOAD(lib, cuMemcpyHtoD_v2); LOAD(lib, cuMemcpyDtoH_v2);
    LOAD(lib, cuCtxDestroy_v2);
    LOAD(lib, cuMemGetAllocationGranularity); LOAD(lib, cuMemCreate); LOAD(lib, cuMemAddressReserve);
    LOAD(lib, cuMemMap); LOAD(lib, cuMemSetAccess); LOAD(lib, cuMemUnmap); LOAD(lib, cuMemRelease);
    LOAD(lib, cuMemAddressFree);

    CK(p_cuInit(0));
    CK(p_cuDeviceGet(&dev, 0));
    CK(p_cuCtxCreate_v2(&ctx, 0, dev));
    CK(p_cuMemAlloc_v2(&d, SZ));
    printf("cuMemAlloc: 0x%llx (%u bytes)\n", (unsigned long long)d, SZ);
    for (size_t i = 0; i < SZ; i++) {
        a[i] = (uint8_t)(i * 7 + 1 + (i >> 12));
        b[i] = (uint8_t)~(i * 13 + 5 + (i >> 9));
    }
    CK(p_cuMemcpyHtoD_v2(d, a, SZ));
    CK(p_cuCtxSynchronize());

    /* 2. export */
    fd = nv_rs_export_dmabuf(d, SZ, NV_RS_DMABUF_ALLOW_MMAP, &st);
    snprintf(msg, sizeof(msg), "fd=%d status=0x%x errno=%d", fd, st, fd < 0 ? errno : 0);
    result("export whole allocation", fd >= 0, msg);
    if (fd < 0) { printf("RESULT: FAIL (%d)\n", fails); return 1; }
    {
        off_t end = lseek(fd, 0, SEEK_END);
        snprintf(msg, sizeof(msg), "lseek(SEEK_END)=%lld", (long long)end);
        result("dma-buf size", end == (off_t)SZ, msg);
        lseek(fd, 0, SEEK_SET);
    }

    /* 3. read through the dma-buf */
    {
        uint8_t *m = mmap(NULL, SZ, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (m == MAP_FAILED) {
            snprintf(msg, sizeof(msg), "mmap errno=%d (%s)", errno, strerror(errno));
            result("mmap dma-buf", 0, msg);
        } else {
            size_t at;
            memcpy(back, m, SZ);
            at = first_diff(back, a, SZ);
            snprintf(msg, sizeof(msg), at == SZ ? "4 MiB match" : "first diff at 0x%zx: got %02x want %02x",
                     at, at < SZ ? back[at] : 0, at < SZ ? a[at] : 0);
            result("dma-buf reads what CUDA wrote", at == SZ, msg);

            /* 4. write through the dma-buf, read back with CUDA */
            memcpy(m, b, SZ);
            __sync_synchronize(); /* a locked instruction: drains the write-combining buffers on x86 */
            CK(p_cuCtxSynchronize());
            CK(p_cuMemcpyDtoH_v2(back, d, SZ));
            at = first_diff(back, b, SZ);
            snprintf(msg, sizeof(msg), at == SZ ? "4 MiB match" : "first diff at 0x%zx: got %02x want %02x",
                     at, at < SZ ? back[at] : 0, at < SZ ? b[at] : 0);
            result("CUDA reads what the dma-buf wrote", at == SZ, msg);
            munmap(m, SZ);
        }
    }

    /* 5. sub-range */
    fd2 = nv_rs_export_dmabuf(d + SUB_OFF, SUB_SZ, NV_RS_DMABUF_ALLOW_MMAP, &st);
    snprintf(msg, sizeof(msg), "fd=%d status=0x%x", fd2, st);
    result("export 1 MiB sub-range at +1 MiB", fd2 >= 0, msg);
    if (fd2 >= 0) {
        uint8_t *m = mmap(NULL, SUB_SZ, PROT_READ, MAP_SHARED, fd2, 0);
        if (m == MAP_FAILED) {
            result("mmap sub-range", 0, strerror(errno));
        } else {
            size_t at = first_diff(m, b + SUB_OFF, SUB_SZ);
            snprintf(msg, sizeof(msg), at == SUB_SZ ? "1 MiB match" : "first diff at +0x%zx", at);
            result("sub-range is the right VRAM", at == SUB_SZ, msg);
            munmap(m, SUB_SZ);
        }
        close(fd2);
    }

    /* 6. refusals */
    /* (not d + SZ: CUDA may sub-allocate from a larger RM allocation, so that can be mapped too) */
    fd2 = nv_rs_export_dmabuf(0x10000, 0x1000, 0, &st);
    snprintf(msg, sizeof(msg), "fd=%d status=0x%x", fd2, st);
    result("unmapped GPU address refused", fd2 < 0, msg);
    if (fd2 >= 0) close(fd2);
    fd2 = nv_rs_export_dmabuf(d, 100, 0, &st);
    snprintf(msg, sizeof(msg), "fd=%d status=0x%x", fd2, st);
    result("unaligned size refused", fd2 < 0, msg);
    if (fd2 >= 0) close(fd2);
    {
        /* a private (COW) mapping of a PFN-mapped dma-buf must be refused, not faulted in */
        void *pm = mmap(NULL, SUB_SZ, PROT_READ, MAP_PRIVATE, fd, 0);
        snprintf(msg, sizeof(msg), "%s", pm == MAP_FAILED ? strerror(errno) : "mapped");
        result("MAP_PRIVATE mmap refused", pm == MAP_FAILED && errno == EINVAL, msg);
        if (pm != MAP_FAILED)
            munmap(pm, SUB_SZ);
    }

    /* 7. revocation zaps CPU mappings */
    {
        CUmemAllocationProp prop = { .type = 1 /* PINNED */, .location = { 1 /* DEVICE */, dev } };
        CUmemAccessDesc acc = { .location = { 1, dev }, .flags = 3 /* PROT_READWRITE */ };
        size_t gran = 0, vsz;
        uint64_t h = 0;
        CUdeviceptr va = 0;
        uint8_t *m, v = 0;
        int vfd;

        CK(p_cuMemGetAllocationGranularity(&gran, &prop, 0));
        vsz = (SUB_SZ + gran - 1) / gran * gran;
        CK(p_cuMemCreate(&h, vsz, &prop, 0));
        CK(p_cuMemAddressReserve(&va, vsz, 0, 0, 0));
        CK(p_cuMemMap(va, vsz, 0, h, 0));
        CK(p_cuMemSetAccess(va, vsz, &acc, 1));
        vfd = nv_rs_export_dmabuf(va, vsz, NV_RS_DMABUF_ALLOW_MMAP, &st);
        m = vfd >= 0 ? mmap(NULL, vsz, PROT_READ | PROT_WRITE, MAP_SHARED, vfd, 0) : MAP_FAILED;
        if (m == MAP_FAILED) {
            snprintf(msg, sizeof(msg), "export fd=%d status=0x%x, mmap %s", vfd, st, strerror(errno));
            result("mmap of a cuMemMap export", 0, msg);
        } else {
            int before, after;

            m[0] = 0x3c;
            __sync_synchronize();
            before = readable(m, &v) && v == 0x3c;
            CK(p_cuMemUnmap(va, vsz));
            CK(p_cuMemRelease(h));
            CK(p_cuMemAddressFree(va, vsz));
            after = readable(m, &v);
            snprintf(msg, sizeof(msg), "before the free: %s; after: %s", before ? "readable" : "NOT readable",
                     after ? "still readable (mapping outlived the memory)" : "faults");
            result("revocation zaps the CPU mapping", before && !after, msg);
            munmap(m, vsz);
        }
        if (vfd >= 0)
            close(vfd);
    }

    close(fd);
    CK(p_cuMemFree_v2(d));
    CK(p_cuCtxDestroy_v2(ctx));
    printf("RESULT: %s (%d failed)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
