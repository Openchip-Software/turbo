// SPDX-License-Identifier: Apache-2.0
// JIT scenarios for Turbo's JIT support. Each mode generates two tiny
// kernels at run time and runs each once with a0 = N:
//
//   kernel(a0): t0 = 0; while (a0) { t0 OP= a0; a0--; } return t0;
//
// with OP = add for the first kernel and sub for the second. Each call
// retires 4N + 4 instructions, N of them the add/sub.
//
// Built by `make -f Makefile.tests jit-concepts`; run by crates/turbo/tests/jit.rs.
//
// Modes:
//   rewrite  one RWX buffer, the add rewritten to sub in place
//   remap    munmap the buffer and map a fresh one (likely same address)
//   memfd    W^X: written through an RW view of a memfd, run through an
//            RX view of the same memory (exec mapping is /memfd:... (deleted))
//   jitdump  like rewrite, but names published in a jitdump (perf's
//            jit-<pid>.dump + PROT_EXEC marker mmap) instead of a perf map
//   anon     like rewrite, no names published: Turbo names by mapping
//
// Except in jitdump/anon mode, kernels are named in /tmp/perf-<pid>.map,
// written before the code first runs, as real JITs (oneDNN, V8, ...) do.
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define N 100000L
#define OP_ADD 0x00a282b3u /* add t0, t0, a0 */
#define OP_SUB 0x40a282b3u /* sub t0, t0, a0 */

typedef long (*fn)(long);

static void emit(uint32_t *p, uint32_t op) {
    const uint32_t code[] = {
        0x00000293, /* li   t0, 0       */
        0x00050863, /* beqz a0, done    */
        op,         /* t0 op= a0        */
        0xfff50513, /* addi a0, a0, -1  */
        0xff5ff06f, /* j    loop        */
        0x00028513, /* done: mv a0, t0  */
        0x00008067, /* ret              */
    };
    memcpy(p, code, sizeof code);
    __builtin___clear_cache((char *)p, (char *)p + sizeof code);
}
#define CODE_BYTES (7 * 4)

static void perf_map(void *p, const char *name) {
    char path[64];
    snprintf(path, sizeof path, "/tmp/perf-%d.map", getpid());
    FILE *f = fopen(path, "a");
    if (!f) return;
    fprintf(f, "%lx %x %s\n", (unsigned long)p, CODE_BYTES, name);
    fclose(f);
}

/* Minimal perf jitdump writer (tools/perf/Documentation/jitdump-specification.txt). */
static int jd_fd = -1;
static uint64_t jd_index;
static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000u + ts.tv_nsec;
}
static void jitdump_open(void) {
    char path[64];
    snprintf(path, sizeof path, "/tmp/jit-%d.dump", getpid());
    jd_fd = open(path, O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (jd_fd < 0) return;
    struct { uint32_t magic, version, size, elf_mach, pad1, pid; uint64_t ts, flags; } h = {
        0x4A695444, 1, sizeof h, 243 /* EM_RISCV */, 0, (uint32_t)getpid(), now_ns(), 0};
    if (write(jd_fd, &h, sizeof h) != sizeof h) return;
    /* The marker mmap perf looks for; also how Turbo finds this file. */
    mmap(NULL, 4096, PROT_READ | PROT_EXEC, MAP_PRIVATE, jd_fd, 0);
}
static void jitdump_load(void *p, const char *name) {
    if (jd_fd < 0) return;
    struct __attribute__((packed)) {
        uint32_t id, total_size; uint64_t ts;
        uint32_t pid, tid; uint64_t vma, code_addr, code_size, code_index;
    } r = {0, 0, now_ns(), (uint32_t)getpid(), (uint32_t)getpid(),
           (uint64_t)p, (uint64_t)p, CODE_BYTES, jd_index++};
    r.total_size = sizeof r + strlen(name) + 1 + CODE_BYTES;
    if (write(jd_fd, &r, sizeof r) < 0 || write(jd_fd, name, strlen(name) + 1) < 0 ||
        write(jd_fd, p, CODE_BYTES) < 0)
        perror("jitdump");
}

static void *rwx(void) {
    void *p = mmap(NULL, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { perror("mmap"); exit(1); }
    return p;
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "rewrite";
    long r1, r2;
    void *p1, *p2;
    if (!strcmp(mode, "rewrite") || !strcmp(mode, "anon") || !strcmp(mode, "jitdump")) {
        int named = strcmp(mode, "anon") != 0, jd = !strcmp(mode, "jitdump");
        if (jd) jitdump_open();
        p1 = p2 = rwx();
        emit(p1, OP_ADD);
        if (jd) jitdump_load(p1, "jit:kernel_add");
        else if (named) perf_map(p1, "jit:kernel_add");
        r1 = ((fn)p1)(N);
        emit(p2, OP_SUB);
        if (jd) jitdump_load(p2, "jit:kernel_sub");
        else if (named) perf_map(p2, "jit:kernel_sub");
        r2 = ((fn)p2)(N);
    } else if (!strcmp(mode, "remap")) {
        p1 = rwx();
        emit(p1, OP_ADD);
        perf_map(p1, "jit:kernel_add");
        r1 = ((fn)p1)(N);
        munmap(p1, 4096);
        p2 = rwx();
        emit(p2, OP_SUB);
        perf_map(p2, "jit:kernel_sub");
        r2 = ((fn)p2)(N);
    } else if (!strcmp(mode, "memfd")) {
        int fd = memfd_create("jit", 0);
        if (fd < 0 || ftruncate(fd, 8192)) { perror("memfd"); return 1; }
        uint32_t *w = mmap(NULL, 8192, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        char *x = mmap(NULL, 8192, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0);
        if (w == MAP_FAILED || x == MAP_FAILED) { perror("mmap"); return 1; }
        emit(w, OP_ADD);
        emit(w + 1024, OP_SUB); /* second kernel on the next page */
        p1 = x;
        p2 = x + 4096;
        __builtin___clear_cache(x, x + 8192);
        perf_map(p1, "jit:kernel_add");
        perf_map(p2, "jit:kernel_sub");
        r1 = ((fn)p1)(N);
        r2 = ((fn)p2)(N);
    } else {
        fprintf(stderr, "usage: %s rewrite|remap|memfd|jitdump|anon\n", argv[0]);
        return 2;
    }
    printf("%s: %p %ld %p %ld\n", mode, p1, r1, p2, r2);
    return !(r1 == N * (N + 1) / 2 && r2 == -N * (N + 1) / 2);
}
