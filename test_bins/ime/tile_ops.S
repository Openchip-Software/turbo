# Integrated matrix extension (IME): tile loads/stores and matrix
# multiply-accumulates with known counts, for VLEN 16384.
#
# vtype e32, m1, lambda 16, vl = VLMAX = 512: a tile is 32 x 32 accumulators,
# or 32 lines of 16 words in memory. Each function runs 10 times:
#
#   tile_load     vmtl.v, leading dimension 64 words: 32 runs of 64 bytes,
#                 256 bytes apart  -> 512 elements, 2048 bytes, 32 lines
#   tile_load_t   vmttl.v, same leading dimension: 16 rows of 32 words
#                 (128 bytes)      -> 512 elements, 2048 bytes, 32 lines
#   tile_masked   vmtl.v v0.t with v0 = 0xffff: only the first line is active
#                                  -> 512 elements, 496 inactive, 1 line
#   mul_fp        vfwmmacc.vv, K = 32 -> 32 * 32 * 32 = 32768 MACs
#   mul_int       vmmacc.vv,   K = 16 -> 32 * 32 * 16 = 16384 MACs
#   mul_partial   vfwmmacc.vv at vl = 16: one column of 32
#                                  -> 32 * 32 = 1024 MACs
#   tile_store    vmts.v           -> 512 elements, 2048 bytes, 32 lines
#
# The accumulator is VLEN / (SEW * lambda^2) = 2 registers, hence even.
#
# Build with the openchip IME SDK's GCC, see the Makefile.

.section .text
.global _start
.option norvc

_start:
    li s0, 10
    la s1, buf
    li s2, 64
    li s3, (5 << 60) | (2 << 3)     # lambda 16, e32, m1
    li s4, 16
    vsetvli t0, zero, e8, m1, ta, ma
    vmv.v.i v1, 0
    vmv.v.i v2, 0
    vmv.v.i v0, 0
    vsetivli zero, 1, e64, m1, tu, ma
    li t1, 0xffff
    vmv.s.x v0, t1

loop:
    vsetvl t0, zero, s3
    call tile_load
    call tile_load_t
    call tile_masked
    call mul_fp
    call mul_int
    call tile_store
    vsetvl t0, s4, s3
    call mul_partial
    addi s0, s0, -1
    bnez s0, loop

    li a7, 93
    li a0, 0
    ecall

.macro func name
.global \name
.type \name, @function
\name:
.endm

func tile_load
    vmtl.v v4, (s1), s2
    ret
.size tile_load, . - tile_load
func tile_load_t
    vmttl.v v5, (s1), s2
    ret
.size tile_load_t, . - tile_load_t
func tile_masked
    vmtl.v v6, (s1), s2, v0.t
    ret
.size tile_masked, . - tile_masked
func mul_fp
    vfwmmacc.vv v8, v1, v2
    ret
.size mul_fp, . - mul_fp
func mul_int
    vmmacc.vv v10, v1, v2
    ret
.size mul_int, . - mul_int
func mul_partial
    vfwmmacc.vv v8, v1, v2
    ret
.size mul_partial, . - mul_partial
func tile_store
    vmts.v v8, (s1), s2
    ret
.size tile_store, . - tile_store

.section .bss
.balign 4096
buf:
    .zero 16384
