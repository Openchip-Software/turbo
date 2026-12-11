# Masked loads, stores and compute ops in one block, each under a different v0.
#
# Every masked execution carries one MASK record (the inactive-lane count),
# emitted by the masked load/store's address capture callback when the tracer
# runs with mem_capture=on, and by a callback of its own otherwise -- and by a
# callback of its own for a masked compute op either way. The consumer pairs
# the records with the masked executions in order, so a record missing for one
# op would hand its successor's count to it.
#
# v0 changes between the ops, so each op's count is distinct and a count that
# lands on the wrong op shows. vl = 8 at e64, 100 iterations:
#
#   masked_load   vle64.v  under v0 = 0x55: 4 lanes off -> 400 inactive
#   masked_add    vadd.vv  under v0 = 0x01: 7 lanes off -> 700 inactive
#   masked_store  vse64.v  under v0 = 0x0f: 4 lanes off -> 400 inactive
#
# The whole loop body is one block: nothing in it ends a TB.

.section .text
.global _start

_start:
    li t0, 8
    vsetvli zero, t0, e64, m1, ta, mu

    la a0, source_data
    la a1, dest_data
    vid.v v1
    vid.v v2
    li t1, 0x55                     # lanes 0, 2, 4, 6
    li t2, 0x01                     # lane 0
    li t3, 0x0f                     # lanes 0..3

    li t4, 100

masked_load:
    vmv.s.x v0, t1
    vle64.v v4, (a0), v0.t

masked_add:
    vmv.s.x v0, t2
    vadd.vv v3, v1, v2, v0.t

masked_store:
    vmv.s.x v0, t3
    vse64.v v3, (a1), v0.t

loop_tail:
    addi t4, t4, -1
    bnez t4, masked_load

end:
    li a7, 93
    li a0, 0
    ecall

.section .data
.align 6
source_data:
    .rept 8
    .dword 0x0123456789abcdef
    .endr
dest_data:
    .rept 8
    .dword 0
    .endr
