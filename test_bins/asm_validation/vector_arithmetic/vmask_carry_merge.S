# Masked compute ops next to the ops whose vm = 0 form is NOT a mask.
#
# vadc/vmadc/vsbc/vmsbc read v0 as a carry/borrow input and vmerge/vfmerge
# read it as a per-lane select, so all vl body lanes of them execute whatever
# v0 holds. Only a real v0.t op turns lanes off.
#
# vl = 8 at e64, v0 = 0b01010101: four lanes on, four off. Per iteration, over
# 100 iterations:
#
#   masked_ops       2 ops x 8 elements, 2 x 4 turned off
#                    -> vector_elements 1600, vector_elements_inactive 800
#   carry_merge_ops  8 ops x 8 elements, nothing turned off
#                    -> vector_elements 6400, vector_elements_inactive 0
#
# Each of the two masked ops shows 400 inactive elements at its own PC.

.section .text
.global _start

_start:
    li t0, 8
    vsetvli zero, t0, e64, m1, ta, mu

    vid.v v1
    vid.v v2
    li t1, 3
    fmv.d.x ft0, t1
    li t2, 0x55                     # lanes 0, 2, 4, 6
    vmv.s.x v0, t2

    li t4, 100

masked_ops:
    vadd.vv v3, v1, v2, v0.t
    vfadd.vv v4, v1, v2, v0.t

carry_merge_ops:
    vmerge.vvm v5, v1, v2, v0
    vmerge.vxm v5, v1, t1, v0
    vmerge.vim v5, v1, 7, v0
    vfmerge.vfm v5, v1, ft0, v0
    vadc.vvm v6, v1, v2, v0
    vmadc.vvm v7, v1, v2, v0
    vsbc.vvm v6, v1, v2, v0
    vmsbc.vvm v7, v1, v2, v0

loop_tail:
    addi t4, t4, -1
    bnez t4, masked_ops

end:
    li a7, 93
    li a0, 0
    ecall
