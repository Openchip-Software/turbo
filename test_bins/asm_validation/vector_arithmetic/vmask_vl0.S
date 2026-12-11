# Masked ops at vl = 0, in the same block as another masked op.
#
# A masked op at vl = 0 turns no lane off, but it is still an executed masked
# instruction, so it still carries its (zero) MASK record: the consumer pops
# one record per masked execution and cannot know vl = 0 lanes were skipped
# without one. The tracer used to drop the record for a masked *compute* op at
# vl = 0 (while emitting the 0 for a masked memory op), so the block below
# carried one record for its two masked ops.
#
# Per iteration, over 100 iterations, with v0 = 0b01010101:
#
#   vl0_ops   vadd.vv v0.t and vle64.v v0.t at vl = 0: no elements, 0 inactive
#   vl8_ops   vadd.vv v0.t at vl = 8: 8 elements, 4 off -> 800 / 400
#
# Each vsetivli ends its block, so vl0_ops' two masked ops share one block.

.section .text
.global _start

_start:
    li t0, 8
    vsetvli zero, t0, e64, m1, ta, mu
    vid.v v1
    vid.v v2
    li t1, 0x55                     # lanes 0, 2, 4, 6
    vmv.s.x v0, t1
    la a0, source_data

    li t4, 100

loop:
    vsetivli zero, 0, e64, m1, ta, mu

vl0_ops:
    vadd.vv v3, v1, v2, v0.t
    vle64.v v4, (a0), v0.t
    vsetivli zero, 8, e64, m1, ta, mu

vl8_ops:
    vadd.vv v3, v1, v2, v0.t
    addi t4, t4, -1
    bnez t4, loop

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
