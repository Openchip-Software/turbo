# Masked segment and indexed loads: a lane turned off skips a whole segment.
#
# RVV 1.0 section 7.8: for segment ops "masking is also applied at the level
# of whole segments", so each lane v0 turns off leaves nf fields unaccessed.
# The element counters count nf fields per lane, so the inactive count must be
# scaled by nf too -- never by the raw lane count.
#
# vl = 8 at e64, v0 = 0b01010101, 100 iterations:
#
#   masked_segment  vlseg2e64.v v0.t: 2 x 8 fields, 2 x 4 off -> 1600 / 800
#   masked_indexed  vluxei64.v v0.t:  8 elements, 4 off       ->  800 / 400

.section .text
.global _start

_start:
    li t0, 8
    vsetvli zero, t0, e64, m1, ta, mu
    la a0, source_data
    vid.v v8
    vsll.vi v8, v8, 3               # indices i * 8
    li t1, 0x55                     # lanes 0, 2, 4, 6
    vmv.s.x v0, t1

    li t4, 100

masked_segment:
    vlseg2e64.v v2, (a0), v0.t

masked_indexed:
    vluxei64.v v4, (a0), v8, v0.t

loop_tail:
    addi t4, t4, -1
    bnez t4, masked_segment

end:
    li a7, 93
    li a0, 0
    ecall

.section .data
.align 6
source_data:
    .rept 16
    .dword 0x0123456789abcdef
    .endr
