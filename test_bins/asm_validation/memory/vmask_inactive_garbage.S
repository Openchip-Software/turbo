# Vector memory ops whose address operands are garbage because nothing is
# accessed through them.
#
# RVV never dereferences an inactive element, so compiled code leaves whatever is
# lying around in the registers it does not need: a masked gather's inactive
# index lanes, the base of a load in a vl = 0 tail, the base of a guarded load
# whose mask came out all-zero. dwarf-p-cloudsc (NEC build) does this, with stale
# FP data (0x42d6bcc41e900000, a double near 1e14) in those registers, and
# aborted the tracer: the mem capture took the garbage for an address and tripped
# the BBT encoding's 56-bit assert.
#
# Every op below runs fine on bare QEMU. What a cache footprint must show:
#
#   * the masked gather: lanes 0, 2, 4 and 6 only, at indices i * 64, so
#     exactly 4 distinct lines. The odd lanes hold the garbage.
#   * every other op: nothing at all -- but each is still an executed vector
#     memory instruction, so it still gets its (empty) capture group, which is
#     what keeps the later groups paired with the right instructions.
#
# Total: 4 lines, 4 cold misses, all at the gather's PC.

.section .text
.global _start

_start:
    li t0, 8
    vsetvli zero, t0, e64, m1, ta, mu

    la t2, source_data
    li t3, 0x42d6bcc41e900000       # the garbage cloudsc left behind

    # Indices: i * 64 on the even lanes, garbage on the odd ones.
    vid.v v8
    vsll.vi v8, v8, 6
    li t4, 0x55                     # lanes 0, 2, 4, 6
    vmv.s.x v0, t4
    vmv.v.x v9, t3
    vmerge.vvm v8, v9, v8, v0       # v8[i] = v0[i] ? i * 64 : garbage

    # 1. Partially masked gather: 4 lines, not 8 and not a garbage address.
    vluxei64.v v4, (t2), v8, v0.t

    # 2-5. Masked, with every element off: garbage base, stride and indices.
    vmv.s.x v0, zero
    vle64.v v5, (t3), v0.t
    vlse64.v v5, (t3), t3, v0.t
    vluxei64.v v5, (t3), v9, v0.t
    vse64.v v5, (t3), v0.t

    # 6-9. vl = 0: garbage base, stride and indices, unmasked.
    vsetivli zero, 0, e64, m1, ta, mu
    vle64.v v5, (t3)
    vlse64.v v5, (t3), t3
    vluxei64.v v5, (t3), v9
    vse64.v v5, (t3)

end:
    li a7, 93
    li a0, 0
    ecall

.section .data
.align 6
source_data:
    .rept 64
    .dword 0x0123456789abcdef
    .endr
