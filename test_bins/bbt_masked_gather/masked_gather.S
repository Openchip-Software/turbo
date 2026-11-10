#ifndef CASE
#define CASE 0
#endif
# Reproducer: BBT mem capture panics "address/stride ... does not fit in 56 bits".
# CASE=1 (default): masked vluxei64 whose masked-off lanes hold garbage (an FP
#   bit pattern). Legal per RVV spec: masked-off elements are never accessed.
# CASE=2: unit-stride vle64 with vl=0 and a garbage base. Also legal: no access.
    .globl _start
    .text
_start:
    la      t0, buf
    # --- CASE 1: masked gather with garbage inactive indices ---
    li      t1, 2
    vsetvli zero, t1, e64, m1, ta, mu
    li      t2, 0x42d6bcc41e900000      # double bits, like cloudsc's stale data
    vmv.v.x v8, t2                      # all indices garbage
    li      t3, 8
    vmv.s.x v8, zero                    # lane 0 index = 0 (valid)
    li      t4, 1
    vmv.s.x v0, t4                      # mask = 0b01: only lane 0 active
#if CASE != 2
    vluxei64.v v4, (t0), v8, v0.t       # lane 1 masked off -> never accessed
#endif
    # --- CASE 2: vl=0 with garbage base ---
    li      t1, 0
    vsetvli zero, t1, e64, m1, ta, ma   # vl = 0
    mv      t5, t2                      # garbage base
#if CASE != 1
    vle64.v v4, (t5)                    # vl=0 -> no access
#endif
    li      a0, 0
    li      a7, 93
    ecall
    .data
    .balign 64
buf: .zero 128
