# v2 "repeated" fixture: the same region names entered many times, both
# iteratively and from inside recursive regions.
#
# Written in assembly (not C) so the instructions inside each region are
# exactly the ones below, independent of compiler scheduling and libc.
#
# RAVE v2 syntax ({-1} is a register holding -1: read the name until \0):
#   rave_begin_region(name):  add zero, <&name>, {-1}
#   rave_end_region(name):    sub zero, <&name>, {-1}
#
# Equivalent C:
#   main()          { iterative(10); recursive(5); }
#   iterative(n)    { for (i < n) { begin("iterative loop"); xori; end(...); } }
#   recursive(n)    { if (n <= 0) return;
#                     begin(names[n]);
#                     iterative(1);
#                     begin("recursion-work"); xori; end("recursion-work");
#                     recursive(n - 1);
#                     end(names[n]); }
#
# Expected counts (the begin marker is not counted, the end marker is not
# counted, every instruction executed in between is -- including nested
# regions' markers):
#   iterative loop:      1 per iteration, 10 + 5 = 15
#   recursion-work:      1 per call, 5 calls     = 5
#   recursive_region_N:  R(N) = R(N-1) + 39, R(1) = 25
#                        -> 25, 64, 103, 142, 181
#
# Tally of recursive_region_N (between its begin and end markers):
#   li a0 + jal                                        2
#   iterative(1): la(2) blez, add xori sub addi bnez, ret 9
#   la str_work(2) + add xori sub                      5
#   addi a0 + jal                                      2
#   reload names[n]: la(2) slli add ld                 5
#                                                     --
#   own instructions                                  23
#   + recursive(0):   blez ret                         2   -> R(1) = 25
#   + recursive(N-1): blez addi sd sd mv la(2) slli add
#                     ld, begin, R(N-1), end,
#                     ld ld addi ret                  16 + R(N-1)
#
# `jal` is used instead of `call` so linker relaxation cannot change the
# instruction count (call = auipc+jalr, relaxable to jal).

.section .rodata
str_iterative:  .asciz "iterative loop"
str_work:       .asciz "recursion-work"
str_r1:         .asciz "recursive_region_1"
str_r2:         .asciz "recursive_region_2"
str_r3:         .asciz "recursive_region_3"
str_r4:         .asciz "recursive_region_4"
str_r5:         .asciz "recursive_region_5"

.balign 8
names:
  .dword 0, str_r1, str_r2, str_r3, str_r4, str_r5

.section .text
.globl _start

_start:
  li s1, -1               # {-1}, preserved across all calls

  li a0, 10
  jal ra, iterative

  li a0, 5
  jal ra, recursive

  li a0, 0
  li a7, 93               # exit
  ecall

# iterative(a0 = n); clobbers a0, a1, a6
iterative:
  la a1, str_iterative
  blez a0, 2f
1:
  add zero, a1, s1        # begin "iterative loop"
  xori a6, a0, 1          # region body: 1 instruction
  sub zero, a1, s1        # end "iterative loop"
  addi a0, a0, -1
  bnez a0, 1b
2:
  ret

# recursive(a0 = n)
recursive:
  blez a0, 9f
  addi sp, sp, -16
  sd ra, 8(sp)
  sd s0, 0(sp)
  mv s0, a0               # s0 = n, callee-saved

  la t0, names
  slli t1, s0, 3
  add t0, t0, t1
  ld t2, 0(t0)            # t2 = names[n]
  add zero, t2, s1        # begin names[n]

  li a0, 1
  jal ra, iterative

  la t3, str_work
  add zero, t3, s1        # begin "recursion-work"
  xori a6, a0, 1
  sub zero, t3, s1        # end "recursion-work"

  addi a0, s0, -1
  jal ra, recursive

  la t0, names            # reload names[n]; t2 was clobbered
  slli t1, s0, 3
  add t0, t0, t1
  ld t2, 0(t0)
  sub zero, t2, s1        # end names[n]

  ld s0, 0(sp)
  ld ra, 8(sp)
  addi sp, sp, 16
9:
  ret
