# v1 "repeated" fixture: one region, entered 10 times.
#
# Written in assembly (not C) so the instructions inside each region are
# exactly the ones below, independent of compiler scheduling and libc.
#
# RAVE v1 syntax:
#   rave_name_event(id, "name"):     and zero, <id>, <-1>   then the name
#   rave_name_value(id, v, "name"):  and zero, <id>, <v>    then the name
#   name encoding: li zero,-1; per char the low nibble first, one
#                  `lui zero, <nibble>` per nibble; li zero,-1
#   rave_event_and_value(id, v):     or zero, <id>, <v>
#
# Value 1 ("iterative loop") opens the region, value 0 ("end") closes it.
# Expected: 10 iterations x 1 instruction (the xori) = 10 instructions.

.section .text
.globl _start

_start:
  li s0, 1000             # event id
  li s1, -1
  li s2, 1                # value: "iterative loop"

  # rave_name_event(1000, "code_block")
  and zero, s0, s1
  li zero, -1
  lui zero, 3; lui zero, 6  # 'c' = 0x63
  lui zero, 15; lui zero, 6  # 'o' = 0x6f
  lui zero, 4; lui zero, 6  # 'd' = 0x64
  lui zero, 5; lui zero, 6  # 'e' = 0x65
  lui zero, 15; lui zero, 5  # '_' = 0x5f
  lui zero, 2; lui zero, 6  # 'b' = 0x62
  lui zero, 12; lui zero, 6  # 'l' = 0x6c
  lui zero, 15; lui zero, 6  # 'o' = 0x6f
  lui zero, 3; lui zero, 6  # 'c' = 0x63
  lui zero, 11; lui zero, 6  # 'k' = 0x6b
  li zero, -1

  # rave_name_value(1000, 0, "end")
  and zero, s0, zero
  li zero, -1
  lui zero, 5; lui zero, 6  # 'e' = 0x65
  lui zero, 14; lui zero, 6  # 'n' = 0x6e
  lui zero, 4; lui zero, 6  # 'd' = 0x64
  li zero, -1

  # rave_name_value(1000, 1, "iterative loop")
  and zero, s0, s2
  li zero, -1
  lui zero, 9; lui zero, 6  # 'i' = 0x69
  lui zero, 4; lui zero, 7  # 't' = 0x74
  lui zero, 5; lui zero, 6  # 'e' = 0x65
  lui zero, 2; lui zero, 7  # 'r' = 0x72
  lui zero, 1; lui zero, 6  # 'a' = 0x61
  lui zero, 4; lui zero, 7  # 't' = 0x74
  lui zero, 9; lui zero, 6  # 'i' = 0x69
  lui zero, 6; lui zero, 7  # 'v' = 0x76
  lui zero, 5; lui zero, 6  # 'e' = 0x65
  lui zero, 0; lui zero, 2  # ' ' = 0x20
  lui zero, 12; lui zero, 6  # 'l' = 0x6c
  lui zero, 15; lui zero, 6  # 'o' = 0x6f
  lui zero, 15; lui zero, 6  # 'o' = 0x6f
  lui zero, 0; lui zero, 7  # 'p' = 0x70
  li zero, -1

  li t0, 10               # iterations
loop:
  or zero, s0, s2         # begin "iterative loop"
  xori a6, a0, 1          # region body: 1 instruction
  or zero, s0, zero       # end "iterative loop"
  addi t0, t0, -1
  bnez t0, loop

  li a0, 0
  li a7, 93               # exit
  ecall
