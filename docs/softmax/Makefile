SHELL   = /bin/bash
CC      = clang
OBJDUMP = llvm-objdump
# Emulator used by `make run`; leave empty to run natively on RISC-V hardware.
RUNNER  = qemu-riscv64
CFLAGS  = --target=riscv64-linux-gnu --sysroot=/usr/riscv64-linux-gnu -O3 -g -march=rv64gcv -Wall -Wextra -I.
LDFLAGS = -static -lm
# Region-of-interest (ROI) markers are compiled out by default. Add -DROIS to
# enable them; this requires rave_user_events.h (downloaded separately) to be
# on the include path, e.g.: make CFLAGS_EXTRA=-DROIS
CFLAGS += $(CFLAGS_EXTRA)

SRC      = softmax.c
VARIANTS = start optimized
TARGETS  = $(addprefix softmax_,$(addsuffix .riscv,$(VARIANTS)))
DUMPS    = $(addprefix softmax_,$(addsuffix .objdump,$(VARIANTS)))

.PHONY: all run objdump clean

all: $(TARGETS)

# One source file, compiled once per kernel header. The -D selects which
# header softmax.c pulls in.
softmax_start.riscv: $(SRC) softmax_start.h
	$(CC) $(CFLAGS) -DSOFTMAX_IMPL_START -o $@ $(SRC) $(LDFLAGS)

softmax_optimized.riscv: $(SRC) softmax_optimized.h
	$(CC) $(CFLAGS) -DSOFTMAX_IMPL_OPTIMIZED -o $@ $(SRC) $(LDFLAGS)

run: $(TARGETS)
	@for t in $(TARGETS); do $(RUNNER) ./$$t || exit 1; echo; done

# Dump only the softmax function's instructions, one file per variant, so the
# two can be diffed: diff softmax_start.objdump softmax_optimized.objdump
objdump: $(DUMPS)

%.objdump: %.riscv
	$(OBJDUMP) -d --no-show-raw-insn $< \
	  | awk 'f && /^[0-9a-f]+ <[^>]+>:/{exit} /^[0-9a-f]+ <softmax>:/{f=1} f' > $@
	@test -s $@ || { echo "error: $@ is empty -- is $(OBJDUMP) installed?"; rm -f $@; exit 1; }
	@echo "wrote $@ ($$(wc -l < $@) lines)"

clean:
	rm -f $(TARGETS) $(DUMPS) softmax.riscv
