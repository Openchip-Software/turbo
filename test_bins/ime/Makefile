# Needs an assembler with the integrated matrix extension, e.g. the openchip
# IME SDK's GCC.
CC := riscv64-openchip-linux-gnu-gcc

all: tile_ops.riscv

%.riscv: %.S
	$(CC) -march=rv64gcv_zvmma_zbb -nostdlib -static -o $@ $<

clean:
	rm -f *.riscv
