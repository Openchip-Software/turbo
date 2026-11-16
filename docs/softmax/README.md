# Softmax Demo

A minimal C implementation of the softmax function, with a benchmark harness
and optional RISC-V Vector (RVV) acceleration.

---

## Algorithm

Softmax converts a vector of K real numbers into a probability distribution:

```
σ(z)_i = exp(z_i) / Σ_j exp(z_j)
```

Each output is in (0, 1) and all outputs sum to 1.

### Numerical stability

Subtracting the maximum element before exponentiation avoids overflow without
changing the result (the constant cancels in numerator and denominator):

```
σ(z)_i = exp(z_i - max(z)) / Σ_j exp(z_j - max(z))
```

### Three-pass implementation

1. **Find max** — single pass to get `max_val`
2. **Exponentiate and sum** — compute `exp(z_i - max_val)` in-place and
   accumulate `sum`
3. **Normalize** — multiply each element by `1 / sum`

---

## Wikipedia Example

Input `z = [1, 2, 3, 4, 1, 2, 3]`:

| i | z_i | exp(z_i - 4) | σ(z)_i  |
|---|-----|-------------|---------|
| 0 | 1   | 0.0498      | 0.0236  |
| 1 | 2   | 0.1353      | 0.0643  |
| 2 | 3   | 0.3679      | 0.1747  |
| 3 | 4   | 1.0000      | 0.4748  |
| 4 | 1   | 0.0498      | 0.0236  |
| 5 | 2   | 0.1353      | 0.0643  |
| 6 | 3   | 0.3679      | 0.1747  |

Sum ≈ 1.0000

---

## Build and Run

`softmax.c` holds the driver, the double-precision reference check and the
benchmark. The kernel itself is selected at compile time from one of two
headers, so both variants run identical harness code:

| Define | Header | Kernel |
|--------|--------|--------|
| `SOFTMAX_IMPL_START` | `softmax_start.h` | plain scalar C, libm `expf` |
| `SOFTMAX_IMPL_OPTIMIZED` | `softmax_optimized.h` | RVV 1.0 intrinsics, polynomial `expf` |

```bash
# Build both: softmax_start.riscv and softmax_optimized.riscv
make

# Run both (under qemu-riscv64 by default; RUNNER= to run natively)
make run

# Dump the softmax function of each into softmax_{start,optimized}.objdump
make objdump
diff softmax_start.objdump softmax_optimized.objdump

# Clean
make clean
```

### Regions of interest (ROIs)

Both kernels mark their three passes as RAVE regions (`rave_begin_region` /
`rave_end_region`), so a trace can attribute cost to each pass. By default the
markers compile away to nothing. To enable them, build with `-DROIS`:

```bash
make clean
make CFLAGS_EXTRA=-DROIS
```

This needs `rave_user_events.h`, which is not included in this repository.
Download it from the RAVE repository and place it in this directory (it is
found through `-I.`):

<https://repo.hca.bsc.es/gitlab/pvizcaino/rave/-/blob/main/rave_sources/interfaces/rvv/rave_user_events.h>

### Compiler flags

| Flag | Purpose |
|------|---------|
| `-O3` | Aggressive scalar/auto-vectorisation optimisations |
| `-march=rv64gcv` | Enable RISC-V base ISA + G extensions + Vector extension |
| `__attribute__((noinline))` | Prevent inlining so `objdump` can isolate the function |
