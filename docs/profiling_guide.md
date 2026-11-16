# Profiling Guide: Softmax with TURBO

This guide teaches you to measure a RISC-V program with TURBO and read the
results. The example is a softmax kernel in `docs/softmax/`. We profile a slow
version, change the code, and profile again.

The goal is to learn TURBO. The code changes are only there to give the
measurements something to show.

## 1. What TURBO does

- TURBO runs a RISC-V binary under QEMU user-mode emulation.
- A QEMU plugin records every instruction the program executes.
- TURBO then reports what ran: instruction counts, instruction mix, vector
  usage and the vector length (`VL`) of every vector instruction.
- It reports per function, and per **region of interest (ROI)** that you mark
  in the source.
- It does not measure time, it counts work done, and how efficiently that work
  was executed on the Risc-V architecture.
- Fewer instructions, and fully utilized vector registers typically indicate
  more efficient code.

See the top-level `README.md` to build TURBO and QEMU. Then check your setup:

```bash
./target/release/turbo config check
```

It should end with `All checks passed.`

All commands below run from the repository root. For short commands, set:

```bash
TURBO=./target/release/turbo
```

## 2. The workload

Softmax turns a vector of numbers into probabilities. It runs in three passes:

1. **find_max**: find the largest element.
2. **exp_and_sum**: replace each element with `exp(x - max)` and add them up.
3. **normalize**: multiply each element by `1 / sum`.

The files:

| File | Purpose |
| --- | --- |
| `softmax.c` | Driver. Checks the result and runs the benchmark. |
| `softmax_start.h` | Plain C kernel. The slow starting point. |
| `softmax_optimized.h` | RVV intrinsics kernel. The faster version. |
| `rave_user_events.h` | Macros that mark ROIs. |
| `Makefile` | Builds `softmax_start.riscv` and `softmax_optimized.riscv`. |

One `softmax.c` builds both binaries. A `-D` flag picks the header.

### How the ROIs are marked

Each pass is wrapped in a pair of markers:

```c
rave_begin_region("1. find_max");
/* ... loop ... */
rave_end_region("1. find_max");
```

The markers compile to instructions that write to `x0`, so they do nothing on
real hardware. TURBO sees them and counts everything between them for that
region. Both headers use the same three region names, so results compare
directly.

### How much work the driver does

`softmax()` is called 4 times per run:

| Call | Size |
| --- | --- |
| Example, plus its reference check | 7 + 7 |
| Benchmark, plus its reference check | 4096 + 4096 |

That is **8206 elements** in total. ROI numbers below are summed over all 4
calls. Divide by 8206 to get instructions per element.

## 3. Build

You need `clang`, `llvm-objdump` and the riscv64 sysroot
(`libc6-riscv64-cross`), adjust to your compilation toolchain as needed.

```bash
make -C docs/softmax          # builds both .riscv binaries
make -C docs/softmax run      # runs both under QEMU, as a sanity check
```

## 4. Profile the start version

```bash
turbo run --vlen 1024 --summary --annotate --src-dir docs/softmax \
    -o softmax_start docs/softmax/softmax_start.riscv
```

What each flag does:

| Flag | Meaning |
| --- | --- |
| `--vlen 1024` | Model a CPU with 1024-bit vector registers. Fix this so runs compare. |
| `--summary` | Print program, region and function tables to the terminal. |
| `--annotate` | Write per-instruction reports with execution counts. |
| `--src-dir docs/softmax` | Where to find the source for the annotate report. |
| `-o softmax_start` | Results go to `output/softmax_start/`. A relative name is placed under `output/`. |

When it finishes, TURBO serves a web UI at `http://127.0.0.1:9829`.
The web page is best for human driven exploration of a profile, while the text mode is more
LLM friendly, and allows quick inspections. All of the raw data is always saved to disk as JSON.
Press Ctrl-C to stop it. Add `--no-server` to skip the UI.

To open saved results later:
```bash
turbo load output/softmax_start
```

### 4.1 Read the region table

```
      Instrs   %Tot   Vec%   AvgVL   Flt%   FMA%     Ld_KB     St_KB   Intens  Region
      352902   40.6    0.0     0.0   39.5   11.6     544.9      32.1     0.31  2. exp_and_sum
       49276    5.7    0.0     0.0   33.3    0.0      32.1       0.0     0.50  1. find_max
        1182    0.1   33.0    63.1   11.0    0.0      32.1      32.1     0.12  3. normalize
```

The same region table is shown graphically in the HTML page view that TURBO
serves in the web UI; the `--summary` flag also prints this text-mode version
of it to the terminal.

![Region table for the start version](images/softmax_regions_start.png)

Columns:

| Column | Meaning |
| --- | --- |
| `Instrs` | Instructions executed inside the region. |
| `%Tot` | Share of all instructions in the program. |
| `Vec%` | Share of instructions that are vector instructions. |
| `AvgVL` | Average elements per vector instruction. Just an average: TURBO also records **full VL histograms per SEW and per LMUL** (see 4.3), which show the real distribution behind this number. |
| `Flt%` / `FMA%` | Share of float and fused multiply-add instructions. |
| `Ld_KB` / `St_KB` | Bytes loaded and stored. |
| `Intens` | Arithmetic intensity: float elements per byte moved. |

What this says:

- **exp_and_sum** is the hotspot: 352,902 instructions, about **43 per
  element**. It is fully scalar (`Vec% 0.0`).
- It loads 545 KB for 32 KB of input. The extra loads are the `expf` lookup
  tables in libm.
- **find_max** is scalar too: 49,276 instructions, **6 per element**.
- **normalize** is already vectorized by the compiler: `Vec% 33`, `AvgVL 63`.
  Only 1,182 instructions. The per-SEW, per-LMUL VL histogram (4.3) shows why:
  every full iteration ran at VL 64 under `e32, m2`.

### 4.2 Vector Length Histograms

TURBO provides the vector length used a runtime as a per-SEW per-LMUL histogram.
This is key information to understanding the vector utilization, and hence also the
overall efficiency of a vectorzied loop. The raw information is provided in the JSON
files, but it is also plotted graphically for each ROI and Function when clicked:

![Vector Length Histogram for SEW e8 - LMUL 1](images/vector_length_histogram.png)

This example shows mostly low utilization (left side of graph, up to VL of ~16 on X axis in use),
and one bar on the far right where the full vector is being used. As a result a "left tailed" histogram
(that's where the high bars are on the right) shows good utilization.

### 4.3 Reading the function table

```
      Instrs   %Tot   Vec%   AvgVL   Flt%   FMA%     Ld_KB     St_KB   Intens  Function
      295416   34.1    0.0     0.0   41.7   13.9     512.9       0.0     0.31  __ieee754_expf
      192771   22.3    0.0     0.0   40.4   17.0     352.4       0.0     0.31  expf64
      123275   14.2    0.0   455.9   43.3    0.0     112.3      64.2     0.32  check_against_reference
      106956   12.3    0.0   820.6   30.7    0.0      96.4      64.3     0.25  softmax
```

- `__ieee754_expf` is libm's `expf`, called once per element by
  exp_and_sum. It costs about 36 instructions per call.
- `expf64` and `check_against_reference` are the double-precision reference
  check. They are not part of the kernel. Regions let you ignore them.
- This is why ROIs matter: the function table mixes kernel and harness work.
- Note the vector length histograms described above are available for function view too.

### 4.3 Read loop trip counts and vectorization

Open the annotate report for `softmax`. In the web UI, click the function.
For manual viewing, just reload the output directory with `turbo load` command.
For LLM based processing, on disk it is `output/softmax_start/html/annotate_softmax.html.gz`.

Each instruction shows its **execution count**. The count on a loop's branch
is the loop's trip count.

| Loop | Branch count | Per call (n=4096) | Vectorized |
| --- | --- | --- | --- |
| find_max | 8202 | 4095 | No |
| exp_and_sum | 8206 | 4096 | No (calls `expf`) |
| normalize | 130 | 64 | Yes, `e32, m2`, VL 64 |

- find_max and exp_and_sum run one element per iteration.
- normalize runs 64 elements per iteration. The compiler chose LMUL=2
  (`m2`): two 1024-bit registers hold 64 floats.
- Hover a vector instruction in the report to see its **full VL histogram,
  broken down per SEW and per LMUL** (e8/e16/e32/e64 x m1..m8/mf2..mf8). For
  normalize at `e32, m2` it shows VL 64 for full iterations and VL 7 for the
  size-7 calls. 

Why the compiler did not vectorize the other two loops:

- **find_max**: a float max reduction. Without `-ffast-math` the compiler
  keeps the strict scalar order.
- **exp_and_sum**: the loop calls `expf`, an external libm function. The
  compiler cannot vectorize a call it cannot see into.

You can confirm this in the disassembly:

```bash
make -C docs/softmax objdump
less docs/softmax/softmax_start.objdump
```

Only the normalize loop contains `vsetvli`, `vle32.v` and `vse32.v`.

## 5. The code changes

`softmax_optimized.h` keeps the same three passes and ROIs. The changes:

- **find_max**: vector loads and `vfmax` into a vector accumulator. One
  `vfredmax` reduction after the loop.
- **exp_and_sum**: `expf` is replaced by an inlined vector polynomial. The
  whole pass stays in vector registers. One `vfredusum` after the loop.
- **normalize**: hand-written with `vfmul`. It uses LMUL=1 (`m1`), not the
  compiler's `m2`.
- All loops use `vsetvl` strip-mining, so there is no scalar tail loop.

## 6. Profile the optimized version

Same command, different binary and output directory:

```bash
turbo run --vlen 1024 --summary --annotate --src-dir docs/softmax \
    -o softmax_optimized docs/softmax/softmax_optimized.riscv
```

### 6.1 Region table

```
      Instrs   %Tot   Vec%   AvgVL   Flt%   FMA%     Ld_KB     St_KB   Intens  Region
        7840    1.6   75.9    31.8   46.4   19.7      32.1      32.1     2.50  2. exp_and_sum
        2402    0.5   22.0    31.8   11.2    0.0      32.1       0.0     0.25  1. find_max
        2334    0.5   33.2    31.8   11.1    0.0      32.1      32.1     0.12  3. normalize
```

![Region table for the optimized version](images/softmax_regions_opt.png)

### 6.2 Compare

| Region | Start instrs | Optimized instrs | Change | Start AvgVL | Optimized AvgVL |
| --- | --- | --- | --- | --- | --- |
| 1. find_max | 49,276 | 2,402 | 20x fewer | scalar | 31.8 |
| 2. exp_and_sum | 352,902 | 7,840 | 45x fewer | scalar | 31.8 |
| 3. normalize | 1,182 | 2,334 | 2x **more** | 63.1 | 31.8 |
| **Total** | **403,360** | **12,576** | **32x fewer** | | |

What the numbers say:

- **exp_and_sum** is now 76% vector instructions. Loads drop from 545 KB to
  32 KB: no more lookup tables. Intensity rises from 0.31 to 2.50.
- **find_max** and **exp_and_sum** process 32 elements per instruction
  instead of 1.
- **normalize** got worse. `AvgVL` fell from 63 to 32. The hand-written loop
  uses `m1` (32 floats), the compiler used `m2` (64 floats). The per-LMUL VL
  histogram makes this visible directly: the start run's `e32, m2` bucket peaks
  at VL 64, the optimized run's `e32, m1` bucket at VL 32. The annotate
  report shows the trip count doubled: 258 instead of 130. Be aware of LMUL as
  it can make it make loop trip counts increase - this is not always bad!

## 7. Summary of Steps

1. Mark each loop of interest with `rave_begin_region` / `rave_end_region`.
2. Build with `-g` so the annotate report can show source lines.
3. Run `turbo run --vlen <bits> --summary --annotate --src-dir <dir> -o <dir> <binary>`.
4. In the region table, find the region with the most `Instrs`.
5. Check `Vec%` and `AvgVL`. Zero means scalar. Low `AvgVL` means narrow vectors.
   Then open the annotate report and read the **per-SEW, per-LMUL VL
   histograms**: `AvgVL` alone hides which LMUL ran and how much of the loop
   was tail.
6. Divide `Instrs` by the element count to get instructions per element.
7. In the annotate report, read branch counts to get loop trip counts.
8. Change the code, rerun the same command with a new `-o`, and compare.

# Conclusion

This guide has shown what turbo is, and how to profile a binary with it.
It highlights the key metrics required to optimize code for high efficiency on
long vector hardware, and explains the `turbo` command itself. Examples of data
from the HTML interface and text mode prints are explained.

For human operation, the HTML page and interactive clicking is highly recommended,
and for LLM based usage ask it to create a "skill" based on the Turbo CLI and your
binaries and environment.
