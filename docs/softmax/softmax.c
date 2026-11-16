// Softmax Demo -- driver and benchmark harness.
//
// Shows how to optimize a math kernel for RISC-V Vector (RVV). The harness in
// this file is shared; the kernel itself comes from one of two headers, chosen
// at compile time:
//
//   -DSOFTMAX_IMPL_START      -> softmax_start.h      plain C code
//   -DSOFTMAX_IMPL_OPTIMIZED  -> softmax_optimized.h  RVV intrinsics
//
// Algorithm (numerically stable):
//   1. Find max(z) for numerical stability
//   2. Compute exp(z_i - max) for each element
//   3. Sum all exponentials
//   4. Divide each by the sum -> probabilities in (0,1) that sum to 1

// Region-of-interest markers. rave_user_events.h is distributed separately,
// so the markers compile away unless built with -DROIS (see Makefile).
#ifdef ROIS
#include "rave_user_events.h"
#else
#define rave_begin_region(name) do { (void)(name); } while (0)
#define rave_end_region(name)   do { (void)(name); } while (0)
#endif

#if defined(SOFTMAX_IMPL_OPTIMIZED)
#include "softmax_optimized.h"
#elif defined(SOFTMAX_IMPL_START)
#include "softmax_start.h"
#else
#error "Define SOFTMAX_IMPL_START or SOFTMAX_IMPL_OPTIMIZED (see Makefile)"
#endif

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

#define BENCH_SIZE 4096
#define BENCH_ITERATIONS 1

// Reference softmax in double precision, used only to check the kernel.
// Deliberately the most obvious implementation possible.
static void softmax_reference(const float *in, double *out, size_t size) {
  double max_val = in[0];
  for (size_t i = 1; i < size; i++)
    if (in[i] > max_val)
      max_val = in[i];

  double sum = 0.0;
  for (size_t i = 0; i < size; i++) {
    out[i] = exp((double)in[i] - max_val);
    sum += out[i];
  }
  for (size_t i = 0; i < size; i++)
    out[i] /= sum;
}

// Compare the kernel against the reference and report the worst relative
// error. Returns 0 on success. The tolerance is loose enough for the
// polynomial expf approximation but tight enough to catch a real bug.
static int check_against_reference(const float *input, size_t size,
                                   double tolerance) {
  float *got = malloc(size * sizeof(float));
  double *want = malloc(size * sizeof(double));
  if (!got || !want) {
    fprintf(stderr, "Memory allocation failed\n");
    free(got);
    free(want);
    return 1;
  }

  for (size_t i = 0; i < size; i++)
    got[i] = input[i];
  softmax_reference(input, want, size);
  softmax(got, size);

  double worst = 0.0;
  for (size_t i = 0; i < size; i++) {
    double err = fabs((double)got[i] - want[i]) / want[i];
    if (err > worst)
      worst = err;
  }

  int failed = !(worst <= tolerance);
  if (failed)
    printf("FAIL: kernel exceeds tolerance\n");

  free(got);
  free(want);
  return failed;
}

static int run_example(void) {
  const float z[] = {1.0f, 2.0f, 3.0f, 4.0f, 1.0f, 2.0f, 3.0f};
  const size_t n = sizeof(z) / sizeof(z[0]);
  float out[sizeof(z) / sizeof(z[0])];

  // copy data to out, as softmax runs "inplace"
  for (size_t i = 0; i < n; i++)
    out[i] = z[i];
  softmax(out, n);

  int failed = check_against_reference(z, n, 1e-4);
  return failed;
}

static int run_benchmark(void) {
  const size_t size = BENCH_SIZE;
  const int iterations = BENCH_ITERATIONS;

  float *x = malloc(size * sizeof(float));
  if (!x) {
    fprintf(stderr, "Memory allocation failed\n");
    return 1;
  }
  for (size_t i = 0; i < size; i++)
    x[i] = (float)i / (float)size;

  int failed = check_against_reference(x, size, 1e-4);

  // No wall-clock timing here, as that is not useful info due to QEMU emulation.
  // Turbo traces the program execution, and provides insight into execution efficiency.
  for (int iter = 0; iter < iterations; iter++)
    softmax(x, size);

  printf("array size: %zu floats (%zu bytes, %zu cachelines), %d iterations\n",
         size, size * sizeof(float), size * sizeof(float) / 64, iterations);
  printf("Sample output: x[0]=%.6f, x[%zu]=%.6f\n", x[0], size - 1,
         x[size - 1]);

  free(x);
  return failed;
}

int main(void) {
  printf("=== softmax variant: %s ===\n", SOFTMAX_VARIANT_NAME);

  int failed = run_example();
  failed |= run_benchmark();

  return failed ? 1 : 0;
}
