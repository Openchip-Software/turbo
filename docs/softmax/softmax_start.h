// Softmax kernel: scalar starting point.
// The same as the "reference" in softmax.c but now annotated with ROI markers
//
// This is the "before" side of the tutorial. It is plain C: three passes over
// the array, one element at a time, using libm's expf(). It is correct and
// readable, and it is what the optimized variant must match numerically.
//
// The three passes are marked as RAVE regions so each can be attributed
// separately in a trace.
#ifndef SOFTMAX_START_H
#define SOFTMAX_START_H


#include <math.h>
#include <stddef.h>

#define SOFTMAX_VARIANT_NAME "plain C code"

// Numerically stable softmax; modifies `values` in-place.
void __attribute__((noinline)) softmax(float *values, size_t size) {
  if (size == 0)
    return;

  // Pass 1: find max for numerical stability.
  rave_begin_region("1. find_max");
  float max_val = values[0];
  for (size_t i = 1; i < size; i++) {
    if (values[i] > max_val)
      max_val = values[i];
  }
  rave_end_region("1. find_max");

  // Pass 2: compute exp(x - max) and accumulate the sum.
  rave_begin_region("2. exp_and_sum");
  float sum = 0.0f;
  for (size_t i = 0; i < size; i++) {
    values[i] = expf(values[i] - max_val);
    sum += values[i];
  }
  rave_end_region("2. exp_and_sum");

  // Pass 3: normalize. sum >= 1.0 always, because the element that attained
  // max_val contributes exp(0) == 1, so the reciprocal is well defined.
  rave_begin_region("3. normalize");
  float inv_sum = 1.0f / sum;
  for (size_t i = 0; i < size; i++) {
    values[i] *= inv_sum;
  }
  rave_end_region("3. normalize");
}

#endif // SOFTMAX_START_H
