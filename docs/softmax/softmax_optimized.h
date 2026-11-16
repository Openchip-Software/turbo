// Softmax kernel: RISC-V Vector (RVV 1.0) intrinsics.
//
// This is the "after" side of the tutorial. Compare it against
// softmax_start.h: the algorithm is identical, but each of the three passes is
// strip-mined over vector registers, and expf() is replaced by an inlined
// polynomial approximation so that pass 2 never leaves vector code.
//
// Three RVV idioms worth noting:
//   * Strip-mining with vsetvl: the loop asks the hardware how many elements
//     it can do this iteration, so the same binary runs on any VLEN and needs
//     no scalar tail loop.
//   * Deferred reduction: the horizontal reduce (vfredmax / vfredusum) is a
//     long-latency instruction, so it is hoisted out of the loop and run once
//     on a vector accumulator.
//   * Explicit tail-undisturbed policy (_tu): the accumulators must keep their
//     upper lanes across the short final iteration. Plain intrinsics are
//     tail-*agnostic*, which leaves those lanes architecturally undefined.
#ifndef SOFTMAX_OPTIMIZED_H
#define SOFTMAX_OPTIMIZED_H


#include <stddef.h>

#ifndef __riscv_vector
#error "softmax_optimized.h requires an RVV target (build with -march=rv64gcv)"
#endif
#include <riscv_vector.h>

#define SOFTMAX_VARIANT_NAME "optimized (RVV intrinsics)"

// Vectorized expf approximation using the identity
//   exp(x) = 2^(x/ln2) = 2^n * exp(f),  n = round(x/ln2),  f = x - n*ln2
// Rounding to nearest (which is exactly what vfcvt.x.f does) puts f in
// [-ln2/2, ln2/2], where the degree-5 Taylor series below is accurate to
// roughly 1e-7 relative -- about float epsilon. 2^n is then applied by
// constructing the IEEE-754 exponent field directly, which costs an integer
// add, a shift and a multiply.
static inline __attribute__((always_inline)) vfloat32m1_t
vexpf_approx_f32m1(vfloat32m1_t x, size_t vl) {
  const float log2e = 1.4426950408889634f; // 1/ln(2)
  const float ln2 = 0.6931471805599453f;

  // Clamp so that 2^n stays a normal float: exp(88.7) ~ FLT_MAX and
  // exp(-87.3) ~ FLT_MIN. Without this, the exponent-field trick would
  // overflow into the sign bit or underflow into denormals.
  vfloat32m1_t xc = __riscv_vfmax_vf_f32m1(x, -87.0f, vl);
  xc = __riscv_vfmin_vf_f32m1(xc, 88.0f, vl);

  // n = round(x * log2(e)), kept in both integer and float form.
  vfloat32m1_t t = __riscv_vfmul_vf_f32m1(xc, log2e, vl);
  vint32m1_t n_i = __riscv_vfcvt_x_f_v_i32m1(t, vl);
  vfloat32m1_t n_f = __riscv_vfcvt_f_x_v_f32m1(n_i, vl);

  // f = x - n*ln2, computed as a fused negative-multiply-accumulate so the
  // cancellation here does not lose precision.
  vfloat32m1_t f = __riscv_vfnmsac_vf_f32m1(xc, ln2, n_f, vl);

  // Horner evaluation of exp(f) ~ 1 + f + f^2/2 + f^3/6 + f^4/24 + f^5/120.
  vfloat32m1_t p = __riscv_vfmv_v_f_f32m1(1.0f / 120.0f, vl);
  p = __riscv_vfmadd_vv_f32m1(p, f, __riscv_vfmv_v_f_f32m1(1.0f / 24.0f, vl), vl);
  p = __riscv_vfmadd_vv_f32m1(p, f, __riscv_vfmv_v_f_f32m1(1.0f / 6.0f, vl), vl);
  p = __riscv_vfmadd_vv_f32m1(p, f, __riscv_vfmv_v_f_f32m1(0.5f, vl), vl);
  p = __riscv_vfmadd_vv_f32m1(p, f, __riscv_vfmv_v_f_f32m1(1.0f, vl), vl);
  p = __riscv_vfmadd_vv_f32m1(p, f, __riscv_vfmv_v_f_f32m1(1.0f, vl), vl);

  // scale = 2^n, built as the raw float bit pattern ((n + 127) << 23).
  vint32m1_t exp_bits =
      __riscv_vsll_vx_i32m1(__riscv_vadd_vx_i32m1(n_i, 127, vl), 23, vl);
  vfloat32m1_t scale = __riscv_vreinterpret_v_i32m1_f32m1(exp_bits);

  return __riscv_vfmul_vv_f32m1(p, scale, vl);
}

// Numerically stable softmax; modifies `values` in-place.
void __attribute__((noinline)) softmax(float *values, size_t size) {
  if (size == 0)
    return;

  const size_t vlmax = __riscv_vsetvlmax_e32m1();
  size_t vl = 0; // set at the top of every loop body, before it is added to i

  // Pass 1: find max for numerical stability.
  // The accumulator holds vlmax partial maxima; one reduce at the end folds
  // them into a scalar.
  rave_begin_region("1. find_max");
  vfloat32m1_t acc = __riscv_vfmv_v_f_f32m1(-__builtin_inff(), vlmax);
  for (size_t i = 0; i < size; i += vl) {
    vl = __riscv_vsetvl_e32m1(size - i);
    vfloat32m1_t v = __riscv_vle32_v_f32m1(values + i, vl);
    acc = __riscv_vfmax_vv_f32m1_tu(acc, acc, v, vl);
  }
  vfloat32m1_t maxv = __riscv_vfmv_v_f_f32m1(-__builtin_inff(), 1);
  maxv = __riscv_vfredmax_vs_f32m1_f32m1(acc, maxv, vlmax);
  float max_val = __riscv_vfmv_f_s_f32m1_f32(maxv);
  rave_end_region("1. find_max");

  // Pass 2: compute exp(x - max) in-place and accumulate the sum.
  rave_begin_region("2. exp_and_sum");
  vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
  for (size_t i = 0; i < size; i += vl) {
    vl = __riscv_vsetvl_e32m1(size - i);
    vfloat32m1_t v = __riscv_vle32_v_f32m1(values + i, vl);
    v = __riscv_vfsub_vf_f32m1(v, max_val, vl);
    v = vexpf_approx_f32m1(v, vl);
    __riscv_vse32_v_f32m1(values + i, v, vl);
    vsum = __riscv_vfadd_vv_f32m1_tu(vsum, vsum, v, vl);
  }
  vfloat32m1_t vsum_s = __riscv_vfmv_v_f_f32m1(0.0f, 1);
  vsum_s = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vsum_s, vlmax);
  float sum = __riscv_vfmv_f_s_f32m1_f32(vsum_s);
  rave_end_region("2. exp_and_sum");

  // Pass 3: normalize. Multiplying by the reciprocal keeps this a single
  // vfmul per element instead of a much slower vfdiv.
  rave_begin_region("3. normalize");
  float inv_sum = 1.0f / sum;
  for (size_t i = 0; i < size; i += vl) {
    vl = __riscv_vsetvl_e32m1(size - i);
    vfloat32m1_t v = __riscv_vle32_v_f32m1(values + i, vl);
    v = __riscv_vfmul_vf_f32m1(v, inv_sum, vl);
    __riscv_vse32_v_f32m1(values + i, v, vl);
  }
  rave_end_region("3. normalize");
}

#endif // SOFTMAX_OPTIMIZED_H
