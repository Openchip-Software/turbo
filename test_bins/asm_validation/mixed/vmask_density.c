// vmask_density: three RVV kernels whose v0.t masks keep a different share of
// lanes active, for eyeballing the annotate report's masked-lane badges:
//   relu_scale ~50%, sparse_fixup ~1/16, masked_gather_sum ~75% active.
// Reproduce (from the repo root):
//   turbo run --vlen 256 --annotate --src-dir test_bins/asm_validation/mixed \
//     test_bins/asm_validation/bins/vmask_density.riscv
#include <riscv_vector.h>
#include <stdio.h>
#include <stdint.h>
#define N 4096
static float a[N], b[N], out[N];
static int32_t idx[N];

__attribute__((noinline)) void relu_scale(float *o, const float *x, size_t n) {
  for (size_t vl; n; n -= vl, x += vl, o += vl) {          // ~50% active
    vl = __riscv_vsetvl_e32m2(n);
    vfloat32m2_t v = __riscv_vle32_v_f32m2(x, vl);
    vbool16_t m = __riscv_vmfgt_vf_f32m2_b16(v, 0.0f, vl);
    vfloat32m2_t r = __riscv_vfmv_v_f_f32m2(0.0f, vl);
    r = __riscv_vfmul_vf_f32m2_mu(m, r, v, 2.0f, vl);
    __riscv_vse32_v_f32m2(o, r, vl);
  }
}
__attribute__((noinline)) void sparse_fixup(float *o, const int32_t *k, size_t n) {
  for (size_t vl; n; n -= vl, k += vl, o += vl) {          // ~1/16 active
    vl = __riscv_vsetvl_e32m4(n);
    vint32m4_t vk = __riscv_vle32_v_i32m4(k, vl);
    vbool8_t m = __riscv_vmseq_vx_i32m4_b8(__riscv_vand_vx_i32m4(vk, 15, vl), 0, vl);
    vfloat32m4_t cur = __riscv_vle32_v_f32m4_mu(m, __riscv_vfmv_v_f_f32m4(0, vl), o, vl);
    cur = __riscv_vfadd_vf_f32m4_mu(m, cur, cur, 1.0f, vl);
    __riscv_vse32_v_f32m4_m(m, o, cur, vl);
  }
}
__attribute__((noinline)) float masked_gather_sum(const float *x, const int32_t *k, size_t n) {
  vfloat32m1_t acc = __riscv_vfmv_v_f_f32m1(0, 1);
  for (size_t vl; n; n -= vl, k += vl) {                   // ~75% active
    vl = __riscv_vsetvl_e32m2(n);
    vint32m2_t vk = __riscv_vle32_v_i32m2(k, vl);
    vbool16_t m = __riscv_vmsne_vx_i32m2_b16(__riscv_vand_vx_i32m2(vk, 3, vl), 0, vl);
    vuint32m2_t off = __riscv_vsll_vx_u32m2(__riscv_vreinterpret_v_i32m2_u32m2(
        __riscv_vand_vx_i32m2(vk, N - 1, vl)), 2, vl);
    vfloat32m2_t g = __riscv_vluxei32_v_f32m2_mu(m, __riscv_vfmv_v_f_f32m2(0, vl), x, off, vl);
    acc = __riscv_vfredusum_vs_f32m2_f32m1_m(m, g, acc, vl);
  }
  return __riscv_vfmv_f_s_f32m1_f32(acc);
}
int main(void) {
  for (int i = 0; i < N; i++) { a[i] = (i % 2 ? 1.f : -1.f) * i; idx[i] = i * 7; b[i] = i; }
  float s = 0;
  for (int it = 0; it < 200; it++) {
    relu_scale(out, a, N);
    sparse_fixup(out, idx, N);
    s += masked_gather_sum(b, idx, N);
  }
  printf("%f %f\n", s, out[16]);
  return 0;
}
