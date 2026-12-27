// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// C ABI header for libkokkos_rattle.so (0-axiom proved x86-64 Linux Rattle kernels)

#ifndef KOKKOS_RATTLE_H
#define KOKKOS_RATTLE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Track 1: SIMD exp & tanh (Regime B scalar==f32x8, Regime C <= 1/2 ULP)
// Precondition: inp_len == out_len, non-aliasing, non-NULL when len > 0.
// ============================================================================
void kokkos_rattle_exp_f32_base(const float* inp_ptr, size_t inp_len,
                                float* out_ptr, size_t out_len);
void kokkos_rattle_exp_f32_opt(const float* inp_ptr, size_t inp_len,
                               float* out_ptr, size_t out_len);

void kokkos_rattle_tanh_f32_base(const float* inp_ptr, size_t inp_len,
                                 float* out_ptr, size_t out_len);
void kokkos_rattle_tanh_f32_opt(const float* inp_ptr, size_t inp_len,
                                float* out_ptr, size_t out_len);

// ============================================================================
// Track 2: SIMD hypot & log (Regime B scalar==f32x8, Regime C <= 2/1 ULP)
// Precondition: x_len == y_len == out_len (or inp_len == out_len), non-aliasing.
// ============================================================================
void kokkos_rattle_hypot_f32_base(const float* x_ptr, size_t x_len,
                                  const float* y_ptr, size_t y_len,
                                  float* out_ptr, size_t out_len);
void kokkos_rattle_hypot_f32_opt(const float* x_ptr, size_t x_len,
                                 const float* y_ptr, size_t y_len,
                                 float* out_ptr, size_t out_len);

void kokkos_rattle_log_f32_base(const float* inp_ptr, size_t inp_len,
                                float* out_ptr, size_t out_len);
void kokkos_rattle_log_f32_opt(const float* inp_ptr, size_t inp_len,
                               float* out_ptr, size_t out_len);

// ============================================================================
// Track 3: Complex SIMD SoA FMA (Regime B bit-exact 0 ULP scalar==SIMD)
// Precondition: all slice lengths equal, output slices non-aliasing.
// ============================================================================
void kokkos_rattle_cmul_f32_base(const float* ar_ptr, size_t ar_len,
                                 const float* ai_ptr, size_t ai_len,
                                 const float* br_ptr, size_t br_len,
                                 const float* bi_ptr, size_t bi_len,
                                 float* or_ptr, size_t or_len,
                                 float* oi_ptr, size_t oi_len);
void kokkos_rattle_cmul_f32_opt(const float* ar_ptr, size_t ar_len,
                                const float* ai_ptr, size_t ai_len,
                                const float* br_ptr, size_t br_len,
                                const float* bi_ptr, size_t bi_len,
                                float* or_ptr, size_t or_len,
                                float* oi_ptr, size_t oi_len);

void kokkos_rattle_conj_cmul_f32_base(const float* ar_ptr, size_t ar_len,
                                      const float* ai_ptr, size_t ai_len,
                                      const float* br_ptr, size_t br_len,
                                      const float* bi_ptr, size_t bi_len,
                                      float* or_ptr, size_t or_len,
                                      float* oi_ptr, size_t oi_len);
void kokkos_rattle_conj_cmul_f32_opt(const float* ar_ptr, size_t ar_len,
                                     const float* ai_ptr, size_t ai_len,
                                     const float* br_ptr, size_t br_len,
                                     const float* bi_ptr, size_t bi_len,
                                     float* or_ptr, size_t or_len,
                                     float* oi_ptr, size_t oi_len);

void kokkos_rattle_cmac_f32_base(const float* ar_ptr, size_t ar_len,
                                 const float* ai_ptr, size_t ai_len,
                                 const float* br_ptr, size_t br_len,
                                 const float* bi_ptr, size_t bi_len,
                                 float* acc_r_ptr, size_t acc_r_len,
                                 float* acc_i_ptr, size_t acc_i_len);
void kokkos_rattle_cmac_f32_opt(const float* ar_ptr, size_t ar_len,
                                const float* ai_ptr, size_t ai_len,
                                const float* br_ptr, size_t br_len,
                                const float* bi_ptr, size_t bi_len,
                                float* acc_r_ptr, size_t acc_r_len,
                                float* acc_i_ptr, size_t acc_i_len);

void kokkos_rattle_mag_f32_base(const float* re_ptr, size_t re_len,
                                const float* im_ptr, size_t im_len,
                                float* out_ptr, size_t out_len);
void kokkos_rattle_mag_f32_opt(const float* re_ptr, size_t re_len,
                               const float* im_ptr, size_t im_len,
                               float* out_ptr, size_t out_len);

void kokkos_rattle_cmul_f64_base(const double* ar_ptr, size_t ar_len,
                                 const double* ai_ptr, size_t ai_len,
                                 const double* br_ptr, size_t br_len,
                                 const double* bi_ptr, size_t bi_len,
                                 double* or_ptr, size_t or_len,
                                 double* oi_ptr, size_t oi_len);
void kokkos_rattle_cmul_f64_opt(const double* ar_ptr, size_t ar_len,
                                const double* ai_ptr, size_t ai_len,
                                const double* br_ptr, size_t br_len,
                                const double* bi_ptr, size_t bi_len,
                                double* or_ptr, size_t or_len,
                                double* oi_ptr, size_t oi_len);

void kokkos_rattle_cmac_f64_base(const double* ar_ptr, size_t ar_len,
                                 const double* ai_ptr, size_t ai_len,
                                 const double* br_ptr, size_t br_len,
                                 const double* bi_ptr, size_t bi_len,
                                 double* acc_r_ptr, size_t acc_r_len,
                                 double* acc_i_ptr, size_t acc_i_len);
void kokkos_rattle_cmac_f64_opt(const double* ar_ptr, size_t ar_len,
                                const double* ai_ptr, size_t ai_len,
                                const double* br_ptr, size_t br_len,
                                const double* bi_ptr, size_t bi_len,
                                double* acc_r_ptr, size_t acc_r_len,
                                double* acc_i_ptr, size_t acc_i_len);

// ============================================================================
// Track 4: Exact Regime A scan, reduce, and XorShift64 PRNG (0 LSB drift)
// Precondition: inp_len == out_len for scan; non-aliasing.
// ============================================================================
uint64_t kokkos_rattle_reduce_sum_u64_base(const uint64_t* xs_ptr, size_t xs_len);
uint64_t kokkos_rattle_reduce_sum_u64_opt(const uint64_t* xs_ptr, size_t xs_len);

uint64_t kokkos_rattle_exscan_u64_base(const uint64_t* inp_ptr, size_t inp_len,
                                       uint64_t* out_ptr, size_t out_len);
uint64_t kokkos_rattle_exscan_u64_opt(const uint64_t* inp_ptr, size_t inp_len,
                                      uint64_t* out_ptr, size_t out_len);

uint64_t kokkos_rattle_inscan_u64_base(const uint64_t* inp_ptr, size_t inp_len,
                                       uint64_t* out_ptr, size_t out_len);
uint64_t kokkos_rattle_inscan_u64_opt(const uint64_t* inp_ptr, size_t inp_len,
                                      uint64_t* out_ptr, size_t out_len);

uint64_t kokkos_rattle_xorshift64_base(uint64_t seed, uint64_t* out_ptr, size_t out_len);
uint64_t kokkos_rattle_xorshift64_opt(uint64_t seed, uint64_t* out_ptr, size_t out_len);

// ============================================================================
// Floor Tier: 0-Axiom Proved Silicon-Floor Kernels
// ============================================================================
void kokkos_rattle_exp_f32_floor(const float* inp_ptr, size_t inp_len,
                                 float* out_ptr, size_t out_len);
void kokkos_rattle_tanh_f32_floor(const float* inp_ptr, size_t inp_len,
                                  float* out_ptr, size_t out_len);
void kokkos_rattle_hypot_f32_floor(const float* x_ptr, size_t x_len,
                                   const float* y_ptr, size_t y_len,
                                   float* out_ptr, size_t out_len);
void kokkos_rattle_log_f32_floor(const float* inp_ptr, size_t inp_len,
                                 float* out_ptr, size_t out_len);

void kokkos_rattle_exp_f64_floor(const double* inp_ptr, size_t inp_len,
                                 double* out_ptr, size_t out_len);
void kokkos_rattle_tanh_f64_floor(const double* inp_ptr, size_t inp_len,
                                  double* out_ptr, size_t out_len);
void kokkos_rattle_hypot_f64_floor(const double* x_ptr, size_t x_len,
                                   const double* y_ptr, size_t y_len,
                                   double* out_ptr, size_t out_len);
void kokkos_rattle_log_f64_floor(const double* inp_ptr, size_t inp_len,
                                 double* out_ptr, size_t out_len);

void kokkos_rattle_cmul_f32_floor(const float* ar_ptr, size_t ar_len,
                                  const float* ai_ptr, size_t ai_len,
                                  const float* br_ptr, size_t br_len,
                                  const float* bi_ptr, size_t bi_len,
                                  float* or_ptr, size_t or_len,
                                  float* oi_ptr, size_t oi_len);
void kokkos_rattle_conj_cmul_f32_floor(const float* ar_ptr, size_t ar_len,
                                       const float* ai_ptr, size_t ai_len,
                                       const float* br_ptr, size_t br_len,
                                       const float* bi_ptr, size_t bi_len,
                                       float* or_ptr, size_t or_len,
                                       float* oi_ptr, size_t oi_len);
void kokkos_rattle_cmac_f32_floor(const float* ar_ptr, size_t ar_len,
                                  const float* ai_ptr, size_t ai_len,
                                  const float* br_ptr, size_t br_len,
                                  const float* bi_ptr, size_t bi_len,
                                  float* acc_r_ptr, size_t acc_r_len,
                                  float* acc_i_ptr, size_t acc_i_len);
void kokkos_rattle_cmul_f64_floor(const double* ar_ptr, size_t ar_len,
                                  const double* ai_ptr, size_t ai_len,
                                  const double* br_ptr, size_t br_len,
                                  const double* bi_ptr, size_t bi_len,
                                  double* or_ptr, size_t or_len,
                                  double* oi_ptr, size_t oi_len);
void kokkos_rattle_cmac_f64_floor(const double* ar_ptr, size_t ar_len,
                                  const double* ai_ptr, size_t ai_len,
                                  const double* br_ptr, size_t br_len,
                                  const double* bi_ptr, size_t bi_len,
                                  double* acc_r_ptr, size_t acc_r_len,
                                  double* acc_i_ptr, size_t acc_i_len);

uint64_t kokkos_rattle_reduce_sum_u64_floor(const uint64_t* xs_ptr, size_t xs_len);
uint64_t kokkos_rattle_exscan_u64_floor(const uint64_t* inp_ptr, size_t inp_len,
                                        uint64_t* out_ptr, size_t out_len);
uint64_t kokkos_rattle_inscan_u64_floor(const uint64_t* inp_ptr, size_t inp_len,
                                        uint64_t* out_ptr, size_t out_len);
uint64_t kokkos_rattle_xorshift64_floor(uint64_t seed, uint64_t* out_ptr, size_t out_len);

// ============================================================================
// Track 5: AVX2 FMA Trig & Cbrt (via @rattle_dsp_proofs//math_f32/sleef_{base,opt})
// ============================================================================
void kokkos_rattle_sin_f32_base(const float* inp_ptr, size_t inp_len,
                                float* out_ptr, size_t out_len);
void kokkos_rattle_sin_f32_opt(const float* inp_ptr, size_t inp_len,
                               float* out_ptr, size_t out_len);

void kokkos_rattle_cos_f32_base(const float* inp_ptr, size_t inp_len,
                                float* out_ptr, size_t out_len);
void kokkos_rattle_cos_f32_opt(const float* inp_ptr, size_t inp_len,
                               float* out_ptr, size_t out_len);

void kokkos_rattle_atan_f32_base(const float* inp_ptr, size_t inp_len,
                                 float* out_ptr, size_t out_len);
void kokkos_rattle_atan_f32_opt(const float* inp_ptr, size_t inp_len,
                                float* out_ptr, size_t out_len);

void kokkos_rattle_cbrt_f32_base(const float* inp_ptr, size_t inp_len,
                                 float* out_ptr, size_t out_len);
void kokkos_rattle_cbrt_f32_opt(const float* inp_ptr, size_t inp_len,
                                float* out_ptr, size_t out_len);

// ============================================================================
// Track 6: Kokkos half_t / bhalf_t Exact IEEE-754 RNE & FP16 Radix Keys
// (0-LSB scalar == AVX2 u32x8, backed by @rattle_dsp_proofs//dsp_core)
// ============================================================================
void kokkos_rattle_f32_to_bf16_base(const uint32_t* inp_ptr, size_t inp_len,
                                    uint16_t* out_ptr, size_t out_len);
void kokkos_rattle_f32_to_bf16_opt(const uint32_t* inp_ptr, size_t inp_len,
                                   uint16_t* out_ptr, size_t out_len);

void kokkos_rattle_bf16_to_f32_base(const uint16_t* inp_ptr, size_t inp_len,
                                    uint32_t* out_ptr, size_t out_len);
void kokkos_rattle_bf16_to_f32_opt(const uint16_t* inp_ptr, size_t inp_len,
                                   uint32_t* out_ptr, size_t out_len);

void kokkos_rattle_f32_to_fp16_base(const uint32_t* inp_ptr, size_t inp_len,
                                    uint16_t* out_ptr, size_t out_len);
void kokkos_rattle_f32_to_fp16_opt(const uint32_t* inp_ptr, size_t inp_len,
                                   uint16_t* out_ptr, size_t out_len);

void kokkos_rattle_fp16_radix_key_base(const uint16_t* inp_ptr, size_t inp_len,
                                       uint16_t* out_ptr, size_t out_len,
                                       uint8_t ascend);
void kokkos_rattle_fp16_radix_key_opt(const uint16_t* inp_ptr, size_t inp_len,
                                      uint16_t* out_ptr, size_t out_len,
                                      uint8_t ascend);

// ============================================================================
// Track 7: Binary64 Conjugate Complex Multiply & IEEE-754 AbsMax Reductions
// ============================================================================
void kokkos_rattle_conj_cmul_f64_base(const double* ar_ptr, size_t ar_len,
                                      const double* ai_ptr, size_t ai_len,
                                      const double* br_ptr, size_t br_len,
                                      const double* bi_ptr, size_t bi_len,
                                      double* or_ptr, size_t or_len,
                                      double* oi_ptr, size_t oi_len);
void kokkos_rattle_conj_cmul_f64_opt(const double* ar_ptr, size_t ar_len,
                                     const double* ai_ptr, size_t ai_len,
                                     const double* br_ptr, size_t br_len,
                                     const double* bi_ptr, size_t bi_len,
                                     double* or_ptr, size_t or_len,
                                     double* oi_ptr, size_t oi_len);
void kokkos_rattle_conj_cmul_f64_floor(const double* ar_ptr, size_t ar_len,
                                       const double* ai_ptr, size_t ai_len,
                                       const double* br_ptr, size_t br_len,
                                       const double* bi_ptr, size_t bi_len,
                                       double* or_ptr, size_t or_len,
                                       double* oi_ptr, size_t oi_len);

float kokkos_rattle_absmax_f32_base(const float* xs_ptr, size_t xs_len);
float kokkos_rattle_absmax_f32_opt(const float* xs_ptr, size_t xs_len);

double kokkos_rattle_absmax_f64_base(const double* xs_ptr, size_t xs_len);
double kokkos_rattle_absmax_f64_opt(const double* xs_ptr, size_t xs_len);

#ifdef __cplusplus
}
#endif

#endif  // KOKKOS_RATTLE_H
