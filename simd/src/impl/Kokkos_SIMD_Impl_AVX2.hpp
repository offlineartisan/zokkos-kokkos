// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_SIMD_IMPL_AVX2_HPP
#define KOKKOS_SIMD_IMPL_AVX2_HPP

#include <immintrin.h>
#include <Kokkos_Array.hpp>
#include <Kokkos_SIMD_Common.hpp>
#include <Kokkos_BitManipulation.hpp>  // bit_cast
#include <limits>

namespace Kokkos::Experimental {

namespace simd_abi {

template <Impl::simd_size_t N>
class avx2_fixed_size {};

}  // namespace simd_abi

namespace Impl {

struct simd_host_tag {};
struct simd_device_tag {};

#ifdef KOKKOS_SIMD_IMPL_DEVICE_SIMD
using simd_backend_t = simd_device_tag;
#else
using simd_backend_t = simd_host_tag;
#endif

template <typename T, typename Abi, typename Tag>
struct simd_vector_impl;

KOKKOS_SIMD_IMPL_DEFINE_HOST_VECTOR(double, simd_abi::avx2_fixed_size<4>,
                                    __m256d)
KOKKOS_SIMD_IMPL_DEFINE_HOST_VECTOR(float, simd_abi::avx2_fixed_size<4>, __m128)
KOKKOS_SIMD_IMPL_DEFINE_HOST_VECTOR(float, simd_abi::avx2_fixed_size<8>, __m256)
KOKKOS_SIMD_IMPL_DEFINE_HOST_VECTOR(std::int32_t, simd_abi::avx2_fixed_size<4>,
                                    __m128i)
KOKKOS_SIMD_IMPL_DEFINE_HOST_VECTOR(std::int32_t, simd_abi::avx2_fixed_size<8>,
                                    __m256i)
KOKKOS_SIMD_IMPL_DEFINE_HOST_VECTOR(std::int64_t, simd_abi::avx2_fixed_size<4>,
                                    __m256i)
KOKKOS_SIMD_IMPL_DEFINE_HOST_VECTOR(std::uint64_t, simd_abi::avx2_fixed_size<4>,
                                    __m256i)

template <typename T, typename Abi>
  requires requires { typename simd_vector_impl<T, Abi, simd_host_tag>::type; }
struct simd_vector_impl<T, Abi, simd_device_tag> {
  using host_type = typename simd_vector_impl<T, Abi, simd_host_tag>::type;
  using type      = Kokkos::Array<char, sizeof(host_type)>;
};

template <typename T, typename Abi, typename Tag>
  requires requires { typename simd_vector_impl<T, Abi, Tag>::type; }
using simd_vector_t = typename simd_vector_impl<T, Abi, Tag>::type;

template <typename T, typename Abi>
concept IsValidSimdType =
    requires { typename simd_vector_impl<T, Abi, simd_host_tag>::type; };

template <typename T, typename Abi, typename Tag>
struct simd_mask_native_ops;

// FIXME
// device
template <>
struct simd_mask_native_ops<double, simd_abi::avx2_fixed_size<4>,
                            simd_device_tag> {
  using abi_type         = simd_abi::avx2_fixed_size<4>;
  using host_vector_type = simd_vector_t<double, abi_type, simd_host_tag>;
  using vector_type      = simd_vector_t<double, abi_type, simd_device_tag>;
  using value_type       = bool;

  KOKKOS_SIMD_IMPL_DEFINE_FN_DEVICE(vector_type, set1, value_type,
                                    vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_DEVICE(vector_type, gen, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_DEVICE(vector_type, convert_from, T,
                                               Abi, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_DEVICE(abi_type)

  KOKKOS_SIMD_IMPL_DEFINE_EXTRACT_FN_DEVICE(value_type, extract, return v[i])

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_DEVICE(vector_type, lnot, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_DEVICE(vector_type, bnot, lnot(v))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, land, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, lor, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, band, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, bor, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, bxor, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, eq, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, neq, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_DEVICE(vector_type, select,
                                                 vector_type{})
};

template <>
struct simd_mask_native_ops<float, simd_abi::avx2_fixed_size<4>,
                            simd_device_tag> {
  using abi_type         = simd_abi::avx2_fixed_size<4>;
  using host_vector_type = simd_vector_t<float, abi_type, simd_host_tag>;
  using vector_type      = simd_vector_t<float, abi_type, simd_device_tag>;
  using value_type       = bool;

  KOKKOS_SIMD_IMPL_DEFINE_FN_DEVICE(vector_type, set1, value_type,
                                    vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_DEVICE(vector_type, gen, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_DEVICE(vector_type, convert_from, T,
                                               Abi, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_DEVICE(abi_type)

  KOKKOS_SIMD_IMPL_DEFINE_EXTRACT_FN_DEVICE(value_type, extract, return v[i])

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_DEVICE(vector_type, lnot, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_DEVICE(vector_type, bnot, lnot(v))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, land, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, lor, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, band, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, bor, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, bxor, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, eq, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, neq, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_DEVICE(vector_type, select,
                                                 vector_type{})
};

template <>
struct simd_mask_native_ops<float, simd_abi::avx2_fixed_size<8>,
                            simd_device_tag> {
  using abi_type         = simd_abi::avx2_fixed_size<8>;
  using host_vector_type = simd_vector_t<float, abi_type, simd_host_tag>;
  using vector_type      = simd_vector_t<float, abi_type, simd_device_tag>;
  using value_type       = bool;

  KOKKOS_SIMD_IMPL_DEFINE_FN_DEVICE(vector_type, set1, value_type,
                                    vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_DEVICE(vector_type, gen, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_DEVICE(vector_type, convert_from, T,
                                               Abi, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_DEVICE(abi_type)

  KOKKOS_SIMD_IMPL_DEFINE_EXTRACT_FN_DEVICE(value_type, extract, return v[i])

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_DEVICE(vector_type, lnot, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_DEVICE(vector_type, bnot, lnot(v))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, land, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, lor, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, band, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, bor, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, bxor, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, eq, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, neq, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_DEVICE(vector_type, select,
                                                 vector_type{})
};

template <>
struct simd_mask_native_ops<std::int32_t, simd_abi::avx2_fixed_size<4>,
                            simd_device_tag> {
  using abi_type         = simd_abi::avx2_fixed_size<4>;
  using host_vector_type = simd_vector_t<std::int32_t, abi_type, simd_host_tag>;
  using vector_type = simd_vector_t<std::int32_t, abi_type, simd_device_tag>;
  using value_type  = bool;

  KOKKOS_SIMD_IMPL_DEFINE_FN_DEVICE(vector_type, set1, value_type,
                                    vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_DEVICE(vector_type, gen, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_DEVICE(vector_type, convert_from, T,
                                               Abi, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_DEVICE(abi_type)

  KOKKOS_SIMD_IMPL_DEFINE_EXTRACT_FN_DEVICE(value_type, extract, return v[i])

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_DEVICE(vector_type, lnot, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_DEVICE(vector_type, bnot, lnot(v))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, land, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, lor, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, band, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, bor, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, bxor, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, eq, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, neq, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_DEVICE(vector_type, select,
                                                 vector_type{})
};

template <>
struct simd_mask_native_ops<std::int32_t, simd_abi::avx2_fixed_size<8>,
                            simd_device_tag> {
  using abi_type         = simd_abi::avx2_fixed_size<8>;
  using host_vector_type = simd_vector_t<std::int32_t, abi_type, simd_host_tag>;
  using vector_type = simd_vector_t<std::int32_t, abi_type, simd_device_tag>;
  using value_type  = bool;

  KOKKOS_SIMD_IMPL_DEFINE_FN_DEVICE(vector_type, set1, value_type,
                                    vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_DEVICE(vector_type, gen, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_DEVICE(vector_type, convert_from, T,
                                               Abi, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_DEVICE(abi_type)

  KOKKOS_SIMD_IMPL_DEFINE_EXTRACT_FN_DEVICE(value_type, extract, return v[i])

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_DEVICE(vector_type, lnot, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_DEVICE(vector_type, bnot, lnot(v))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, land, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, lor, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, band, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, bor, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, bxor, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, eq, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, neq, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_DEVICE(vector_type, select,
                                                 vector_type{})
};

template <>
struct simd_mask_native_ops<std::int64_t, simd_abi::avx2_fixed_size<4>,
                            simd_device_tag> {
  using abi_type         = simd_abi::avx2_fixed_size<4>;
  using host_vector_type = simd_vector_t<std::int64_t, abi_type, simd_host_tag>;
  using vector_type = simd_vector_t<std::int64_t, abi_type, simd_device_tag>;
  using value_type  = bool;

  KOKKOS_SIMD_IMPL_DEFINE_FN_DEVICE(vector_type, set1, value_type,
                                    vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_DEVICE(vector_type, gen, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_DEVICE(vector_type, convert_from, T,
                                               Abi, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_DEVICE(abi_type)

  KOKKOS_SIMD_IMPL_DEFINE_EXTRACT_FN_DEVICE(value_type, extract, return v[i])

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_DEVICE(vector_type, lnot, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_DEVICE(vector_type, bnot, lnot(v))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, land, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, lor, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, band, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, bor, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, bxor, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, eq, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, neq, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_DEVICE(vector_type, select,
                                                 vector_type{})
};

template <>
struct simd_mask_native_ops<std::uint64_t, simd_abi::avx2_fixed_size<4>,
                            simd_device_tag> {
  using abi_type = simd_abi::avx2_fixed_size<4>;
  using host_vector_type =
      simd_vector_t<std::uint64_t, abi_type, simd_host_tag>;
  using vector_type = simd_vector_t<std::uint64_t, abi_type, simd_device_tag>;
  using value_type  = bool;

  KOKKOS_SIMD_IMPL_DEFINE_FN_DEVICE(vector_type, set1, value_type,
                                    vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_DEVICE(vector_type, gen, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_DEVICE(vector_type, convert_from, T,
                                               Abi, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_DEVICE(abi_type)

  KOKKOS_SIMD_IMPL_DEFINE_EXTRACT_FN_DEVICE(value_type, extract, return v[i])

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_DEVICE(vector_type, lnot, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_DEVICE(vector_type, bnot, lnot(v))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, land, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, lor, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, band, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, bor, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, bxor, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, eq, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, neq, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_DEVICE(vector_type, select,
                                                 vector_type{})
};

KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_DEVICE(
    simd_mask_native_ops, double, simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_DEVICE(
    simd_mask_native_ops, float, simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_DEVICE(
    simd_mask_native_ops, float, simd_abi::avx2_fixed_size<8>)
KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_DEVICE(
    simd_mask_native_ops, std::int32_t, simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_DEVICE(
    simd_mask_native_ops, std::int32_t, simd_abi::avx2_fixed_size<8>)
KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_DEVICE(
    simd_mask_native_ops, std::int64_t, simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_DEVICE(
    simd_mask_native_ops, std::uint64_t, simd_abi::avx2_fixed_size<4>)

// host
#ifndef KOKKOS_SIMD_IMPL_DEVICE_SIMD
template <>
struct simd_mask_native_ops<double, simd_abi::avx2_fixed_size<4>,
                            simd_host_tag> {
  using abi_type         = simd_abi::avx2_fixed_size<4>;
  using host_vector_type = simd_vector_t<double, abi_type, simd_host_tag>;
  using vector_type      = host_vector_type;
  using value_type       = bool;

  KOKKOS_SIMD_IMPL_DEFINE_FN_HOST(
      vector_type, set1, value_type,
      _mm256_castsi256_pd(_mm256_set1_epi64x(-std::int64_t(v))))

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_HOST(
      vector_type, gen,
      _mm256_castsi256_pd(_mm256_setr_epi64x(
          -std::int64_t(v(std::integral_constant<simd_size_t, 0>())),
          -std::int64_t(v(std::integral_constant<simd_size_t, 1>())),
          -std::int64_t(v(std::integral_constant<simd_size_t, 2>())),
          -std::int64_t(v(std::integral_constant<simd_size_t, 3>())))))

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_HOST(vector_type, convert_from, float,
                                             abi_type, _mm256_cvtps_pd(v))
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_HOST(vector_type, convert_from,
                                             std::int32_t, abi_type,
                                             _mm256_cvtepi32_pd(v))
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_HOST(vector_type, convert_from,
                                             std::int64_t, abi_type,
                                             _mm256_castsi256_pd(v))
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_HOST(abi_type)

  KOKKOS_SIMD_IMPL_DEFINE_EXTRACT_FN_HOST(value_type, extract,
                                          return (_mm256_movemask_pd(v) &
                                                  (1 << i)) != 0)

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_HOST(vector_type, lnot,
                                        _mm256_andnot_pd(v, set1(true)))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_HOST(vector_type, bnot, lnot(v);)

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, land, band(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, lor, bor(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, band,
                                         _mm256_and_pd(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, bor,
                                         _mm256_or_pd(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, bxor,
                                         _mm256_xor_pd(lhs, rhs))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(value_type, eq,
                                         (_mm256_movemask_pd(lhs) ==
                                          _mm256_movemask_pd(rhs)))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(value_type, neq, !eq(lhs, rhs))

  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_HOST(vector_type, select,
                                               _mm256_blendv_pd(c, b, a))
};

template <>
struct simd_mask_native_ops<float, simd_abi::avx2_fixed_size<4>,
                            simd_host_tag> {
  using abi_type         = simd_abi::avx2_fixed_size<4>;
  using host_vector_type = simd_vector_t<float, abi_type, simd_host_tag>;
  using vector_type      = host_vector_type;
  using value_type       = bool;

  KOKKOS_SIMD_IMPL_DEFINE_FN_HOST(
      vector_type, set1, value_type,
      _mm_castsi128_ps(_mm_set1_epi32(-std::int32_t(v))))

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_HOST(
      vector_type, gen,
      _mm_castsi128_ps(_mm_setr_epi32(
          -std::int32_t(v(std::integral_constant<simd_size_t, 0>())),
          -std::int32_t(v(std::integral_constant<simd_size_t, 1>())),
          -std::int32_t(v(std::integral_constant<simd_size_t, 2>())),
          -std::int32_t(v(std::integral_constant<simd_size_t, 3>())))))

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_HOST(vector_type, convert_from,
                                             std::int32_t, abi_type,
                                             _mm_cvtepi32_ps(v))
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_HOST(abi_type)

  KOKKOS_SIMD_IMPL_DEFINE_EXTRACT_FN_HOST(value_type, extract,
                                          return (_mm_movemask_ps(v) &
                                                  (1 << i)) != 0)

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_HOST(vector_type, lnot,
                                        _mm_andnot_ps(v, set1(true)))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_HOST(vector_type, bnot, lnot(v);)

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, land, band(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, lor, bor(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, band,
                                         _mm_and_ps(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, bor, _mm_or_ps(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, bxor,
                                         _mm_xor_ps(lhs, rhs))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(value_type, eq,
                                         (_mm_movemask_ps(lhs) ==
                                          _mm_movemask_ps(rhs)))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(value_type, neq, !eq(lhs, rhs))

  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_HOST(vector_type, select,
                                               _mm_blendv_ps(c, b, a))
};

template <>
struct simd_mask_native_ops<float, simd_abi::avx2_fixed_size<8>,
                            simd_host_tag> {
  using abi_type         = simd_abi::avx2_fixed_size<8>;
  using host_vector_type = simd_vector_t<float, abi_type, simd_host_tag>;
  using vector_type      = host_vector_type;
  using value_type       = bool;

  KOKKOS_SIMD_IMPL_DEFINE_FN_HOST(
      vector_type, set1, value_type,
      _mm256_castsi256_ps(_mm256_set1_epi32(-std::int32_t(v))))

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_HOST(
      vector_type, gen,
      _mm256_castsi256_ps(_mm256_setr_epi32(
          -std::int32_t(v(std::integral_constant<simd_size_t, 0>())),
          -std::int32_t(v(std::integral_constant<simd_size_t, 1>())),
          -std::int32_t(v(std::integral_constant<simd_size_t, 2>())),
          -std::int32_t(v(std::integral_constant<simd_size_t, 3>())),
          -std::int32_t(v(std::integral_constant<simd_size_t, 4>())),
          -std::int32_t(v(std::integral_constant<simd_size_t, 5>())),
          -std::int32_t(v(std::integral_constant<simd_size_t, 6>())),
          -std::int32_t(v(std::integral_constant<simd_size_t, 7>())))))

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_HOST(vector_type, convert_from,
                                             std::int32_t, abi_type,
                                             _mm256_castsi256_ps(v))
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_HOST(abi_type)

  KOKKOS_SIMD_IMPL_DEFINE_EXTRACT_FN_HOST(value_type, extract,
                                          return (_mm256_movemask_ps(v) &
                                                  (1 << i)) != 0)

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_HOST(vector_type, lnot,
                                        _mm256_andnot_ps(v, set1(true)))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_HOST(vector_type, bnot, lnot(v);)

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, land, band(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, lor, bor(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, band,
                                         _mm256_and_ps(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, bor,
                                         _mm256_or_ps(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, bxor,
                                         _mm256_xor_ps(lhs, rhs))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(value_type, eq,
                                         (_mm256_movemask_ps(lhs) ==
                                          _mm256_movemask_ps(rhs)))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(value_type, neq, !eq(lhs, rhs))

  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_HOST(vector_type, select,
                                               _mm256_blendv_ps(c, b, a))
};

template <>
struct simd_mask_native_ops<std::int32_t, simd_abi::avx2_fixed_size<4>,
                            simd_host_tag> {
  using abi_type         = simd_abi::avx2_fixed_size<4>;
  using host_vector_type = simd_vector_t<std::int32_t, abi_type, simd_host_tag>;
  using vector_type      = host_vector_type;
  using value_type       = bool;

  KOKKOS_SIMD_IMPL_DEFINE_FN_HOST(vector_type, set1, value_type,
                                  _mm_set1_epi32(-std::int32_t(v)))

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_HOST(
      vector_type, gen,
      _mm_setr_epi32(
          -std::int32_t(v(std::integral_constant<simd_size_t, 0>())),
          -std::int32_t(v(std::integral_constant<simd_size_t, 1>())),
          -std::int32_t(v(std::integral_constant<simd_size_t, 2>())),
          -std::int32_t(v(std::integral_constant<simd_size_t, 3>()))))

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_HOST(vector_type, convert_from, float,
                                             abi_type, _mm_castps_si128(v))
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_HOST(abi_type)

  KOKKOS_SIMD_IMPL_DEFINE_EXTRACT_FN_HOST(
      value_type, extract,
      return (_mm_movemask_ps(_mm_castsi128_ps(v)) & (1 << i)) != 0)

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_HOST(vector_type, lnot,
                                        _mm_andnot_si128(v, set1(true)))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_HOST(vector_type, bnot, lnot(v);)

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, land, band(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, lor, bor(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, band,
                                         _mm_and_si128(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, bor,
                                         _mm_or_si128(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, bxor,
                                         _mm_xor_si128(lhs, rhs))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(
      value_type, eq,
      (_mm_movemask_ps(_mm_castsi128_ps(lhs)) ==
       _mm_movemask_ps(_mm_castsi128_ps(rhs))))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(value_type, neq, !eq(lhs, rhs))

  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_HOST(
      vector_type, select,
      _mm_castps_si128(_mm_blendv_ps(_mm_castsi128_ps(c), _mm_castsi128_ps(b),
                                     _mm_castsi128_ps(a))))
};

template <>
struct simd_mask_native_ops<std::int32_t, simd_abi::avx2_fixed_size<8>,
                            simd_host_tag> {
  using abi_type         = simd_abi::avx2_fixed_size<8>;
  using host_vector_type = simd_vector_t<std::int32_t, abi_type, simd_host_tag>;
  using vector_type      = host_vector_type;
  using value_type       = bool;

  KOKKOS_SIMD_IMPL_DEFINE_FN_HOST(vector_type, set1, value_type,
                                  _mm256_set1_epi32(-std::int32_t(v)))

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_HOST(
      vector_type, gen,
      _mm256_setr_epi32(
          -std::int32_t(v(std::integral_constant<simd_size_t, 0>())),
          -std::int32_t(v(std::integral_constant<simd_size_t, 1>())),
          -std::int32_t(v(std::integral_constant<simd_size_t, 2>())),
          -std::int32_t(v(std::integral_constant<simd_size_t, 3>())),
          -std::int32_t(v(std::integral_constant<simd_size_t, 4>())),
          -std::int32_t(v(std::integral_constant<simd_size_t, 5>())),
          -std::int32_t(v(std::integral_constant<simd_size_t, 6>())),
          -std::int32_t(v(std::integral_constant<simd_size_t, 7>()))))

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_HOST(vector_type, convert_from, float,
                                             abi_type, _mm256_castps_si256(v))
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_HOST(abi_type)

  KOKKOS_SIMD_IMPL_DEFINE_EXTRACT_FN_HOST(
      value_type, extract,
      return (_mm256_movemask_ps(_mm256_castsi256_ps(v)) & (1 << i)) != 0)

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_HOST(vector_type, lnot,
                                        _mm256_andnot_si256(v, set1(true)))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_HOST(vector_type, bnot, lnot(v);)

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, land, band(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, lor, bor(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, band,
                                         _mm256_and_si256(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, bor,
                                         _mm256_or_si256(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, bxor,
                                         _mm256_xor_si256(lhs, rhs))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(
      value_type, eq,
      (_mm256_movemask_ps(_mm256_castsi256_ps(lhs)) ==
       _mm256_movemask_ps(_mm256_castsi256_ps(rhs))))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(value_type, neq, !eq(lhs, rhs))

  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_HOST(
      vector_type, select,
      _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(c),
                                           _mm256_castsi256_ps(b),
                                           _mm256_castsi256_ps(a))))
};

template <>
struct simd_mask_native_ops<std::int64_t, simd_abi::avx2_fixed_size<4>,
                            simd_host_tag> {
  using abi_type         = simd_abi::avx2_fixed_size<4>;
  using host_vector_type = simd_vector_t<std::int64_t, abi_type, simd_host_tag>;
  using vector_type      = host_vector_type;
  using value_type       = bool;

  KOKKOS_SIMD_IMPL_DEFINE_FN_HOST(vector_type, set1, value_type,
                                  _mm256_set1_epi64x(-std::int64_t(v)))

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_HOST(
      vector_type, gen,
      _mm256_setr_epi64x(
          -std::int64_t(v(std::integral_constant<simd_size_t, 0>())),
          -std::int64_t(v(std::integral_constant<simd_size_t, 1>())),
          -std::int64_t(v(std::integral_constant<simd_size_t, 2>())),
          -std::int64_t(v(std::integral_constant<simd_size_t, 3>()))))

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_HOST(
      vector_type, convert_from, float, abi_type,
      _mm256_cvtepi32_epi64(_mm_castps_si128(v)))
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_HOST(vector_type, convert_from,
                                             std::int32_t, abi_type,
                                             _mm256_cvtepi32_epi64(v))
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_HOST(vector_type, convert_from, double,
                                             abi_type, _mm256_castpd_si256(v))
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_HOST(vector_type, convert_from,
                                             std::uint64_t, abi_type, v)
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_HOST(abi_type)

  KOKKOS_SIMD_IMPL_DEFINE_EXTRACT_FN_HOST(
      value_type, extract,
      return (_mm256_movemask_pd(_mm256_castsi256_pd(v)) & (1 << i)) != 0)

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_HOST(vector_type, lnot,
                                        _mm256_andnot_si256(v, set1(true)))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_HOST(vector_type, bnot, lnot(v);)

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, land, band(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, lor, bor(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, band,
                                         _mm256_and_si256(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, bor,
                                         _mm256_or_si256(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, bxor,
                                         _mm256_xor_si256(lhs, rhs))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(
      value_type, eq,
      (_mm256_movemask_pd(_mm256_castsi256_pd(lhs)) ==
       _mm256_movemask_pd(_mm256_castsi256_pd(rhs))))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(value_type, neq, !eq(lhs, rhs))

  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_HOST(
      vector_type, select,
      _mm256_castpd_si256(_mm256_blendv_pd(_mm256_castsi256_pd(c),
                                           _mm256_castsi256_pd(b),
                                           _mm256_castsi256_pd(a))))
};

template <>
struct simd_mask_native_ops<std::uint64_t, simd_abi::avx2_fixed_size<4>,
                            simd_host_tag> {
  using abi_type = simd_abi::avx2_fixed_size<4>;
  using host_vector_type =
      simd_vector_t<std::uint64_t, abi_type, simd_host_tag>;
  using vector_type = host_vector_type;
  using value_type  = bool;

  KOKKOS_SIMD_IMPL_DEFINE_FN_HOST(vector_type, set1, value_type,
                                  _mm256_set1_epi64x(-std::int64_t(v)))

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_HOST(
      vector_type, gen,
      _mm256_setr_epi64x(
          -std::int64_t(v(std::integral_constant<simd_size_t, 0>())),
          -std::int64_t(v(std::integral_constant<simd_size_t, 1>())),
          -std::int64_t(v(std::integral_constant<simd_size_t, 2>())),
          -std::int64_t(v(std::integral_constant<simd_size_t, 3>()))))

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_HOST(
      vector_type, convert_from, float, abi_type,
      _mm256_cvtepi32_epi64(_mm_castps_si128(v)))
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_HOST(vector_type, convert_from,
                                             std::int32_t, abi_type,
                                             _mm256_cvtepi32_epi64(v))
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_HOST(vector_type, convert_from, double,
                                             abi_type, _mm256_castpd_si256(v))
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_HOST(vector_type, convert_from,
                                             std::int64_t, abi_type, v)
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_HOST(abi_type)

  KOKKOS_SIMD_IMPL_DEFINE_EXTRACT_FN_HOST(
      value_type, extract,
      return (_mm256_movemask_pd(_mm256_castsi256_pd(v)) & (1 << i)) != 0)

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_HOST(vector_type, lnot,
                                        _mm256_andnot_si256(v, set1(true)))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_HOST(vector_type, bnot, lnot(v);)

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, land, band(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, lor, bor(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, band,
                                         _mm256_and_si256(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, bor,
                                         _mm256_or_si256(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, bxor,
                                         _mm256_xor_si256(lhs, rhs))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(
      value_type, eq,
      (_mm256_movemask_pd(_mm256_castsi256_pd(lhs)) ==
       _mm256_movemask_pd(_mm256_castsi256_pd(rhs))))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(value_type, neq, !eq(lhs, rhs))

  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_HOST(
      vector_type, select,
      _mm256_castpd_si256(_mm256_blendv_pd(_mm256_castsi256_pd(c),
                                           _mm256_castsi256_pd(b),
                                           _mm256_castsi256_pd(a))))
};

KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_HOST(
    simd_mask_native_ops, double, simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_HOST(
    simd_mask_native_ops, float, simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_HOST(
    simd_mask_native_ops, float, simd_abi::avx2_fixed_size<8>)
KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_HOST(
    simd_mask_native_ops, std::int32_t, simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_HOST(
    simd_mask_native_ops, std::int32_t, simd_abi::avx2_fixed_size<8>)
KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_HOST(
    simd_mask_native_ops, std::int64_t, simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_HOST(
    simd_mask_native_ops, std::uint64_t, simd_abi::avx2_fixed_size<4>)

#endif

template <typename T, typename Abi, typename Tag>
struct simd_native_ops;

// FIXME
// device
template <>
struct simd_native_ops<double, simd_abi::avx2_fixed_size<4>, simd_device_tag> {
  using abi_type         = simd_abi::avx2_fixed_size<4>;
  using host_vector_type = simd_vector_t<double, abi_type, simd_host_tag>;
  using vector_type      = simd_vector_t<double, abi_type, simd_device_tag>;
  using value_type       = double;

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_DEVICE(vector_type, set1, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_DEVICE(vector_type, gen, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_LOAD_DEVICE(vector_type, load, const value_type*,
                                      return vector_type{};)
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_LOAD_DEVICE(vector_type, masked_load,
                                             const value_type*, vector_type,
                                             return vector_type{};)
  KOKKOS_SIMD_IMPL_DEFINE_STORE_DEVICE(store, value_type*, vector_type, {})
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_STORE_DEVICE(masked_store, value_type*,
                                              vector_type, vector_type, {})

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_DEVICE(vector_type, convert_from, T,
                                               Abi, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_DEVICE(abi_type)

  KOKKOS_SIMD_IMPL_DEFINE_EXTRACT_FN_DEVICE(value_type, extract, return v[i])

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_DEVICE(vector_type, neg, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, plus, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, minus, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, multiply, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, divide, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, eq, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, neq, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, ge, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, le, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, gt, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, lt, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, copysign, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, abs, vector_type{})
  using rounded_data_type = value_type;
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, floor,
                                               vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, ceil, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, round,
                                               vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, trunc,
                                               vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, sqrt, vector_type{})

#ifdef KOKKOS_HAVE_INTEL_SVML
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, cbrt, vector_type{})
#endif
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, exp, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, exp2, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, log, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, log2, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, tanh, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_DEVICE(vector_type, hypot,
                                                vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_DEVICE(vector_type, fma,
                                                 vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_DEVICE(vector_type, max, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_DEVICE(vector_type, min, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_DEVICE(vector_type, condition,
                                                 vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_DEVICE(vector_type, select,
                                                 vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_DEVICE(vector_type, unchecked,
                                                vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_DEVICE(vector_type, unchecked,
                                                       vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_DEVICE(
      vector_type, partial, unchecked_gather_from(in, indices, flag))
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_DEVICE(
      vector_type, partial, unchecked_gather_from(in, indices, mmask, flag))
};

template <>
struct simd_native_ops<float, simd_abi::avx2_fixed_size<4>, simd_device_tag> {
  using abi_type         = simd_abi::avx2_fixed_size<4>;
  using host_vector_type = simd_vector_t<float, abi_type, simd_host_tag>;
  using vector_type      = simd_vector_t<float, abi_type, simd_device_tag>;
  using value_type       = float;

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_DEVICE(vector_type, set1, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_DEVICE(vector_type, gen, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_LOAD_DEVICE(vector_type, load, const value_type*,
                                      return vector_type{};)
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_LOAD_DEVICE(vector_type, masked_load,
                                             const value_type*, vector_type,
                                             return vector_type{};)
  KOKKOS_SIMD_IMPL_DEFINE_STORE_DEVICE(store, value_type*, vector_type, {})
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_STORE_DEVICE(masked_store, value_type*,
                                              vector_type, vector_type, {})

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_DEVICE(vector_type, convert_from, T,
                                               Abi, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_DEVICE(abi_type)

  KOKKOS_SIMD_IMPL_DEFINE_EXTRACT_FN_DEVICE(value_type, extract, return v[i])

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_DEVICE(vector_type, neg, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, plus, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, minus, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, multiply, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, divide, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, eq, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, neq, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, ge, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, le, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, gt, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, lt, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, copysign, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, abs, vector_type{})
  using rounded_data_type = value_type;
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, floor,
                                               vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, ceil, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, round,
                                               vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, trunc,
                                               vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, sqrt, vector_type{})

#ifdef KOKKOS_HAVE_INTEL_SVML
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, cbrt, vector_type{})
#endif
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, exp, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, exp2, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, log, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, log2, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, tanh, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_DEVICE(vector_type, hypot,
                                                vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_DEVICE(vector_type, fma,
                                                 vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_DEVICE(vector_type, max, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_DEVICE(vector_type, min, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_DEVICE(vector_type, condition,
                                                 vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_DEVICE(vector_type, select,
                                                 vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_DEVICE(vector_type, unchecked,
                                                vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_DEVICE(vector_type, unchecked,
                                                       vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_DEVICE(
      vector_type, partial, unchecked_gather_from(in, indices, flag))
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_DEVICE(
      vector_type, partial, unchecked_gather_from(in, indices, mmask, flag))
};

template <>
struct simd_native_ops<float, simd_abi::avx2_fixed_size<8>, simd_device_tag> {
  using abi_type         = simd_abi::avx2_fixed_size<8>;
  using host_vector_type = simd_vector_t<float, abi_type, simd_host_tag>;
  using vector_type      = simd_vector_t<float, abi_type, simd_device_tag>;
  using value_type       = float;

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_DEVICE(vector_type, set1, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_DEVICE(vector_type, gen, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_LOAD_DEVICE(vector_type, load, const value_type*,
                                      return vector_type{};)
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_LOAD_DEVICE(vector_type, masked_load,
                                             const value_type*, vector_type,
                                             return vector_type{};)
  KOKKOS_SIMD_IMPL_DEFINE_STORE_DEVICE(store, value_type*, vector_type, {})
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_STORE_DEVICE(masked_store, value_type*,
                                              vector_type, vector_type, {})

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_DEVICE(vector_type, convert_from, T,
                                               Abi, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_DEVICE(abi_type)

  KOKKOS_SIMD_IMPL_DEFINE_EXTRACT_FN_DEVICE(value_type, extract, return v[i])

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_DEVICE(vector_type, neg, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, plus, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, minus, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, multiply, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, divide, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, eq, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, neq, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, ge, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, le, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, gt, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, lt, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, copysign, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, abs, vector_type{})
  using rounded_data_type = value_type;
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, floor,
                                               vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, ceil, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, round,
                                               vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, trunc,
                                               vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, sqrt, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, cbrt, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, exp, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, log, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, sin, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, cos, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, atan, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, tanh, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_DEVICE(vector_type, hypot,
                                                vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_DEVICE(vector_type, fma,
                                                 vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_DEVICE(vector_type, max, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_DEVICE(vector_type, min, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_DEVICE(vector_type, condition,
                                                 vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_DEVICE(vector_type, select,
                                                 vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_DEVICE(vector_type, unchecked,
                                                vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_DEVICE(vector_type, unchecked,
                                                       vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_DEVICE(
      vector_type, partial, unchecked_gather_from(in, indices, flag))
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_DEVICE(
      vector_type, partial, unchecked_gather_from(in, indices, mmask, flag))
};

template <>
struct simd_native_ops<std::int32_t, simd_abi::avx2_fixed_size<4>,
                       simd_device_tag> {
  using abi_type         = simd_abi::avx2_fixed_size<4>;
  using host_vector_type = simd_vector_t<std::int32_t, abi_type, simd_host_tag>;
  using vector_type = simd_vector_t<std::int32_t, abi_type, simd_device_tag>;
  using value_type  = std::int32_t;

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_DEVICE(vector_type, set1, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_DEVICE(vector_type, gen, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_LOAD_DEVICE(vector_type, load, const value_type*,
                                      return vector_type{};)
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_LOAD_DEVICE(vector_type, masked_load,
                                             const value_type*, vector_type,
                                             return vector_type{};)
  KOKKOS_SIMD_IMPL_DEFINE_STORE_DEVICE(store, value_type*, vector_type, {})
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_STORE_DEVICE(masked_store, value_type*,
                                              vector_type, vector_type, {})

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_DEVICE(vector_type, convert_from, T,
                                               Abi, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_DEVICE(abi_type)

  KOKKOS_SIMD_IMPL_DEFINE_EXTRACT_FN_DEVICE(value_type, extract, return v[i])

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_DEVICE(vector_type, neg, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_DEVICE(vector_type, bnot, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, plus, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, minus, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, multiply, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, band, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, bor, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, bxor, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, sll, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, sra, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_SHIFT_SCALAR_DEVICE(vector_type, sll, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_SHIFT_SCALAR_DEVICE(vector_type, sra, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, eq, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, neq, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, ge, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, le, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, gt, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, lt, vector_type{})
  // KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, copysign,
  // vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, abs, vector_type{})

  using rounded_data_type = double;
  using rounded_type =
      simd_vector_t<rounded_data_type, abi_type, simd_device_tag>;
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(rounded_type, floor,
                                               rounded_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(rounded_type, ceil,
                                               rounded_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(rounded_type, round,
                                               rounded_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(rounded_type, trunc,
                                               rounded_type{})

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_DEVICE(vector_type, max, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_DEVICE(vector_type, min, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_DEVICE(vector_type, condition,
                                                 vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_DEVICE(vector_type, select,
                                                 vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_DEVICE(vector_type, unchecked,
                                                vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_DEVICE(vector_type, unchecked,
                                                       vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_DEVICE(
      vector_type, partial, unchecked_gather_from(in, indices, flag))
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_DEVICE(
      vector_type, partial, unchecked_gather_from(in, indices, mmask, flag))
};

template <>
struct simd_native_ops<std::int32_t, simd_abi::avx2_fixed_size<8>,
                       simd_device_tag> {
  using abi_type         = simd_abi::avx2_fixed_size<8>;
  using host_vector_type = simd_vector_t<std::int32_t, abi_type, simd_host_tag>;
  using vector_type = simd_vector_t<std::int32_t, abi_type, simd_device_tag>;
  using value_type  = std::int32_t;

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_DEVICE(vector_type, set1, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_DEVICE(vector_type, gen, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_LOAD_DEVICE(vector_type, load, const value_type*,
                                      return vector_type{};)
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_LOAD_DEVICE(vector_type, masked_load,
                                             const value_type*, vector_type,
                                             return vector_type{};)
  KOKKOS_SIMD_IMPL_DEFINE_STORE_DEVICE(store, value_type*, vector_type, {})
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_STORE_DEVICE(masked_store, value_type*,
                                              vector_type, vector_type, {})

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_DEVICE(vector_type, convert_from, T,
                                               Abi, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_DEVICE(abi_type)

  KOKKOS_SIMD_IMPL_DEFINE_EXTRACT_FN_DEVICE(value_type, extract, return v[i])

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_DEVICE(vector_type, neg, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_DEVICE(vector_type, bnot, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, plus, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, minus, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, multiply, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, band, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, bor, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, bxor, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, sll, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, sra, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_SHIFT_SCALAR_DEVICE(vector_type, sll, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_SHIFT_SCALAR_DEVICE(vector_type, sra, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, eq, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, neq, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, ge, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, le, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, gt, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, lt, vector_type{})
  // KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, copysign,
  // vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, abs, vector_type{})

  using rounded_data_type = float;
  using rounded_type =
      simd_vector_t<rounded_data_type, abi_type, simd_device_tag>;
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(rounded_type, floor,
                                               rounded_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(rounded_type, ceil,
                                               rounded_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(rounded_type, round,
                                               rounded_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(rounded_type, trunc,
                                               rounded_type{})

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_DEVICE(vector_type, max, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_DEVICE(vector_type, min, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_DEVICE(vector_type, condition,
                                                 vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_DEVICE(vector_type, select,
                                                 vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_DEVICE(vector_type, unchecked,
                                                vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_DEVICE(vector_type, unchecked,
                                                       vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_DEVICE(
      vector_type, partial, unchecked_gather_from(in, indices, flag))
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_DEVICE(
      vector_type, partial, unchecked_gather_from(in, indices, mmask, flag))
};

template <>
struct simd_native_ops<std::int64_t, simd_abi::avx2_fixed_size<4>,
                       simd_device_tag> {
  using abi_type         = simd_abi::avx2_fixed_size<4>;
  using host_vector_type = simd_vector_t<std::int64_t, abi_type, simd_host_tag>;
  using vector_type = simd_vector_t<std::int64_t, abi_type, simd_device_tag>;
  using value_type  = std::int64_t;

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_DEVICE(vector_type, set1, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_DEVICE(vector_type, gen, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_LOAD_DEVICE(vector_type, load, const value_type*,
                                      return vector_type{};)
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_LOAD_DEVICE(vector_type, masked_load,
                                             const value_type*, vector_type,
                                             return vector_type{};)
  KOKKOS_SIMD_IMPL_DEFINE_STORE_DEVICE(store, value_type*, vector_type, {})
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_STORE_DEVICE(masked_store, value_type*,
                                              vector_type, vector_type, {})

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_DEVICE(vector_type, convert_from, T,
                                               Abi, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_DEVICE(abi_type)

  KOKKOS_SIMD_IMPL_DEFINE_EXTRACT_FN_DEVICE(value_type, extract, return v[i])

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_DEVICE(vector_type, neg, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_DEVICE(vector_type, bnot, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, plus, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, minus, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, multiply, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, band, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, bor, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, bxor, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, sll, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, sra, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_SHIFT_SCALAR_DEVICE(vector_type, sll, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_SHIFT_SCALAR_DEVICE(vector_type, sra, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, eq, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, neq, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, ge, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, le, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, gt, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, lt, vector_type{})
  // KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, copysign,
  // vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, abs, vector_type{})

  using rounded_data_type = double;
  using rounded_type =
      simd_vector_t<rounded_data_type, abi_type, simd_device_tag>;
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(rounded_type, floor,
                                               rounded_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(rounded_type, ceil,
                                               rounded_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(rounded_type, round,
                                               rounded_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(rounded_type, trunc,
                                               rounded_type{})

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_DEVICE(vector_type, max, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_DEVICE(vector_type, min, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_DEVICE(vector_type, condition,
                                                 vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_DEVICE(vector_type, select,
                                                 vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_DEVICE(vector_type, unchecked,
                                                vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_DEVICE(vector_type, unchecked,
                                                       vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_DEVICE(
      vector_type, partial, unchecked_gather_from(in, indices, flag))
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_DEVICE(
      vector_type, partial, unchecked_gather_from(in, indices, mmask, flag))
};

template <>
struct simd_native_ops<std::uint64_t, simd_abi::avx2_fixed_size<4>,
                       simd_device_tag> {
  using abi_type = simd_abi::avx2_fixed_size<4>;
  using host_vector_type =
      simd_vector_t<std::uint64_t, abi_type, simd_host_tag>;
  using vector_type = simd_vector_t<std::uint64_t, abi_type, simd_device_tag>;
  using value_type  = std::uint64_t;

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_DEVICE(vector_type, set1, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_DEVICE(vector_type, gen, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_LOAD_DEVICE(vector_type, load, const value_type*,
                                      return vector_type{};)
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_LOAD_DEVICE(vector_type, masked_load,
                                             const value_type*, vector_type,
                                             return vector_type{};)
  KOKKOS_SIMD_IMPL_DEFINE_STORE_DEVICE(store, value_type*, vector_type, {})
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_STORE_DEVICE(masked_store, value_type*,
                                              vector_type, vector_type, {})

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_DEVICE(vector_type, convert_from, T,
                                               Abi, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_DEVICE(abi_type)

  KOKKOS_SIMD_IMPL_DEFINE_EXTRACT_FN_DEVICE(value_type, extract, return v[i])

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_DEVICE(vector_type, neg, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_DEVICE(vector_type, bnot, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, plus, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, minus, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, multiply, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, band, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, bor, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, bxor, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, sll, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, sra, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_SHIFT_SCALAR_DEVICE(vector_type, sll, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_SHIFT_SCALAR_DEVICE(vector_type, sra, vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, eq, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, neq, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, ge, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, le, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, gt, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, lt, vector_type{})
  // KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_DEVICE(vector_type, copysign,
  // vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(vector_type, abs, vector_type{})

  using rounded_data_type = double;
  using rounded_type =
      simd_vector_t<rounded_data_type, abi_type, simd_device_tag>;
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(rounded_type, floor,
                                               rounded_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(rounded_type, ceil,
                                               rounded_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(rounded_type, round,
                                               rounded_type{})
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_DEVICE(rounded_type, trunc,
                                               rounded_type{})

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_DEVICE(vector_type, max, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_DEVICE(vector_type, min, vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_DEVICE(vector_type, condition,
                                                 vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_DEVICE(vector_type, select,
                                                 vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_DEVICE(vector_type, unchecked,
                                                vector_type{})
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_DEVICE(vector_type, unchecked,
                                                       vector_type{})

  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_DEVICE(
      vector_type, partial, unchecked_gather_from(in, indices, flag))
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_DEVICE(
      vector_type, partial, unchecked_gather_from(in, indices, mmask, flag))
};

KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_DEVICE(
    simd_native_ops, double, simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_DEVICE(
    simd_native_ops, float, simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_DEVICE(
    simd_native_ops, float, simd_abi::avx2_fixed_size<8>)
KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_DEVICE(
    simd_native_ops, std::int32_t, simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_DEVICE(
    simd_native_ops, std::int32_t, simd_abi::avx2_fixed_size<8>)
KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_DEVICE(
    simd_native_ops, std::int64_t, simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_DEVICE(
    simd_native_ops, std::uint64_t, simd_abi::avx2_fixed_size<4>)

// host
#ifndef KOKKOS_SIMD_IMPL_DEVICE_SIMD
template <>
struct simd_native_ops<double, simd_abi::avx2_fixed_size<4>, simd_host_tag> {
  using abi_type         = simd_abi::avx2_fixed_size<4>;
  using host_vector_type = simd_vector_t<double, abi_type, simd_host_tag>;
  using vector_type      = host_vector_type;
  using value_type       = double;

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_HOST(vector_type, set1,
                                      _mm256_set1_pd(value_type(v)))

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_HOST(
      vector_type, gen,
      _mm256_setr_pd(
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 0>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 1>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 2>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 3>()))))

  KOKKOS_SIMD_IMPL_DEFINE_LOAD_HOST(
      vector_type, load, const value_type*,
      if constexpr (std::is_same_v<simd_flags<Flags...>,
                                   simd_flags<simd_alignment_vector_aligned>>) {
        return _mm256_load_pd(ptr);
      } else { return _mm256_loadu_pd(ptr); })

  KOKKOS_SIMD_IMPL_DEFINE_MASKED_LOAD_HOST(
      vector_type, masked_load, const value_type*, vector_type,
      return _mm256_maskload_pd(ptr, _mm256_castpd_si256(mask));)

  KOKKOS_SIMD_IMPL_DEFINE_STORE_HOST(
      store, value_type*, vector_type,
      if constexpr (std::is_same_v<simd_flags<Flags...>,
                                   simd_flags<simd_alignment_vector_aligned>>) {
        _mm256_store_pd(ptr, v);
      } else { _mm256_storeu_pd(ptr, v); })

  KOKKOS_SIMD_IMPL_DEFINE_MASKED_STORE_HOST(
      masked_store, value_type*, vector_type, vector_type,
      _mm256_maskstore_pd(ptr, _mm256_castpd_si256(mask), v);)

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_HOST(vector_type, convert_from, float,
                                             abi_type, _mm256_cvtps_pd(v))
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_HOST(vector_type, convert_from,
                                             std::int32_t, abi_type,
                                             _mm256_cvtepi32_pd(v))
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_HOST(abi_type)

  KOKKOS_SIMD_IMPL_DEFINE_EXTRACT_FN_HOST(
      value_type, extract,
      constexpr auto size = sizeof(vector_type) / sizeof(value_type);
      value_type tmp[size]; _mm256_storeu_pd(tmp, v); return tmp[i];)

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_HOST(vector_type, neg,
                                        _mm256_sub_pd(_mm256_set1_pd(0.0), v))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, plus,
                                         _mm256_add_pd(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, minus,
                                         _mm256_sub_pd(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, multiply,
                                         _mm256_mul_pd(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, divide,
                                         _mm256_div_pd(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, eq,
                                         _mm256_cmp_pd(lhs, rhs, _CMP_EQ_OS))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, neq,
                                         _mm256_cmp_pd(lhs, rhs, _CMP_NEQ_OS))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, ge,
                                         _mm256_cmp_pd(lhs, rhs, _CMP_GE_OS))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, le,
                                         _mm256_cmp_pd(lhs, rhs, _CMP_LE_OS))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, gt,
                                         _mm256_cmp_pd(lhs, rhs, _CMP_GT_OS))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, lt,
                                         _mm256_cmp_pd(lhs, rhs, _CMP_LT_OS))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(
      vector_type, copysign,
      _mm256_xor_pd(_mm256_andnot_pd(_mm256_set1_pd(-0.0), lhs),
                    _mm256_and_pd(_mm256_set1_pd(-0.0), rhs)))

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(
      vector_type, abs, _mm256_andnot_pd(_mm256_set1_pd(-0.0), v))
  using rounded_data_type = value_type;
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(
      vector_type, floor,
      _mm256_round_pd(v, (_MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC)))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(
      vector_type, ceil,
      _mm256_round_pd(v, (_MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC)))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(
      vector_type, round,
      _mm256_round_pd(v, (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(
      vector_type, trunc,
      _mm256_round_pd(v, (_MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC)))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(vector_type, sqrt,
                                             _mm256_sqrt_pd(v))

#ifdef KOKKOS_HAVE_INTEL_SVML
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(vector_type, cbrt,
                                             _mm256_cbrt_pd(v))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(vector_type, exp, _mm256_exp_pd(v))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(vector_type, exp2,
                                             _mm256_exp2_pd(v))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(vector_type, log, _mm256_log_pd(v))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(vector_type, log2,
                                             _mm256_log2_pd(v))
#else
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
  static vector_type exp(vector_type v) {
    // Clamp domain to [-746, 710]: below -1075*ln(2) (~-745.133), exp(v) <
    // 2^-1075 rounds to +0; above 1024*ln(2) (~709.783), exp(v) > DBL_MAX
    // overflows to +Inf. v is passed first so NaN lanes stay finite before
    // int32 conversion and are restored via the trailing unordered blend.
    const vector_type lo = _mm256_set1_pd(-746.0);
    const vector_type hi = _mm256_set1_pd(710.0);
    const vector_type xc = _mm256_min_pd(_mm256_max_pd(v, lo), hi);

    // Cody-Waite range reduction: xc = k * ln(2) + r, |r| <= ln(2)/2 (~0.3466).
    // ln2_hi holds the top 32 significant bits of ln(2) (21 trailing zero
    // bits), so k * ln2_hi is exact in binary64 for |k| <= 2^21; ln2_lo =
    // ln(2) - ln2_hi leaves residual < 1.4e-27 across |k| <= 1076.
    const vector_type inv_ln2 = _mm256_set1_pd(0x1.71547652b82fep+0);
    const vector_type ln2_hi  = _mm256_set1_pd(0x1.62e42ffp-1);
    const vector_type ln2_lo  = _mm256_set1_pd(-0x1.718432a1b0e26p-35);

    const vector_type kf =
        _mm256_round_pd(_mm256_mul_pd(xc, inv_ln2),
                        (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m128i k32 = _mm256_cvtpd_epi32(kf);

    const vector_type r =
        _mm256_fnmadd_pd(kf, ln2_lo, _mm256_fnmadd_pd(kf, ln2_hi, xc));
    const vector_type r2 = _mm256_mul_pd(r, r);
    const vector_type r4 = _mm256_mul_pd(r2, r2);

    // Degree-12 Remez minimax polynomial for (exp(r) - 1 - r) / r^2 on
    // [-ln(2)/2, ln(2)/2] minimizing relative error vs exp(r).
    // Max relative approximation error with binary64 coeffs: 7.16e-19 (0.0065
    // ULP).
    const vector_type c2  = _mm256_set1_pd(0x1p-1);
    const vector_type c3  = _mm256_set1_pd(0x1.555555555555bp-3);
    const vector_type c4  = _mm256_set1_pd(0x1.5555555555503p-5);
    const vector_type c5  = _mm256_set1_pd(0x1.111111110ec65p-7);
    const vector_type c6  = _mm256_set1_pd(0x1.6c16c16c30439p-10);
    const vector_type c7  = _mm256_set1_pd(0x1.a01a01b37b43bp-13);
    const vector_type c8  = _mm256_set1_pd(0x1.a01a01369f9a2p-16);
    const vector_type c9  = _mm256_set1_pd(0x1.71ddf02859008p-19);
    const vector_type c10 = _mm256_set1_pd(0x1.27e5b4337b3a6p-22);
    const vector_type c11 = _mm256_set1_pd(0x1.af6bda7b8afd2p-26);
    const vector_type c12 = _mm256_set1_pd(0x1.1e3d35f4ae3adp-29);

    const vector_type p23   = _mm256_fmadd_pd(c3, r, c2);
    const vector_type p45   = _mm256_fmadd_pd(c5, r, c4);
    const vector_type p67   = _mm256_fmadd_pd(c7, r, c6);
    const vector_type p89   = _mm256_fmadd_pd(c9, r, c8);
    const vector_type p1011 = _mm256_fmadd_pd(c11, r, c10);
    const vector_type q_lo  = _mm256_fmadd_pd(p45, r2, p23);
    const vector_type q_mid = _mm256_fmadd_pd(p89, r2, p67);
    const vector_type q_hi  = _mm256_fmadd_pd(c12, r2, p1011);
    const vector_type q =
        _mm256_fmadd_pd(_mm256_fmadd_pd(q_hi, r4, q_mid), r4, q_lo);

    // Evaluate r + q*r^2 before adding 1.0 so negative r retains full precision
    // prior to the final addition, preserving strict monotonicity.
    const vector_type poly =
        _mm256_add_pd(_mm256_fmadd_pd(q, r2, r), _mm256_set1_pd(1.0));

    // Split 2^k = 2^k1 * 2^k2 with k1 = k >> 1, k2 = k - k1 in 32-bit before
    // widening to 64-bit exponent bits. For k in [-1076, 1024], both biased
    // exponents lie in [485, 1535] (strictly normal), so poly * s1 is exact and
    // the final multiply by s2 performs exact IEEE-754 subnormal rounding and
    // overflow.
    const __m128i bias32 = _mm_set1_epi32(1023);
    const __m128i k1_32  = _mm_srai_epi32(k32, 1);
    const __m128i k2_32  = _mm_sub_epi32(k32, k1_32);
    const vector_type s1 = _mm256_castsi256_pd(_mm256_slli_epi64(
        _mm256_cvtepi32_epi64(_mm_add_epi32(k1_32, bias32)), 52));
    const vector_type s2 = _mm256_castsi256_pd(_mm256_slli_epi64(
        _mm256_cvtepi32_epi64(_mm_add_epi32(k2_32, bias32)), 52));

    const vector_type res    = _mm256_mul_pd(_mm256_mul_pd(poly, s1), s2);
    const vector_type is_nan = _mm256_cmp_pd(v, v, _CMP_UNORD_Q);
    return _mm256_blendv_pd(res, _mm256_add_pd(v, v), is_nan);
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
  static vector_type exp2(vector_type v) {
    // Clamp domain to [-1076, 1025]: below -1075, 2^v rounds to +0; at/above
    // 1024, 2^v overflows to +Inf.
    const vector_type lo = _mm256_set1_pd(-1076.0);
    const vector_type hi = _mm256_set1_pd(1025.0);
    const vector_type xc = _mm256_min_pd(_mm256_max_pd(v, lo), hi);

    // Exact range reduction: xc = k + r with |r| <= 0.5; integer inputs yield
    // r == 0 and bit-exact 2^k.
    const vector_type kf =
        _mm256_round_pd(xc, (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m128i k32    = _mm256_cvtpd_epi32(kf);
    const vector_type r  = _mm256_sub_pd(xc, kf);
    const vector_type r2 = _mm256_mul_pd(r, r);
    const vector_type r4 = _mm256_mul_pd(r2, r2);

    // Degree-12 Remez minimax polynomial for (2^r - 1 - ln(2)*r) / r^2 on
    // [-0.5, 0.5] with double-double linear term (c1_hi + c1_lo) * r.
    // Max relative approximation error with binary64 coeffs: 2.13e-18 (0.019
    // ULP).
    const vector_type c1_hi = _mm256_set1_pd(0x1.62e42fefa39efp-1);
    const vector_type c1_lo = _mm256_set1_pd(0x1.abc9e3b39803fp-56);
    const vector_type c2    = _mm256_set1_pd(0x1.ebfbdff82c58fp-3);
    const vector_type c3    = _mm256_set1_pd(0x1.c6b08d704a0c8p-5);
    const vector_type c4    = _mm256_set1_pd(0x1.3b2ab6fba4e2bp-7);
    const vector_type c5    = _mm256_set1_pd(0x1.5d87fe78a384p-10);
    const vector_type c6    = _mm256_set1_pd(0x1.430912f8831a5p-13);
    const vector_type c7    = _mm256_set1_pd(0x1.ffcbfc70614c9p-17);
    const vector_type c8    = _mm256_set1_pd(0x1.62c021e06f683p-20);
    const vector_type c9    = _mm256_set1_pd(0x1.b524e58e435cbp-24);
    const vector_type c10   = _mm256_set1_pd(0x1.e4d08006742bp-28);
    const vector_type c11   = _mm256_set1_pd(0x1.e9f60ce18cc0bp-32);
    const vector_type c12   = _mm256_set1_pd(0x1.c2a7c0a3459edp-36);

    const vector_type p23   = _mm256_fmadd_pd(c3, r, c2);
    const vector_type p45   = _mm256_fmadd_pd(c5, r, c4);
    const vector_type p67   = _mm256_fmadd_pd(c7, r, c6);
    const vector_type p89   = _mm256_fmadd_pd(c9, r, c8);
    const vector_type p1011 = _mm256_fmadd_pd(c11, r, c10);
    const vector_type q_lo  = _mm256_fmadd_pd(p45, r2, p23);
    const vector_type q_mid = _mm256_fmadd_pd(p89, r2, p67);
    const vector_type q_hi  = _mm256_fmadd_pd(c12, r2, p1011);
    const vector_type q =
        _mm256_fmadd_pd(_mm256_fmadd_pd(q_hi, r4, q_mid), r4, q_lo);

    const vector_type rem = _mm256_fmadd_pd(r, c1_lo, _mm256_mul_pd(q, r2));
    const vector_type poly =
        _mm256_add_pd(_mm256_fmadd_pd(r, c1_hi, rem), _mm256_set1_pd(1.0));

    const __m128i bias32 = _mm_set1_epi32(1023);
    const __m128i k1_32  = _mm_srai_epi32(k32, 1);
    const __m128i k2_32  = _mm_sub_epi32(k32, k1_32);
    const vector_type s1 = _mm256_castsi256_pd(_mm256_slli_epi64(
        _mm256_cvtepi32_epi64(_mm_add_epi32(k1_32, bias32)), 52));
    const vector_type s2 = _mm256_castsi256_pd(_mm256_slli_epi64(
        _mm256_cvtepi32_epi64(_mm_add_epi32(k2_32, bias32)), 52));

    const vector_type res    = _mm256_mul_pd(_mm256_mul_pd(poly, s1), s2);
    const vector_type is_nan = _mm256_cmp_pd(v, v, _CMP_UNORD_Q);
    return _mm256_blendv_pd(res, _mm256_add_pd(v, v), is_nan);
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
  static vector_type log(vector_type v) {
    const vector_type zero = _mm256_setzero_pd();
    const vector_type one  = _mm256_set1_pd(1.0);
    // Normalize positive subnormals v in (0, 2^-1022) by scaling by 2^54 into
    // [2^-1020, 2^-968) and subtracting 54 from the extracted exponent.
    const vector_type min_normal = _mm256_set1_pd(0x1p-1022);
    const vector_type two54      = _mm256_set1_pd(0x1p+54);
    const vector_type inf =
        _mm256_set1_pd(std::numeric_limits<value_type>::infinity());
    const vector_type ninf =
        _mm256_set1_pd(-std::numeric_limits<value_type>::infinity());
    const vector_type qnan =
        _mm256_set1_pd(std::numeric_limits<value_type>::quiet_NaN());

    const vector_type is_sub = _mm256_cmp_pd(v, min_normal, _CMP_LT_OQ);
    const vector_type xn = _mm256_blendv_pd(v, _mm256_mul_pd(v, two54), is_sub);

    // Split xn = m * 2^e with m in [sqrt(0.5), sqrt(2)) and e in [-1074, 1024]:
    // 0x3fe6a09e667f3bcd is the binary64 encoding of sqrt(0.5). Adding
    // (1024 << 52) makes the top 12 bits non-negative so unsigned shift +
    // 2^52 bias converts e to double cleanly in pure AVX2.
    const __m256i sqrt_half_bits = _mm256_set1_epi64x(0x3fe6a09e667f3bcdLL);
    const __m256i mant_mask      = _mm256_set1_epi64x(0x000fffffffffffffLL);
    const __m256i ix             = _mm256_castpd_si256(xn);
    const __m256i diff           = _mm256_sub_epi64(ix, sqrt_half_bits);

    const __m256i e_u64 = _mm256_srli_epi64(
        _mm256_add_epi64(diff, _mm256_set1_epi64x(1024LL << 52)), 52);
    const vector_type magic_norm = _mm256_set1_pd(0x1p+52 + 1024.0);
    const vector_type magic_sub  = _mm256_set1_pd(0x1p+52 + 1078.0);
    const vector_type magic_bias =
        _mm256_blendv_pd(magic_norm, magic_sub, is_sub);
    const vector_type ef =
        _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(
                          e_u64, _mm256_set1_epi64x(0x4330000000000000LL))),
                      magic_bias);

    const vector_type m = _mm256_castsi256_pd(
        _mm256_add_epi64(_mm256_and_si256(diff, mant_mask), sqrt_half_bits));
    // f = m - 1 in [sqrt(0.5) - 1, sqrt(2) - 1] is exact by Sterbenz's lemma;
    // s = f / (m + 1) satisfies s^2 <= (3 - 2*sqrt(2))^2 (~0.02944).
    const vector_type f  = _mm256_sub_pd(m, one);
    const vector_type s  = _mm256_div_pd(f, _mm256_add_pd(m, one));
    const vector_type s2 = _mm256_mul_pd(s, s);
    const vector_type s4 = _mm256_mul_pd(s2, s2);
    const vector_type s8 = _mm256_mul_pd(s4, s4);

    // Degree-7 Remez minimax polynomial in s^2 (odd degree 17 in s) for
    // (ln((1 + s) / (1 - s)) - 2*s) / s^3 on s^2 in [0, (3 - 2*sqrt(2))^2].
    // Max relative approximation error with binary64 coeffs: 2.95e-19 (0.0027
    // ULP).
    const vector_type c3  = _mm256_set1_pd(0x1.5555555555555p-1);
    const vector_type c5  = _mm256_set1_pd(0x1.9999999999dfbp-2);
    const vector_type c7  = _mm256_set1_pd(0x1.249249242b91p-2);
    const vector_type c9  = _mm256_set1_pd(0x1.c71c7258a5784p-3);
    const vector_type c11 = _mm256_set1_pd(0x1.745cde4faeef8p-3);
    const vector_type c13 = _mm256_set1_pd(0x1.3b20a75482c31p-3);
    const vector_type c15 = _mm256_set1_pd(0x1.0f5d241b590ep-3);
    const vector_type c17 = _mm256_set1_pd(0x1.0f5ff7ce07575p-3);

    const vector_type p01 = _mm256_fmadd_pd(c5, s2, c3);
    const vector_type p23 = _mm256_fmadd_pd(c9, s2, c7);
    const vector_type p45 = _mm256_fmadd_pd(c13, s2, c11);
    const vector_type p67 = _mm256_fmadd_pd(c17, s2, c15);
    const vector_type lo  = _mm256_fmadd_pd(p23, s4, p01);
    const vector_type hi  = _mm256_fmadd_pd(p67, s4, p45);
    const vector_type p   = _mm256_fmadd_pd(hi, s8, lo);

    // FastTwoSum(ef * ln2_hi, f) is exact for all integer ef and f in
    // [-0.293, 0.415], keeping total error <= 1 ULP and strictly monotonic.
    const vector_type ln2_hi = _mm256_set1_pd(0x1.62e42ffp-1);
    const vector_type ln2_lo = _mm256_set1_pd(-0x1.718432a1b0e26p-35);
    const vector_type eh     = _mm256_mul_pd(ef, ln2_hi);
    const vector_type t_hi   = _mm256_add_pd(eh, f);
    const vector_type t_lo   = _mm256_sub_pd(f, _mm256_sub_pd(t_hi, eh));
    const vector_type corr   = _mm256_fmadd_pd(s, _mm256_fmsub_pd(s2, p, f),
                                               _mm256_mul_pd(ef, ln2_lo));
    vector_type res          = _mm256_add_pd(t_hi, _mm256_add_pd(t_lo, corr));

    // IEEE-754 special values: log(+-0) = -Inf, log(+Inf) = +Inf,
    // log(v < 0 or NaN) = qNaN (_CMP_NGE_UQ matches strictly negative and NaN).
    const vector_type is_zero = _mm256_cmp_pd(v, zero, _CMP_EQ_OQ);
    const vector_type is_bad  = _mm256_cmp_pd(v, zero, _CMP_NGE_UQ);
    const vector_type is_inf  = _mm256_cmp_pd(v, inf, _CMP_EQ_OQ);
    res                       = _mm256_blendv_pd(res, ninf, is_zero);
    res                       = _mm256_blendv_pd(res, inf, is_inf);
    res                       = _mm256_blendv_pd(res, qnan, is_bad);
    return res;
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
  static vector_type log2(vector_type v) {
    const vector_type zero       = _mm256_setzero_pd();
    const vector_type one        = _mm256_set1_pd(1.0);
    const vector_type min_normal = _mm256_set1_pd(0x1p-1022);
    const vector_type two54      = _mm256_set1_pd(0x1p+54);
    const vector_type inf =
        _mm256_set1_pd(std::numeric_limits<value_type>::infinity());
    const vector_type ninf =
        _mm256_set1_pd(-std::numeric_limits<value_type>::infinity());
    const vector_type qnan =
        _mm256_set1_pd(std::numeric_limits<value_type>::quiet_NaN());

    const vector_type is_sub = _mm256_cmp_pd(v, min_normal, _CMP_LT_OQ);
    const vector_type xn = _mm256_blendv_pd(v, _mm256_mul_pd(v, two54), is_sub);

    const __m256i sqrt_half_bits = _mm256_set1_epi64x(0x3fe6a09e667f3bcdLL);
    const __m256i mant_mask      = _mm256_set1_epi64x(0x000fffffffffffffLL);
    const __m256i ix             = _mm256_castpd_si256(xn);
    const __m256i diff           = _mm256_sub_epi64(ix, sqrt_half_bits);

    const __m256i e_u64 = _mm256_srli_epi64(
        _mm256_add_epi64(diff, _mm256_set1_epi64x(1024LL << 52)), 52);
    const vector_type magic_norm = _mm256_set1_pd(0x1p+52 + 1024.0);
    const vector_type magic_sub  = _mm256_set1_pd(0x1p+52 + 1078.0);
    const vector_type magic_bias =
        _mm256_blendv_pd(magic_norm, magic_sub, is_sub);
    const vector_type ef =
        _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(
                          e_u64, _mm256_set1_epi64x(0x4330000000000000LL))),
                      magic_bias);

    const vector_type m = _mm256_castsi256_pd(
        _mm256_add_epi64(_mm256_and_si256(diff, mant_mask), sqrt_half_bits));
    const vector_type f  = _mm256_sub_pd(m, one);
    const vector_type s  = _mm256_div_pd(f, _mm256_add_pd(m, one));
    const vector_type s2 = _mm256_mul_pd(s, s);
    const vector_type s4 = _mm256_mul_pd(s2, s2);
    const vector_type s8 = _mm256_mul_pd(s4, s4);

    const vector_type c3  = _mm256_set1_pd(0x1.5555555555555p-1);
    const vector_type c5  = _mm256_set1_pd(0x1.9999999999dfbp-2);
    const vector_type c7  = _mm256_set1_pd(0x1.249249242b91p-2);
    const vector_type c9  = _mm256_set1_pd(0x1.c71c7258a5784p-3);
    const vector_type c11 = _mm256_set1_pd(0x1.745cde4faeef8p-3);
    const vector_type c13 = _mm256_set1_pd(0x1.3b20a75482c31p-3);
    const vector_type c15 = _mm256_set1_pd(0x1.0f5d241b590ep-3);
    const vector_type c17 = _mm256_set1_pd(0x1.0f5ff7ce07575p-3);

    const vector_type p01 = _mm256_fmadd_pd(c5, s2, c3);
    const vector_type p23 = _mm256_fmadd_pd(c9, s2, c7);
    const vector_type p45 = _mm256_fmadd_pd(c13, s2, c11);
    const vector_type p67 = _mm256_fmadd_pd(c17, s2, c15);
    const vector_type lo  = _mm256_fmadd_pd(p23, s4, p01);
    const vector_type hi  = _mm256_fmadd_pd(p67, s4, p45);
    const vector_type p   = _mm256_fmadd_pd(hi, s8, lo);

    // Double-double scaling of ln(m) by 1/ln(2), then exact FastTwoSum with ef
    // (bit-exact for powers of 2).
    const vector_type inv_ln2_hi = _mm256_set1_pd(0x1.71547652b82fep+0);
    const vector_type inv_ln2_lo = _mm256_set1_pd(0x1.777d0ffda0d24p-56);
    const vector_type c          = _mm256_mul_pd(s, _mm256_fmsub_pd(s2, p, f));
    const vector_type f_hi       = _mm256_mul_pd(inv_ln2_hi, f);
    const vector_type f_lo       = _mm256_add_pd(
        _mm256_fmsub_pd(inv_ln2_hi, f, f_hi),
        _mm256_fmadd_pd(inv_ln2_lo, f, _mm256_mul_pd(inv_ln2_hi, c)));

    const vector_type t_hi = _mm256_add_pd(ef, f_hi);
    const vector_type t_lo = _mm256_sub_pd(f_hi, _mm256_sub_pd(t_hi, ef));
    vector_type res        = _mm256_add_pd(t_hi, _mm256_add_pd(t_lo, f_lo));

    const vector_type is_zero = _mm256_cmp_pd(v, zero, _CMP_EQ_OQ);
    const vector_type is_bad  = _mm256_cmp_pd(v, zero, _CMP_NGE_UQ);
    const vector_type is_inf  = _mm256_cmp_pd(v, inf, _CMP_EQ_OQ);
    res                       = _mm256_blendv_pd(res, ninf, is_zero);
    res                       = _mm256_blendv_pd(res, inf, is_inf);
    res                       = _mm256_blendv_pd(res, qnan, is_bad);
    return res;
  }
#endif

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
  static vector_type tanh(vector_type v) {
    // Odd symmetry: tanh(v) = copysign(tanh(|v|), v), preserving exact sign of
    // +-0.
    const vector_type sign_mask = _mm256_set1_pd(-0.0);
    // At/above 0x1.30fc1931f09cap+4 (~19.061547465398498), 1 - tanh(|v|) <=
    // 0.5*ulp(1.0), so binary64 tanh(|v|) saturates exactly to 1.0 (incl.
    // +-Inf).
    const vector_type sat_thresh = _mm256_set1_pd(0x1.30fc1931f09cap+4);
    const vector_type small_cut  = _mm256_set1_pd(1.0);
    const vector_type one        = _mm256_set1_pd(1.0);
    const vector_type two        = _mm256_set1_pd(2.0);

    const vector_type sign   = _mm256_and_pd(v, sign_mask);
    const vector_type ax     = _mm256_andnot_pd(sign_mask, v);
    const vector_type is_sat = _mm256_cmp_pd(ax, sat_thresh, _CMP_GE_OQ);
    const vector_type is_sml = _mm256_cmp_pd(ax, small_cut, _CMP_LT_OQ);
    // Clamp |v| to 20.0 with ax first so NaN lanes stay finite for int32
    // conversion; z = 2*axc in [0, 40] keeps k in [0, 58] (k + 1023 strictly
    // normal so a single exponent shift suffices).
    const vector_type axc = _mm256_min_pd(ax, _mm256_set1_pd(20.0));

    // Large branch (1.0 <= |v| < sat_thresh): u = exp(2*|v|), tanh(|v|) =
    // 1 - 2 / (u + 1), sharing a single hardware division with the small
    // branch.
    const vector_type z           = _mm256_add_pd(axc, axc);
    const vector_type two_inv_ln2 = _mm256_set1_pd(0x1.71547652b82fep+1);
    const vector_type ln2_hi      = _mm256_set1_pd(0x1.62e42ffp-1);
    const vector_type ln2_lo      = _mm256_set1_pd(-0x1.718432a1b0e26p-35);

    const vector_type kf =
        _mm256_round_pd(_mm256_mul_pd(axc, two_inv_ln2),
                        (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m128i k32 = _mm256_cvtpd_epi32(kf);
    const vector_type r =
        _mm256_fnmadd_pd(kf, ln2_lo, _mm256_fnmadd_pd(kf, ln2_hi, z));
    const vector_type r2 = _mm256_mul_pd(r, r);
    const vector_type r4 = _mm256_mul_pd(r2, r2);

    const vector_type e2  = _mm256_set1_pd(0x1p-1);
    const vector_type e3  = _mm256_set1_pd(0x1.555555555555bp-3);
    const vector_type e4  = _mm256_set1_pd(0x1.5555555555503p-5);
    const vector_type e5  = _mm256_set1_pd(0x1.111111110ec65p-7);
    const vector_type e6  = _mm256_set1_pd(0x1.6c16c16c30439p-10);
    const vector_type e7  = _mm256_set1_pd(0x1.a01a01b37b43bp-13);
    const vector_type e8  = _mm256_set1_pd(0x1.a01a01369f9a2p-16);
    const vector_type e9  = _mm256_set1_pd(0x1.71ddf02859008p-19);
    const vector_type e10 = _mm256_set1_pd(0x1.27e5b4337b3a6p-22);
    const vector_type e11 = _mm256_set1_pd(0x1.af6bda7b8afd2p-26);
    const vector_type e12 = _mm256_set1_pd(0x1.1e3d35f4ae3adp-29);

    const vector_type ep23   = _mm256_fmadd_pd(e3, r, e2);
    const vector_type ep45   = _mm256_fmadd_pd(e5, r, e4);
    const vector_type ep67   = _mm256_fmadd_pd(e7, r, e6);
    const vector_type ep89   = _mm256_fmadd_pd(e9, r, e8);
    const vector_type ep1011 = _mm256_fmadd_pd(e11, r, e10);
    const vector_type eq_lo  = _mm256_fmadd_pd(ep45, r2, ep23);
    const vector_type eq_mid = _mm256_fmadd_pd(ep89, r2, ep67);
    const vector_type eq_hi  = _mm256_fmadd_pd(e12, r2, ep1011);
    const vector_type eq =
        _mm256_fmadd_pd(_mm256_fmadd_pd(eq_hi, r4, eq_mid), r4, eq_lo);
    const vector_type epoly = _mm256_add_pd(_mm256_fmadd_pd(eq, r2, r), one);

    const vector_type scale = _mm256_castsi256_pd(_mm256_slli_epi64(
        _mm256_cvtepi32_epi64(_mm_add_epi32(k32, _mm_set1_epi32(1023))), 52));
    const vector_type u     = _mm256_mul_pd(epoly, scale);
    const vector_type d_lrg = _mm256_add_pd(u, one);

    // Small branch (|v| < 1.0): Pade [4/4] rational approximation for
    // (x - tanh(x)) / x^3 on [0, 1.0]: tanh(x) = x - (x^3 * P(x^2)) / Q(x^2).
    // Max relative approximation error with binary64 coeffs: 1.67e-17 (0.15
    // ULP).
    const vector_type x2 = _mm256_mul_pd(axc, axc);
    const vector_type x4 = _mm256_mul_pd(x2, x2);
    const vector_type x3 = _mm256_mul_pd(axc, x2);

    const vector_type p0 = _mm256_set1_pd(0x1.5555555555555p-2);
    const vector_type p1 = _mm256_set1_pd(0x1.8c06c96818c07p-6);
    const vector_type p2 = _mm256_set1_pd(0x1.b2e8eed5f1046p-12);
    const vector_type p3 = _mm256_set1_pd(0x1.d508b0b0ce014p-20);
    const vector_type p4 = _mm256_set1_pd(0x1.2a8c8d9673c52p-35);

    const vector_type q1 = _mm256_set1_pd(0x1.e3dadf5d1e3dbp-2);
    const vector_type q2 = _mm256_set1_pd(0x1.d0691cc2efd96p-6);
    const vector_type q3 = _mm256_set1_pd(0x1.d752fb8dab02cp-12);
    const vector_type q4 = _mm256_set1_pd(0x1.e2905353717c6p-20);

    const vector_type pv =
        _mm256_fmadd_pd(_mm256_fmadd_pd(p4, x4, _mm256_fmadd_pd(p3, x2, p2)),
                        x4, _mm256_fmadd_pd(p1, x2, p0));
    const vector_type qv =
        _mm256_fmadd_pd(_mm256_fmadd_pd(q4, x4, _mm256_fmadd_pd(q3, x2, q2)),
                        x4, _mm256_fmadd_pd(q1, x2, one));
    const vector_type n_sml = _mm256_mul_pd(x3, pv);

    const vector_type base = _mm256_blendv_pd(one, axc, is_sml);
    const vector_type num  = _mm256_blendv_pd(two, n_sml, is_sml);
    const vector_type den  = _mm256_blendv_pd(d_lrg, qv, is_sml);
    vector_type res        = _mm256_sub_pd(base, _mm256_div_pd(num, den));

    res                      = _mm256_blendv_pd(res, one, is_sat);
    res                      = _mm256_or_pd(res, sign);
    const vector_type is_nan = _mm256_cmp_pd(v, v, _CMP_UNORD_Q);
    return _mm256_blendv_pd(res, _mm256_add_pd(v, v), is_nan);
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
  static vector_type hypot(vector_type lhs, vector_type rhs) {
    const vector_type sign_mask = _mm256_set1_pd(-0.0);
    const vector_type ax        = _mm256_andnot_pd(sign_mask, lhs);
    const vector_type ay        = _mm256_andnot_pd(sign_mask, rhs);
    // Reverse operand order in min so any NaN in either operand propagates into
    // (mx, mn) and therefore into s (forcing the cold fallback). For non-NaN
    // lanes, mx = max(|a|, |b|) and mn = min(|a|, |b|), making s = mx^2 + mn^2
    // bit-exact commutative and keeping the dominant square unrounded in the
    // FMA.
    const vector_type mx = _mm256_max_pd(ax, ay);
    const vector_type mn = _mm256_min_pd(ay, ax);
    const vector_type s  = _mm256_fmadd_pd(mx, mx, _mm256_mul_pd(mn, mn));

    // Fast path: when every lane has s = mx^2 + mn^2 in [2^-900, 2^900]
    // (binary64 bits [0x07b0000000000000, 0x7830000000000000]), all operands
    // are finite, overflow-free, and normal-scaled. Flip sign bit for unsigned
    // range test via signed _mm256_cmpgt_epi64.
    const __m256i s_bits  = _mm256_castpd_si256(s);
    const __m256i lo_bits = _mm256_set1_epi64x(0x07b0000000000000LL);
    const __m256i sign_bit =
        _mm256_set1_epi64x(static_cast<long long>(0x8000000000000000ull));
    const __m256i limit =
        _mm256_set1_epi64x(static_cast<long long>(0xf080000000000000ull));
    const __m256i bad = _mm256_cmpgt_epi64(
        _mm256_xor_si256(_mm256_sub_epi64(s_bits, lo_bits), sign_bit), limit);
    if (_mm256_testz_si256(bad, bad)) [[likely]] {
      return _mm256_sqrt_pd(s);
    } else [[unlikely]] {
      // Cold fallback for zeros, subnormals, huge values, +-Inf, and NaN:
      // exact power-of-2 scaling (2^+-600) preserves <= 1 ULP accuracy, exact
      // hypot(x, +-0) == |x|, hypot(x, y) >= max(|x|, |y|), and IEEE-754
      // hypot(+-Inf, NaN) == +Inf with canonical qNaN on unordered lanes.
      const vector_type one = _mm256_set1_pd(1.0);
      const vector_type inf =
          _mm256_set1_pd(std::numeric_limits<value_type>::infinity());
      const vector_type qnan =
          _mm256_set1_pd(std::numeric_limits<value_type>::quiet_NaN());

      const vector_type is_big =
          _mm256_cmp_pd(mx, _mm256_set1_pd(0x1p+450), _CMP_GT_OQ);
      const vector_type is_sml =
          _mm256_cmp_pd(mx, _mm256_set1_pd(0x1p-450), _CMP_LT_OQ);
      vector_type scale_in =
          _mm256_blendv_pd(one, _mm256_set1_pd(0x1p-600), is_big);
      vector_type scale_out =
          _mm256_blendv_pd(one, _mm256_set1_pd(0x1p+600), is_big);
      scale_in  = _mm256_blendv_pd(scale_in, _mm256_set1_pd(0x1p+600), is_sml);
      scale_out = _mm256_blendv_pd(scale_out, _mm256_set1_pd(0x1p-600), is_sml);

      const vector_type mxs = _mm256_mul_pd(mx, scale_in);
      const vector_type mns = _mm256_mul_pd(mn, scale_in);
      vector_type res       = _mm256_mul_pd(
          _mm256_sqrt_pd(_mm256_fmadd_pd(mxs, mxs, _mm256_mul_pd(mns, mns))),
          scale_out);

      const vector_type is_unord = _mm256_cmp_pd(ax, ay, _CMP_UNORD_Q);
      res                        = _mm256_blendv_pd(res, qnan, is_unord);

      const vector_type is_inf =
          _mm256_or_pd(_mm256_cmp_pd(ax, inf, _CMP_EQ_OQ),
                       _mm256_cmp_pd(ay, inf, _CMP_EQ_OQ));
      return _mm256_blendv_pd(res, inf, is_inf);
    }
  }

  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_HOST(vector_type, fma,
                                               _mm256_fmadd_pd(a, b, c))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_HOST(vector_type, max,
                                              _mm256_max_pd(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_HOST(vector_type, min,
                                              _mm256_min_pd(lhs, rhs))

  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_HOST(vector_type, condition,
                                               _mm256_blendv_pd(c, b, a))
  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_HOST(vector_type, select,
                                               _mm256_blendv_pd(c, b, a))

  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_HOST(
      vector_type, unchecked, _mm256_i32gather_pd(Ranges::data(in), indices, 8))
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_HOST(
      vector_type, unchecked,
      _mm256_mask_i32gather_pd(_mm256_set1_pd(value_type{}), Ranges::data(in),
                               indices, mmask, 8))

  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_HOST(vector_type, partial,
                                              unchecked_gather_from(in, indices,
                                                                    flag))
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_HOST(
      vector_type, partial, unchecked_gather_from(in, indices, mmask, flag))
};

template <>
struct simd_native_ops<float, simd_abi::avx2_fixed_size<4>, simd_host_tag> {
  using abi_type         = simd_abi::avx2_fixed_size<4>;
  using host_vector_type = simd_vector_t<float, abi_type, simd_host_tag>;
  using vector_type      = host_vector_type;
  using value_type       = float;

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_HOST(vector_type, set1,
                                      _mm_set1_ps(value_type(v)))

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_HOST(
      vector_type, gen,
      _mm_setr_ps(
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 0>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 1>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 2>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 3>()))))

  KOKKOS_SIMD_IMPL_DEFINE_LOAD_HOST(
      vector_type, load, const value_type*,
      if constexpr (std::is_same_v<simd_flags<Flags...>,
                                   simd_flags<simd_alignment_vector_aligned>>) {
        return _mm_load_ps(ptr);
      } else { return _mm_loadu_ps(ptr); })

  KOKKOS_SIMD_IMPL_DEFINE_MASKED_LOAD_HOST(
      vector_type, masked_load, const value_type*, vector_type,
      return _mm_maskload_ps(ptr, _mm_castps_si128(mask));)

  KOKKOS_SIMD_IMPL_DEFINE_STORE_HOST(
      store, value_type*, vector_type,
      if constexpr (std::is_same_v<simd_flags<Flags...>,
                                   simd_flags<simd_alignment_vector_aligned>>) {
        _mm_store_ps(ptr, v);
      } else { _mm_storeu_ps(ptr, v); })

  KOKKOS_SIMD_IMPL_DEFINE_MASKED_STORE_HOST(
      masked_store, value_type*, vector_type, vector_type,
      _mm_maskstore_ps(ptr, _mm_castps_si128(mask), v);)

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_HOST(vector_type, convert_from, double,
                                             abi_type, _mm256_cvtpd_ps(v))
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_HOST(vector_type, convert_from,
                                             std::int32_t, abi_type,
                                             _mm_cvtepi32_ps(v))
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_HOST(abi_type)

  KOKKOS_SIMD_IMPL_DEFINE_EXTRACT_FN_HOST(
      value_type, extract, auto index = _mm_cvtsi32_si128(i);
      auto tmp = _mm_permutevar_ps(v, index); return _mm_cvtss_f32(tmp);)

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_HOST(vector_type, neg,
                                        _mm_sub_ps(_mm_set1_ps(0.0), v))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, plus,
                                         _mm_add_ps(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, minus,
                                         _mm_sub_ps(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, multiply,
                                         _mm_mul_ps(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, divide,
                                         _mm_div_ps(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, eq,
                                         _mm_cmpeq_ps(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, neq,
                                         _mm_cmpneq_ps(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, ge,
                                         _mm_cmpge_ps(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, le,
                                         _mm_cmple_ps(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, gt,
                                         _mm_cmpgt_ps(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, lt,
                                         _mm_cmplt_ps(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(
      vector_type, copysign,
      _mm_xor_ps(_mm_andnot_ps(_mm_set1_ps(-0.0), lhs),
                 _mm_and_ps(_mm_set1_ps(-0.0), rhs)))

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(vector_type, abs,
                                             _mm_andnot_ps(_mm_set1_ps(-0.0),
                                                           v))
  using rounded_data_type = value_type;
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(
      vector_type, floor,
      _mm_round_ps(v, (_MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC)))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(
      vector_type, ceil,
      _mm_round_ps(v, (_MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC)))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(
      vector_type, round,
      _mm_round_ps(v, (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(
      vector_type, trunc,
      _mm_round_ps(v, (_MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC)))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(vector_type, sqrt, _mm_sqrt_ps(v))

#ifdef KOKKOS_HAVE_INTEL_SVML
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(vector_type, cbrt, _mm_cbrt_ps(v))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(vector_type, exp, _mm_exp_ps(v))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(vector_type, log, _mm_log_ps(v))
#endif

  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_HOST(vector_type, fma,
                                               _mm_fmadd_ps(a, b, c))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_HOST(vector_type, max,
                                              _mm_max_ps(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_HOST(vector_type, min,
                                              _mm_min_ps(lhs, rhs))

  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_HOST(vector_type, condition,
                                               _mm_blendv_ps(c, b, a))
  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_HOST(vector_type, select,
                                               _mm_blendv_ps(c, b, a))

  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_HOST(vector_type, unchecked,
                                              _mm_i32gather_ps(Ranges::data(in),
                                                               indices, 4))
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_HOST(
      vector_type, unchecked,
      _mm_mask_i32gather_ps(_mm_set1_ps(value_type{}), Ranges::data(in),
                            indices, mmask, 4))

  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_HOST(vector_type, partial,
                                              unchecked_gather_from(in, indices,
                                                                    flag))
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_HOST(
      vector_type, partial, unchecked_gather_from(in, indices, mmask, flag))
};

template <>
struct simd_native_ops<float, simd_abi::avx2_fixed_size<8>, simd_host_tag> {
  using abi_type         = simd_abi::avx2_fixed_size<8>;
  using host_vector_type = simd_vector_t<float, abi_type, simd_host_tag>;
  using vector_type      = host_vector_type;
  using value_type       = float;

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_HOST(vector_type, set1,
                                      _mm256_set1_ps(value_type(v)))

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_HOST(
      vector_type, gen,
      _mm256_setr_ps(
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 0>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 1>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 2>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 3>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 4>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 5>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 6>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 7>()))))

  KOKKOS_SIMD_IMPL_DEFINE_LOAD_HOST(
      vector_type, load, const value_type*,
      if constexpr (std::is_same_v<simd_flags<Flags...>,
                                   simd_flags<simd_alignment_vector_aligned>>) {
        return _mm256_load_ps(ptr);
      } else { return _mm256_loadu_ps(ptr); })

  KOKKOS_SIMD_IMPL_DEFINE_MASKED_LOAD_HOST(
      vector_type, masked_load, const value_type*, vector_type,
      return _mm256_maskload_ps(ptr, _mm256_castps_si256(mask));)

  KOKKOS_SIMD_IMPL_DEFINE_STORE_HOST(
      store, value_type*, vector_type,
      if constexpr (std::is_same_v<simd_flags<Flags...>,
                                   simd_flags<simd_alignment_vector_aligned>>) {
        _mm256_store_ps(ptr, v);
      } else { _mm256_storeu_ps(ptr, v); })

  KOKKOS_SIMD_IMPL_DEFINE_MASKED_STORE_HOST(
      masked_store, value_type*, vector_type, vector_type,
      _mm256_maskstore_ps(ptr, _mm256_castps_si256(mask), v);)

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_HOST(vector_type, convert_from,
                                             std::int32_t, abi_type,
                                             _mm256_cvtepi32_ps(v))
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_HOST(abi_type)

  KOKKOS_SIMD_IMPL_DEFINE_EXTRACT_FN_HOST(
      value_type, extract, auto index = _mm256_set1_epi32(i);
      auto tmp = _mm256_permutevar8x32_ps(v, index);
      return _mm256_cvtss_f32(tmp);)

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_HOST(vector_type, neg,
                                        _mm256_sub_ps(_mm256_set1_ps(0.0), v))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, plus,
                                         _mm256_add_ps(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, minus,
                                         _mm256_sub_ps(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, multiply,
                                         _mm256_mul_ps(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, divide,
                                         _mm256_div_ps(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, eq,
                                         _mm256_cmp_ps(lhs, rhs, _CMP_EQ_OS))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, neq,
                                         _mm256_cmp_ps(lhs, rhs, _CMP_NEQ_OS))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, ge,
                                         _mm256_cmp_ps(lhs, rhs, _CMP_GE_OS))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, le,
                                         _mm256_cmp_ps(lhs, rhs, _CMP_LE_OS))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, gt,
                                         _mm256_cmp_ps(lhs, rhs, _CMP_GT_OS))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, lt,
                                         _mm256_cmp_ps(lhs, rhs, _CMP_LT_OS))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(
      vector_type, copysign,
      _mm256_xor_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0), lhs),
                    _mm256_and_ps(_mm256_set1_ps(-0.0), rhs)))

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(
      vector_type, abs, _mm256_andnot_ps(_mm256_set1_ps(-0.0), v))
  using rounded_data_type = value_type;
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(
      vector_type, floor,
      _mm256_round_ps(v, (_MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC)))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(
      vector_type, ceil,
      _mm256_round_ps(v, (_MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC)))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(
      vector_type, round,
      _mm256_round_ps(v, (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(
      vector_type, trunc,
      _mm256_round_ps(v, (_MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC)))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(vector_type, sqrt,
                                             _mm256_sqrt_ps(v))

#ifdef KOKKOS_HAVE_INTEL_SVML
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(vector_type, cbrt,
                                             _mm256_cbrt_ps(v))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(vector_type, exp, _mm256_exp_ps(v))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(vector_type, log, _mm256_log_ps(v))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(vector_type, sin, _mm256_sin_ps(v))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(vector_type, cos, _mm256_cos_ps(v))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(vector_type, atan,
                                             _mm256_atan_ps(v))
#else
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
  static vector_type exp(vector_type v) {
    // Clamp domain to [-105, 89.5]: below -150*ln(2) (~-103.972), exp(v) <
    // 2^-150 rounds to +0; above 128*ln(2) (~88.723), exp(v) > FLT_MAX
    // overflows to +Inf. v is passed first so NaN lanes become finite before
    // int32 conversion and are restored via the trailing unordered blend.
    const vector_type lo = _mm256_set1_ps(-105.0f);
    const vector_type hi = _mm256_set1_ps(89.5f);
    const vector_type xc = _mm256_min_ps(_mm256_max_ps(v, lo), hi);

    // Cody-Waite range reduction: xc = k * ln(2) + r, |r| <= ln(2)/2 (~0.3466).
    // inv_ln2 = round_f32(1 / ln(2)); maps [-105, 89.5] to k in [-151, 129].
    // ln2_hi holds the top 16 significant bits of ln(2) (8 trailing zero bits),
    // so k * ln2_hi is exact in binary32 for |k| <= 256 and xc - k * ln2_hi
    // cancels without rounding error. ln2_lo = round_f32(ln(2) - ln2_hi),
    // leaving residual |ln2_hi + ln2_lo - ln(2)| < 5.5e-14 (< 1e-4 ULP across
    // |k| <= 151).
    const vector_type inv_ln2 = _mm256_set1_ps(0x1.715476p+0f);
    const vector_type ln2_hi  = _mm256_set1_ps(0x1.62e400p-1f);
    const vector_type ln2_lo  = _mm256_set1_ps(0x1.7f7d1cp-20f);

    const vector_type kf =
        _mm256_round_ps(_mm256_mul_ps(xc, inv_ln2),
                        (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m256i k = _mm256_cvtps_epi32(kf);

    const vector_type r =
        _mm256_fnmadd_ps(kf, ln2_lo, _mm256_fnmadd_ps(kf, ln2_hi, xc));
    const vector_type r2 = _mm256_mul_ps(r, r);

    // Degree-6 Remez minimax polynomial for (exp(r) - 1 - r) / r^2 on
    // [-ln(2)/2, ln(2)/2] minimizing relative error vs exp(r).
    // Taylor reference: 1/2!, 1/3!, 1/4!, 1/5!, 1/6!.
    // Max relative approximation error with binary32 coeffs: 3.83e-9 (0.032
    // ULP); max intermediate poly <= 1.415. Combined error <= 1 ULP over all
    // 2^32 f32.
    const vector_type c2 = _mm256_set1_ps(0x1.fffffcp-2f);
    const vector_type c3 = _mm256_set1_ps(0x1.555492p-3f);
    const vector_type c4 = _mm256_set1_ps(0x1.5558f2p-5f);
    const vector_type c5 = _mm256_set1_ps(0x1.1239d4p-7f);
    const vector_type c6 = _mm256_set1_ps(0x1.6a244cp-10f);

    const vector_type p23 = _mm256_fmadd_ps(c3, r, c2);
    const vector_type p45 = _mm256_fmadd_ps(c5, r, c4);
    const vector_type q =
        _mm256_fmadd_ps(_mm256_fmadd_ps(c6, r2, p45), r2, p23);
    // Evaluate r + q*r^2 before adding 1.0f so negative r retains full
    // precision before the final addition, ensuring strict monotonicity across
    // all 2^32 binary32 inputs.
    const vector_type poly =
        _mm256_add_ps(_mm256_fmadd_ps(q, r2, r), _mm256_set1_ps(1.0f));

    // Split 2^k = 2^k1 * 2^k2 with k1 = k >> 1, k2 = k - k1. For k in [-151,
    // 129], both biased exponents (k1 + 127, k2 + 127) lie in [51, 192]
    // (strictly normal, shifted into IEEE-754 exponent bits [30:23]). poly * s1
    // is exact, and the final multiply by s2 performs exact IEEE-754 subnormal
    // rounding and overflow.
    const __m256i bias = _mm256_set1_epi32(127);
    const __m256i k1   = _mm256_srai_epi32(k, 1);
    const __m256i k2   = _mm256_sub_epi32(k, k1);
    const vector_type s1 =
        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k1, bias), 23));
    const vector_type s2 =
        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k2, bias), 23));

    const vector_type res    = _mm256_mul_ps(_mm256_mul_ps(poly, s1), s2);
    const vector_type is_nan = _mm256_cmp_ps(v, v, _CMP_UNORD_Q);
    return _mm256_blendv_ps(res, _mm256_add_ps(v, v), is_nan);
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
  static vector_type log(vector_type v) {
    const vector_type zero = _mm256_setzero_ps();
    const vector_type one  = _mm256_set1_ps(1.0f);
    // Normalize positive subnormals v in (0, 2^-126) by scaling by 2^24 into
    // [2^-125, 2^-102) and subtracting 24 from the extracted exponent.
    const vector_type min_normal = _mm256_set1_ps(0x1p-126f);
    const vector_type two24      = _mm256_set1_ps(0x1p+24f);
    const vector_type inf =
        _mm256_set1_ps(std::numeric_limits<value_type>::infinity());
    const vector_type ninf =
        _mm256_set1_ps(-std::numeric_limits<value_type>::infinity());
    const vector_type qnan =
        _mm256_set1_ps(std::numeric_limits<value_type>::quiet_NaN());

    const vector_type is_sub = _mm256_cmp_ps(v, min_normal, _CMP_LT_OQ);
    const vector_type xn = _mm256_blendv_ps(v, _mm256_mul_ps(v, two24), is_sub);

    // Split xn = m * 2^e with m in [sqrt(0.5), sqrt(2)) and e in [-149, 128]:
    // 0x3f3504f3 is the binary32 encoding of sqrt(0.5) (~0.70710677f);
    // 0x007fffff masks the 23-bit significand. Subtracting 0x3f3504f3 promotes
    // significands >= sqrt(2) by +1 in exponent and halves m into [sqrt(0.5),
    // 1).
    const __m256i sqrt_half_bits = _mm256_set1_epi32(0x3f3504f3);
    const __m256i mant_mask      = _mm256_set1_epi32(0x007fffff);
    const __m256i ix             = _mm256_castps_si256(xn);
    const __m256i diff           = _mm256_sub_epi32(ix, sqrt_half_bits);
    const __m256i e_raw          = _mm256_srai_epi32(diff, 23);
    const __m256i e_sub =
        _mm256_and_si256(_mm256_castps_si256(is_sub), _mm256_set1_epi32(24));
    const vector_type ef = _mm256_cvtepi32_ps(_mm256_sub_epi32(e_raw, e_sub));

    const vector_type m = _mm256_castsi256_ps(
        _mm256_add_epi32(_mm256_and_si256(diff, mant_mask), sqrt_half_bits));
    // f = m - 1 in [-0.2928932, 0.4142136] is exact by Sterbenz's lemma.
    const vector_type f  = _mm256_sub_ps(m, one);
    const vector_type f2 = _mm256_mul_ps(f, f);
    const vector_type f4 = _mm256_mul_ps(f2, f2);

    // Degree-10 Remez minimax polynomial for (log(1 + f) - f) / f^2 on
    // [sqrt(0.5) - 1, sqrt(2) - 1] minimizing relative error vs log(1 + f).
    // Taylor reference: (-1)^(k+1) / k for k = 2..10.
    // Max relative approximation error with binary32 coeffs: 5.10e-9 (0.043
    // ULP).
    const vector_type c2  = _mm256_set1_ps(-0x1.fffff8p-2f);
    const vector_type c3  = _mm256_set1_ps(0x1.555550p-2f);
    const vector_type c4  = _mm256_set1_ps(-0x1.000426p-2f);
    const vector_type c5  = _mm256_set1_ps(0x1.99a3f2p-3f);
    const vector_type c6  = _mm256_set1_ps(-0x1.54276ep-3f);
    const vector_type c7  = _mm256_set1_ps(0x1.22719cp-3f);
    const vector_type c8  = _mm256_set1_ps(-0x1.0f3766p-3f);
    const vector_type c9  = _mm256_set1_ps(0x1.084864p-3f);
    const vector_type c10 = _mm256_set1_ps(-0x1.383022p-4f);

    const vector_type p23 = _mm256_fmadd_ps(c3, f, c2);
    const vector_type p45 = _mm256_fmadd_ps(c5, f, c4);
    const vector_type p67 = _mm256_fmadd_ps(c7, f, c6);
    const vector_type p89 = _mm256_fmadd_ps(c9, f, c8);
    const vector_type lo  = _mm256_fmadd_ps(p45, f2, p23);
    const vector_type hi =
        _mm256_fmadd_ps(_mm256_fmadd_ps(c10, f2, p89), f2, p67);
    const vector_type q    = _mm256_fmadd_ps(hi, f4, lo);
    const vector_type poly = _mm256_fmadd_ps(q, f2, f);

    // Two-part Cody-Waite reconstruction: ln2_hi (top 16 bits of ln(2)) makes
    // ef * ln2_hi exact for |e| <= 149; ln2_lo = round_f32(ln(2) - ln2_hi)
    // keeps total error <= 1 ULP across all positive normal and subnormal
    // binary32 inputs.
    const vector_type ln2_hi = _mm256_set1_ps(0x1.62e400p-1f);
    const vector_type ln2_lo = _mm256_set1_ps(0x1.7f7d1cp-20f);
    vector_type res =
        _mm256_fmadd_ps(ef, ln2_hi, _mm256_fmadd_ps(ef, ln2_lo, poly));

    // IEEE-754 special values: log(+-0) = -Inf, log(+Inf) = +Inf,
    // log(v < 0 or NaN) = qNaN (_CMP_NGE_UQ matches strictly negative and NaN).
    const vector_type is_zero = _mm256_cmp_ps(v, zero, _CMP_EQ_OQ);
    const vector_type is_bad  = _mm256_cmp_ps(v, zero, _CMP_NGE_UQ);
    const vector_type is_inf  = _mm256_cmp_ps(v, inf, _CMP_EQ_OQ);
    res                       = _mm256_blendv_ps(res, ninf, is_zero);
    res                       = _mm256_blendv_ps(res, inf, is_inf);
    res                       = _mm256_blendv_ps(res, qnan, is_bad);
    return res;
  }

  // Self-contained Payne-Hanek range reduction for |x| >= 25000.0f (or lanes
  // sharing a vector with a large/non-finite input). Uses 256 bits of 2/pi
  // with binary64 reconstruction so sin/cos remain <= 1 ULP across all 2^32
  // binary32 inputs with zero libm calls.
  static float payne_hanek_trig_f32(float x, bool is_cos) {
    const std::uint32_t bits    = Kokkos::bit_cast<std::uint32_t>(x);
    std::uint32_t sign          = bits & 0x80000000u;
    const std::uint32_t ax_bits = bits & 0x7fffffffu;
    if (ax_bits >= 0x7f800000u) {
      return std::numeric_limits<float>::quiet_NaN();
    }
    const int exp            = static_cast<int>(ax_bits >> 23) - 127;
    const std::uint32_t mant = (ax_bits & 0x007fffffu) | 0x00800000u;
    const int shift          = exp - 23;

    // Fractional bits of 2/pi (8 x 32 = 256 bits), covering exponents up to
    // 2^127 with > 64 guard bits below the binary point.
    static constexpr std::uint32_t inv_pi_2[8] = {
        0xa2f9836eu, 0x4e441529u, 0xfc2757d1u, 0xf534ddc0u,
        0xdb629599u, 0x3c439041u, 0xfe5163abu, 0xdebbc561u,
    };

    std::uint32_t q = 0;
    double r        = 0.0;
    if (shift < 0) {
      // |x| < 2^23: binary64 Cody-Waite reduction with 29-bit pi2_hi makes
      // kd * pi2_hi and (ax - kd * pi2_hi) exact for all |kd| < 2^24.
      const double ax = static_cast<double>(Kokkos::bit_cast<float>(ax_bits));
      constexpr double inv_pi2 = 0x1.45f306dc9c883p-1;
      const std::int64_t ki    = static_cast<std::int64_t>(ax * inv_pi2 + 0.5);
      const double kd          = static_cast<double>(ki);
      q                        = static_cast<std::uint32_t>(ki) & 3u;
      constexpr double pi2_hi  = 0x1.921fb54000000p+0;
      constexpr double pi2_lo  = 0x1.10b4611a62633p-30;
      r                        = (ax - kd * pi2_hi) - kd * pi2_lo;
    } else {
      const int b0      = (shift >= 2) ? (shift - 2) : 0;
      const int w0      = b0 / 32;
      const int bit_off = b0 % 32;
      std::uint32_t seg[4];
      for (int j = 0; j < 4; ++j) {
        const int idx0         = w0 + j;
        const int idx1         = idx0 + 1;
        const std::uint32_t hi = (idx0 >= 0 && idx0 < 8) ? inv_pi_2[idx0] : 0u;
        const std::uint32_t lo = (idx1 >= 0 && idx1 < 8) ? inv_pi_2[idx1] : 0u;
        seg[j] =
            (bit_off == 0) ? hi : ((hi << bit_off) | (lo >> (32 - bit_off)));
      }
      const std::uint64_t p3 = static_cast<std::uint64_t>(seg[3]) * mant;
      const std::uint64_t p2 =
          static_cast<std::uint64_t>(seg[2]) * mant + (p3 >> 32);
      const std::uint64_t p1 =
          static_cast<std::uint64_t>(seg[1]) * mant + (p2 >> 32);
      const std::uint64_t p0 =
          static_cast<std::uint64_t>(seg[0]) * mant + (p1 >> 32);
      const int int_pos = 32 - (shift - b0);
      const std::uint64_t lo64 =
          ((p1 & 0xffffffffULL) << 32) | (p2 & 0xffffffffULL);
      std::uint64_t q_raw = p0 >> int_pos;
      std::uint64_t frac64;
      if (int_pos == 32) {
        frac64 = ((p0 & 0xffffffffULL) << 32) | (p1 & 0xffffffffULL);
      } else {
        const std::uint64_t mask = (1ULL << int_pos) - 1ULL;
        frac64 = ((p0 & mask) << (64 - int_pos)) | (lo64 >> int_pos);
      }
      const std::int64_t sfrac = static_cast<std::int64_t>(frac64);
      if (sfrac < 0) q_raw += 1;
      q                      = static_cast<std::uint32_t>(q_raw & 3ULL);
      constexpr double scale = 1.57079632679489661923132169163975144 * 0x1p-64;
      r                      = static_cast<double>(sfrac) * scale;
    }

    if (is_cos) {
      q    = (q + 1u) & 3u;
      sign = 0u;
    }
    const double r2 = r * r;
    double val;
    if ((q & 1u) == 0u) {
      const double p =
          (((((-2.5052108385441718775e-8 * r2 + 2.7557319223985890653e-6) * r2 -
              1.9841269841269841270e-4) *
                 r2 +
             8.3333333333333333333e-3) *
                r2 -
            1.6666666666666666667e-1) *
           r2);
      val = r + r * p;
    } else {
      val = 1.0 +
            r2 * (-0.5 +
                  r2 * (4.1666666666666666667e-2 +
                        r2 * (-1.3888888888888888889e-3 +
                              r2 * (2.4801587301587301587e-5 +
                                    r2 * (-2.7557319223985890653e-7 +
                                          2.0876756987868098979e-9 * r2)))));
    }
    const float fval         = static_cast<float>(val);
    const std::uint32_t flip = ((q & 2u) << 30) ^ sign;
    return Kokkos::bit_cast<float>(Kokkos::bit_cast<std::uint32_t>(fval) ^
                                   flip);
  }

#if defined(__GNUC__) || defined(__clang__)
  [[gnu::noinline, gnu::cold]]
#endif
  static vector_type payne_hanek_trig_cold(vector_type v, bool is_cos) {
    alignas(32) float in[8];
    alignas(32) float out[8];
    _mm256_store_ps(in, v);
    for (int i = 0; i < 8; ++i) {
      out[i] = payne_hanek_trig_f32(in[i], is_cos);
    }
    return _mm256_load_ps(out);
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
  static vector_type sin(vector_type v) {
    const __m256i sign_mask = _mm256_set1_epi32(static_cast<int>(0x80000000u));
    const __m256i v_bits    = _mm256_castps_si256(v);
    const __m256i sign      = _mm256_and_si256(v_bits, sign_mask);
    const __m256i ax_bits   = _mm256_andnot_si256(sign_mask, v_bits);
    const vector_type ax    = _mm256_castsi256_ps(ax_bits);

    // Fast path for |x| < 25000.0f (0x46c35000, |k| <= 15915 < 2^14).
    // Since ax_bits has sign bit 0, signed cmpgt against 0x46c34fff matches
    // all finite |x| >= 25000.0f, +-Inf, and NaN.
    const __m256i slow_mask =
        _mm256_cmpgt_epi32(ax_bits, _mm256_set1_epi32(0x46c34fff));
    if (_mm256_testz_si256(slow_mask, slow_mask)) [[likely]] {
      const vector_type inv_pi2 = _mm256_set1_ps(0x1.45f306p-1f);
      const vector_type kf =
          _mm256_round_ps(_mm256_mul_ps(ax, inv_pi2),
                          (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
      const __m256i k = _mm256_cvtps_epi32(kf);

      // 4-part Cody-Waite reduction with compensated low residual (d, d_lo):
      // pi2_0 and pi2_1 have 10 significant bits each so kf * pi2_0 and
      // kf * pi2_1 are exact in binary32 for |k| <= 16384.
      const vector_type pi2_0 = _mm256_set1_ps(0x1.920000p+0f);
      const vector_type pi2_1 = _mm256_set1_ps(0x1.fb8000p-12f);
      const vector_type pi2_2 = _mm256_set1_ps(-0x1.5e0000p-23f);
      const vector_type pi2_3 = _mm256_set1_ps(0x1.0b4612p-34f);

      const vector_type d1 =
          _mm256_fnmadd_ps(kf, pi2_1, _mm256_fnmadd_ps(kf, pi2_0, ax));
      const vector_type rem =
          _mm256_fmadd_ps(kf, pi2_2, _mm256_mul_ps(kf, pi2_3));
      const vector_type d    = _mm256_sub_ps(d1, rem);
      const vector_type d_lo = _mm256_fnmadd_ps(
          kf, pi2_3, _mm256_fnmadd_ps(kf, pi2_2, _mm256_sub_ps(d1, d)));
      const vector_type s = _mm256_mul_ps(d, d);

      // Degree-9 odd sin (0.061 ULP) and degree-8 even cos (0.003 ULP) on
      // [-pi/4, pi/4] with first-order d_lo correction: <= 1 ULP everywhere.
      const vector_type s0 = _mm256_set1_ps(-0x1.555556p-3f);
      const vector_type s1 = _mm256_set1_ps(0x1.111108p-7f);
      const vector_type s2 = _mm256_set1_ps(-0x1.a00f82p-13f);
      const vector_type s3 = _mm256_set1_ps(0x1.6cd260p-19f);
      const vector_type sp = _mm256_fmadd_ps(
          _mm256_fmadd_ps(_mm256_fmadd_ps(s3, s, s2), s, s1), s, s0);

      const vector_type c0 = _mm256_set1_ps(0x1.55554ap-5f);
      const vector_type c1 = _mm256_set1_ps(-0x1.6c0c34p-10f);
      const vector_type c2 = _mm256_set1_ps(0x1.99eb9ap-16f);
      const vector_type cp = _mm256_fmadd_ps(_mm256_fmadd_ps(c2, s, c1), s, c0);
      const vector_type cos_base =
          _mm256_fmadd_ps(s, _mm256_fmadd_ps(s, cp, _mm256_set1_ps(-0.5f)),
                          _mm256_set1_ps(1.0f));
      const vector_type sin_r =
          _mm256_add_ps(d, _mm256_fmadd_ps(_mm256_mul_ps(s, d), sp,
                                           _mm256_mul_ps(cos_base, d_lo)));
      const vector_type cos_r = _mm256_fnmadd_ps(d, d_lo, cos_base);

      const vector_type use_cos = _mm256_castsi256_ps(_mm256_slli_epi32(k, 31));
      const vector_type poly    = _mm256_blendv_ps(sin_r, cos_r, use_cos);
      const __m256i qsign =
          _mm256_slli_epi32(_mm256_and_si256(k, _mm256_set1_epi32(2)), 30);
      const __m256i total_sign = _mm256_xor_si256(sign, qsign);
      return _mm256_castsi256_ps(
          _mm256_xor_si256(_mm256_castps_si256(poly), total_sign));
    } else [[unlikely]] {
      return payne_hanek_trig_cold(v, false);
    }
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
  static vector_type cos(vector_type v) {
    const __m256i sign_mask = _mm256_set1_epi32(static_cast<int>(0x80000000u));
    const __m256i ax_bits =
        _mm256_andnot_si256(sign_mask, _mm256_castps_si256(v));
    const vector_type ax = _mm256_castsi256_ps(ax_bits);

    const __m256i slow_mask =
        _mm256_cmpgt_epi32(ax_bits, _mm256_set1_epi32(0x46c34fff));
    if (_mm256_testz_si256(slow_mask, slow_mask)) [[likely]] {
      const vector_type inv_pi2 = _mm256_set1_ps(0x1.45f306p-1f);
      const vector_type kf =
          _mm256_round_ps(_mm256_mul_ps(ax, inv_pi2),
                          (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
      const __m256i k =
          _mm256_add_epi32(_mm256_cvtps_epi32(kf), _mm256_set1_epi32(1));

      const vector_type pi2_0 = _mm256_set1_ps(0x1.920000p+0f);
      const vector_type pi2_1 = _mm256_set1_ps(0x1.fb8000p-12f);
      const vector_type pi2_2 = _mm256_set1_ps(-0x1.5e0000p-23f);
      const vector_type pi2_3 = _mm256_set1_ps(0x1.0b4612p-34f);

      const vector_type d1 =
          _mm256_fnmadd_ps(kf, pi2_1, _mm256_fnmadd_ps(kf, pi2_0, ax));
      const vector_type rem =
          _mm256_fmadd_ps(kf, pi2_2, _mm256_mul_ps(kf, pi2_3));
      const vector_type d    = _mm256_sub_ps(d1, rem);
      const vector_type d_lo = _mm256_fnmadd_ps(
          kf, pi2_3, _mm256_fnmadd_ps(kf, pi2_2, _mm256_sub_ps(d1, d)));
      const vector_type s = _mm256_mul_ps(d, d);

      const vector_type s0 = _mm256_set1_ps(-0x1.555556p-3f);
      const vector_type s1 = _mm256_set1_ps(0x1.111108p-7f);
      const vector_type s2 = _mm256_set1_ps(-0x1.a00f82p-13f);
      const vector_type s3 = _mm256_set1_ps(0x1.6cd260p-19f);
      const vector_type sp = _mm256_fmadd_ps(
          _mm256_fmadd_ps(_mm256_fmadd_ps(s3, s, s2), s, s1), s, s0);

      const vector_type c0 = _mm256_set1_ps(0x1.55554ap-5f);
      const vector_type c1 = _mm256_set1_ps(-0x1.6c0c34p-10f);
      const vector_type c2 = _mm256_set1_ps(0x1.99eb9ap-16f);
      const vector_type cp = _mm256_fmadd_ps(_mm256_fmadd_ps(c2, s, c1), s, c0);
      const vector_type cos_base =
          _mm256_fmadd_ps(s, _mm256_fmadd_ps(s, cp, _mm256_set1_ps(-0.5f)),
                          _mm256_set1_ps(1.0f));
      const vector_type sin_r =
          _mm256_add_ps(d, _mm256_fmadd_ps(_mm256_mul_ps(s, d), sp,
                                           _mm256_mul_ps(cos_base, d_lo)));
      const vector_type cos_r = _mm256_fnmadd_ps(d, d_lo, cos_base);

      const vector_type use_cos = _mm256_castsi256_ps(_mm256_slli_epi32(k, 31));
      const vector_type poly    = _mm256_blendv_ps(sin_r, cos_r, use_cos);
      const __m256i qsign =
          _mm256_slli_epi32(_mm256_and_si256(k, _mm256_set1_epi32(2)), 30);
      return _mm256_castsi256_ps(
          _mm256_xor_si256(_mm256_castps_si256(poly), qsign));
    } else [[unlikely]] {
      return payne_hanek_trig_cold(v, true);
    }
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
  static vector_type atan(vector_type v) {
    const vector_type sign_mask = _mm256_set1_ps(-0.0f);
    const vector_type sign      = _mm256_and_ps(v, sign_mask);
    const vector_type ax        = _mm256_andnot_ps(sign_mask, v);
    const vector_type one       = _mm256_set1_ps(1.0f);
    const vector_type zero      = _mm256_setzero_ps();

    // 3-region reduction to |s| <= tan(pi/8) = sqrt(2) - 1:
    //   |x| <= tan(pi/8)          -> s = |x|,               off = 0
    //   tan(pi/8) < |x| <= 1+sq2  -> s = (|x|-1)/(|x|+1),   off = pi/4
    //   |x| > 1 + sqrt(2)         -> s = -1 / |x|,          off = pi/2
    const vector_type gt_t1 =
        _mm256_cmp_ps(ax, _mm256_set1_ps(0x1.a8279ap-2f), _CMP_GT_OQ);
    const vector_type gt_t2 =
        _mm256_cmp_ps(ax, _mm256_set1_ps(0x1.3504f4p+1f), _CMP_GT_OQ);

    vector_type num = _mm256_blendv_ps(ax, _mm256_sub_ps(ax, one), gt_t1);
    num             = _mm256_blendv_ps(num, _mm256_set1_ps(-1.0f), gt_t2);
    vector_type den = _mm256_blendv_ps(one, _mm256_add_ps(ax, one), gt_t1);
    den             = _mm256_blendv_ps(den, ax, gt_t2);

    const vector_type s  = _mm256_div_ps(num, den);
    const vector_type t  = _mm256_mul_ps(s, s);
    const vector_type t2 = _mm256_mul_ps(t, t);

    // Compensated division residual s_lo for Region 1 (where ax + 1 rounds) and
    // Region 2 (where -1 / ax rounds), using exact TwoSum(ax, 1) and a single
    // fast reciprocal. Guarantees <= 1 ULP and strict monotonicity over all
    // 2^32.
    const vector_type is_reg1 = _mm256_andnot_ps(gt_t2, gt_t1);
    const vector_type is_fin =
        _mm256_cmp_ps(ax, _mm256_set1_ps(0x1p+25f), _CMP_LT_OQ);
    const vector_type bb     = _mm256_sub_ps(den, ax);
    const vector_type den_lo = _mm256_and_ps(
        is_reg1, _mm256_add_ps(_mm256_sub_ps(ax, _mm256_sub_ps(den, bb)),
                               _mm256_sub_ps(one, bb)));
    const vector_type den_safe = _mm256_blendv_ps(one, den, is_fin);
    const vector_type s_safe   = _mm256_and_ps(is_fin, s);
    const vector_type num_safe = _mm256_and_ps(is_fin, num);
    const vector_type s_rem    = _mm256_fnmadd_ps(
        s_safe, den_lo, _mm256_fnmadd_ps(s_safe, den_safe, num_safe));
    const vector_type s_lo =
        _mm256_and_ps(is_fin, _mm256_mul_ps(s_rem, _mm256_rcp_ps(den_safe)));
    const vector_type s_corr = _mm256_fnmadd_ps(s_lo, t, s_lo);

    // Degree-11 odd minimax polynomial on |s| <= sqrt(2) - 1 (0.050 ULP).
    const vector_type a0 = _mm256_set1_ps(-0x1.55554ap-2f);
    const vector_type a1 = _mm256_set1_ps(0x1.999196p-3f);
    const vector_type a2 = _mm256_set1_ps(-0x1.23b524p-3f);
    const vector_type a3 = _mm256_set1_ps(0x1.b1ec36p-4f);
    const vector_type a4 = _mm256_set1_ps(-0x1.f1eda8p-5f);

    const vector_type p01 = _mm256_fmadd_ps(a1, t, a0);
    const vector_type p23 = _mm256_fmadd_ps(a3, t, a2);
    const vector_type u =
        _mm256_fmadd_ps(_mm256_fmadd_ps(a4, t2, p23), t2, p01);
    const vector_type poly_tail = _mm256_mul_ps(_mm256_mul_ps(s, t), u);

    vector_type off_hi =
        _mm256_blendv_ps(zero, _mm256_set1_ps(0x1.921fb6p-1f), gt_t1);
    off_hi = _mm256_blendv_ps(off_hi, _mm256_set1_ps(0x1.921fb6p+0f), gt_t2);
    vector_type off_lo =
        _mm256_blendv_ps(zero, _mm256_set1_ps(-0x1.777a5cp-26f), gt_t1);
    off_lo = _mm256_blendv_ps(off_lo, _mm256_set1_ps(-0x1.777a5cp-25f), gt_t2);

    // FastTwoSum(off_hi, s) preserves <= 1 ULP and strict monotonicity across
    // all 2^32 binary32 inputs, including atan(+-Inf) = +-pi/2.
    const vector_type hi   = _mm256_add_ps(off_hi, s);
    const vector_type lo   = _mm256_add_ps(_mm256_sub_ps(off_hi, hi), s);
    const vector_type tail = _mm256_add_ps(_mm256_add_ps(lo, s_corr),
                                           _mm256_add_ps(poly_tail, off_lo));
    const vector_type res  = _mm256_add_ps(hi, tail);
    const vector_type signed_res = _mm256_xor_ps(res, sign);
    const vector_type is_nan     = _mm256_cmp_ps(v, v, _CMP_UNORD_Q);
    return _mm256_blendv_ps(signed_res, _mm256_add_ps(v, v), is_nan);
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
  static vector_type cbrt(vector_type v) {
    const __m256i sign_mask = _mm256_set1_epi32(static_cast<int>(0x80000000u));
    const __m256i v_bits    = _mm256_castps_si256(v);
    const __m256i sign      = _mm256_and_si256(v_bits, sign_mask);
    const __m256i ax_bits   = _mm256_andnot_si256(sign_mask, v_bits);
    const vector_type ax    = _mm256_castsi256_ps(ax_bits);

    // Scale subnormals by 2^24 and adjust exponent bias by +24.
    const __m256i is_sub_i =
        _mm256_cmpgt_epi32(_mm256_set1_epi32(0x00800000), ax_bits);
    const vector_type ax_s =
        _mm256_blendv_ps(ax, _mm256_mul_ps(ax, _mm256_set1_ps(0x1p+24f)),
                         _mm256_castsi256_ps(is_sub_i));
    const __m256i ax_s_bits = _mm256_castps_si256(ax_s);

    const __m256i raw_exp = _mm256_srli_epi32(ax_s_bits, 23);
    const __m256i bias =
        _mm256_add_epi32(_mm256_set1_epi32(0x7e),
                         _mm256_and_si256(is_sub_i, _mm256_set1_epi32(24)));
    const __m256i e     = _mm256_sub_epi32(raw_exp, bias);
    const vector_type d = _mm256_castsi256_ps(_mm256_or_si256(
        _mm256_and_si256(ax_s_bits, _mm256_set1_epi32(0x007fffff)),
        _mm256_set1_epi32(0x3f000000)));  // d in [0.5, 1.0)

    // Exact floor division of e in [-149, 128] by 3: u = e + 150 in [1, 278].
    const __m256i u = _mm256_add_epi32(e, _mm256_set1_epi32(150));
    const __m256i qu =
        _mm256_srli_epi32(_mm256_mullo_epi32(u, _mm256_set1_epi32(21846)), 16);
    const __m256i re =
        _mm256_sub_epi32(u, _mm256_add_epi32(_mm256_slli_epi32(qu, 1), qu));
    const __m256i q_exp = _mm256_sub_epi32(qu, _mm256_set1_epi32(50));

    const vector_type is_r1 =
        _mm256_castsi256_ps(_mm256_cmpeq_epi32(re, _mm256_set1_epi32(1)));
    const vector_type is_r2 =
        _mm256_castsi256_ps(_mm256_cmpeq_epi32(re, _mm256_set1_epi32(2)));
    vector_type q_hi = _mm256_blendv_ps(_mm256_set1_ps(1.0f),
                                        _mm256_set1_ps(0x1.428a30p+0f), is_r1);
    q_hi = _mm256_blendv_ps(q_hi, _mm256_set1_ps(0x1.965feap+0f), is_r2);
    vector_type q_lo = _mm256_blendv_ps(
        _mm256_setzero_ps(), _mm256_set1_ps(-0x1.9ca35ep-26f), is_r1);
    q_lo = _mm256_blendv_ps(q_lo, _mm256_set1_ps(0x1.4f5b90p-26f), is_r2);

    // Direct degree-8 Estrin minimax for cbrt(0.75 + t) on t = d - 0.75 in
    // [-0.25, 0.25) (exact by Sterbenz's lemma; max rel error 0.086 ULP).
    const vector_type t    = _mm256_sub_ps(d, _mm256_set1_ps(0.75f));
    const vector_type t2   = _mm256_mul_ps(t, t);
    const vector_type t4   = _mm256_mul_ps(t2, t2);
    const vector_type p12  = _mm256_fmadd_ps(_mm256_set1_ps(-0x1.6f8cfap-3f), t,
                                             _mm256_set1_ps(0x1.9d7eecp-2f));
    const vector_type p34  = _mm256_fmadd_ps(_mm256_set1_ps(-0x1.e44f3ep-4f), t,
                                             _mm256_set1_ps(0x1.104dd4p-3f));
    const vector_type p56  = _mm256_fmadd_ps(_mm256_set1_ps(-0x1.dfb8dcp-4f), t,
                                             _mm256_set1_ps(0x1.d42dc2p-4f));
    const vector_type p78  = _mm256_fmadd_ps(_mm256_set1_ps(-0x1.7927f6p-3f), t,
                                             _mm256_set1_ps(0x1.3dee10p-3f));
    const vector_type plo  = _mm256_fmadd_ps(p34, t2, p12);
    const vector_type phi  = _mm256_fmadd_ps(p78, t2, p56);
    const vector_type poly = _mm256_fmadd_ps(phi, t4, plo);

    // Two-part (m_hi, m_lo) * (q_hi, q_lo) keeps total error <= 1 ULP and
    // guarantees strict monotonicity across all 2^32 binary32 inputs.
    const vector_type cb0_hi = _mm256_set1_ps(0x1.d12ed0p-1f);
    const vector_type cb0_lo = _mm256_set1_ps(0x1.5e3450p-26f);
    const vector_type delta  = _mm256_fmadd_ps(t, poly, cb0_lo);
    const vector_type m_hi   = _mm256_add_ps(cb0_hi, delta);
    const vector_type m_lo = _mm256_add_ps(_mm256_sub_ps(cb0_hi, m_hi), delta);

    const vector_type scaled_m = _mm256_fmadd_ps(
        m_hi, q_hi, _mm256_fmadd_ps(m_hi, q_lo, _mm256_mul_ps(m_lo, q_hi)));
    const __m256i res_bits =
        _mm256_or_si256(_mm256_add_epi32(_mm256_castps_si256(scaled_m),
                                         _mm256_slli_epi32(q_exp, 23)),
                        sign);
    const vector_type res = _mm256_castsi256_ps(res_bits);

    const __m256i is_zero = _mm256_cmpeq_epi32(ax_bits, _mm256_setzero_si256());
    const __m256i is_inf_nan =
        _mm256_cmpgt_epi32(ax_bits, _mm256_set1_epi32(0x7f7fffff));
    const vector_type is_special =
        _mm256_castsi256_ps(_mm256_or_si256(is_zero, is_inf_nan));
    return _mm256_blendv_ps(res, _mm256_add_ps(v, v), is_special);
  }
#endif

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
  static vector_type tanh(vector_type v) {
    // Odd symmetry: tanh(v) = copysign(tanh(|v|), v), preserving exact sign of
    // +-0.
    const vector_type sign_mask = _mm256_set1_ps(-0.0f);
    // Above 0x1.205966p+3f (~9.010913f), 1 - tanh(|v|) < 2^-25 = 0.5*ulp(1.0f),
    // so binary32 tanh(|v|) rounds exactly to 1.0f (including +-Inf).
    const vector_type sat_thresh = _mm256_set1_ps(0x1.205966p+3f);
    // Crossover 5/8 = 0.625f separates small-|v| odd polynomial from
    // exp(-2|v|).
    const vector_type small_cut = _mm256_set1_ps(0.625f);
    const vector_type one       = _mm256_set1_ps(1.0f);

    const vector_type sign   = _mm256_and_ps(v, sign_mask);
    const vector_type ax     = _mm256_andnot_ps(sign_mask, v);
    const vector_type is_sat = _mm256_cmp_ps(ax, sat_thresh, _CMP_GE_OQ);
    const vector_type is_sml = _mm256_cmp_ps(ax, small_cut, _CMP_LT_OQ);
    // Clamp |v| to 9.5f with ax first so NaN lanes stay finite for int32
    // conversion; z = 2*axc in [0, 19] keeps k in [0, 27] (k + 127 in
    // [127, 154], strictly normal so a single exponent shift suffices).
    const vector_type axc = _mm256_min_ps(ax, _mm256_set1_ps(9.5f));

    // Large branch (0.625 <= |v| < sat_thresh): u = exp(2*|v|) in [3.49,
    // 1.78e8], tanh(|v|) = 1 - 2 / (u + 1) avoids the coarse 1 + exp(-2|v|)
    // rounding steps and guarantees strict monotonicity (0 violations across
    // all 2^32 inputs) and |tanh(v)| <= 1.0f. Uses the same Cody-Waite ln(2)
    // split and degree-6 Remez exp polynomial as exp() above (max poly relative
    // error 3.83e-9 = 0.032 ULP).
    const vector_type two         = _mm256_set1_ps(2.0f);
    const vector_type z           = _mm256_add_ps(axc, axc);
    const vector_type two_inv_ln2 = _mm256_set1_ps(0x1.715476p+1f);
    const vector_type ln2_hi      = _mm256_set1_ps(0x1.62e400p-1f);
    const vector_type ln2_lo      = _mm256_set1_ps(0x1.7f7d1cp-20f);

    const vector_type kf =
        _mm256_round_ps(_mm256_mul_ps(axc, two_inv_ln2),
                        (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m256i k = _mm256_cvtps_epi32(kf);
    const vector_type r =
        _mm256_fnmadd_ps(kf, ln2_lo, _mm256_fnmadd_ps(kf, ln2_hi, z));
    const vector_type r2 = _mm256_mul_ps(r, r);

    const vector_type e2   = _mm256_set1_ps(0x1.fffffcp-2f);
    const vector_type e3   = _mm256_set1_ps(0x1.555492p-3f);
    const vector_type e4   = _mm256_set1_ps(0x1.5558f2p-5f);
    const vector_type e5   = _mm256_set1_ps(0x1.1239d4p-7f);
    const vector_type e6   = _mm256_set1_ps(0x1.6a244cp-10f);
    const vector_type ep23 = _mm256_fmadd_ps(e3, r, e2);
    const vector_type ep45 = _mm256_fmadd_ps(e5, r, e4);
    const vector_type eq =
        _mm256_fmadd_ps(_mm256_fmadd_ps(e6, r2, ep45), r2, ep23);
    const vector_type epoly = _mm256_add_ps(_mm256_fmadd_ps(eq, r2, r), one);

    const vector_type scale = _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_add_epi32(k, _mm256_set1_epi32(127)), 23));
    const vector_type u = _mm256_mul_ps(epoly, scale);
    const vector_type large_res =
        _mm256_sub_ps(one, _mm256_div_ps(two, _mm256_add_ps(u, one)));

    // Small branch (|v| < 0.625): degree-11 odd Remez minimax polynomial for
    // (tanh(x) - x) / x^3 on [0, 0.625] minimizing relative error vs tanh(x).
    // Taylor reference: -1/3, +2/15, -17/315, +62/2835, -1382/155925.
    // Max relative approximation error with binary32 coeffs: 8.60e-9 (0.072
    // ULP).
    const vector_type x2  = _mm256_mul_ps(axc, axc);
    const vector_type x4  = _mm256_mul_ps(x2, x2);
    const vector_type c3  = _mm256_set1_ps(-0x1.555532p-2f);
    const vector_type c5  = _mm256_set1_ps(0x1.110726p-3f);
    const vector_type c7  = _mm256_set1_ps(-0x1.b83c5ap-5f);
    const vector_type c9  = _mm256_set1_ps(0x1.52269cp-6f);
    const vector_type c11 = _mm256_set1_ps(-0x1.75e1cep-8f);

    const vector_type tp_lo = _mm256_fmadd_ps(c5, x2, c3);
    const vector_type tp_hi =
        _mm256_fmadd_ps(_mm256_fmadd_ps(c11, x2, c9), x2, c7);
    const vector_type tp = _mm256_fmadd_ps(tp_hi, x4, tp_lo);
    const vector_type small_res =
        _mm256_fmadd_ps(_mm256_mul_ps(axc, x2), tp, axc);

    vector_type res          = _mm256_blendv_ps(large_res, small_res, is_sml);
    res                      = _mm256_blendv_ps(res, one, is_sat);
    res                      = _mm256_or_ps(res, sign);
    const vector_type is_nan = _mm256_cmp_ps(v, v, _CMP_UNORD_Q);
    return _mm256_blendv_ps(res, _mm256_add_ps(v, v), is_nan);
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
  static vector_type hypot(vector_type lhs, vector_type rhs) {
    // Overflow- and underflow-safe scaling: mx * sqrt(fma(r, r, 1.0f)) with
    // mx = max(|lhs|, |rhs|), mn = min(|lhs|, |rhs|), r = mn / (mx == 0 ? 1 :
    // mx). Since r in [0, 1], 1 + r^2 in [1, 2] and sqrt(1 + r^2) in [1,
    // sqrt(2)], eliminating intermediate overflow/underflow. Error budget: <=
    // 0.5u (div)
    // -> <= 1.0u (fma) -> <= 1.0u (sqrt) -> <= 1.5u (mul), so <= 2 ULP overall.
    const vector_type sign_mask = _mm256_set1_ps(-0.0f);
    const vector_type zero      = _mm256_setzero_ps();
    const vector_type one       = _mm256_set1_ps(1.0f);
    const vector_type inf =
        _mm256_set1_ps(std::numeric_limits<value_type>::infinity());
    const vector_type qnan =
        _mm256_set1_ps(std::numeric_limits<value_type>::quiet_NaN());

    const vector_type ax = _mm256_andnot_ps(sign_mask, lhs);
    const vector_type ay = _mm256_andnot_ps(sign_mask, rhs);
    const vector_type mx = _mm256_max_ps(ax, ay);
    const vector_type mn = _mm256_min_ps(ay, ax);

    const vector_type mx_zero = _mm256_cmp_ps(mx, zero, _CMP_EQ_OQ);
    const vector_type denom   = _mm256_blendv_ps(mx, one, mx_zero);
    const vector_type r       = _mm256_div_ps(mn, denom);
    vector_type res =
        _mm256_mul_ps(mx, _mm256_sqrt_ps(_mm256_fmadd_ps(r, r, one)));

    // IEEE-754 order: return canonical qNaN when unordered (preserving
    // bit-exact commutativity even across distinct NaN payloads), then override
    // with +Inf if either operand is +-Inf so hypot(+-Inf, NaN) == +Inf.
    const vector_type is_unord = _mm256_cmp_ps(ax, ay, _CMP_UNORD_Q);
    res                        = _mm256_blendv_ps(res, qnan, is_unord);

    const vector_type is_inf = _mm256_or_ps(_mm256_cmp_ps(ax, inf, _CMP_EQ_OQ),
                                            _mm256_cmp_ps(ay, inf, _CMP_EQ_OQ));
    return _mm256_blendv_ps(res, inf, is_inf);
  }

  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_HOST(vector_type, fma,
                                               _mm256_fmadd_ps(a, b, c))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_HOST(vector_type, max,
                                              _mm256_max_ps(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_HOST(vector_type, min,
                                              _mm256_min_ps(lhs, rhs))

  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_HOST(vector_type, condition,
                                               _mm256_blendv_ps(c, b, a))
  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_HOST(vector_type, select,
                                               _mm256_blendv_ps(c, b, a))

  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_HOST(
      vector_type, unchecked, _mm256_i32gather_ps(Ranges::data(in), indices, 4))
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_HOST(
      vector_type, unchecked,
      _mm256_mask_i32gather_ps(_mm256_set1_ps(value_type{}), Ranges::data(in),
                               indices, mmask, 4))

  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_HOST(vector_type, partial,
                                              unchecked_gather_from(in, indices,
                                                                    flag))
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_HOST(
      vector_type, partial, unchecked_gather_from(in, indices, mmask, flag))
};

template <>
struct simd_native_ops<std::int32_t, simd_abi::avx2_fixed_size<4>,
                       simd_host_tag> {
  using abi_type         = simd_abi::avx2_fixed_size<4>;
  using host_vector_type = simd_vector_t<std::int32_t, abi_type, simd_host_tag>;
  using vector_type      = host_vector_type;
  using value_type       = std::int32_t;

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_HOST(vector_type, set1,
                                      _mm_set1_epi32(value_type(v)))

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_HOST(
      vector_type, gen,
      _mm_setr_epi32(
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 0>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 1>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 2>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 3>()))))

  KOKKOS_SIMD_IMPL_DEFINE_LOAD_HOST(
      vector_type, load, const value_type*,
      if constexpr (std::is_same_v<simd_flags<Flags...>,
                                   simd_flags<simd_alignment_vector_aligned>>) {
        return _mm_load_si128(reinterpret_cast<const vector_type*>(ptr));
      } else {
        return _mm_loadu_si128(reinterpret_cast<const vector_type*>(ptr));
      })

  KOKKOS_SIMD_IMPL_DEFINE_MASKED_LOAD_HOST(vector_type, masked_load,
                                           const value_type*, vector_type,
                                           return _mm_maskload_epi32(ptr,
                                                                     mask);)

  KOKKOS_SIMD_IMPL_DEFINE_STORE_HOST(
      store, value_type*, vector_type,
      if constexpr (std::is_same_v<simd_flags<Flags...>,
                                   simd_flags<simd_alignment_vector_aligned>>) {
        _mm_store_si128(reinterpret_cast<vector_type*>(ptr), v);
      } else { _mm_storeu_si128(reinterpret_cast<vector_type*>(ptr), v); })

  KOKKOS_SIMD_IMPL_DEFINE_MASKED_STORE_HOST(masked_store, value_type*,
                                            vector_type, vector_type,
                                            _mm_maskstore_epi32(ptr, mask, v);)

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_HOST(vector_type, convert_from, float,
                                             abi_type, _mm_cvtps_epi32(v))
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_HOST(vector_type, convert_from, double,
                                             abi_type, _mm256_cvtpd_epi32(v))
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_HOST(abi_type)

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
  static value_type extract(vector_type v, simd_size_t i) {
    switch (i) {
      case 0: return _mm_extract_epi32(v, 0x0);
      case 1: return _mm_extract_epi32(v, 0x1);
      case 2: return _mm_extract_epi32(v, 0x2);
      case 3: return _mm_extract_epi32(v, 0x3);
      default: Kokkos::abort("Index out of bound"); break;
    }
// missing return statement warning with cuda >= 12.9
#if defined(KOKKOS_COMPILER_NVCC) && (KOKKOS_COMPILER_NVCC >= 1290) && \
    defined(KOKKOS_ENABLE_DEBUG_BOUNDS_CHECK)
    return value_type{};
#endif
  }

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_HOST(vector_type, neg, minus(set1(0), v))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_HOST(vector_type, bnot,
                                        _mm_andnot_si128(v,
                                                         set1(~value_type(0))))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, plus,
                                         _mm_add_epi32(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, minus,
                                         _mm_sub_epi32(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, multiply,
                                         _mm_mullo_epi32(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, band,
                                         _mm_and_si128(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, bor,
                                         _mm_or_si128(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, bxor,
                                         _mm_xor_si128(lhs, rhs))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, sll,
                                         _mm_sllv_epi32(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, sra,
                                         _mm_srav_epi32(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_SHIFT_SCALAR_HOST(vector_type, sll,
                                            _mm_slli_epi32(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_SHIFT_SCALAR_HOST(vector_type, sra,
                                            _mm_srai_epi32(lhs, rhs))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, eq,
                                         _mm_cmpeq_epi32(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, neq, bnot(eq(lhs, rhs)))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, gt,
                                         _mm_cmpgt_epi32(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, lt,
                                         _mm_cmplt_epi32(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, ge,
                                         bor(gt(lhs, rhs), eq(lhs, rhs)))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, le,
                                         bor(lt(lhs, rhs), eq(lhs, rhs)))
  // KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, copysign,
  // _mm256_xor_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0),
  // static_cast<vector_type>(lhs)),
  //                   _mm256_and_ps(_mm256_set1_ps(-0.0),
  //                   static_cast<vector_type>(rhs))))

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(vector_type, abs, _mm_abs_epi32(v))

  using rounded_data_type = double;
  using rounded_type =
      simd_vector_t<rounded_data_type, abi_type, simd_host_tag>;
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(rounded_type, floor,
                                             _mm256_cvtepi32_pd(v))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(rounded_type, ceil,
                                             _mm256_cvtepi32_pd(v))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(rounded_type, round,
                                             _mm256_cvtepi32_pd(v))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(rounded_type, trunc,
                                             _mm256_cvtepi32_pd(v))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_HOST(vector_type, max,
                                              _mm_max_epi32(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_HOST(vector_type, min,
                                              _mm_min_epi32(lhs, rhs))

  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_HOST(
      vector_type, condition,
      _mm_castps_si128(_mm_blendv_ps(_mm_castsi128_ps(c), _mm_castsi128_ps(b),
                                     _mm_castsi128_ps(a))))
  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_HOST(
      vector_type, select,
      _mm_castps_si128(_mm_blendv_ps(_mm_castsi128_ps(c), _mm_castsi128_ps(b),
                                     _mm_castsi128_ps(a))))

  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_HOST(
      vector_type, unchecked, _mm_i32gather_epi32(Ranges::data(in), indices, 4))
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_HOST(
      vector_type, unchecked,
      _mm_mask_i32gather_epi32(_mm_set1_epi32(value_type{}), Ranges::data(in),
                               indices, mmask, 4))

  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_HOST(vector_type, partial,
                                              unchecked_gather_from(in, indices,
                                                                    flag))
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_HOST(
      vector_type, partial, unchecked_gather_from(in, indices, mmask, flag))
};

template <>
struct simd_native_ops<std::int32_t, simd_abi::avx2_fixed_size<8>,
                       simd_host_tag> {
  using abi_type         = simd_abi::avx2_fixed_size<8>;
  using host_vector_type = simd_vector_t<std::int32_t, abi_type, simd_host_tag>;
  using vector_type      = host_vector_type;
  using value_type       = std::int32_t;

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_HOST(vector_type, set1,
                                      _mm256_set1_epi32(value_type(v)))

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_HOST(
      vector_type, gen,
      _mm256_setr_epi32(
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 0>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 1>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 2>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 3>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 4>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 5>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 6>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 7>()))))

  KOKKOS_SIMD_IMPL_DEFINE_LOAD_HOST(
      vector_type, load, const value_type*,
      if constexpr (std::is_same_v<simd_flags<Flags...>,
                                   simd_flags<simd_alignment_vector_aligned>>) {
        return _mm256_load_si256(reinterpret_cast<const vector_type*>(ptr));
      } else {
        return _mm256_loadu_si256(reinterpret_cast<const vector_type*>(ptr));
      })

  KOKKOS_SIMD_IMPL_DEFINE_MASKED_LOAD_HOST(vector_type, masked_load,
                                           const value_type*, vector_type,
                                           return _mm256_maskload_epi32(ptr,
                                                                        mask);)

  KOKKOS_SIMD_IMPL_DEFINE_STORE_HOST(
      store, value_type*, vector_type,
      if constexpr (std::is_same_v<simd_flags<Flags...>,
                                   simd_flags<simd_alignment_vector_aligned>>) {
        _mm256_store_si256(reinterpret_cast<vector_type*>(ptr), v);
      } else { _mm256_storeu_si256(reinterpret_cast<vector_type*>(ptr), v); })

  KOKKOS_SIMD_IMPL_DEFINE_MASKED_STORE_HOST(masked_store, value_type*,
                                            vector_type, vector_type,
                                            _mm256_maskstore_epi32(ptr, mask,
                                                                   v);)

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_HOST(vector_type, convert_from, float,
                                             abi_type, _mm256_cvtps_epi32(v))
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_HOST(abi_type)

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
  static value_type extract(vector_type v, simd_size_t i) {
// _mm256_cvtsi256_si32 was not added in GCC until 11
#if defined(KOKKOS_COMPILER_GNU) && (KOKKOS_COMPILER_GNU < 1100)
    constexpr std::size_t size = 8;
    value_type tmp[size];
    _mm256_maskstore_epi32(tmp, set1(-1), v);
    return tmp[i];
#else
    auto index = _mm256_set1_epi32(i);
    auto tmp   = _mm256_permutevar8x32_epi32(v, index);
    return _mm256_cvtsi256_si32(tmp);
#endif
  }

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_HOST(vector_type, neg, minus(set1(0), v))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_HOST(
      vector_type, bnot, _mm256_andnot_si256(v, set1(~value_type(0))))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, plus,
                                         _mm256_add_epi32(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, minus,
                                         _mm256_sub_epi32(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, multiply,
                                         _mm256_mullo_epi32(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, band,
                                         _mm256_and_si256(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, bor,
                                         _mm256_or_si256(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, bxor,
                                         _mm256_xor_si256(lhs, rhs))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, sll,
                                         _mm256_sllv_epi32(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, sra,
                                         _mm256_srav_epi32(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_SHIFT_SCALAR_HOST(vector_type, sll,
                                            _mm256_slli_epi32(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_SHIFT_SCALAR_HOST(vector_type, sra,
                                            _mm256_srai_epi32(lhs, rhs))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, eq,
                                         _mm256_cmpeq_epi32(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, neq, bnot(eq(lhs, rhs)))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, gt,
                                         _mm256_cmpgt_epi32(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, ge,
                                         bor(gt(lhs, rhs), eq(lhs, rhs)))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, lt, bnot(ge(lhs, rhs)))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, le,
                                         bor(lt(lhs, rhs), eq(lhs, rhs)))
  // KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, copysign,
  // _mm256_xor_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0),
  // static_cast<vector_type>(a)),
  //                   _mm256_and_ps(_mm256_set1_ps(-0.0),
  //                   static_cast<vector_type>(b))))

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(vector_type, abs,
                                             _mm256_abs_epi32(v))

  using rounded_data_type = float;
  using rounded_type =
      simd_vector_t<rounded_data_type, abi_type, simd_host_tag>;
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(rounded_type, floor,
                                             _mm256_cvtepi32_ps(v))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(rounded_type, ceil,
                                             _mm256_cvtepi32_ps(v))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(rounded_type, round,
                                             _mm256_cvtepi32_ps(v))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(rounded_type, trunc,
                                             _mm256_cvtepi32_ps(v))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_HOST(vector_type, max,
                                              _mm256_max_epi32(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_HOST(vector_type, min,
                                              _mm256_min_epi32(lhs, rhs))

  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_HOST(
      vector_type, condition,
      _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(c),
                                           _mm256_castsi256_ps(b),
                                           _mm256_castsi256_ps(a))))
  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_HOST(
      vector_type, select,
      _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(c),
                                           _mm256_castsi256_ps(b),
                                           _mm256_castsi256_ps(a))))
  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_HOST(
      vector_type, unchecked,
      _mm256_i32gather_epi32(Ranges::data(in), indices, 4))
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_HOST(
      vector_type, unchecked,
      _mm256_mask_i32gather_epi32(_mm256_set1_epi32(value_type{}),
                                  Ranges::data(in), indices, mmask, 4))

  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_HOST(vector_type, partial,
                                              unchecked_gather_from(in, indices,
                                                                    flag))
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_HOST(
      vector_type, partial, unchecked_gather_from(in, indices, mmask, flag))
};

template <>
struct simd_native_ops<std::int64_t, simd_abi::avx2_fixed_size<4>,
                       simd_host_tag> {
  using abi_type         = simd_abi::avx2_fixed_size<4>;
  using host_vector_type = simd_vector_t<std::int64_t, abi_type, simd_host_tag>;
  using vector_type      = host_vector_type;
  using value_type       = std::int64_t;

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_HOST(vector_type, set1,
                                      _mm256_set1_epi64x(value_type(v)))

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_HOST(
      vector_type, gen,
      _mm256_setr_epi64x(
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 0>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 1>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 2>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 3>()))))

  KOKKOS_SIMD_IMPL_DEFINE_LOAD_HOST(
      vector_type, load, const value_type*,
      if constexpr (std::is_same_v<simd_flags<Flags...>,
                                   simd_flags<simd_alignment_vector_aligned>>) {
        return _mm256_load_si256(reinterpret_cast<const vector_type*>(ptr));
      } else {
        return _mm256_loadu_si256(reinterpret_cast<const vector_type*>(ptr));
      })

  KOKKOS_SIMD_IMPL_DEFINE_MASKED_LOAD_HOST(
      vector_type, masked_load, const value_type*, vector_type,
      return _mm256_maskload_epi64(reinterpret_cast<long long const*>(ptr),
                                   mask);)

  KOKKOS_SIMD_IMPL_DEFINE_STORE_HOST(
      store, value_type*, vector_type,
      if constexpr (std::is_same_v<simd_flags<Flags...>,
                                   simd_flags<simd_alignment_vector_aligned>>) {
        _mm256_store_si256(reinterpret_cast<vector_type*>(ptr), v);
      } else { _mm256_storeu_si256(reinterpret_cast<vector_type*>(ptr), v); })

  KOKKOS_SIMD_IMPL_DEFINE_MASKED_STORE_HOST(
      masked_store, value_type*, vector_type, vector_type,
      _mm256_maskstore_epi64(reinterpret_cast<long long int*>(ptr), mask, v);)

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_HOST(vector_type, convert_from,
                                             std::int32_t, abi_type,
                                             _mm256_cvtepi32_epi64(v))
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_HOST(vector_type, convert_from,
                                             std::uint64_t, abi_type, v)
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_HOST(abi_type)

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
  static value_type extract(vector_type v, simd_size_t i) {
    switch (i) {
      case 0: return _mm256_extract_epi64(v, 0x0);
      case 1: return _mm256_extract_epi64(v, 0x1);
      case 2: return _mm256_extract_epi64(v, 0x2);
      case 3: return _mm256_extract_epi64(v, 0x3);
      default: Kokkos::abort("Index out of bound"); break;
    }
#if defined(KOKKOS_COMPILER_NVCC) && (KOKKOS_COMPILER_NVCC >= 1290) && \
    defined(KOKKOS_ENABLE_DEBUG_BOUNDS_CHECK)
    return value_type{};
#endif
  }

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_HOST(vector_type, neg,
                                        _mm256_sub_epi64(set1(0), v))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_HOST(
      vector_type, bnot, _mm256_andnot_si256(v, set1(~value_type(0))))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, plus,
                                         _mm256_add_epi64(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, minus,
                                         _mm256_sub_epi64(lhs, rhs))

  // fallback basic_simd multiplication using generator constructor
  // multiplying vectors of 64-bit signed integers is not available in AVX2
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, multiply,
                                         gen([&](simd_size_t i) {
                                           return extract(lhs, i) *
                                                  extract(rhs, i);
                                         }))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, band,
                                         _mm256_and_si256(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, bor,
                                         _mm256_or_si256(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, bxor,
                                         _mm256_xor_si256(lhs, rhs))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, sll,
                                         _mm256_sllv_epi64(lhs, rhs))

  // fallback basic_simd shift right arithmetic using generator constructor
  // Shift right arithmetic for 64bit packed ints is not available in AVX2
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, sra,
                                         gen([&](simd_size_t i) {
                                           return extract(lhs, i) >>
                                                  extract(rhs, i);
                                         }))
  KOKKOS_SIMD_IMPL_DEFINE_SHIFT_SCALAR_HOST(vector_type, sll,
                                            _mm256_slli_epi64(lhs, rhs))

  // fallback basic_simd shift right arithmetic using generator constructor
  // Shift right arithmetic for 64bit packed ints is not available in AVX2
  KOKKOS_SIMD_IMPL_DEFINE_SHIFT_SCALAR_HOST(vector_type, sra,
                                            gen([&](simd_size_t i) {
                                              return extract(lhs, i) >> rhs;
                                            }))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, eq,
                                         _mm256_cmpeq_epi64(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, neq, bnot(eq(lhs, rhs)))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, gt,
                                         _mm256_cmpgt_epi64(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, ge,
                                         bor(gt(lhs, rhs), eq(lhs, rhs)))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, lt, gt(rhs, lhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, le,
                                         bor(lt(lhs, rhs), eq(lhs, rhs)))
  // KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, copysign,
  // _mm256_xor_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0),
  // static_cast<vector_type>(a)),
  //                   _mm256_and_ps(_mm256_set1_ps(-0.0),
  //                   static_cast<vector_type>(b))))

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(vector_type, abs,
                                             gen([&](simd_size_t i) {
                                               auto a = extract(v, i);
                                               return (a < 0) ? -a : a;
                                             }))

  using rounded_data_type = double;
  using rounded_type =
      simd_vector_t<rounded_data_type, simd_abi::avx2_fixed_size<4>,
                    simd_host_tag>;
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(rounded_type, floor,
                                             _mm256_setr_pd(extract(v, 0),
                                                            extract(v, 1),
                                                            extract(v, 2),
                                                            extract(v, 3)))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(rounded_type, ceil,
                                             _mm256_setr_pd(extract(v, 0),
                                                            extract(v, 1),
                                                            extract(v, 2),
                                                            extract(v, 3)))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(rounded_type, round,
                                             _mm256_setr_pd(extract(v, 0),
                                                            extract(v, 1),
                                                            extract(v, 2),
                                                            extract(v, 3)))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(rounded_type, trunc,
                                             _mm256_setr_pd(extract(v, 0),
                                                            extract(v, 1),
                                                            extract(v, 2),
                                                            extract(v, 3)))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_HOST(vector_type, max,
                                              _mm256_blendv_epi8(lhs, rhs,
                                                                 gt(rhs, lhs)))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_HOST(vector_type, min,
                                              _mm256_blendv_epi8(lhs, rhs,
                                                                 lt(rhs, lhs)))

  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_HOST(
      vector_type, condition,
      _mm256_castpd_si256(_mm256_blendv_pd(_mm256_castsi256_pd(c),
                                           _mm256_castsi256_pd(b),
                                           _mm256_castsi256_pd(a))))
  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_HOST(
      vector_type, select,
      _mm256_castpd_si256(_mm256_blendv_pd(_mm256_castsi256_pd(c),
                                           _mm256_castsi256_pd(b),
                                           _mm256_castsi256_pd(a))))

  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_HOST(
      vector_type, unchecked,
      _mm256_i32gather_epi64(
          reinterpret_cast<long long const*>(Ranges::data(in)), indices, 8))
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_HOST(
      vector_type, unchecked,
      _mm256_mask_i32gather_epi64(
          _mm256_set1_epi64x(value_type{}),
          reinterpret_cast<long long const*>(Ranges::data(in)), indices, mmask,
          8))

  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_HOST(vector_type, partial,
                                              unchecked_gather_from(in, indices,
                                                                    flag))
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_HOST(
      vector_type, partial, unchecked_gather_from(in, indices, mmask, flag))
};

template <>
struct simd_native_ops<std::uint64_t, simd_abi::avx2_fixed_size<4>,
                       simd_host_tag> {
  using abi_type = simd_abi::avx2_fixed_size<4>;
  using host_vector_type =
      simd_vector_t<std::uint64_t, abi_type, simd_host_tag>;
  using vector_type = host_vector_type;
  using value_type  = std::uint64_t;

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_HOST(
      vector_type, set1,
      _mm256_set1_epi64x(Kokkos::bit_cast<std::int64_t>(value_type(v))))

  KOKKOS_SIMD_IMPL_DEFINE_GEN_FN_HOST(
      vector_type, gen,
      _mm256_setr_epi64x(
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 0>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 1>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 2>())),
          static_cast<value_type>(v(std::integral_constant<simd_size_t, 3>()))))

  KOKKOS_SIMD_IMPL_DEFINE_LOAD_HOST(
      vector_type, load, const value_type*,
      if constexpr (std::is_same_v<simd_flags<Flags...>,
                                   simd_flags<simd_alignment_vector_aligned>>) {
        return _mm256_load_si256(reinterpret_cast<const vector_type*>(ptr));
      } else {
        return _mm256_loadu_si256(reinterpret_cast<const vector_type*>(ptr));
      })

  KOKKOS_SIMD_IMPL_DEFINE_MASKED_LOAD_HOST(
      vector_type, masked_load, const value_type*, vector_type,
      return _mm256_maskload_epi64(reinterpret_cast<long long const*>(ptr),
                                   mask);)

  KOKKOS_SIMD_IMPL_DEFINE_STORE_HOST(
      store, value_type*, vector_type,
      if constexpr (std::is_same_v<simd_flags<Flags...>,
                                   simd_flags<simd_alignment_vector_aligned>>) {
        _mm256_store_si256(reinterpret_cast<vector_type*>(ptr), v);
      } else { _mm256_storeu_si256(reinterpret_cast<vector_type*>(ptr), v); })

  KOKKOS_SIMD_IMPL_DEFINE_MASKED_STORE_HOST(
      masked_store, value_type*, vector_type, vector_type,
      _mm256_maskstore_epi64(reinterpret_cast<long long int*>(ptr), mask, v);)

  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_HOST(vector_type, convert_from,
                                             std::int32_t, abi_type,
                                             _mm256_cvtepi32_epi64(v))
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FN_HOST(vector_type, convert_from,
                                             std::int64_t, abi_type, v)
  KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DECL_HOST(abi_type)

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
  static value_type extract(vector_type v, simd_size_t i) {
    switch (i) {
      case 0: return _mm256_extract_epi64(v, 0x0);
      case 1: return _mm256_extract_epi64(v, 0x1);
      case 2: return _mm256_extract_epi64(v, 0x2);
      case 3: return _mm256_extract_epi64(v, 0x3);
      default: Kokkos::abort("Index out of bound"); break;
    }
#if defined(KOKKOS_COMPILER_NVCC) && (KOKKOS_COMPILER_NVCC >= 1290) && \
    defined(KOKKOS_ENABLE_DEBUG_BOUNDS_CHECK)
    return value_type{};
#endif
  }

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_HOST(vector_type, neg,
                                        _mm256_sub_epi64(set1(0), v))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_OP_HOST(
      vector_type, bnot, _mm256_andnot_si256(v, set1(~value_type(0))))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, plus,
                                         _mm256_add_epi64(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, minus,
                                         _mm256_sub_epi64(lhs, rhs))

  // fallback basic_simd multiplication using generator constructor
  // multiplying vectors of 64-bit signed integers is not available in AVX2
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, multiply,
                                         gen([&](simd_size_t i) {
                                           return extract(lhs, i) *
                                                  extract(rhs, i);
                                         }))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, band,
                                         _mm256_and_si256(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, bor,
                                         _mm256_or_si256(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, bxor,
                                         _mm256_xor_si256(lhs, rhs))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, sll,
                                         _mm256_sllv_epi64(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, sra,
                                         _mm256_srlv_epi64(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_SHIFT_SCALAR_HOST(vector_type, sll,
                                            _mm256_slli_epi64(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_SHIFT_SCALAR_HOST(vector_type, sra,
                                            _mm256_srli_epi64(lhs, rhs))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, eq,
                                         _mm256_cmpeq_epi64(lhs, rhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, neq,
                                         bxor(eq(lhs, rhs), set1(-1));)

  using signed_t = simd_native_ops<std::int64_t, abi_type, simd_host_tag>;
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(
      vector_type, gt,
      // We use the following bit trick to compute the unsigned comparison from
      // the signed values since there is no intrinsic for unsigned int
      // comparison in AVX2: (a < 0) ^ (b < 0) ^ (a > b) If a and b have the
      // same sign, the signed and unsigned comparison will give the same
      // result. In this case:
      //  (a < 0) == (b < 0) => (a < 0) ^ (b < 0) = 0, and 0 ^ (a > b) == (a >
      //  b)
      // If they have different signs, the signed and unsigned comparisons will
      // give opposite results (negative values are higher than positive values
      // when interpreting them as unsigned). In that case:
      //  (a < 0) != (b < 0) => (a < 0) ^ (b < 0) = 1, and 1 ^ (a > b) == !(a >
      //  b)
      signed_t::bxor(signed_t::bxor(signed_t::lt(lhs, signed_t::set1(0)),
                                    signed_t::lt(rhs, signed_t::set1(0))),
                     signed_t::gt(lhs, rhs));)

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, lt, gt(rhs, lhs))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, ge, bnot(lt(lhs, rhs)))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, le, bnot(gt(lhs, rhs)))
  // KOKKOS_SIMD_IMPL_DEFINE_BINARY_OP_HOST(vector_type, copysign,
  // _mm256_xor_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0),
  // static_cast<vector_type>(a)),
  //                   _mm256_and_ps(_mm256_set1_ps(-0.0),
  //                   static_cast<vector_type>(b))))

  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(vector_type, abs, v)

  using rounded_data_type = double;
  using rounded_type =
      simd_vector_t<rounded_data_type, abi_type, simd_host_tag>;
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(rounded_type, floor,
                                             _mm256_setr_pd(extract(v, 0),
                                                            extract(v, 1),
                                                            extract(v, 2),
                                                            extract(v, 3)))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(rounded_type, ceil,
                                             _mm256_setr_pd(extract(v, 0),
                                                            extract(v, 1),
                                                            extract(v, 2),
                                                            extract(v, 3)))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(rounded_type, round,
                                             _mm256_setr_pd(extract(v, 0),
                                                            extract(v, 1),
                                                            extract(v, 2),
                                                            extract(v, 3)))
  KOKKOS_SIMD_IMPL_DEFINE_UNARY_MATH_OP_HOST(rounded_type, trunc,
                                             _mm256_setr_pd(extract(v, 0),
                                                            extract(v, 1),
                                                            extract(v, 2),
                                                            extract(v, 3)))

  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_HOST(vector_type, max,
                                              _mm256_blendv_epi8(lhs, rhs,
                                                                 gt(rhs, lhs)))
  KOKKOS_SIMD_IMPL_DEFINE_BINARY_MATH_OP_HOST(vector_type, min,
                                              _mm256_blendv_epi8(lhs, rhs,
                                                                 lt(rhs, lhs)))

  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_HOST(
      vector_type, condition,
      _mm256_castpd_si256(_mm256_blendv_pd(_mm256_castsi256_pd(c),
                                           _mm256_castsi256_pd(b),
                                           _mm256_castsi256_pd(a))))
  KOKKOS_SIMD_IMPL_DEFINE_TERNARY_MATH_OP_HOST(
      vector_type, select,
      _mm256_castpd_si256(_mm256_blendv_pd(_mm256_castsi256_pd(c),
                                           _mm256_castsi256_pd(b),
                                           _mm256_castsi256_pd(a))))

  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_HOST(
      vector_type, unchecked,
      _mm256_i32gather_epi64(
          reinterpret_cast<long long const*>(Ranges::data(in)), indices, 8))
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_HOST(
      vector_type, unchecked,
      _mm256_mask_i32gather_epi64(
          _mm256_set1_epi64x(value_type{}),
          reinterpret_cast<long long const*>(Ranges::data(in)), indices, mmask,
          8))

  KOKKOS_SIMD_IMPL_DEFINE_GATHER_FROM_FN_HOST(vector_type, partial,
                                              unchecked_gather_from(in, indices,
                                                                    flag))
  KOKKOS_SIMD_IMPL_DEFINE_MASKED_GATHER_FROM_FN_HOST(
      vector_type, partial, unchecked_gather_from(in, indices, mmask, flag))
};

KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_HOST(
    simd_native_ops, double, simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_HOST(
    simd_native_ops, float, simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_HOST(
    simd_native_ops, float, simd_abi::avx2_fixed_size<8>)
KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_HOST(
    simd_native_ops, std::int32_t, simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_HOST(
    simd_native_ops, std::int32_t, simd_abi::avx2_fixed_size<8>)
KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_HOST(
    simd_native_ops, std::int64_t, simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_CONVERSION_FALLBACK_DEFN_HOST(
    simd_native_ops, std::uint64_t, simd_abi::avx2_fixed_size<4>)

#endif

}  // namespace Impl
}  // namespace Kokkos::Experimental

#endif
