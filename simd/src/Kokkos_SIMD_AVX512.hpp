// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_SIMD_AVX512_HPP
#define KOKKOS_SIMD_AVX512_HPP

#include <functional>
#include <limits>
#include <type_traits>

#include <Kokkos_SIMD_Common.hpp>
#include <Kokkos_BitManipulation.hpp>  // bit_cast

#include <immintrin.h>

#ifdef KOKKOS_SIMD_COMMON_MATH_HPP
#error \
    "Kokkos_SIMD_AVX512.hpp must be included before Kokkos_SIMD_Common_Math.hpp!"
#endif

namespace Kokkos {
namespace Experimental {

namespace simd_abi {

template <Impl::simd_size_t N>
class avx512_fixed_size {};

}  // namespace simd_abi

template <class T>
class basic_simd_mask<T, simd_abi::avx512_fixed_size<8>> {
  __mmask8 m_value;

 public:
  using value_type = bool;
  using abi_type   = simd_abi::avx512_fixed_size<8>;

  static constexpr std::integral_constant<Impl::simd_size_t, 8> size{};

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd_mask() noexcept = default;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd_mask(
      value_type value) noexcept
      : m_value(-std::int16_t(value)) {}
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd_mask(
      __mmask8 const& value_in)
      : m_value(value_in) {}
  template <class U>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd_mask(
      basic_simd_mask<U, simd_abi::avx512_fixed_size<8>> const& other) noexcept
      : m_value(static_cast<__mmask8>(other)) {}
  template <class G>
    requires Impl::InvocableWithReturnType<
        G, value_type, std::integral_constant<Impl::simd_size_t, 0>>
  // NOLINTNEXTLINE(bugprone-forwarding-reference-overload)
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd_mask(G&& gen) noexcept
      : m_value(false) {
    m_value =
        (static_cast<bool>(gen(std::integral_constant<Impl::simd_size_t, 0>())))
            ? m_value | 0x01
            : m_value;
    m_value =
        (static_cast<bool>(gen(std::integral_constant<Impl::simd_size_t, 1>())))
            ? m_value | 0x02
            : m_value;
    m_value =
        (static_cast<bool>(gen(std::integral_constant<Impl::simd_size_t, 2>())))
            ? m_value | 0x04
            : m_value;
    m_value =
        (static_cast<bool>(gen(std::integral_constant<Impl::simd_size_t, 3>())))
            ? m_value | 0x08
            : m_value;
    m_value =
        (static_cast<bool>(gen(std::integral_constant<Impl::simd_size_t, 4>())))
            ? m_value | 0x10
            : m_value;
    m_value =
        (static_cast<bool>(gen(std::integral_constant<Impl::simd_size_t, 5>())))
            ? m_value | 0x20
            : m_value;
    m_value =
        (static_cast<bool>(gen(std::integral_constant<Impl::simd_size_t, 6>())))
            ? m_value | 0x40
            : m_value;
    m_value =
        (static_cast<bool>(gen(std::integral_constant<Impl::simd_size_t, 7>())))
            ? m_value | 0x80
            : m_value;
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION value_type
  operator[](Impl::simd_size_t i) const {
    auto const bit_mask = __mmask8(std::int16_t(1 << i));
    return (m_value & bit_mask) != 0;
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd_mask
  operator!() const noexcept {
    return operator~();
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd_mask
  operator~() const noexcept {
    return basic_simd_mask(_knot_mask8(m_value));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit operator __mmask8()
      const noexcept {
    return m_value;
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd_mask operator&&(
      basic_simd_mask const& lhs, basic_simd_mask const& rhs) noexcept {
    return lhs & rhs;
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd_mask operator||(
      basic_simd_mask const& lhs, basic_simd_mask const& rhs) noexcept {
    return lhs | rhs;
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd_mask operator&(
      basic_simd_mask const& lhs, basic_simd_mask const& rhs) noexcept {
    return basic_simd_mask(_kand_mask8(lhs.m_value, rhs.m_value));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd_mask operator|(
      basic_simd_mask const& lhs, basic_simd_mask const& rhs) noexcept {
    return basic_simd_mask(_kor_mask8(lhs.m_value, rhs.m_value));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd_mask operator^(
      basic_simd_mask const& lhs, basic_simd_mask const& rhs) noexcept {
    return basic_simd_mask(_kxor_mask8(lhs.m_value, rhs.m_value));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd_mask operator==(
      basic_simd_mask const& lhs, basic_simd_mask const& rhs) noexcept {
    return basic_simd_mask(lhs.m_value == rhs.m_value);
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd_mask operator!=(
      basic_simd_mask const& lhs, basic_simd_mask const& rhs) noexcept {
    return basic_simd_mask(lhs.m_value != rhs.m_value);
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd_mask impl_simd_select(
      basic_simd_mask const& mask, basic_simd_mask const& a,
      basic_simd_mask const& b) noexcept {
    return basic_simd_mask(_kor_mask8(_kand_mask8(mask.m_value, a.m_value),
                                      _kandn_mask8(mask.m_value, b.m_value)));
  }
};

template <class T>
class basic_simd_mask<T, simd_abi::avx512_fixed_size<16>> {
  __mmask16 m_value;

 public:
  using value_type = bool;
  using abi_type   = simd_abi::avx512_fixed_size<16>;

  static constexpr std::integral_constant<Impl::simd_size_t, 16> size{};

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd_mask() noexcept = default;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd_mask(
      value_type value) noexcept
      : m_value(-std::int32_t(value)) {}
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd_mask(
      __mmask16 const& value_in) noexcept
      : m_value(value_in) {}
  template <class U>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd_mask(
      basic_simd_mask<U, simd_abi::avx512_fixed_size<16>> const& other) noexcept
      : m_value(static_cast<__mmask16>(other)) {}
  template <class G>
    requires Impl::InvocableWithReturnType<
        G, value_type, std::integral_constant<Impl::simd_size_t, 0>>
  // NOLINTNEXTLINE(bugprone-forwarding-reference-overload)
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd_mask(G&& gen) noexcept
      : m_value(false) {
    m_value =
        (static_cast<bool>(gen(std::integral_constant<Impl::simd_size_t, 0>())))
            ? m_value | 0x0001
            : m_value;
    m_value =
        (static_cast<bool>(gen(std::integral_constant<Impl::simd_size_t, 1>())))
            ? m_value | 0x0002
            : m_value;
    m_value =
        (static_cast<bool>(gen(std::integral_constant<Impl::simd_size_t, 2>())))
            ? m_value | 0x0004
            : m_value;
    m_value =
        (static_cast<bool>(gen(std::integral_constant<Impl::simd_size_t, 3>())))
            ? m_value | 0x0008
            : m_value;
    m_value =
        (static_cast<bool>(gen(std::integral_constant<Impl::simd_size_t, 4>())))
            ? m_value | 0x0010
            : m_value;
    m_value =
        (static_cast<bool>(gen(std::integral_constant<Impl::simd_size_t, 5>())))
            ? m_value | 0x0020
            : m_value;
    m_value =
        (static_cast<bool>(gen(std::integral_constant<Impl::simd_size_t, 6>())))
            ? m_value | 0x0040
            : m_value;
    m_value =
        (static_cast<bool>(gen(std::integral_constant<Impl::simd_size_t, 7>())))
            ? m_value | 0x0080
            : m_value;
    m_value =
        (static_cast<bool>(gen(std::integral_constant<Impl::simd_size_t, 8>())))
            ? m_value | 0x0100
            : m_value;
    m_value =
        (static_cast<bool>(gen(std::integral_constant<Impl::simd_size_t, 9>())))
            ? m_value | 0x0200
            : m_value;
    m_value = (static_cast<bool>(
                  gen(std::integral_constant<Impl::simd_size_t, 10>())))
                  ? m_value | 0x0400
                  : m_value;
    m_value = (static_cast<bool>(
                  gen(std::integral_constant<Impl::simd_size_t, 11>())))
                  ? m_value | 0x0800
                  : m_value;
    m_value = (static_cast<bool>(
                  gen(std::integral_constant<Impl::simd_size_t, 12>())))
                  ? m_value | 0x1000
                  : m_value;
    m_value = (static_cast<bool>(
                  gen(std::integral_constant<Impl::simd_size_t, 13>())))
                  ? m_value | 0x2000
                  : m_value;
    m_value = (static_cast<bool>(
                  gen(std::integral_constant<Impl::simd_size_t, 14>())))
                  ? m_value | 0x4000
                  : m_value;
    m_value = (static_cast<bool>(
                  gen(std::integral_constant<Impl::simd_size_t, 15>())))
                  ? m_value | 0x8000
                  : m_value;
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION value_type
  operator[](Impl::simd_size_t i) const {
    auto const bit_mask = __mmask16(std::int32_t(1 << i));
    return (m_value & bit_mask) != 0;
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd_mask
  operator!() const noexcept {
    return operator~();
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd_mask
  operator~() const noexcept {
    return basic_simd_mask(_knot_mask16(m_value));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit operator __mmask16()
      const noexcept {
    return m_value;
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd_mask operator&&(
      basic_simd_mask const& lhs, basic_simd_mask const& rhs) noexcept {
    return lhs & rhs;
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd_mask operator||(
      basic_simd_mask const& lhs, basic_simd_mask const& rhs) noexcept {
    return lhs | rhs;
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd_mask operator&(
      basic_simd_mask const& lhs, basic_simd_mask const& rhs) noexcept {
    return basic_simd_mask(_kand_mask16(lhs.m_value, rhs.m_value));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd_mask operator|(
      basic_simd_mask const& lhs, basic_simd_mask const& rhs) noexcept {
    return basic_simd_mask(_kor_mask16(lhs.m_value, rhs.m_value));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd_mask operator^(
      basic_simd_mask const& lhs, basic_simd_mask const& rhs) noexcept {
    return basic_simd_mask(_kxor_mask16(lhs.m_value, rhs.m_value));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd_mask operator==(
      basic_simd_mask const& lhs, basic_simd_mask const& rhs) noexcept {
    return basic_simd_mask(lhs.m_value == rhs.m_value);
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd_mask operator!=(
      basic_simd_mask const& lhs, basic_simd_mask const& rhs) noexcept {
    return basic_simd_mask(lhs.m_value != rhs.m_value);
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd_mask impl_simd_select(
      basic_simd_mask const& mask, basic_simd_mask const& a,
      basic_simd_mask const& b) noexcept {
    return basic_simd_mask(_kor_mask16(_kand_mask16(mask.m_value, a.m_value),
                                       _kandn_mask16(mask.m_value, b.m_value)));
  }
};

template <>
class basic_simd<double, simd_abi::avx512_fixed_size<8>> {
  __m512d m_value;

 public:
  using value_type = double;
  using abi_type   = simd_abi::avx512_fixed_size<8>;
  using mask_type  = basic_simd_mask<value_type, abi_type>;

  static constexpr std::integral_constant<Impl::simd_size_t, 8> size{};

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd() noexcept = default;
  template <class U>
    requires std::convertible_to<U, value_type>
  // NOLINTNEXTLINE(bugprone-forwarding-reference-overload)
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd(U&& value) noexcept
      : m_value(_mm512_set1_pd(value_type(value))) {}
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      __m512d const& value_in) noexcept
      : m_value(value_in) {}
  template <typename U>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit(
      Impl::needs_explicit_conversion_v<U, value_type>)
      basic_simd(basic_simd<U, abi_type> const& other) noexcept
      : m_value(basic_simd([&](Impl::simd_size_t i) {
          return static_cast<value_type>(other[i]);
        })) {}
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd(
      basic_simd<float, abi_type> const& other) noexcept;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<std::int64_t, abi_type> const& other) noexcept;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<std::uint64_t, abi_type> const& other) noexcept;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<std::int32_t, abi_type> const& other) noexcept;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<std::uint32_t, abi_type> const& other) noexcept;
  template <class G>
    requires Impl::InvocableWithReturnType<
        G, value_type, std::integral_constant<Impl::simd_size_t, 0>>
  // NOLINTNEXTLINE(bugprone-forwarding-reference-overload)
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      G&& gen) noexcept
      : m_value(_mm512_setr_pd(
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 0>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 1>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 2>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 3>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 4>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 5>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 6>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 7>())))) {}
  template <typename... Flags>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      value_type const* ptr, simd_flags<Flags...> = {}) noexcept {
    if constexpr (std::is_same_v<simd_flags<Flags...>,
                                 simd_flags<simd_alignment_vector_aligned>>) {
      m_value = _mm512_load_pd(ptr);
    } else {
      m_value = _mm512_loadu_pd(ptr);
    }
  }
  template <typename... Flags>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      const value_type* ptr, mask_type const& mask,
      simd_flags<Flags...> = {}) noexcept {
    if constexpr (std::is_same_v<simd_flags<Flags...>,
                                 simd_flags<simd_alignment_vector_aligned>>) {
      m_value = _mm512_maskz_load_pd(static_cast<__mmask8>(mask), ptr);
    } else {
      m_value = _mm512_maskz_loadu_pd(static_cast<__mmask8>(mask), ptr);
    }
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION value_type
  operator[](Impl::simd_size_t i) const {
    auto index = _mm512_set1_epi32(i);
    auto tmp   = _mm512_permutexvar_pd(index, m_value);
    return _mm512_cvtsd_f64(tmp);
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd operator-() const noexcept {
    return basic_simd(_mm512_sub_pd(_mm512_set1_pd(0.0), m_value));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit operator __m512d()
      const noexcept {
    return m_value;
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator+(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm512_add_pd(static_cast<__m512d>(lhs), static_cast<__m512d>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator-(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm512_sub_pd(static_cast<__m512d>(lhs), static_cast<__m512d>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator*(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm512_mul_pd(static_cast<__m512d>(lhs), static_cast<__m512d>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator/(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm512_div_pd(static_cast<__m512d>(lhs), static_cast<__m512d>(rhs)));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator==(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmp_pd_mask(static_cast<__m512d>(lhs),
                                        static_cast<__m512d>(rhs), _CMP_EQ_OS));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator!=(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmp_pd_mask(
        static_cast<__m512d>(lhs), static_cast<__m512d>(rhs), _CMP_NEQ_OS));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator>=(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmp_pd_mask(static_cast<__m512d>(lhs),
                                        static_cast<__m512d>(rhs), _CMP_GE_OS));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator<=(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmp_pd_mask(static_cast<__m512d>(lhs),
                                        static_cast<__m512d>(rhs), _CMP_LE_OS));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator>(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmp_pd_mask(static_cast<__m512d>(lhs),
                                        static_cast<__m512d>(rhs), _CMP_GT_OS));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator<(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmp_pd_mask(static_cast<__m512d>(lhs),
                                        static_cast<__m512d>(rhs), _CMP_LT_OS));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd impl_simd_select(
      mask_type const& mask, basic_simd const& a,
      basic_simd const& b) noexcept {
    return basic_simd(_mm512_mask_blend_pd(static_cast<__mmask8>(mask),
                                           b.m_value, a.m_value));
  }
};

}  // namespace Experimental

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
copysign(Experimental::basic_simd<
             double, Experimental::simd_abi::avx512_fixed_size<8>> const& a,
         Experimental::basic_simd<
             double, Experimental::simd_abi::avx512_fixed_size<8>> const& b) {
  static const __m512i sign_mask =
      reinterpret_cast<__m512i>(static_cast<__m512d>(
          Experimental::basic_simd<
              double, Experimental::simd_abi::avx512_fixed_size<8>>(-0.0)));
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      reinterpret_cast<__m512d>(_mm512_xor_epi64(
          _mm512_andnot_epi64(
              sign_mask, reinterpret_cast<__m512i>(static_cast<__m512d>(a))),
          _mm512_and_epi64(
              sign_mask, reinterpret_cast<__m512i>(static_cast<__m512d>(b))))));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
abs(Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  __m512d const rhs = static_cast<__m512d>(a);
#if defined(KOKKOS_COMPILER_GNU) && (KOKKOS_COMPILER_GNU < 830)
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      (__m512d)_mm512_and_epi64((__m512i)rhs,
                                _mm512_set1_epi64(0x7fffffffffffffffLL)));
#else
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_abs_pd(rhs));
#endif
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
floor(Experimental::basic_simd<
      double, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  __m512d const val = static_cast<__m512d>(a);
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_roundscale_pd(val, _MM_FROUND_TO_NEG_INF));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
ceil(Experimental::basic_simd<
     double, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  __m512d const val = static_cast<__m512d>(a);
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_roundscale_pd(val, _MM_FROUND_TO_POS_INF));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
round(Experimental::basic_simd<
      double, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  __m512d const val = static_cast<__m512d>(a);
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_roundscale_pd(val, _MM_FROUND_TO_NEAREST_INT));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
trunc(Experimental::basic_simd<
      double, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  __m512d const val = static_cast<__m512d>(a);
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_roundscale_pd(val, _MM_FROUND_TO_ZERO));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
sqrt(Experimental::basic_simd<
     double, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_sqrt_pd(static_cast<__m512d>(a)));
}

#ifdef KOKKOS_HAVE_INTEL_SVML

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
cbrt(Experimental::basic_simd<
     double, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_cbrt_pd(static_cast<__m512d>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
exp(Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_exp_pd(static_cast<__m512d>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
exp2(Experimental::basic_simd<
     double, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_exp2_pd(static_cast<__m512d>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
log(Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_log_pd(static_cast<__m512d>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
log2(Experimental::basic_simd<
     double, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_log2_pd(static_cast<__m512d>(a)));
}

#else

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
exp(Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  __m512d const v = static_cast<__m512d>(a);
  // Clamp domain to [-746, 710]: below -1075*ln(2) (~-745.133), exp(v) <
  // 2^-1075 rounds to +0; above 1024*ln(2) (~709.783), exp(v) > DBL_MAX
  // overflows to +Inf. v is passed second so NaN lanes propagate through
  // min/max, roundscale, and scalef without extra masking.
  __m512d const lo = _mm512_set1_pd(-746.0);
  __m512d const hi = _mm512_set1_pd(710.0);
  __m512d const xc = _mm512_min_pd(hi, _mm512_max_pd(lo, v));

  // Cody-Waite range reduction: xc = k * ln(2) + r, |r| <= ln(2)/2 (~0.3466).
  // ln2_hi holds the top 32 significant bits of ln(2) (21 trailing zero bits),
  // so k * ln2_hi is exact in binary64 for |k| <= 2^21; ln2_lo = ln(2) - ln2_hi
  // leaves residual < 1.4e-27 (< 2e-11 ULP across |k| <= 1076).
  __m512d const inv_ln2 = _mm512_set1_pd(0x1.71547652b82fep+0);
  __m512d const ln2_hi  = _mm512_set1_pd(0x1.62e42ffp-1);
  __m512d const ln2_lo  = _mm512_set1_pd(-0x1.718432a1b0e26p-35);

  __m512d const kf =
      _mm512_roundscale_pd(_mm512_mul_pd(xc, inv_ln2),
                           (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  __m512d const r =
      _mm512_fnmadd_pd(kf, ln2_lo, _mm512_fnmadd_pd(kf, ln2_hi, xc));
  __m512d const r2 = _mm512_mul_pd(r, r);
  __m512d const r4 = _mm512_mul_pd(r2, r2);

  // Degree-12 Remez minimax polynomial for (exp(r) - 1 - r) / r^2 on
  // [-ln(2)/2, ln(2)/2] minimizing relative error vs exp(r).
  // Max relative approximation error with binary64 coeffs: 7.16e-19 (0.0065
  // ULP).
  __m512d const c2  = _mm512_set1_pd(0x1p-1);
  __m512d const c3  = _mm512_set1_pd(0x1.555555555555bp-3);
  __m512d const c4  = _mm512_set1_pd(0x1.5555555555503p-5);
  __m512d const c5  = _mm512_set1_pd(0x1.111111110ec65p-7);
  __m512d const c6  = _mm512_set1_pd(0x1.6c16c16c30439p-10);
  __m512d const c7  = _mm512_set1_pd(0x1.a01a01b37b43bp-13);
  __m512d const c8  = _mm512_set1_pd(0x1.a01a01369f9a2p-16);
  __m512d const c9  = _mm512_set1_pd(0x1.71ddf02859008p-19);
  __m512d const c10 = _mm512_set1_pd(0x1.27e5b4337b3a6p-22);
  __m512d const c11 = _mm512_set1_pd(0x1.af6bda7b8afd2p-26);
  __m512d const c12 = _mm512_set1_pd(0x1.1e3d35f4ae3adp-29);

  __m512d const p23   = _mm512_fmadd_pd(c3, r, c2);
  __m512d const p45   = _mm512_fmadd_pd(c5, r, c4);
  __m512d const p67   = _mm512_fmadd_pd(c7, r, c6);
  __m512d const p89   = _mm512_fmadd_pd(c9, r, c8);
  __m512d const p1011 = _mm512_fmadd_pd(c11, r, c10);
  __m512d const q_lo  = _mm512_fmadd_pd(p45, r2, p23);
  __m512d const q_mid = _mm512_fmadd_pd(p89, r2, p67);
  __m512d const q_hi  = _mm512_fmadd_pd(c12, r2, p1011);
  __m512d const q = _mm512_fmadd_pd(_mm512_fmadd_pd(q_hi, r4, q_mid), r4, q_lo);

  // Evaluate r + q*r^2 before adding 1.0 so negative r retains full precision
  // prior to the final addition, preserving strict monotonicity.
  __m512d const poly =
      _mm512_add_pd(_mm512_fmadd_pd(q, r2, r), _mm512_set1_pd(1.0));

  // Hardware scaling by 2^kf handles normals, subnormals, underflow to +0, and
  // overflow to +Inf with exact IEEE-754 rounding (<= 1 ULP).
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_scalef_pd(poly, kf));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
exp2(Experimental::basic_simd<
     double, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  __m512d const v = static_cast<__m512d>(a);
  // Clamp domain to [-1076, 1025]: below -1075, 2^v rounds to +0; at/above
  // 1024, 2^v overflows to +Inf. v is passed second so NaN lanes propagate.
  __m512d const lo = _mm512_set1_pd(-1076.0);
  __m512d const hi = _mm512_set1_pd(1025.0);
  __m512d const xc = _mm512_min_pd(hi, _mm512_max_pd(lo, v));

  // Exact range reduction: xc = k + r with |r| <= 0.5; integer inputs yield
  // r == 0 and bit-exact 2^k.
  __m512d const kf =
      _mm512_roundscale_pd(xc, (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  __m512d const r  = _mm512_sub_pd(xc, kf);
  __m512d const r2 = _mm512_mul_pd(r, r);
  __m512d const r4 = _mm512_mul_pd(r2, r2);

  // Degree-12 Remez minimax polynomial for (2^r - 1 - ln(2)*r) / r^2 on
  // [-0.5, 0.5] with double-double linear term (c1_hi + c1_lo) * r.
  // Max relative approximation error with binary64 coeffs: 2.13e-18 (0.019
  // ULP).
  __m512d const c1_hi = _mm512_set1_pd(0x1.62e42fefa39efp-1);
  __m512d const c1_lo = _mm512_set1_pd(0x1.abc9e3b39803fp-56);
  __m512d const c2    = _mm512_set1_pd(0x1.ebfbdff82c58fp-3);
  __m512d const c3    = _mm512_set1_pd(0x1.c6b08d704a0c8p-5);
  __m512d const c4    = _mm512_set1_pd(0x1.3b2ab6fba4e2bp-7);
  __m512d const c5    = _mm512_set1_pd(0x1.5d87fe78a384p-10);
  __m512d const c6    = _mm512_set1_pd(0x1.430912f8831a5p-13);
  __m512d const c7    = _mm512_set1_pd(0x1.ffcbfc70614c9p-17);
  __m512d const c8    = _mm512_set1_pd(0x1.62c021e06f683p-20);
  __m512d const c9    = _mm512_set1_pd(0x1.b524e58e435cbp-24);
  __m512d const c10   = _mm512_set1_pd(0x1.e4d08006742bp-28);
  __m512d const c11   = _mm512_set1_pd(0x1.e9f60ce18cc0bp-32);
  __m512d const c12   = _mm512_set1_pd(0x1.c2a7c0a3459edp-36);

  __m512d const p23   = _mm512_fmadd_pd(c3, r, c2);
  __m512d const p45   = _mm512_fmadd_pd(c5, r, c4);
  __m512d const p67   = _mm512_fmadd_pd(c7, r, c6);
  __m512d const p89   = _mm512_fmadd_pd(c9, r, c8);
  __m512d const p1011 = _mm512_fmadd_pd(c11, r, c10);
  __m512d const q_lo  = _mm512_fmadd_pd(p45, r2, p23);
  __m512d const q_mid = _mm512_fmadd_pd(p89, r2, p67);
  __m512d const q_hi  = _mm512_fmadd_pd(c12, r2, p1011);
  __m512d const q = _mm512_fmadd_pd(_mm512_fmadd_pd(q_hi, r4, q_mid), r4, q_lo);

  __m512d const rem = _mm512_fmadd_pd(r, c1_lo, _mm512_mul_pd(q, r2));
  __m512d const poly =
      _mm512_add_pd(_mm512_fmadd_pd(r, c1_hi, rem), _mm512_set1_pd(1.0));
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_scalef_pd(poly, kf));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
log(Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  __m512d const v    = static_cast<__m512d>(a);
  __m512d const zero = _mm512_setzero_pd();
  __m512d const one  = _mm512_set1_pd(1.0);
  __m512d const inf  = _mm512_set1_pd(std::numeric_limits<double>::infinity());
  __m512d const ninf = _mm512_set1_pd(-std::numeric_limits<double>::infinity());
  __m512d const qnan = _mm512_set1_pd(std::numeric_limits<double>::quiet_NaN());

  // Hardware mantissa/exponent split handles positive normals and subnormals
  // natively without branches. _MM_MANT_NORM_p75_1p5 maps [1.5, 2) to [0.75, 1)
  // by halving, so increment e whenever m < 1.0 to preserve v = m * 2^e.
  __m512d const m =
      _mm512_getmant_pd(v, _MM_MANT_NORM_p75_1p5, _MM_MANT_SIGN_zero);
  __m512d e             = _mm512_getexp_pd(v);
  __mmask8 const lt_one = _mm512_cmp_pd_mask(m, one, _CMP_LT_OQ);
  e                     = _mm512_mask_add_pd(e, lt_one, e, one);

  // f = m - 1 in [-0.25, 0.5) is exact by Sterbenz's lemma; s = f / (m + 1)
  // lies in [-1/7, 0.2] so s^2 <= 0.04 and ln(m) = f + s * (s^2 * P(s^2) - f).
  __m512d const f  = _mm512_sub_pd(m, one);
  __m512d const s  = _mm512_div_pd(f, _mm512_add_pd(m, one));
  __m512d const s2 = _mm512_mul_pd(s, s);
  __m512d const s4 = _mm512_mul_pd(s2, s2);
  __m512d const s8 = _mm512_mul_pd(s4, s4);

  // Degree-7 Remez minimax polynomial in s^2 (odd degree 17 in s) for
  // (ln((1 + s) / (1 - s)) - 2*s) / s^3 on s^2 in [0, 0.04].
  // Max relative approximation error with binary64 coeffs: 4.22e-19 (0.0038
  // ULP).
  __m512d const c3  = _mm512_set1_pd(0x1.555555555554fp-1);
  __m512d const c5  = _mm512_set1_pd(0x1.999999999c0ccp-2);
  __m512d const c7  = _mm512_set1_pd(0x1.24924921ee4c7p-2);
  __m512d const c9  = _mm512_set1_pd(0x1.c71c74870d96ap-3);
  __m512d const c11 = _mm512_set1_pd(0x1.745c4cdd0af13p-3);
  __m512d const c13 = _mm512_set1_pd(0x1.3b358028eb307p-3);
  __m512d const c15 = _mm512_set1_pd(0x1.0dcfc7395acadp-3);
  __m512d const c17 = _mm512_set1_pd(0x1.1b65800716fa9p-3);

  __m512d const p01 = _mm512_fmadd_pd(c5, s2, c3);
  __m512d const p23 = _mm512_fmadd_pd(c9, s2, c7);
  __m512d const p45 = _mm512_fmadd_pd(c13, s2, c11);
  __m512d const p67 = _mm512_fmadd_pd(c17, s2, c15);
  __m512d const lo  = _mm512_fmadd_pd(p23, s4, p01);
  __m512d const hi  = _mm512_fmadd_pd(p67, s4, p45);
  __m512d const p   = _mm512_fmadd_pd(hi, s8, lo);

  // FastTwoSum(e * ln2_hi, f) is exact for all integer e and f in [-0.25, 0.5]
  // because |e * ln2_hi| >= ln2_hi > 0.5 >= |f| for e != 0 and t_lo == 0 for
  // e == 0, keeping total error <= 1 ULP and strictly monotonic everywhere.
  __m512d const ln2_hi = _mm512_set1_pd(0x1.62e42ffp-1);
  __m512d const ln2_lo = _mm512_set1_pd(-0x1.718432a1b0e26p-35);
  __m512d const eh     = _mm512_mul_pd(e, ln2_hi);
  __m512d const t_hi   = _mm512_add_pd(eh, f);
  __m512d const t_lo   = _mm512_sub_pd(f, _mm512_sub_pd(t_hi, eh));
  __m512d const corr =
      _mm512_fmadd_pd(s, _mm512_fmsub_pd(s2, p, f), _mm512_mul_pd(e, ln2_lo));
  __m512d res = _mm512_add_pd(t_hi, _mm512_add_pd(t_lo, corr));

  // IEEE-754 special values: log(+-0) = -Inf, log(+Inf) = +Inf,
  // log(v < 0 or NaN) = qNaN (_CMP_NGE_UQ matches strictly negative and NaN).
  __mmask8 const is_zero = _mm512_cmp_pd_mask(v, zero, _CMP_EQ_OQ);
  __mmask8 const is_inf  = _mm512_cmp_pd_mask(v, inf, _CMP_EQ_OQ);
  __mmask8 const is_bad  = _mm512_cmp_pd_mask(v, zero, _CMP_NGE_UQ);
  res                    = _mm512_mask_mov_pd(res, is_zero, ninf);
  res                    = _mm512_mask_mov_pd(res, is_inf, inf);
  res                    = _mm512_mask_mov_pd(res, is_bad, qnan);
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      res);
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
log2(Experimental::basic_simd<
     double, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  __m512d const v    = static_cast<__m512d>(a);
  __m512d const zero = _mm512_setzero_pd();
  __m512d const one  = _mm512_set1_pd(1.0);
  __m512d const inf  = _mm512_set1_pd(std::numeric_limits<double>::infinity());
  __m512d const ninf = _mm512_set1_pd(-std::numeric_limits<double>::infinity());
  __m512d const qnan = _mm512_set1_pd(std::numeric_limits<double>::quiet_NaN());

  __m512d const m =
      _mm512_getmant_pd(v, _MM_MANT_NORM_p75_1p5, _MM_MANT_SIGN_zero);
  __m512d e             = _mm512_getexp_pd(v);
  __mmask8 const lt_one = _mm512_cmp_pd_mask(m, one, _CMP_LT_OQ);
  e                     = _mm512_mask_add_pd(e, lt_one, e, one);

  __m512d const f  = _mm512_sub_pd(m, one);
  __m512d const s  = _mm512_div_pd(f, _mm512_add_pd(m, one));
  __m512d const s2 = _mm512_mul_pd(s, s);
  __m512d const s4 = _mm512_mul_pd(s2, s2);
  __m512d const s8 = _mm512_mul_pd(s4, s4);

  __m512d const c3  = _mm512_set1_pd(0x1.555555555554fp-1);
  __m512d const c5  = _mm512_set1_pd(0x1.999999999c0ccp-2);
  __m512d const c7  = _mm512_set1_pd(0x1.24924921ee4c7p-2);
  __m512d const c9  = _mm512_set1_pd(0x1.c71c74870d96ap-3);
  __m512d const c11 = _mm512_set1_pd(0x1.745c4cdd0af13p-3);
  __m512d const c13 = _mm512_set1_pd(0x1.3b358028eb307p-3);
  __m512d const c15 = _mm512_set1_pd(0x1.0dcfc7395acadp-3);
  __m512d const c17 = _mm512_set1_pd(0x1.1b65800716fa9p-3);

  __m512d const p01 = _mm512_fmadd_pd(c5, s2, c3);
  __m512d const p23 = _mm512_fmadd_pd(c9, s2, c7);
  __m512d const p45 = _mm512_fmadd_pd(c13, s2, c11);
  __m512d const p67 = _mm512_fmadd_pd(c17, s2, c15);
  __m512d const lo  = _mm512_fmadd_pd(p23, s4, p01);
  __m512d const hi  = _mm512_fmadd_pd(p67, s4, p45);
  __m512d const p   = _mm512_fmadd_pd(hi, s8, lo);

  // Double-double scaling of ln(m) by 1/ln(2), then exact FastTwoSum with e
  // (|e| >= 1 > 0.722 >= |f_hi| for e != 0; bit-exact for powers of 2).
  __m512d const inv_ln2_hi = _mm512_set1_pd(0x1.71547652b82fep+0);
  __m512d const inv_ln2_lo = _mm512_set1_pd(0x1.777d0ffda0d24p-56);
  __m512d const c          = _mm512_mul_pd(s, _mm512_fmsub_pd(s2, p, f));
  __m512d const f_hi       = _mm512_mul_pd(inv_ln2_hi, f);
  __m512d const f_lo       = _mm512_add_pd(
      _mm512_fmsub_pd(inv_ln2_hi, f, f_hi),
      _mm512_fmadd_pd(inv_ln2_lo, f, _mm512_mul_pd(inv_ln2_hi, c)));

  __m512d const t_hi = _mm512_add_pd(e, f_hi);
  __m512d const t_lo = _mm512_sub_pd(f_hi, _mm512_sub_pd(t_hi, e));
  __m512d res        = _mm512_add_pd(t_hi, _mm512_add_pd(t_lo, f_lo));

  __mmask8 const is_zero = _mm512_cmp_pd_mask(v, zero, _CMP_EQ_OQ);
  __mmask8 const is_inf  = _mm512_cmp_pd_mask(v, inf, _CMP_EQ_OQ);
  __mmask8 const is_bad  = _mm512_cmp_pd_mask(v, zero, _CMP_NGE_UQ);
  res                    = _mm512_mask_mov_pd(res, is_zero, ninf);
  res                    = _mm512_mask_mov_pd(res, is_inf, inf);
  res                    = _mm512_mask_mov_pd(res, is_bad, qnan);
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      res);
}

#endif

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
tanh(Experimental::basic_simd<
     double, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  __m512d const v = static_cast<__m512d>(a);
  // Odd symmetry: tanh(v) = copysign(tanh(|v|), v), preserving exact sign of
  // +-0. Pure AVX-512F integer bit ops avoid requiring AVX-512DQ.
  __m512i const sign_mask =
      _mm512_set1_epi64(static_cast<long long>(0x8000000000000000ull));
  // At/above 0x1.30fc1931f09cap+4 (~19.061547465398498), 1 - tanh(|v|) <=
  // 0.5*ulp(1.0), so binary64 tanh(|v|) saturates exactly to 1.0 (incl. +-Inf).
  __m512d const sat_thresh = _mm512_set1_pd(0x1.30fc1931f09cap+4);
  __m512d const small_cut  = _mm512_set1_pd(1.0);
  __m512d const one        = _mm512_set1_pd(1.0);
  __m512d const two        = _mm512_set1_pd(2.0);

  __m512i const v_bits = _mm512_castpd_si512(v);
  __m512i const sign   = _mm512_and_si512(v_bits, sign_mask);
  __m512d const ax =
      _mm512_castsi512_pd(_mm512_andnot_si512(sign_mask, v_bits));

  __mmask8 const is_sat = _mm512_cmp_pd_mask(ax, sat_thresh, _CMP_GE_OQ);
  __mmask8 const is_sml = _mm512_cmp_pd_mask(ax, small_cut, _CMP_LT_OQ);
  // Pass ax second so NaN lanes propagate naturally to the final result.
  __m512d const axc = _mm512_min_pd(_mm512_set1_pd(20.0), ax);

  // Large branch (1.0 <= |v| < sat_thresh): u = exp(2*|v|) via Cody-Waite
  // range reduction, degree-12 Remez polynomial, and _mm512_scalef_pd; then
  // tanh(|v|) = 1 - 2 / (u + 1), sharing a single hardware division with the
  // small branch.
  __m512d const z           = _mm512_add_pd(axc, axc);
  __m512d const two_inv_ln2 = _mm512_set1_pd(0x1.71547652b82fep+1);
  __m512d const ln2_hi      = _mm512_set1_pd(0x1.62e42ffp-1);
  __m512d const ln2_lo      = _mm512_set1_pd(-0x1.718432a1b0e26p-35);

  __m512d const kf =
      _mm512_roundscale_pd(_mm512_mul_pd(axc, two_inv_ln2),
                           (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  __m512d const r =
      _mm512_fnmadd_pd(kf, ln2_lo, _mm512_fnmadd_pd(kf, ln2_hi, z));
  __m512d const r2 = _mm512_mul_pd(r, r);
  __m512d const r4 = _mm512_mul_pd(r2, r2);

  __m512d const e2  = _mm512_set1_pd(0x1p-1);
  __m512d const e3  = _mm512_set1_pd(0x1.555555555555bp-3);
  __m512d const e4  = _mm512_set1_pd(0x1.5555555555503p-5);
  __m512d const e5  = _mm512_set1_pd(0x1.111111110ec65p-7);
  __m512d const e6  = _mm512_set1_pd(0x1.6c16c16c30439p-10);
  __m512d const e7  = _mm512_set1_pd(0x1.a01a01b37b43bp-13);
  __m512d const e8  = _mm512_set1_pd(0x1.a01a01369f9a2p-16);
  __m512d const e9  = _mm512_set1_pd(0x1.71ddf02859008p-19);
  __m512d const e10 = _mm512_set1_pd(0x1.27e5b4337b3a6p-22);
  __m512d const e11 = _mm512_set1_pd(0x1.af6bda7b8afd2p-26);
  __m512d const e12 = _mm512_set1_pd(0x1.1e3d35f4ae3adp-29);

  __m512d const ep23   = _mm512_fmadd_pd(e3, r, e2);
  __m512d const ep45   = _mm512_fmadd_pd(e5, r, e4);
  __m512d const ep67   = _mm512_fmadd_pd(e7, r, e6);
  __m512d const ep89   = _mm512_fmadd_pd(e9, r, e8);
  __m512d const ep1011 = _mm512_fmadd_pd(e11, r, e10);
  __m512d const eq_lo  = _mm512_fmadd_pd(ep45, r2, ep23);
  __m512d const eq_mid = _mm512_fmadd_pd(ep89, r2, ep67);
  __m512d const eq_hi  = _mm512_fmadd_pd(e12, r2, ep1011);
  __m512d const eq =
      _mm512_fmadd_pd(_mm512_fmadd_pd(eq_hi, r4, eq_mid), r4, eq_lo);
  __m512d const epoly = _mm512_add_pd(_mm512_fmadd_pd(eq, r2, r), one);
  __m512d const u     = _mm512_scalef_pd(epoly, kf);
  __m512d const d_lrg = _mm512_add_pd(u, one);

  // Small branch (|v| < 1.0): Pade [4/4] rational approximation for
  // (x - tanh(x)) / x^3 on [0, 1.0]: tanh(x) = x - (x^3 * P(x^2)) / Q(x^2).
  // Max relative approximation error with binary64 coeffs: 1.67e-17 (0.15 ULP).
  __m512d const x2 = _mm512_mul_pd(axc, axc);
  __m512d const x4 = _mm512_mul_pd(x2, x2);
  __m512d const x3 = _mm512_mul_pd(axc, x2);

  __m512d const p0 = _mm512_set1_pd(0x1.5555555555555p-2);
  __m512d const p1 = _mm512_set1_pd(0x1.8c06c96818c07p-6);
  __m512d const p2 = _mm512_set1_pd(0x1.b2e8eed5f1046p-12);
  __m512d const p3 = _mm512_set1_pd(0x1.d508b0b0ce014p-20);
  __m512d const p4 = _mm512_set1_pd(0x1.2a8c8d9673c52p-35);

  __m512d const q1 = _mm512_set1_pd(0x1.e3dadf5d1e3dbp-2);
  __m512d const q2 = _mm512_set1_pd(0x1.d0691cc2efd96p-6);
  __m512d const q3 = _mm512_set1_pd(0x1.d752fb8dab02cp-12);
  __m512d const q4 = _mm512_set1_pd(0x1.e2905353717c6p-20);

  __m512d const pv =
      _mm512_fmadd_pd(_mm512_fmadd_pd(p4, x4, _mm512_fmadd_pd(p3, x2, p2)), x4,
                      _mm512_fmadd_pd(p1, x2, p0));
  __m512d const qv =
      _mm512_fmadd_pd(_mm512_fmadd_pd(q4, x4, _mm512_fmadd_pd(q3, x2, q2)), x4,
                      _mm512_fmadd_pd(q1, x2, one));
  __m512d const n_sml = _mm512_mul_pd(x3, pv);

  __m512d const base = _mm512_mask_blend_pd(is_sml, one, axc);
  __m512d const num  = _mm512_mask_blend_pd(is_sml, two, n_sml);
  __m512d const den  = _mm512_mask_blend_pd(is_sml, d_lrg, qv);
  __m512d res        = _mm512_sub_pd(base, _mm512_div_pd(num, den));

  res = _mm512_mask_blend_pd(is_sat, res, one);
  res = _mm512_castsi512_pd(_mm512_or_si512(_mm512_castpd_si512(res), sign));
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      res);
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
hypot(Experimental::basic_simd<
          double, Experimental::simd_abi::avx512_fixed_size<8>> const& a,
      Experimental::basic_simd<
          double, Experimental::simd_abi::avx512_fixed_size<8>> const& b) {
  __m512d const lhs = static_cast<__m512d>(a);
  __m512d const rhs = static_cast<__m512d>(b);
  __m512d const ax  = _mm512_abs_pd(lhs);
  __m512d const ay  = _mm512_abs_pd(rhs);
  // Reverse operand order in min so any NaN in either operand propagates into
  // (mx, mn) and therefore into s (forcing the cold fallback). For non-NaN
  // lanes, mx = max(|a|, |b|) and mn = min(|a|, |b|), making s = mx^2 + mn^2
  // bit-exact commutative and keeping the dominant square unrounded in the FMA.
  __m512d const mx = _mm512_max_pd(ax, ay);
  __m512d const mn = _mm512_min_pd(ay, ax);
  __m512d const s  = _mm512_fmadd_pd(mx, mx, _mm512_mul_pd(mn, mn));

  // Fast path: when every lane has s = mx^2 + mn^2 in [2^-900, 2^900]
  // (binary64 bits [0x07b0000000000000, 0x7830000000000000]), all operands are
  // finite, overflow-free, and normal-scaled. Hardware _mm512_sqrt_pd yields
  // <= 1 ULP, exact hypot(x, +-0) == |x|, and hypot(x, y) >= max(|x|, |y|).
  __m512i const s_bits  = _mm512_castpd_si512(s);
  __m512i const lo_bits = _mm512_set1_epi64(0x07b0000000000000LL);
  __m512i const span    = _mm512_set1_epi64(0x7080000000000000LL);
  __mmask8 const bad =
      _mm512_cmpgt_epu64_mask(_mm512_sub_epi64(s_bits, lo_bits), span);
  if (bad == 0) [[likely]] {
    return Experimental::basic_simd<
        double, Experimental::simd_abi::avx512_fixed_size<8>>(
        _mm512_sqrt_pd(s));
  } else [[unlikely]] {
    // Cold fallback for zeros, subnormals, huge values, +-Inf, and NaN:
    // exact power-of-2 scaling (2^+-600) preserves <= 1 ULP accuracy, exact
    // hypot(x, +-0) == |x|, hypot(x, y) >= max(|x|, |y|), and IEEE-754
    // hypot(+-Inf, NaN) == +Inf with canonical qNaN on unordered lanes.
    __m512d const one = _mm512_set1_pd(1.0);
    __m512d const inf = _mm512_set1_pd(std::numeric_limits<double>::infinity());
    __m512d const qnan =
        _mm512_set1_pd(std::numeric_limits<double>::quiet_NaN());

    __mmask8 const is_big =
        _mm512_cmp_pd_mask(mx, _mm512_set1_pd(0x1p+450), _CMP_GT_OQ);
    __mmask8 const is_sml =
        _mm512_cmp_pd_mask(mx, _mm512_set1_pd(0x1p-450), _CMP_LT_OQ);
    __m512d scale_in =
        _mm512_mask_blend_pd(is_big, one, _mm512_set1_pd(0x1p-600));
    __m512d scale_out =
        _mm512_mask_blend_pd(is_big, one, _mm512_set1_pd(0x1p+600));
    scale_in = _mm512_mask_blend_pd(is_sml, scale_in, _mm512_set1_pd(0x1p+600));
    scale_out =
        _mm512_mask_blend_pd(is_sml, scale_out, _mm512_set1_pd(0x1p-600));

    __m512d const mxs = _mm512_mul_pd(mx, scale_in);
    __m512d const mns = _mm512_mul_pd(mn, scale_in);
    __m512d res       = _mm512_mul_pd(
        _mm512_sqrt_pd(_mm512_fmadd_pd(mxs, mxs, _mm512_mul_pd(mns, mns))),
        scale_out);

    __mmask8 const is_unord = _mm512_cmp_pd_mask(ax, ay, _CMP_UNORD_Q);
    res                     = _mm512_mask_blend_pd(is_unord, res, qnan);

    __mmask8 const is_inf = _mm512_cmp_pd_mask(ax, inf, _CMP_EQ_OQ) |
                            _mm512_cmp_pd_mask(ay, inf, _CMP_EQ_OQ);
    return Experimental::basic_simd<
        double, Experimental::simd_abi::avx512_fixed_size<8>>(
        _mm512_mask_blend_pd(is_inf, res, inf));
  }
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
fma(Experimental::basic_simd<
        double, Experimental::simd_abi::avx512_fixed_size<8>> const& a,
    Experimental::basic_simd<
        double, Experimental::simd_abi::avx512_fixed_size<8>> const& b,
    Experimental::basic_simd<
        double, Experimental::simd_abi::avx512_fixed_size<8>> const& c) {
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_fmadd_pd(static_cast<__m512d>(a), static_cast<__m512d>(b),
                      static_cast<__m512d>(c)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
max(Experimental::basic_simd<
        double, Experimental::simd_abi::avx512_fixed_size<8>> const& a,
    Experimental::basic_simd<
        double, Experimental::simd_abi::avx512_fixed_size<8>> const& b) {
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_max_pd(static_cast<__m512d>(a), static_cast<__m512d>(b)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
min(Experimental::basic_simd<
        double, Experimental::simd_abi::avx512_fixed_size<8>> const& a,
    Experimental::basic_simd<
        double, Experimental::simd_abi::avx512_fixed_size<8>> const& b) {
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_min_pd(static_cast<__m512d>(a), static_cast<__m512d>(b)));
}

namespace Experimental {

template <typename SimdType, typename... Flags>
  requires std::same_as<typename SimdType::abi_type,
                        simd_abi::avx512_fixed_size<8>>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
    basic_simd<double, simd_abi::avx512_fixed_size<8>>
    simd_unchecked_load(const double* ptr,
                        simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<double, simd_abi::avx512_fixed_size<8>>(ptr, flag);
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
    basic_simd<double, simd_abi::avx512_fixed_size<8>>
    simd_unchecked_load(
        const double* ptr,
        basic_simd_mask<double, simd_abi::avx512_fixed_size<8>> const& mask,
        simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<double, simd_abi::avx512_fixed_size<8>>(ptr, mask, flag);
}

template <typename SimdType, typename... Flags>
  requires std::same_as<typename SimdType::abi_type,
                        simd_abi::avx512_fixed_size<8>>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
    basic_simd<double, simd_abi::avx512_fixed_size<8>>
    simd_unchecked_load(
        const double* ptr,
        basic_simd_mask<double, simd_abi::avx512_fixed_size<8>> const& mask,
        simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<double, simd_abi::avx512_fixed_size<8>>(ptr, mask, flag);
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
    basic_simd<double, simd_abi::avx512_fixed_size<8>>
    simd_partial_load(
        const double* ptr,
        basic_simd_mask<double, simd_abi::avx512_fixed_size<8>> const& mask,
        simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<double, simd_abi::avx512_fixed_size<8>>(ptr, mask, flag);
}

template <typename SimdType, typename... Flags>
  requires std::same_as<typename SimdType::abi_type,
                        simd_abi::avx512_fixed_size<8>>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
    basic_simd<double, simd_abi::avx512_fixed_size<8>>
    simd_partial_load(
        const double* ptr,
        basic_simd_mask<double, simd_abi::avx512_fixed_size<8>> const& mask,
        simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<double, simd_abi::avx512_fixed_size<8>>(ptr, mask, flag);
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION void simd_unchecked_store(
    basic_simd<double, simd_abi::avx512_fixed_size<8>> const& simd, double* ptr,
    simd_flags<Flags...> = simd_flag_default) {
  if constexpr (std::is_same_v<simd_flags<Flags...>,
                               simd_flags<simd_alignment_vector_aligned>>) {
    _mm512_store_pd(ptr, static_cast<__m512d>(simd));
  } else {
    _mm512_storeu_pd(ptr, static_cast<__m512d>(simd));
  }
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION void simd_unchecked_store(
    basic_simd<double, simd_abi::avx512_fixed_size<8>> const& simd, double* ptr,
    basic_simd_mask<double, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> = simd_flag_default) {
  if constexpr (std::is_same_v<simd_flags<Flags...>,
                               simd_flags<simd_alignment_vector_aligned>>) {
    _mm512_mask_store_pd(ptr, static_cast<__mmask8>(mask),
                         static_cast<__m512d>(simd));
  } else {
    _mm512_mask_storeu_pd(ptr, static_cast<__mmask8>(mask),
                          static_cast<__m512d>(simd));
  }
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION void simd_partial_store(
    basic_simd<double, simd_abi::avx512_fixed_size<8>> const& simd, double* ptr,
    basic_simd_mask<double, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> = simd_flag_default) {
  if constexpr (std::is_same_v<simd_flags<Flags...>,
                               simd_flags<simd_alignment_vector_aligned>>) {
    _mm512_mask_store_pd(ptr, static_cast<__mmask8>(mask),
                         static_cast<__m512d>(simd));
  } else {
    _mm512_mask_storeu_pd(ptr, static_cast<__mmask8>(mask),
                          static_cast<__m512d>(simd));
  }
}

#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_5
KOKKOS_DEPRECATED_WITH_COMMENT("Use select instead.")
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<double, simd_abi::avx512_fixed_size<8>> condition(
    basic_simd_mask<double, simd_abi::avx512_fixed_size<8>> const& a,
    basic_simd<double, simd_abi::avx512_fixed_size<8>> const& b,
    basic_simd<double, simd_abi::avx512_fixed_size<8>> const& c) {
  return basic_simd<double, simd_abi::avx512_fixed_size<8>>(
      _mm512_mask_blend_pd(static_cast<__mmask8>(a), static_cast<__m512d>(c),
                           static_cast<__m512d>(b)));
}
#endif

template <>
class basic_simd<float, simd_abi::avx512_fixed_size<8>> {
  __m256 m_value;

 public:
  using value_type = float;
  using abi_type   = simd_abi::avx512_fixed_size<8>;
  using mask_type  = basic_simd_mask<value_type, abi_type>;

  static constexpr std::integral_constant<Impl::simd_size_t, 8> size{};

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd() noexcept = default;
  template <class U>
    requires std::convertible_to<U, value_type>
  // NOLINTNEXTLINE(bugprone-forwarding-reference-overload)
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd(U&& value) noexcept
      : m_value(_mm256_set1_ps(value_type(value))) {}
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      __m256 const& value_in) noexcept
      : m_value(value_in) {}
  template <typename U>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit(
      Impl::needs_explicit_conversion_v<U, value_type>)
      basic_simd(basic_simd<U, abi_type> const& other) noexcept
      : m_value(basic_simd([&](Impl::simd_size_t i) {
          return static_cast<value_type>(other[i]);
        })) {}
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<double, abi_type> const& other) noexcept;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<std::int64_t, abi_type> const& other) noexcept;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<std::uint64_t, abi_type> const& other) noexcept;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<std::int32_t, abi_type> const& other) noexcept;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<std::uint32_t, abi_type> const& other) noexcept;
  template <class G>
    requires Impl::InvocableWithReturnType<
        G, value_type, std::integral_constant<Impl::simd_size_t, 0>>
  // NOLINTNEXTLINE(bugprone-forwarding-reference-overload)
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd(G&& gen) noexcept
      : m_value(_mm256_setr_ps(
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 0>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 1>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 2>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 3>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 4>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 5>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 6>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 7>())))) {}
  template <typename... Flags>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      value_type const* ptr, simd_flags<Flags...> = {}) noexcept {
    if constexpr (std::is_same_v<simd_flags<Flags...>,
                                 simd_flags<simd_alignment_vector_aligned>>) {
      m_value = _mm256_load_ps(ptr);
    } else {
      m_value = _mm256_loadu_ps(ptr);
    }
  }
  template <typename... Flags>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      const value_type* ptr, mask_type const& mask,
      simd_flags<Flags...> = {}) noexcept {
    if constexpr (std::is_same_v<simd_flags<Flags...>,
                                 simd_flags<simd_alignment_vector_aligned>>) {
      m_value = _mm256_maskz_load_ps(static_cast<__mmask8>(mask), ptr);
    } else {
      m_value = _mm256_maskz_loadu_ps(static_cast<__mmask8>(mask), ptr);
    }
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION value_type
  operator[](Impl::simd_size_t i) const {
    auto index = _mm256_set1_epi32(i);
    auto tmp   = _mm256_permutexvar_ps(index, m_value);
    return _mm256_cvtss_f32(tmp);
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit operator __m256()
      const noexcept {
    return m_value;
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd operator-() const noexcept {
    return basic_simd(_mm256_sub_ps(_mm256_set1_ps(0.0), m_value));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator+(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(_mm256_add_ps(lhs.m_value, rhs.m_value));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator-(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(_mm256_sub_ps(lhs.m_value, rhs.m_value));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator*(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(_mm256_mul_ps(lhs.m_value, rhs.m_value));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator/(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(_mm256_div_ps(lhs.m_value, rhs.m_value));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator==(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm256_cmp_ps_mask(lhs.m_value, rhs.m_value, _CMP_EQ_OS));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator!=(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm256_cmp_ps_mask(lhs.m_value, rhs.m_value, _CMP_NEQ_OS));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator>=(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm256_cmp_ps_mask(lhs.m_value, rhs.m_value, _CMP_GE_OS));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator<=(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm256_cmp_ps_mask(lhs.m_value, rhs.m_value, _CMP_LE_OS));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator>(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm256_cmp_ps_mask(lhs.m_value, rhs.m_value, _CMP_GT_OS));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator<(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm256_cmp_ps_mask(lhs.m_value, rhs.m_value, _CMP_LT_OS));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd impl_simd_select(
      mask_type const& mask, basic_simd const& a,
      basic_simd const& b) noexcept {
    return basic_simd(_mm256_mask_blend_ps(static_cast<__mmask8>(mask),
                                           b.m_value, a.m_value));
  }
};

}  // namespace Experimental

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<8>>
copysign(Experimental::basic_simd<
             float, Experimental::simd_abi::avx512_fixed_size<8>> const& a,
         Experimental::basic_simd<
             float, Experimental::simd_abi::avx512_fixed_size<8>> const& b) {
  __m256 const sign_mask = _mm256_set1_ps(-0.0);
  return Experimental::basic_simd<float,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm256_xor_ps(_mm256_andnot_ps(sign_mask, static_cast<__m256>(a)),
                    _mm256_and_ps(sign_mask, static_cast<__m256>(b))));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<8>>
abs(Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  __m256 const sign_mask = _mm256_set1_ps(-0.0);
  return Experimental::basic_simd<float,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm256_andnot_ps(sign_mask, static_cast<__m256>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<8>>
floor(Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  __m256 const val = static_cast<__m256>(a);
  return Experimental::basic_simd<float,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm256_roundscale_ps(val, _MM_FROUND_TO_NEG_INF));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<8>>
ceil(Experimental::basic_simd<
     float, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  __m256 const val = static_cast<__m256>(a);
  return Experimental::basic_simd<float,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm256_roundscale_ps(val, _MM_FROUND_TO_POS_INF));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<8>>
round(Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  __m256 const val = static_cast<__m256>(a);
  return Experimental::basic_simd<float,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm256_roundscale_ps(val, _MM_FROUND_TO_NEAREST_INT));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<8>>
trunc(Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  __m256 const val = static_cast<__m256>(a);
  return Experimental::basic_simd<float,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm256_roundscale_ps(val, _MM_FROUND_TO_ZERO));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<8>>
sqrt(Experimental::basic_simd<
     float, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return Experimental::basic_simd<float,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm256_sqrt_ps(static_cast<__m256>(a)));
}

#ifdef KOKKOS_HAVE_INTEL_SVML
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<8>>
cbrt(Experimental::basic_simd<
     float, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return Experimental::basic_simd<float,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm256_cbrt_ps(static_cast<__m256>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<8>>
exp(Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return Experimental::basic_simd<float,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm256_exp_ps(static_cast<__m256>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<8>>
log(Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return Experimental::basic_simd<float,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm256_log_ps(static_cast<__m256>(a)));
}

#endif

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<8>>
fma(Experimental::basic_simd<
        float, Experimental::simd_abi::avx512_fixed_size<8>> const& a,
    Experimental::basic_simd<
        float, Experimental::simd_abi::avx512_fixed_size<8>> const& b,
    Experimental::basic_simd<
        float, Experimental::simd_abi::avx512_fixed_size<8>> const& c) {
  return Experimental::basic_simd<float,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm256_fmadd_ps(static_cast<__m256>(a), static_cast<__m256>(b),
                      static_cast<__m256>(c)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<8>>
max(Experimental::basic_simd<
        float, Experimental::simd_abi::avx512_fixed_size<8>> const& a,
    Experimental::basic_simd<
        float, Experimental::simd_abi::avx512_fixed_size<8>> const& b) {
  return Experimental::basic_simd<float,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm256_max_ps(static_cast<__m256>(a), static_cast<__m256>(b)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<8>>
min(Experimental::basic_simd<
        float, Experimental::simd_abi::avx512_fixed_size<8>> const& a,
    Experimental::basic_simd<
        float, Experimental::simd_abi::avx512_fixed_size<8>> const& b) {
  return Experimental::basic_simd<float,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm256_min_ps(static_cast<__m256>(a), static_cast<__m256>(b)));
}

namespace Experimental {

template <typename SimdType, typename... Flags>
  requires std::same_as<typename SimdType::abi_type,
                        simd_abi::avx512_fixed_size<8>>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
    basic_simd<float, simd_abi::avx512_fixed_size<8>>
    simd_unchecked_load(const float* ptr,
                        simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<float, simd_abi::avx512_fixed_size<8>>(ptr, flag);
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
    basic_simd<float, simd_abi::avx512_fixed_size<8>>
    simd_unchecked_load(
        const float* ptr,
        basic_simd_mask<float, simd_abi::avx512_fixed_size<8>> const& mask,
        simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<float, simd_abi::avx512_fixed_size<8>>(ptr, mask, flag);
}

template <typename SimdType, typename... Flags>
  requires std::same_as<typename SimdType::abi_type,
                        simd_abi::avx512_fixed_size<8>>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
    basic_simd<float, simd_abi::avx512_fixed_size<8>>
    simd_unchecked_load(
        const float* ptr,
        basic_simd_mask<float, simd_abi::avx512_fixed_size<8>> const& mask,
        simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<float, simd_abi::avx512_fixed_size<8>>(ptr, mask, flag);
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
    basic_simd<float, simd_abi::avx512_fixed_size<8>>
    simd_partial_load(
        const float* ptr,
        basic_simd_mask<float, simd_abi::avx512_fixed_size<8>> const& mask,
        simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<float, simd_abi::avx512_fixed_size<8>>(ptr, mask, flag);
}

template <typename SimdType, typename... Flags>
  requires std::same_as<typename SimdType::abi_type,
                        simd_abi::avx512_fixed_size<8>>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
    basic_simd<float, simd_abi::avx512_fixed_size<8>>
    simd_partial_load(
        const float* ptr,
        basic_simd_mask<float, simd_abi::avx512_fixed_size<8>> const& mask,
        simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<float, simd_abi::avx512_fixed_size<8>>(ptr, mask, flag);
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION void simd_unchecked_store(
    basic_simd<float, simd_abi::avx512_fixed_size<8>> const& simd, float* ptr,
    simd_flags<Flags...> = simd_flag_default) {
  if constexpr (std::is_same_v<simd_flags<Flags...>,
                               simd_flags<simd_alignment_vector_aligned>>) {
    _mm256_store_ps(ptr, static_cast<__m256>(simd));
  } else {
    _mm256_storeu_ps(ptr, static_cast<__m256>(simd));
  }
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION void simd_unchecked_store(
    basic_simd<float, simd_abi::avx512_fixed_size<8>> const& simd, float* ptr,
    basic_simd_mask<float, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> = simd_flag_default) {
  if constexpr (std::is_same_v<simd_flags<Flags...>,
                               simd_flags<simd_alignment_vector_aligned>>) {
    _mm256_mask_store_ps(ptr, static_cast<__mmask8>(mask),
                         static_cast<__m256>(simd));
  } else {
    _mm256_mask_storeu_ps(ptr, static_cast<__mmask8>(mask),
                          static_cast<__m256>(simd));
  }
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION void simd_partial_store(
    basic_simd<float, simd_abi::avx512_fixed_size<8>> const& simd, float* ptr,
    basic_simd_mask<float, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> = simd_flag_default) {
  if constexpr (std::is_same_v<simd_flags<Flags...>,
                               simd_flags<simd_alignment_vector_aligned>>) {
    _mm256_mask_store_ps(ptr, static_cast<__mmask8>(mask),
                         static_cast<__m256>(simd));
  } else {
    _mm256_mask_storeu_ps(ptr, static_cast<__mmask8>(mask),
                          static_cast<__m256>(simd));
  }
}

#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_5
KOKKOS_DEPRECATED_WITH_COMMENT("Use select instead.")
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<float, simd_abi::avx512_fixed_size<8>> condition(
    basic_simd_mask<float, simd_abi::avx512_fixed_size<8>> const& a,
    basic_simd<float, simd_abi::avx512_fixed_size<8>> const& b,
    basic_simd<float, simd_abi::avx512_fixed_size<8>> const& c) {
  return basic_simd<float, simd_abi::avx512_fixed_size<8>>(
      _mm256_mask_blend_ps(static_cast<__mmask8>(a), static_cast<__m256>(c),
                           static_cast<__m256>(b)));
}
#endif

template <>
class basic_simd<float, simd_abi::avx512_fixed_size<16>> {
  __m512 m_value;

 public:
  using value_type = float;
  using abi_type   = simd_abi::avx512_fixed_size<16>;
  using mask_type  = basic_simd_mask<value_type, abi_type>;

  static constexpr std::integral_constant<Impl::simd_size_t, 16> size{};

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd() noexcept = default;
  template <class U>
    requires std::convertible_to<U, value_type>
  // NOLINTNEXTLINE(bugprone-forwarding-reference-overload)
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd(U&& value) noexcept
      : m_value(_mm512_set1_ps(value_type(value))) {}
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      __m512 const& value_in) noexcept
      : m_value(value_in) {}
  template <typename U>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit(
      Impl::needs_explicit_conversion_v<U, value_type>)
      basic_simd(basic_simd<U, abi_type> const& other) noexcept
      : m_value(basic_simd([&](Impl::simd_size_t i) {
          return static_cast<value_type>(other[i]);
        })) {}
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<std::int32_t, abi_type> const& other) noexcept;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<std::uint32_t, abi_type> const& other) noexcept;
  template <class G>
    requires Impl::InvocableWithReturnType<
        G, value_type, std::integral_constant<Impl::simd_size_t, 0>>
  // NOLINTNEXTLINE(bugprone-forwarding-reference-overload)
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd(G&& gen) noexcept
      : m_value(_mm512_setr_ps(
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 0>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 1>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 2>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 3>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 4>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 5>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 6>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 7>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 8>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 9>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 10>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 11>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 12>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 13>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 14>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 15>())))) {}
  template <typename... Flags>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      value_type const* ptr, simd_flags<Flags...> = {}) noexcept {
    if constexpr (std::is_same_v<simd_flags<Flags...>,
                                 simd_flags<simd_alignment_vector_aligned>>) {
      m_value = _mm512_load_ps(ptr);
    } else {
      m_value = _mm512_loadu_ps(ptr);
    }
  }
  template <typename... Flags>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      const value_type* ptr, mask_type const& mask,
      simd_flags<Flags...> = {}) noexcept {
    if constexpr (std::is_same_v<simd_flags<Flags...>,
                                 simd_flags<simd_alignment_vector_aligned>>) {
      m_value = _mm512_maskz_load_ps(static_cast<__mmask16>(mask), ptr);
    } else {
      m_value = _mm512_maskz_loadu_ps(static_cast<__mmask16>(mask), ptr);
    }
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION value_type
  operator[](Impl::simd_size_t i) const {
    auto index = _mm512_set1_epi32(i);
    auto tmp   = _mm512_permutexvar_ps(index, m_value);
    return _mm512_cvtss_f32(tmp);
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit operator __m512()
      const noexcept {
    return m_value;
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd operator-() const noexcept {
    return basic_simd(_mm512_sub_ps(_mm512_set1_ps(0.0), m_value));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator+(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(_mm512_add_ps(lhs.m_value, rhs.m_value));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator-(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(_mm512_sub_ps(lhs.m_value, rhs.m_value));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator*(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(_mm512_mul_ps(lhs.m_value, rhs.m_value));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator/(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(_mm512_div_ps(lhs.m_value, rhs.m_value));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator==(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmp_ps_mask(lhs.m_value, rhs.m_value, _CMP_EQ_OS));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator!=(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmp_ps_mask(lhs.m_value, rhs.m_value, _CMP_NEQ_OS));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator>=(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmp_ps_mask(lhs.m_value, rhs.m_value, _CMP_GE_OS));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator<=(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmp_ps_mask(lhs.m_value, rhs.m_value, _CMP_LE_OS));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator>(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmp_ps_mask(lhs.m_value, rhs.m_value, _CMP_GT_OS));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator<(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmp_ps_mask(lhs.m_value, rhs.m_value, _CMP_LT_OS));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd impl_simd_select(
      mask_type const& mask, basic_simd const& a,
      basic_simd const& b) noexcept {
    return basic_simd(_mm512_mask_blend_ps(static_cast<__mmask16>(mask),
                                           b.m_value, a.m_value));
  }
};

}  // namespace Experimental

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<16>>
copysign(Experimental::basic_simd<
             float, Experimental::simd_abi::avx512_fixed_size<16>> const& a,
         Experimental::basic_simd<
             float, Experimental::simd_abi::avx512_fixed_size<16>> const& b) {
  __m512 const sign_mask = _mm512_set1_ps(-0.0);
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_xor_ps(_mm512_andnot_ps(sign_mask, static_cast<__m512>(a)),
                    _mm512_and_ps(sign_mask, static_cast<__m512>(b))));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<16>>
abs(Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  __m512 const sign_mask = _mm512_set1_ps(-0.0);
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_andnot_ps(sign_mask, static_cast<__m512>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<16>>
floor(Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  __m512 const val = static_cast<__m512>(a);
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_roundscale_ps(val, _MM_FROUND_TO_NEG_INF));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<16>>
ceil(Experimental::basic_simd<
     float, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  __m512 const val = static_cast<__m512>(a);
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_roundscale_ps(val, _MM_FROUND_TO_POS_INF));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<16>>
round(Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  __m512 const val = static_cast<__m512>(a);
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_roundscale_ps(val, _MM_FROUND_TO_NEAREST_INT));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<16>>
trunc(Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  __m512 const val = static_cast<__m512>(a);
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_roundscale_ps(val, _MM_FROUND_TO_ZERO));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<16>>
sqrt(Experimental::basic_simd<
     float, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_sqrt_ps(static_cast<__m512>(a)));
}

#ifdef KOKKOS_HAVE_INTEL_SVML

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<16>>
cbrt(Experimental::basic_simd<
     float, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_cbrt_ps(static_cast<__m512>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<16>>
exp(Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_exp_ps(static_cast<__m512>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<16>>
log(Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_log_ps(static_cast<__m512>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<16>>
sin(Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_sin_ps(static_cast<__m512>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<16>>
cos(Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_cos_ps(static_cast<__m512>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<16>>
atan(Experimental::basic_simd<
     float, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_atan_ps(static_cast<__m512>(a)));
}

#else

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<16>>
exp(Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  __m512 const v = static_cast<__m512>(a);
  // Clamp domain to [-105, 89.5]: below -150*ln(2) (~-103.972), exp(v) < 2^-150
  // rounds to +0; above 128*ln(2) (~88.723), exp(v) > FLT_MAX overflows to
  // +Inf. v is passed second so NaN lanes propagate through min/max,
  // roundscale, and scalef without extra masking.
  __m512 const lo = _mm512_set1_ps(-105.0f);
  __m512 const hi = _mm512_set1_ps(89.5f);
  __m512 const xc = _mm512_min_ps(hi, _mm512_max_ps(lo, v));

  // Cody-Waite range reduction: xc = k * ln(2) + r, |r| <= ln(2)/2 (~0.3466).
  // ln2_hi holds the top 15 significant bits of ln(2) (9 trailing zero bits),
  // so k * ln2_hi is exact in binary32 for |k| <= 512.
  __m512 const inv_ln2 = _mm512_set1_ps(0x1.715476p+0f);
  __m512 const ln2_hi  = _mm512_set1_ps(0x1.62e400p-1f);
  __m512 const ln2_lo  = _mm512_set1_ps(0x1.7f7d1cp-20f);

  __m512 const kf =
      _mm512_roundscale_ps(_mm512_mul_ps(xc, inv_ln2),
                           (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  __m512 const r =
      _mm512_fnmadd_ps(kf, ln2_lo, _mm512_fnmadd_ps(kf, ln2_hi, xc));
  __m512 const r2 = _mm512_mul_ps(r, r);

  // Degree-6 Remez minimax polynomial for (exp(r) - 1 - r) / r^2 on
  // [-ln(2)/2, ln(2)/2] minimizing relative error vs exp(r).
  // Max relative approximation error with binary32 coeffs: 3.83e-9 (0.032 ULP).
  __m512 const c2 = _mm512_set1_ps(0x1.fffffcp-2f);
  __m512 const c3 = _mm512_set1_ps(0x1.555492p-3f);
  __m512 const c4 = _mm512_set1_ps(0x1.5558f2p-5f);
  __m512 const c5 = _mm512_set1_ps(0x1.1239d4p-7f);
  __m512 const c6 = _mm512_set1_ps(0x1.6a244cp-10f);

  __m512 const p23 = _mm512_fmadd_ps(c3, r, c2);
  __m512 const p45 = _mm512_fmadd_ps(c5, r, c4);
  __m512 const q   = _mm512_fmadd_ps(_mm512_fmadd_ps(c6, r2, p45), r2, p23);
  // Evaluate r + q*r^2 before adding 1.0f so negative r retains full
  // precision before the final addition, ensuring strict monotonicity across
  // all 2^32 binary32 inputs.
  __m512 const poly =
      _mm512_add_ps(_mm512_fmadd_ps(q, r2, r), _mm512_set1_ps(1.0f));

  // Hardware scaling by 2^kf handles normals, subnormals, underflow to +0, and
  // overflow to +Inf with exact IEEE-754 rounding (<= 1 ULP across all 2^32
  // binary32 inputs).
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_scalef_ps(poly, kf));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<16>>
log(Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  __m512 const v    = static_cast<__m512>(a);
  __m512 const zero = _mm512_setzero_ps();
  __m512 const one  = _mm512_set1_ps(1.0f);
  __m512 const inf  = _mm512_set1_ps(std::numeric_limits<float>::infinity());
  __m512 const ninf = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
  __m512 const qnan = _mm512_set1_ps(std::numeric_limits<float>::quiet_NaN());

  // Hardware mantissa/exponent split handles positive normals and subnormals
  // natively without branches. _MM_MANT_NORM_p75_1p5 maps significands in
  // [1.5, 2) to [0.75, 1) by halving, so increment the extracted exponent
  // whenever m < 1.0f to preserve v = m * 2^e with m in [0.75, 1.5).
  __m512 const m =
      _mm512_getmant_ps(v, _MM_MANT_NORM_p75_1p5, _MM_MANT_SIGN_zero);
  __m512 e               = _mm512_getexp_ps(v);
  __mmask16 const lt_one = _mm512_cmp_ps_mask(m, one, _CMP_LT_OQ);
  e                      = _mm512_mask_add_ps(e, lt_one, e, one);

  // f = m - 1 in [-0.25, 0.5) is exact by Sterbenz's lemma.
  __m512 const f  = _mm512_sub_ps(m, one);
  __m512 const f2 = _mm512_mul_ps(f, f);
  __m512 const f4 = _mm512_mul_ps(f2, f2);

  // Degree-10 fpminimax polynomial for (log(1 + f) - f) / f^2 on [-0.25, 0.5]
  // minimizing relative error vs log(1 + f).
  // Max relative approximation error with binary32 coeffs: 4.95e-9 (0.083 ULP).
  __m512 const c2  = _mm512_set1_ps(-0x1.000000p-1f);
  __m512 const c3  = _mm512_set1_ps(0x1.5555a4p-2f);
  __m512 const c4  = _mm512_set1_ps(-0x1.000046p-2f);
  __m512 const c5  = _mm512_set1_ps(0x1.99697ap-3f);
  __m512 const c6  = _mm512_set1_ps(-0x1.54ee28p-3f);
  __m512 const c7  = _mm512_set1_ps(0x1.2883bep-3f);
  __m512 const c8  = _mm512_set1_ps(-0x1.0d9942p-3f);
  __m512 const c9  = _mm512_set1_ps(0x1.acd726p-4f);
  __m512 const c10 = _mm512_set1_ps(-0x1.71a1fcp-5f);

  __m512 const p23  = _mm512_fmadd_ps(c3, f, c2);
  __m512 const p45  = _mm512_fmadd_ps(c5, f, c4);
  __m512 const p67  = _mm512_fmadd_ps(c7, f, c6);
  __m512 const p89  = _mm512_fmadd_ps(c9, f, c8);
  __m512 const lo   = _mm512_fmadd_ps(p45, f2, p23);
  __m512 const hi   = _mm512_fmadd_ps(_mm512_fmadd_ps(c10, f2, p89), f2, p67);
  __m512 const q    = _mm512_fmadd_ps(hi, f4, lo);
  __m512 const poly = _mm512_fmadd_ps(q, f2, f);

  // Two-part Cody-Waite reconstruction keeps total error <= 1 ULP across all
  // positive normal and subnormal binary32 inputs.
  __m512 const ln2_hi = _mm512_set1_ps(0x1.62e400p-1f);
  __m512 const ln2_lo = _mm512_set1_ps(0x1.7f7d1cp-20f);
  __m512 res = _mm512_fmadd_ps(e, ln2_hi, _mm512_fmadd_ps(e, ln2_lo, poly));

  // IEEE-754 special values: log(+-0) = -Inf, log(+Inf) = +Inf,
  // log(v < 0 or NaN) = qNaN (_CMP_NGE_UQ matches strictly negative and NaN).
  __mmask16 const is_zero = _mm512_cmp_ps_mask(v, zero, _CMP_EQ_OQ);
  __mmask16 const is_inf  = _mm512_cmp_ps_mask(v, inf, _CMP_EQ_OQ);
  __mmask16 const is_bad  = _mm512_cmp_ps_mask(v, zero, _CMP_NGE_UQ);
  res                     = _mm512_mask_mov_ps(res, is_zero, ninf);
  res                     = _mm512_mask_mov_ps(res, is_inf, inf);
  res                     = _mm512_mask_mov_ps(res, is_bad, qnan);
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(res);
}

namespace Experimental::Impl {

// Self-contained Payne-Hanek range reduction for |x| >= 25000.0f (or lanes
// sharing a vector with a large/non-finite input). Uses 256 bits of 2/pi
// with binary64 reconstruction so sin/cos remain <= 1 ULP across all 2^32
// binary32 inputs with zero libm calls.
inline float avx512_payne_hanek_trig_f32(float x, bool is_cos) {
  std::uint32_t const bits    = Kokkos::bit_cast<std::uint32_t>(x);
  std::uint32_t sign          = bits & 0x80000000u;
  std::uint32_t const ax_bits = bits & 0x7fffffffu;
  if (ax_bits >= 0x7f800000u) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  int const exp            = static_cast<int>(ax_bits >> 23) - 127;
  std::uint32_t const mant = (ax_bits & 0x007fffffu) | 0x00800000u;
  int const shift          = exp - 23;

  static constexpr std::uint32_t inv_pi_2[8] = {
      0xa2f9836eu, 0x4e441529u, 0xfc2757d1u, 0xf534ddc0u,
      0xdb629599u, 0x3c439041u, 0xfe5163abu, 0xdebbc561u,
  };

  std::uint32_t q = 0;
  double r        = 0.0;
  if (shift < 0) {
    double const ax = static_cast<double>(Kokkos::bit_cast<float>(ax_bits));
    constexpr double inv_pi2 = 0x1.45f306dc9c883p-1;
    std::int64_t const ki    = static_cast<std::int64_t>(ax * inv_pi2 + 0.5);
    double const kd          = static_cast<double>(ki);
    q                        = static_cast<std::uint32_t>(ki) & 3u;
    constexpr double pi2_hi  = 0x1.921fb54000000p+0;
    constexpr double pi2_lo  = 0x1.10b4611a62633p-30;
    r                        = (ax - kd * pi2_hi) - kd * pi2_lo;
  } else {
    int const b0      = (shift >= 2) ? (shift - 2) : 0;
    int const w0      = b0 / 32;
    int const bit_off = b0 % 32;
    std::uint32_t seg[4];
    for (int j = 0; j < 4; ++j) {
      int const idx0         = w0 + j;
      int const idx1         = idx0 + 1;
      std::uint32_t const hi = (idx0 >= 0 && idx0 < 8) ? inv_pi_2[idx0] : 0u;
      std::uint32_t const lo = (idx1 >= 0 && idx1 < 8) ? inv_pi_2[idx1] : 0u;
      seg[j] = (bit_off == 0) ? hi : ((hi << bit_off) | (lo >> (32 - bit_off)));
    }
    std::uint64_t const p3 = static_cast<std::uint64_t>(seg[3]) * mant;
    std::uint64_t const p2 =
        static_cast<std::uint64_t>(seg[2]) * mant + (p3 >> 32);
    std::uint64_t const p1 =
        static_cast<std::uint64_t>(seg[1]) * mant + (p2 >> 32);
    std::uint64_t const p0 =
        static_cast<std::uint64_t>(seg[0]) * mant + (p1 >> 32);
    int const int_pos = 32 - (shift - b0);
    std::uint64_t const lo64 =
        ((p1 & 0xffffffffULL) << 32) | (p2 & 0xffffffffULL);
    std::uint64_t q_raw = p0 >> int_pos;
    std::uint64_t frac64;
    if (int_pos == 32) {
      frac64 = ((p0 & 0xffffffffULL) << 32) | (p1 & 0xffffffffULL);
    } else {
      std::uint64_t const mask = (1ULL << int_pos) - 1ULL;
      frac64 = ((p0 & mask) << (64 - int_pos)) | (lo64 >> int_pos);
    }
    std::int64_t const sfrac = static_cast<std::int64_t>(frac64);
    if (sfrac < 0) q_raw += 1;
    q                      = static_cast<std::uint32_t>(q_raw & 3ULL);
    constexpr double scale = 1.57079632679489661923132169163975144 * 0x1p-64;
    r                      = static_cast<double>(sfrac) * scale;
  }

  if (is_cos) {
    q    = (q + 1u) & 3u;
    sign = 0u;
  }
  double const r2 = r * r;
  double val;
  if ((q & 1u) == 0u) {
    double const p =
        (((((-2.5052108385441718775e-8 * r2 + 2.7557319223985890653e-6) * r2 -
            1.9841269841269841270e-4) *
               r2 +
           8.3333333333333333333e-3) *
              r2 -
          1.6666666666666666667e-1) *
         r2);
    val = r + r * p;
  } else {
    val =
        1.0 +
        r2 * (-0.5 + r2 * (4.1666666666666666667e-2 +
                           r2 * (-1.3888888888888888889e-3 +
                                 r2 * (2.4801587301587301587e-5 +
                                       r2 * (-2.7557319223985890653e-7 +
                                             2.0876756987868098979e-9 * r2)))));
  }
  float const fval         = static_cast<float>(val);
  std::uint32_t const flip = ((q & 2u) << 30) ^ sign;
  return Kokkos::bit_cast<float>(Kokkos::bit_cast<std::uint32_t>(fval) ^ flip);
}

#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline, gnu::cold]]
#endif
inline __m512 avx512_payne_hanek_trig_cold(__m512 v, bool is_cos) {
  alignas(64) float in[16];
  alignas(64) float out[16];
  _mm512_store_ps(in, v);
  for (int i = 0; i < 16; ++i) {
    out[i] = avx512_payne_hanek_trig_f32(in[i], is_cos);
  }
  return _mm512_load_ps(out);
}

}  // namespace Experimental::Impl

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<16>>
sin(Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  __m512 const v          = static_cast<__m512>(a);
  __m512i const sign_mask = _mm512_set1_epi32(static_cast<int>(0x80000000u));
  __m512i const v_bits    = _mm512_castps_si512(v);
  __m512i const sign      = _mm512_and_si512(v_bits, sign_mask);
  __m512i const ax_bits   = _mm512_andnot_si512(sign_mask, v_bits);
  __m512 const ax         = _mm512_castsi512_ps(ax_bits);

  // Fast path for |x| < 25000.0f (0x46c35000, |k| <= 15915 < 2^14).
  // Pure AVX-512F integer bit ops avoid requiring AVX-512DQ.
  __mmask16 const slow_mask =
      _mm512_cmpge_epu32_mask(ax_bits, _mm512_set1_epi32(0x46c35000));
  if (_kortestz_mask16_u8(slow_mask, slow_mask)) [[likely]] {
    __m512 const inv_pi2 = _mm512_set1_ps(0x1.45f306p-1f);
    __m512 const kf =
        _mm512_roundscale_ps(_mm512_mul_ps(ax, inv_pi2),
                             (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    __m512i const k = _mm512_cvtps_epi32(kf);

    __m512 const pi2_0 = _mm512_set1_ps(0x1.920000p+0f);
    __m512 const pi2_1 = _mm512_set1_ps(0x1.fb8000p-12f);
    __m512 const pi2_2 = _mm512_set1_ps(-0x1.5e0000p-23f);
    __m512 const pi2_3 = _mm512_set1_ps(0x1.0b4612p-34f);

    __m512 const d1 =
        _mm512_fnmadd_ps(kf, pi2_1, _mm512_fnmadd_ps(kf, pi2_0, ax));
    __m512 const rem  = _mm512_fmadd_ps(kf, pi2_2, _mm512_mul_ps(kf, pi2_3));
    __m512 const d    = _mm512_sub_ps(d1, rem);
    __m512 const d_lo = _mm512_fnmadd_ps(
        kf, pi2_3, _mm512_fnmadd_ps(kf, pi2_2, _mm512_sub_ps(d1, d)));
    __m512 const s = _mm512_mul_ps(d, d);

    __m512 const s0 = _mm512_set1_ps(-0x1.555556p-3f);
    __m512 const s1 = _mm512_set1_ps(0x1.111108p-7f);
    __m512 const s2 = _mm512_set1_ps(-0x1.a00f82p-13f);
    __m512 const s3 = _mm512_set1_ps(0x1.6cd260p-19f);
    __m512 const sp = _mm512_fmadd_ps(
        _mm512_fmadd_ps(_mm512_fmadd_ps(s3, s, s2), s, s1), s, s0);

    __m512 const c0       = _mm512_set1_ps(0x1.55554ap-5f);
    __m512 const c1       = _mm512_set1_ps(-0x1.6c0c34p-10f);
    __m512 const c2       = _mm512_set1_ps(0x1.99eb9ap-16f);
    __m512 const cp       = _mm512_fmadd_ps(_mm512_fmadd_ps(c2, s, c1), s, c0);
    __m512 const cos_base = _mm512_fmadd_ps(
        s, _mm512_fmadd_ps(s, cp, _mm512_set1_ps(-0.5f)), _mm512_set1_ps(1.0f));
    __m512 const sin_r =
        _mm512_add_ps(d, _mm512_fmadd_ps(_mm512_mul_ps(s, d), sp,
                                         _mm512_mul_ps(cos_base, d_lo)));
    __m512 const cos_r = _mm512_fnmadd_ps(d, d_lo, cos_base);

    __mmask16 const use_cos = _mm512_test_epi32_mask(k, _mm512_set1_epi32(1));
    __m512 const poly       = _mm512_mask_blend_ps(use_cos, sin_r, cos_r);
    __m512i const qsign =
        _mm512_slli_epi32(_mm512_and_si512(k, _mm512_set1_epi32(2)), 30);
    __m512i const total_sign = _mm512_xor_si512(sign, qsign);
    return Experimental::basic_simd<
        float, Experimental::simd_abi::avx512_fixed_size<16>>(
        _mm512_castsi512_ps(
            _mm512_xor_si512(_mm512_castps_si512(poly), total_sign)));
  } else [[unlikely]] {
    return Experimental::basic_simd<
        float, Experimental::simd_abi::avx512_fixed_size<16>>(
        Experimental::Impl::avx512_payne_hanek_trig_cold(v, false));
  }
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<16>>
cos(Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  __m512 const v          = static_cast<__m512>(a);
  __m512i const sign_mask = _mm512_set1_epi32(static_cast<int>(0x80000000u));
  __m512i const ax_bits =
      _mm512_andnot_si512(sign_mask, _mm512_castps_si512(v));
  __m512 const ax = _mm512_castsi512_ps(ax_bits);

  __mmask16 const slow_mask =
      _mm512_cmpge_epu32_mask(ax_bits, _mm512_set1_epi32(0x46c35000));
  if (_kortestz_mask16_u8(slow_mask, slow_mask)) [[likely]] {
    __m512 const inv_pi2 = _mm512_set1_ps(0x1.45f306p-1f);
    __m512 const kf =
        _mm512_roundscale_ps(_mm512_mul_ps(ax, inv_pi2),
                             (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    __m512i const k =
        _mm512_add_epi32(_mm512_cvtps_epi32(kf), _mm512_set1_epi32(1));

    __m512 const pi2_0 = _mm512_set1_ps(0x1.920000p+0f);
    __m512 const pi2_1 = _mm512_set1_ps(0x1.fb8000p-12f);
    __m512 const pi2_2 = _mm512_set1_ps(-0x1.5e0000p-23f);
    __m512 const pi2_3 = _mm512_set1_ps(0x1.0b4612p-34f);

    __m512 const d1 =
        _mm512_fnmadd_ps(kf, pi2_1, _mm512_fnmadd_ps(kf, pi2_0, ax));
    __m512 const rem  = _mm512_fmadd_ps(kf, pi2_2, _mm512_mul_ps(kf, pi2_3));
    __m512 const d    = _mm512_sub_ps(d1, rem);
    __m512 const d_lo = _mm512_fnmadd_ps(
        kf, pi2_3, _mm512_fnmadd_ps(kf, pi2_2, _mm512_sub_ps(d1, d)));
    __m512 const s = _mm512_mul_ps(d, d);

    __m512 const s0 = _mm512_set1_ps(-0x1.555556p-3f);
    __m512 const s1 = _mm512_set1_ps(0x1.111108p-7f);
    __m512 const s2 = _mm512_set1_ps(-0x1.a00f82p-13f);
    __m512 const s3 = _mm512_set1_ps(0x1.6cd260p-19f);
    __m512 const sp = _mm512_fmadd_ps(
        _mm512_fmadd_ps(_mm512_fmadd_ps(s3, s, s2), s, s1), s, s0);

    __m512 const c0       = _mm512_set1_ps(0x1.55554ap-5f);
    __m512 const c1       = _mm512_set1_ps(-0x1.6c0c34p-10f);
    __m512 const c2       = _mm512_set1_ps(0x1.99eb9ap-16f);
    __m512 const cp       = _mm512_fmadd_ps(_mm512_fmadd_ps(c2, s, c1), s, c0);
    __m512 const cos_base = _mm512_fmadd_ps(
        s, _mm512_fmadd_ps(s, cp, _mm512_set1_ps(-0.5f)), _mm512_set1_ps(1.0f));
    __m512 const sin_r =
        _mm512_add_ps(d, _mm512_fmadd_ps(_mm512_mul_ps(s, d), sp,
                                         _mm512_mul_ps(cos_base, d_lo)));
    __m512 const cos_r = _mm512_fnmadd_ps(d, d_lo, cos_base);

    __mmask16 const use_cos = _mm512_test_epi32_mask(k, _mm512_set1_epi32(1));
    __m512 const poly       = _mm512_mask_blend_ps(use_cos, sin_r, cos_r);
    __m512i const qsign =
        _mm512_slli_epi32(_mm512_and_si512(k, _mm512_set1_epi32(2)), 30);
    return Experimental::basic_simd<
        float, Experimental::simd_abi::avx512_fixed_size<16>>(
        _mm512_castsi512_ps(
            _mm512_xor_si512(_mm512_castps_si512(poly), qsign)));
  } else [[unlikely]] {
    return Experimental::basic_simd<
        float, Experimental::simd_abi::avx512_fixed_size<16>>(
        Experimental::Impl::avx512_payne_hanek_trig_cold(v, true));
  }
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<16>>
atan(Experimental::basic_simd<
     float, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  __m512 const v          = static_cast<__m512>(a);
  __m512i const sign_mask = _mm512_set1_epi32(static_cast<int>(0x80000000u));
  __m512i const v_bits    = _mm512_castps_si512(v);
  __m512i const sign      = _mm512_and_si512(v_bits, sign_mask);
  __m512 const ax = _mm512_castsi512_ps(_mm512_andnot_si512(sign_mask, v_bits));
  __m512 const one = _mm512_set1_ps(1.0f);

  // 3-region reduction to |s| <= tan(pi/8) = sqrt(2) - 1:
  //   |x| <= tan(pi/8)          -> s = |x|,               off = 0
  //   tan(pi/8) < |x| <= 1+sq2  -> s = (|x|-1)/(|x|+1),   off = pi/4
  //   |x| > 1 + sqrt(2)         -> s = -1 / |x|,          off = pi/2
  __mmask16 const gt_t1 =
      _mm512_cmp_ps_mask(ax, _mm512_set1_ps(0x1.a8279ap-2f), _CMP_GT_OQ);
  __mmask16 const gt_t2 =
      _mm512_cmp_ps_mask(ax, _mm512_set1_ps(0x1.3504f4p+1f), _CMP_GT_OQ);

  __m512 num = _mm512_mask_sub_ps(ax, gt_t1, ax, one);
  num        = _mm512_mask_blend_ps(gt_t2, num, _mm512_set1_ps(-1.0f));
  __m512 den = _mm512_mask_add_ps(one, gt_t1, ax, one);
  den        = _mm512_mask_blend_ps(gt_t2, den, ax);

  __m512 const s  = _mm512_div_ps(num, den);
  __m512 const t  = _mm512_mul_ps(s, s);
  __m512 const t2 = _mm512_mul_ps(t, t);

  // Compensated division residual s_lo for Region 1 (where ax + 1 rounds) and
  // Region 2 (where -1 / ax rounds), using exact TwoSum(ax, 1) and a single
  // fast reciprocal. Guarantees <= 1 ULP and strict monotonicity over all 2^32.
  __mmask16 const is_reg1 = static_cast<__mmask16>(gt_t1 & ~gt_t2);
  __mmask16 const is_fin =
      _mm512_cmp_ps_mask(ax, _mm512_set1_ps(0x1p+25f), _CMP_LT_OQ);
  __m512 const bb = _mm512_sub_ps(den, ax);
  __m512 const den_lo =
      _mm512_maskz_add_ps(is_reg1, _mm512_sub_ps(ax, _mm512_sub_ps(den, bb)),
                          _mm512_sub_ps(one, bb));
  __m512 const den_safe = _mm512_mask_blend_ps(is_fin, one, den);
  __m512 const s_safe   = _mm512_maskz_mov_ps(is_fin, s);
  __m512 const num_safe = _mm512_maskz_mov_ps(is_fin, num);
  __m512 const s_rem    = _mm512_fnmadd_ps(
      s_safe, den_lo, _mm512_fnmadd_ps(s_safe, den_safe, num_safe));
  __m512 const s_lo =
      _mm512_maskz_mul_ps(is_fin, s_rem, _mm512_rcp14_ps(den_safe));
  __m512 const s_corr = _mm512_fnmadd_ps(s_lo, t, s_lo);

  // Degree-11 odd minimax polynomial on |s| <= sqrt(2) - 1 (0.050 ULP).
  __m512 const a0 = _mm512_set1_ps(-0x1.55554ap-2f);
  __m512 const a1 = _mm512_set1_ps(0x1.999196p-3f);
  __m512 const a2 = _mm512_set1_ps(-0x1.23b524p-3f);
  __m512 const a3 = _mm512_set1_ps(0x1.b1ec36p-4f);
  __m512 const a4 = _mm512_set1_ps(-0x1.f1eda8p-5f);

  __m512 const p01 = _mm512_fmadd_ps(a1, t, a0);
  __m512 const p23 = _mm512_fmadd_ps(a3, t, a2);
  __m512 const u   = _mm512_fmadd_ps(_mm512_fmadd_ps(a4, t2, p23), t2, p01);
  __m512 const poly_tail = _mm512_mul_ps(_mm512_mul_ps(s, t), u);

  __m512 off_hi = _mm512_mask_blend_ps(gt_t1, _mm512_setzero_ps(),
                                       _mm512_set1_ps(0x1.921fb6p-1f));
  off_hi = _mm512_mask_blend_ps(gt_t2, off_hi, _mm512_set1_ps(0x1.921fb6p+0f));
  __m512 off_lo = _mm512_mask_blend_ps(gt_t1, _mm512_setzero_ps(),
                                       _mm512_set1_ps(-0x1.777a5cp-26f));
  off_lo =
      _mm512_mask_blend_ps(gt_t2, off_lo, _mm512_set1_ps(-0x1.777a5cp-25f));

  // FastTwoSum(off_hi, s) preserves <= 1 ULP and strict monotonicity across
  // all 2^32 binary32 inputs, including atan(+-Inf) = +-pi/2.
  __m512 const hi   = _mm512_add_ps(off_hi, s);
  __m512 const lo   = _mm512_add_ps(_mm512_sub_ps(off_hi, hi), s);
  __m512 const tail = _mm512_add_ps(_mm512_add_ps(lo, s_corr),
                                    _mm512_add_ps(poly_tail, off_lo));
  __m512 const res  = _mm512_add_ps(hi, tail);
  __m512 const signed_res =
      _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(res), sign));
  __mmask16 const is_nan = _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q);
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_mask_add_ps(signed_res, is_nan, v, v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<16>>
cbrt(Experimental::basic_simd<
     float, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  __m512 const v          = static_cast<__m512>(a);
  __m512i const sign_mask = _mm512_set1_epi32(static_cast<int>(0x80000000u));
  __m512i const v_bits    = _mm512_castps_si512(v);
  __m512i const sign      = _mm512_and_si512(v_bits, sign_mask);
  __m512i const ax_bits   = _mm512_andnot_si512(sign_mask, v_bits);
  __m512 const ax         = _mm512_castsi512_ps(ax_bits);

  __mmask16 const is_sub =
      _mm512_cmplt_epu32_mask(ax_bits, _mm512_set1_epi32(0x00800000));
  __m512 const ax_s =
      _mm512_mask_mul_ps(ax, is_sub, ax, _mm512_set1_ps(0x1p+24f));
  __m512i const ax_s_bits = _mm512_castps_si512(ax_s);

  __m512i const raw_exp = _mm512_srli_epi32(ax_s_bits, 23);
  __m512i const bias = _mm512_mask_blend_epi32(is_sub, _mm512_set1_epi32(0x7e),
                                               _mm512_set1_epi32(0x7e + 24));
  __m512i const e    = _mm512_sub_epi32(raw_exp, bias);
  __m512 const d     = _mm512_castsi512_ps(_mm512_or_si512(
      _mm512_and_si512(ax_s_bits, _mm512_set1_epi32(0x007fffff)),
      _mm512_set1_epi32(0x3f000000)));  // d in [0.5, 1.0)

  // Exact floor division of e in [-149, 128] by 3: u = e + 150 in [1, 278].
  __m512i const u = _mm512_add_epi32(e, _mm512_set1_epi32(150));
  __m512i const qu =
      _mm512_srli_epi32(_mm512_mullo_epi32(u, _mm512_set1_epi32(21846)), 16);
  __m512i const re =
      _mm512_sub_epi32(u, _mm512_add_epi32(_mm512_slli_epi32(qu, 1), qu));
  __m512i const q_exp = _mm512_sub_epi32(qu, _mm512_set1_epi32(50));

  __mmask16 const is_r1 = _mm512_cmpeq_epi32_mask(re, _mm512_set1_epi32(1));
  __mmask16 const is_r2 = _mm512_cmpeq_epi32_mask(re, _mm512_set1_epi32(2));
  __m512 q_hi           = _mm512_mask_blend_ps(is_r1, _mm512_set1_ps(1.0f),
                                               _mm512_set1_ps(0x1.428a30p+0f));
  q_hi = _mm512_mask_blend_ps(is_r2, q_hi, _mm512_set1_ps(0x1.965feap+0f));
  __m512 q_lo = _mm512_mask_blend_ps(is_r1, _mm512_setzero_ps(),
                                     _mm512_set1_ps(-0x1.9ca35ep-26f));
  q_lo = _mm512_mask_blend_ps(is_r2, q_lo, _mm512_set1_ps(0x1.4f5b90p-26f));

  // Direct degree-8 Estrin minimax for cbrt(0.75 + t) on t = d - 0.75 in
  // [-0.25, 0.25) (exact by Sterbenz's lemma; max rel error 0.086 ULP).
  __m512 const t    = _mm512_sub_ps(d, _mm512_set1_ps(0.75f));
  __m512 const t2   = _mm512_mul_ps(t, t);
  __m512 const t4   = _mm512_mul_ps(t2, t2);
  __m512 const p12  = _mm512_fmadd_ps(_mm512_set1_ps(-0x1.6f8cfap-3f), t,
                                      _mm512_set1_ps(0x1.9d7eecp-2f));
  __m512 const p34  = _mm512_fmadd_ps(_mm512_set1_ps(-0x1.e44f3ep-4f), t,
                                      _mm512_set1_ps(0x1.104dd4p-3f));
  __m512 const p56  = _mm512_fmadd_ps(_mm512_set1_ps(-0x1.dfb8dcp-4f), t,
                                      _mm512_set1_ps(0x1.d42dc2p-4f));
  __m512 const p78  = _mm512_fmadd_ps(_mm512_set1_ps(-0x1.7927f6p-3f), t,
                                      _mm512_set1_ps(0x1.3dee10p-3f));
  __m512 const plo  = _mm512_fmadd_ps(p34, t2, p12);
  __m512 const phi  = _mm512_fmadd_ps(p78, t2, p56);
  __m512 const poly = _mm512_fmadd_ps(phi, t4, plo);

  // Two-part (m_hi, m_lo) * (q_hi, q_lo) keeps total error <= 1 ULP and
  // guarantees strict monotonicity across all 2^32 binary32 inputs.
  __m512 const cb0_hi = _mm512_set1_ps(0x1.d12ed0p-1f);
  __m512 const cb0_lo = _mm512_set1_ps(0x1.5e3450p-26f);
  __m512 const delta  = _mm512_fmadd_ps(t, poly, cb0_lo);
  __m512 const m_hi   = _mm512_add_ps(cb0_hi, delta);
  __m512 const m_lo   = _mm512_add_ps(_mm512_sub_ps(cb0_hi, m_hi), delta);

  __m512 const scaled_m = _mm512_fmadd_ps(
      m_hi, q_hi, _mm512_fmadd_ps(m_hi, q_lo, _mm512_mul_ps(m_lo, q_hi)));
  __m512i const res_bits =
      _mm512_or_si512(_mm512_add_epi32(_mm512_castps_si512(scaled_m),
                                       _mm512_slli_epi32(q_exp, 23)),
                      sign);
  __m512 const res = _mm512_castsi512_ps(res_bits);

  __mmask16 const is_zero =
      _mm512_cmpeq_epi32_mask(ax_bits, _mm512_setzero_si512());
  __mmask16 const is_inf_nan =
      _mm512_cmpge_epu32_mask(ax_bits, _mm512_set1_epi32(0x7f800000));
  __mmask16 const is_special = static_cast<__mmask16>(is_zero | is_inf_nan);
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_mask_add_ps(res, is_special, v, v));
}

#endif

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<16>>
tanh(Experimental::basic_simd<
     float, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  __m512 const v = static_cast<__m512>(a);
  // Odd symmetry: tanh(v) = copysign(tanh(|v|), v), preserving exact sign of
  // +-0. Pure AVX-512F integer bit ops avoid requiring AVX-512DQ.
  __m512i const sign_mask = _mm512_set1_epi32(static_cast<int>(0x80000000u));
  // Above 0x1.205966p+3f (~9.010913f), 1 - tanh(|v|) < 0.5*ulp(1.0f), so
  // binary32 tanh(|v|) saturates exactly to 1.0f (including +-Inf).
  __m512 const sat_thresh = _mm512_set1_ps(0x1.205966p+3f);
  __m512 const small_cut  = _mm512_set1_ps(0.625f);
  __m512 const one        = _mm512_set1_ps(1.0f);

  __m512i const v_bits = _mm512_castps_si512(v);
  __m512i const sign   = _mm512_and_si512(v_bits, sign_mask);
  __m512 const ax = _mm512_castsi512_ps(_mm512_andnot_si512(sign_mask, v_bits));

  __mmask16 const is_sat = _mm512_cmp_ps_mask(ax, sat_thresh, _CMP_GE_OQ);
  __mmask16 const is_sml = _mm512_cmp_ps_mask(ax, small_cut, _CMP_LT_OQ);
  // Pass ax second so NaN lanes propagate naturally to the final result.
  __m512 const axc = _mm512_min_ps(_mm512_set1_ps(9.5f), ax);

  // Large branch (0.625 <= |v| < sat_thresh): u = exp(2*|v|) in [3.49, 1.78e8]
  // via Cody-Waite range reduction, degree-6 Remez polynomial, and
  // _mm512_scalef_ps; then tanh(|v|) = 1 - 2 / (u + 1) using _mm512_rcp14_ps +
  // 1-FMA Newton-Raphson. Using u = exp(+2|v|) avoids the coarse 1 + exp(-2|v|)
  // rounding steps and guarantees strict monotonicity and |tanh(v)| <= 1.0f.
  __m512 const two         = _mm512_set1_ps(2.0f);
  __m512 const z           = _mm512_add_ps(axc, axc);
  __m512 const two_inv_ln2 = _mm512_set1_ps(0x1.715476p+1f);
  __m512 const ln2_hi      = _mm512_set1_ps(0x1.62e400p-1f);
  __m512 const ln2_lo      = _mm512_set1_ps(0x1.7f7d1cp-20f);

  __m512 const kf =
      _mm512_roundscale_ps(_mm512_mul_ps(axc, two_inv_ln2),
                           (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  __m512 const r =
      _mm512_fnmadd_ps(kf, ln2_lo, _mm512_fnmadd_ps(kf, ln2_hi, z));
  __m512 const r2 = _mm512_mul_ps(r, r);

  __m512 const e2    = _mm512_set1_ps(0x1.fffffcp-2f);
  __m512 const e3    = _mm512_set1_ps(0x1.555492p-3f);
  __m512 const e4    = _mm512_set1_ps(0x1.5558f2p-5f);
  __m512 const e5    = _mm512_set1_ps(0x1.1239d4p-7f);
  __m512 const e6    = _mm512_set1_ps(0x1.6a244cp-10f);
  __m512 const ep23  = _mm512_fmadd_ps(e3, r, e2);
  __m512 const ep45  = _mm512_fmadd_ps(e5, r, e4);
  __m512 const eq    = _mm512_fmadd_ps(_mm512_fmadd_ps(e6, r2, ep45), r2, ep23);
  __m512 const epoly = _mm512_add_ps(_mm512_fmadd_ps(eq, r2, r), one);
  __m512 const u     = _mm512_scalef_ps(epoly, kf);

  __m512 const d = _mm512_add_ps(u, one);
  __m512 rcp     = _mm512_rcp14_ps(d);
  rcp            = _mm512_fmadd_ps(rcp, _mm512_fnmadd_ps(d, rcp, one), rcp);
  __m512 const large_res = _mm512_fnmadd_ps(two, rcp, one);

  // Small branch (|v| < 0.625): degree-11 odd Remez minimax polynomial for
  // (tanh(x) - x) / x^3 on [0, 0.625] minimizing relative error vs tanh(x).
  __m512 const x2    = _mm512_mul_ps(axc, axc);
  __m512 const x4    = _mm512_mul_ps(x2, x2);
  __m512 const c3    = _mm512_set1_ps(-0x1.555532p-2f);
  __m512 const c5    = _mm512_set1_ps(0x1.110726p-3f);
  __m512 const c7    = _mm512_set1_ps(-0x1.b83c5ap-5f);
  __m512 const c9    = _mm512_set1_ps(0x1.52269cp-6f);
  __m512 const c11   = _mm512_set1_ps(-0x1.75e1cep-8f);
  __m512 const tp_lo = _mm512_fmadd_ps(c5, x2, c3);
  __m512 const tp_hi = _mm512_fmadd_ps(_mm512_fmadd_ps(c11, x2, c9), x2, c7);
  __m512 const tp    = _mm512_fmadd_ps(tp_hi, x4, tp_lo);
  __m512 const small_res = _mm512_fmadd_ps(_mm512_mul_ps(axc, x2), tp, axc);

  __m512 res = _mm512_mask_blend_ps(is_sml, large_res, small_res);
  res        = _mm512_mask_blend_ps(is_sat, res, one);
  res = _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(res), sign));
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(res);
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<16>>
hypot(Experimental::basic_simd<
          float, Experimental::simd_abi::avx512_fixed_size<16>> const& a,
      Experimental::basic_simd<
          float, Experimental::simd_abi::avx512_fixed_size<16>> const& b) {
  __m512 const lhs = static_cast<__m512>(a);
  __m512 const rhs = static_cast<__m512>(b);
  __m512 const ax  = _mm512_abs_ps(lhs);
  __m512 const ay  = _mm512_abs_ps(rhs);
  // Reverse operand order in min so any NaN in either operand propagates into
  // (mx, mn) and therefore into s (forcing the cold fallback). For non-NaN
  // lanes, mx = max(|a|, |b|) and mn = min(|a|, |b|), making s = mx^2 + mn^2
  // bit-exact commutative and keeping the dominant square unrounded in the FMA.
  __m512 const mx = _mm512_max_ps(ax, ay);
  __m512 const mn = _mm512_min_ps(ay, ax);
  __m512 const s  = _mm512_fmadd_ps(mx, mx, _mm512_mul_ps(mn, mn));

  // Fast path: when every lane has s = mx^2 + mn^2 in [2^-100, 2^100]
  // (binary32 bits [0x0d800000, 0x71800000]), all operands are finite,
  // overflow-free, and normal-scaled (any smaller square < 2^-126 contributes
  // < 2^-25 relative to s). Compute sqrt(s) via _mm512_rsqrt14_ps + Tuckerman
  // FMA Newton-Raphson (<= 1 ULP on the fast path).
  __m512i const s_bits  = _mm512_castps_si512(s);
  __m512i const lo_bits = _mm512_set1_epi32(0x0d800000);
  __m512i const span    = _mm512_set1_epi32(0x64000000);
  __mmask16 const bad =
      _mm512_cmpgt_epu32_mask(_mm512_sub_epi32(s_bits, lo_bits), span);
  if (_kortestz_mask16_u8(bad, bad)) [[likely]] {
    __m512 const r0 = _mm512_rsqrt14_ps(s);
    __m512 const h0 = _mm512_mul_ps(s, r0);
    __m512 const rh = _mm512_mul_ps(_mm512_set1_ps(0.5f), r0);
    __m512 const e  = _mm512_fnmadd_ps(h0, h0, s);
    __m512 res      = _mm512_fmadd_ps(e, rh, h0);
    // Single merge-masked max guarantees hypot(x, y) >= max(|x|, |y|) when
    // mn != 0 and exact hypot(x, +-0) == |x| when mn == 0 across all AVX-512
    // implementations regardless of vrsqrt14ps table rounding.
    __mmask16 const mn_nz =
        _mm512_cmp_ps_mask(mn, _mm512_setzero_ps(), _CMP_NEQ_OQ);
    res = _mm512_mask_max_ps(mx, mn_nz, res, mx);
    return Experimental::basic_simd<
        float, Experimental::simd_abi::avx512_fixed_size<16>>(res);
  } else [[unlikely]] {
    // Cold fallback for zeros, subnormals, huge values, +-Inf, and NaN:
    // overflow/underflow-safe max-scaled mx * sqrt(fma(mn/mx, mn/mx, 1.0f))
    // with IEEE-754 hypot(+-Inf, NaN) == +Inf and hypot(+-0, +-0) == +0.
    __m512 const zero = _mm512_setzero_ps();
    __m512 const one  = _mm512_set1_ps(1.0f);
    __m512 const inf  = _mm512_set1_ps(std::numeric_limits<float>::infinity());
    __m512 const qnan = _mm512_set1_ps(std::numeric_limits<float>::quiet_NaN());

    __mmask16 const mx_zero = _mm512_cmp_ps_mask(mx, zero, _CMP_EQ_OQ);
    __m512 const denom      = _mm512_mask_blend_ps(mx_zero, mx, one);
    __m512 const r          = _mm512_div_ps(mn, denom);
    __m512 res = _mm512_mul_ps(mx, _mm512_sqrt_ps(_mm512_fmadd_ps(r, r, one)));

    __mmask16 const is_unord = _mm512_cmp_ps_mask(ax, ay, _CMP_UNORD_Q);
    res                      = _mm512_mask_blend_ps(is_unord, res, qnan);

    __mmask16 const is_inf = _mm512_cmp_ps_mask(ax, inf, _CMP_EQ_OQ) |
                             _mm512_cmp_ps_mask(ay, inf, _CMP_EQ_OQ);
    return Experimental::basic_simd<
        float, Experimental::simd_abi::avx512_fixed_size<16>>(
        _mm512_mask_blend_ps(is_inf, res, inf));
  }
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<16>>
fma(Experimental::basic_simd<
        float, Experimental::simd_abi::avx512_fixed_size<16>> const& a,
    Experimental::basic_simd<
        float, Experimental::simd_abi::avx512_fixed_size<16>> const& b,
    Experimental::basic_simd<
        float, Experimental::simd_abi::avx512_fixed_size<16>> const& c) {
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(_mm512_fmadd_ps(
      static_cast<__m512>(a), static_cast<__m512>(b), static_cast<__m512>(c)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<16>>
max(Experimental::basic_simd<
        float, Experimental::simd_abi::avx512_fixed_size<16>> const& a,
    Experimental::basic_simd<
        float, Experimental::simd_abi::avx512_fixed_size<16>> const& b) {
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_max_ps(static_cast<__m512>(a), static_cast<__m512>(b)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<float, Experimental::simd_abi::avx512_fixed_size<16>>
min(Experimental::basic_simd<
        float, Experimental::simd_abi::avx512_fixed_size<16>> const& a,
    Experimental::basic_simd<
        float, Experimental::simd_abi::avx512_fixed_size<16>> const& b) {
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_min_ps(static_cast<__m512>(a), static_cast<__m512>(b)));
}

namespace Experimental {

template <typename SimdType, typename... Flags>
  requires std::same_as<typename SimdType::abi_type,
                        simd_abi::avx512_fixed_size<16>>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
    basic_simd<float, simd_abi::avx512_fixed_size<16>>
    simd_unchecked_load(const float* ptr,
                        simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<float, simd_abi::avx512_fixed_size<16>>(ptr, flag);
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
    basic_simd<float, simd_abi::avx512_fixed_size<16>>
    simd_unchecked_load(
        const float* ptr,
        basic_simd_mask<float, simd_abi::avx512_fixed_size<16>> const& mask,
        simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<float, simd_abi::avx512_fixed_size<16>>(ptr, mask, flag);
}

template <typename SimdType, typename... Flags>
  requires std::same_as<typename SimdType::abi_type,
                        simd_abi::avx512_fixed_size<16>>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
    basic_simd<float, simd_abi::avx512_fixed_size<16>>
    simd_unchecked_load(
        const float* ptr,
        basic_simd_mask<float, simd_abi::avx512_fixed_size<16>> const& mask,
        simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<float, simd_abi::avx512_fixed_size<16>>(ptr, mask, flag);
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
    basic_simd<float, simd_abi::avx512_fixed_size<16>>
    simd_partial_load(
        const float* ptr,
        basic_simd_mask<float, simd_abi::avx512_fixed_size<16>> const& mask,
        simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<float, simd_abi::avx512_fixed_size<16>>(ptr, mask, flag);
}

template <typename SimdType, typename... Flags>
  requires std::same_as<typename SimdType::abi_type,
                        simd_abi::avx512_fixed_size<16>>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
    basic_simd<float, simd_abi::avx512_fixed_size<16>>
    simd_partial_load(
        const float* ptr,
        basic_simd_mask<float, simd_abi::avx512_fixed_size<16>> const& mask,
        simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<float, simd_abi::avx512_fixed_size<16>>(ptr, mask, flag);
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION void simd_unchecked_store(
    basic_simd<float, simd_abi::avx512_fixed_size<16>> const& simd, float* ptr,
    simd_flags<Flags...> = simd_flag_default) {
  if constexpr (std::is_same_v<simd_flags<Flags...>,
                               simd_flags<simd_alignment_vector_aligned>>) {
    _mm512_store_ps(ptr, static_cast<__m512>(simd));
  } else {
    _mm512_storeu_ps(ptr, static_cast<__m512>(simd));
  }
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION void simd_unchecked_store(
    basic_simd<float, simd_abi::avx512_fixed_size<16>> const& simd, float* ptr,
    basic_simd_mask<float, simd_abi::avx512_fixed_size<16>> const& mask,
    simd_flags<Flags...> = simd_flag_default) {
  if constexpr (std::is_same_v<simd_flags<Flags...>,
                               simd_flags<simd_alignment_vector_aligned>>) {
    _mm512_mask_store_ps(ptr, static_cast<__mmask16>(mask),
                         static_cast<__m512>(simd));
  } else {
    _mm512_mask_storeu_ps(ptr, static_cast<__mmask16>(mask),
                          static_cast<__m512>(simd));
  }
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION void simd_partial_store(
    basic_simd<float, simd_abi::avx512_fixed_size<16>> const& simd, float* ptr,
    basic_simd_mask<float, simd_abi::avx512_fixed_size<16>> const& mask,
    simd_flags<Flags...> = simd_flag_default) {
  if constexpr (std::is_same_v<simd_flags<Flags...>,
                               simd_flags<simd_alignment_vector_aligned>>) {
    _mm512_mask_store_ps(ptr, static_cast<__mmask16>(mask),
                         static_cast<__m512>(simd));
  } else {
    _mm512_mask_storeu_ps(ptr, static_cast<__mmask16>(mask),
                          static_cast<__m512>(simd));
  }
}

#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_5
KOKKOS_DEPRECATED_WITH_COMMENT("Use select instead.")
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<float, simd_abi::avx512_fixed_size<16>> condition(
    basic_simd_mask<float, simd_abi::avx512_fixed_size<16>> const& a,
    basic_simd<float, simd_abi::avx512_fixed_size<16>> const& b,
    basic_simd<float, simd_abi::avx512_fixed_size<16>> const& c) {
  return basic_simd<float, simd_abi::avx512_fixed_size<16>>(
      _mm512_mask_blend_ps(static_cast<__mmask16>(a), static_cast<__m512>(c),
                           static_cast<__m512>(b)));
}
#endif

template <>
class basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>> {
  __m256i m_value;

 public:
  using value_type = std::int32_t;
  using abi_type   = simd_abi::avx512_fixed_size<8>;
  using mask_type  = basic_simd_mask<value_type, abi_type>;

  static constexpr std::integral_constant<Impl::simd_size_t, 8> size{};

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd() noexcept = default;
  template <class U>
    requires std::convertible_to<U, value_type>
  // NOLINTNEXTLINE(bugprone-forwarding-reference-overload)
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd(U&& value) noexcept
      : m_value(_mm256_set1_epi32(value_type(value))) {}
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      __m256i const& value_in) noexcept
      : m_value(value_in) {}
  template <typename U>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit(
      Impl::needs_explicit_conversion_v<U, value_type>)
      basic_simd(basic_simd<U, abi_type> const& other) noexcept
      : m_value(basic_simd([&](Impl::simd_size_t i) {
          return static_cast<value_type>(other[i]);
        })) {}
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<double, abi_type> const& other) noexcept;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<float, abi_type> const& other) noexcept;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<std::uint32_t, abi_type> const& other) noexcept;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<std::int64_t, abi_type> const& other) noexcept;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<std::uint64_t, abi_type> const& other) noexcept;
  template <class G>
    requires Impl::InvocableWithReturnType<
        G, value_type, std::integral_constant<Impl::simd_size_t, 0>>
  // NOLINTNEXTLINE(bugprone-forwarding-reference-overload)
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      G&& gen) noexcept
      : m_value(_mm256_setr_epi32(
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 0>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 1>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 2>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 3>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 4>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 5>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 6>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 7>())))) {}
  template <typename... Flags>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      value_type const* ptr, simd_flags<Flags...> = {}) noexcept {
    if constexpr (std::is_same_v<simd_flags<Flags...>,
                                 simd_flags<simd_alignment_vector_aligned>>) {
      m_value =
          _mm256_maskz_load_epi32(static_cast<__mmask8>(mask_type(true)), ptr);
    } else {
      m_value =
          _mm256_maskz_loadu_epi32(static_cast<__mmask8>(mask_type(true)), ptr);
    }
  }
  template <typename... Flags>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      const value_type* ptr, mask_type const& mask,
      simd_flags<Flags...> = {}) noexcept {
    if constexpr (std::is_same_v<simd_flags<Flags...>,
                                 simd_flags<simd_alignment_vector_aligned>>) {
      m_value = _mm256_maskz_load_epi32(static_cast<__mmask8>(mask), ptr);
    } else {
      m_value = _mm256_maskz_loadu_epi32(static_cast<__mmask8>(mask), ptr);
    }
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION value_type
  operator[](Impl::simd_size_t i) const {
// _mm256_cvtsi256_si32 was not added in GCC until 11
#if defined(KOKKOS_COMPILER_GNU) && (KOKKOS_COMPILER_GNU < 1100)
    value_type tmp[size()];
    _mm256_mask_storeu_epi32(tmp, static_cast<__mmask8>(mask_type(true)),
                             m_value);
    return tmp[i];
#else
    auto index = _mm256_set1_epi32(i);
    auto tmp   = _mm256_permutevar8x32_epi32(m_value, index);
    return _mm256_cvtsi256_si32(tmp);
#endif
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit operator __m256i()
      const noexcept {
    return m_value;
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd operator~() const noexcept {
    return basic_simd(
        _mm256_andnot_si256(m_value, basic_simd(~value_type(0)).m_value));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd operator-() const noexcept {
    return basic_simd(_mm256_sub_epi32(_mm256_set1_epi32(0), m_value));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator+(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>(
        _mm256_add_epi32(static_cast<__m256i>(lhs), static_cast<__m256i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator-(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>(
        _mm256_sub_epi32(static_cast<__m256i>(lhs), static_cast<__m256i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator*(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(_mm256_mullo_epi32(static_cast<__m256i>(lhs),
                                         static_cast<__m256i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator&(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm256_and_si256(static_cast<__m256i>(lhs), static_cast<__m256i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator|(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm256_or_si256(static_cast<__m256i>(lhs), static_cast<__m256i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator^(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm256_xor_si256(static_cast<__m256i>(lhs), static_cast<__m256i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator<<(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(_mm256_sllv_epi32(static_cast<__m256i>(lhs),
                                        static_cast<__m256i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator>>(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(_mm256_srav_epi32(static_cast<__m256i>(lhs),
                                        static_cast<__m256i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator<<(
      basic_simd const& lhs, Impl::simd_size_t rhs) noexcept {
    return basic_simd(_mm256_slli_epi32(static_cast<__m256i>(lhs), rhs));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator>>(
      basic_simd const& lhs, Impl::simd_size_t rhs) noexcept {
    return basic_simd(_mm256_srai_epi32(static_cast<__m256i>(lhs), rhs));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator==(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm256_cmpeq_epi32_mask(static_cast<__m256i>(lhs),
                                             static_cast<__m256i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator!=(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm256_cmpneq_epi32_mask(static_cast<__m256i>(lhs),
                                              static_cast<__m256i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator>=(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm256_cmple_epi32_mask(static_cast<__m256i>(rhs),
                                             static_cast<__m256i>(lhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator<=(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm256_cmple_epi32_mask(static_cast<__m256i>(lhs),
                                             static_cast<__m256i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator>(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm256_cmplt_epi32_mask(static_cast<__m256i>(rhs),
                                             static_cast<__m256i>(lhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator<(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm256_cmplt_epi32_mask(static_cast<__m256i>(lhs),
                                             static_cast<__m256i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd impl_simd_select(
      mask_type const& mask, basic_simd const& a,
      basic_simd const& b) noexcept {
    return basic_simd(_mm256_mask_blend_epi32(static_cast<__mmask8>(mask),
                                              b.m_value, a.m_value));
  }
};

}  // namespace Experimental

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    std::int32_t, Experimental::simd_abi::avx512_fixed_size<8>>
abs(Experimental::basic_simd<
    std::int32_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  __m256i const rhs = static_cast<__m256i>(a);
  return Experimental::basic_simd<std::int32_t,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm256_abs_epi32(rhs));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
floor(Experimental::basic_simd<
      std::int32_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_cvtepi32_pd(static_cast<__m256i>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
ceil(Experimental::basic_simd<
     std::int32_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_cvtepi32_pd(static_cast<__m256i>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
round(Experimental::basic_simd<
      std::int32_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_cvtepi32_pd(static_cast<__m256i>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
trunc(Experimental::basic_simd<
      std::int32_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_cvtepi32_pd(static_cast<__m256i>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<std::int32_t,
                         Experimental::simd_abi::avx512_fixed_size<8>>
max(Experimental::basic_simd<
        std::int32_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a,
    Experimental::basic_simd<
        std::int32_t, Experimental::simd_abi::avx512_fixed_size<8>> const& b) {
  return Experimental::basic_simd<std::int32_t,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm256_max_epi32(static_cast<__m256i>(a), static_cast<__m256i>(b)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<std::int32_t,
                         Experimental::simd_abi::avx512_fixed_size<8>>
min(Experimental::basic_simd<
        std::int32_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a,
    Experimental::basic_simd<
        std::int32_t, Experimental::simd_abi::avx512_fixed_size<8>> const& b) {
  return Experimental::basic_simd<std::int32_t,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm256_min_epi32(static_cast<__m256i>(a), static_cast<__m256i>(b)));
}

namespace Experimental {

template <typename SimdType, typename... Flags>
  requires std::same_as<typename SimdType::abi_type,
                        simd_abi::avx512_fixed_size<8>>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>
    simd_unchecked_load(const std::int32_t* ptr,
                        simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>(ptr, flag);
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd<std::int32_t,
                                                 simd_abi::avx512_fixed_size<8>>
simd_unchecked_load(
    const std::int32_t* ptr,
    basic_simd_mask<std::int32_t, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>(ptr, mask,
                                                                  flag);
}

template <typename SimdType, typename... Flags>
  requires std::same_as<typename SimdType::abi_type,
                        simd_abi::avx512_fixed_size<8>>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd<std::int32_t,
                                                 simd_abi::avx512_fixed_size<8>>
simd_unchecked_load(
    const std::int32_t* ptr,
    basic_simd_mask<std::int32_t, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>(ptr, mask,
                                                                  flag);
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd<std::int32_t,
                                                 simd_abi::avx512_fixed_size<8>>
simd_partial_load(
    const std::int32_t* ptr,
    basic_simd_mask<std::int32_t, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>(ptr, mask,
                                                                  flag);
}

template <typename SimdType, typename... Flags>
  requires std::same_as<typename SimdType::abi_type,
                        simd_abi::avx512_fixed_size<8>>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd<std::int32_t,
                                                 simd_abi::avx512_fixed_size<8>>
simd_partial_load(
    const std::int32_t* ptr,
    basic_simd_mask<std::int32_t, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>(ptr, mask,
                                                                  flag);
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION void simd_unchecked_store(
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>> const& simd,
    std::int32_t* ptr, simd_flags<Flags...> = simd_flag_default) {
  using mask_type =
      basic_simd_mask<std::int32_t, simd_abi::avx512_fixed_size<8>>;
  if constexpr (std::is_same_v<simd_flags<Flags...>,
                               simd_flags<simd_alignment_vector_aligned>>) {
    _mm256_mask_store_epi32(ptr, static_cast<__mmask8>(mask_type(true)),
                            static_cast<__m256i>(simd));
  } else {
    _mm256_mask_storeu_epi32(ptr, static_cast<__mmask8>(mask_type(true)),
                             static_cast<__m256i>(simd));
  }
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION void simd_unchecked_store(
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>> const& simd,
    std::int32_t* ptr,
    basic_simd_mask<std::int32_t, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> = simd_flag_default) {
  if constexpr (std::is_same_v<simd_flags<Flags...>,
                               simd_flags<simd_alignment_vector_aligned>>) {
    _mm256_mask_store_epi32(ptr, static_cast<__mmask8>(mask),
                            static_cast<__m256i>(simd));
  } else {
    _mm256_mask_storeu_epi32(ptr, static_cast<__mmask8>(mask),
                             static_cast<__m256i>(simd));
  }
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION void simd_partial_store(
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>> const& simd,
    std::int32_t* ptr,
    basic_simd_mask<std::int32_t, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> = simd_flag_default) {
  if constexpr (std::is_same_v<simd_flags<Flags...>,
                               simd_flags<simd_alignment_vector_aligned>>) {
    _mm256_mask_store_epi32(ptr, static_cast<__mmask8>(mask),
                            static_cast<__m256i>(simd));
  } else {
    _mm256_mask_storeu_epi32(ptr, static_cast<__mmask8>(mask),
                             static_cast<__m256i>(simd));
  }
}

#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_5
KOKKOS_DEPRECATED_WITH_COMMENT("Use select instead.")
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>> condition(
    basic_simd_mask<std::int32_t, simd_abi::avx512_fixed_size<8>> const& a,
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>> const& b,
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>> const& c) {
  return basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>(
      _mm256_mask_blend_epi32(static_cast<__mmask8>(a), static_cast<__m256i>(c),
                              static_cast<__m256i>(b)));
}
#endif

template <>
class basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>> {
  __m512i m_value;

 public:
  using value_type = std::int32_t;
  using abi_type   = simd_abi::avx512_fixed_size<16>;
  using mask_type  = basic_simd_mask<value_type, abi_type>;

  static constexpr std::integral_constant<Impl::simd_size_t, 16> size{};

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd() noexcept = default;
  template <class U>
    requires std::convertible_to<U, value_type>
  // NOLINTNEXTLINE(bugprone-forwarding-reference-overload)
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd(U&& value) noexcept
      : m_value(_mm512_set1_epi32(value_type(value))) {}
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      __m512i const& value_in) noexcept
      : m_value(value_in) {}
  template <typename U>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit(
      Impl::needs_explicit_conversion_v<U, value_type>)
      basic_simd(basic_simd<U, abi_type> const& other) noexcept
      : m_value(basic_simd([&](Impl::simd_size_t i) {
          return static_cast<value_type>(other[i]);
        })) {}
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<float, abi_type> const& other) noexcept;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<std::uint32_t, abi_type> const& other) noexcept;
  template <class G>
    requires Impl::InvocableWithReturnType<
        G, value_type, std::integral_constant<Impl::simd_size_t, 0>>
  // NOLINTNEXTLINE(bugprone-forwarding-reference-overload)
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      G&& gen) noexcept
      : m_value(_mm512_setr_epi32(
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 0>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 1>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 2>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 3>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 4>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 5>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 6>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 7>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 8>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 9>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 10>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 11>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 12>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 13>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 14>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 15>())))) {}
  template <typename... Flags>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      value_type const* ptr, simd_flags<Flags...> = {}) noexcept {
    if constexpr (std::is_same_v<simd_flags<Flags...>,
                                 simd_flags<simd_alignment_vector_aligned>>) {
      m_value = _mm512_load_epi32(ptr);
    } else {
      mask_type mask(true);
      m_value = _mm512_maskz_loadu_epi32(static_cast<__mmask16>(mask), ptr);
    }
  }
  template <typename... Flags>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      const value_type* ptr, mask_type const& mask,
      simd_flags<Flags...> = {}) noexcept {
    if constexpr (std::is_same_v<simd_flags<Flags...>,
                                 simd_flags<simd_alignment_vector_aligned>>) {
      m_value = _mm512_maskz_load_epi32(static_cast<__mmask16>(mask), ptr);
    } else {
      m_value = _mm512_maskz_loadu_epi32(static_cast<__mmask16>(mask), ptr);
    }
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION value_type
  operator[](Impl::simd_size_t i) const {
// _mm512_cvtsi512_si32 was not added in GCC until 11
#if defined(KOKKOS_COMPILER_GNU) && (KOKKOS_COMPILER_GNU < 1100)
    value_type tmp[size()];
    _mm512_mask_storeu_epi32(tmp, static_cast<__mmask16>(mask_type(true)),
                             m_value);
    return tmp[i];
#else
    auto index = _mm512_set1_epi32(i);
    auto tmp   = _mm512_permutexvar_epi32(index, m_value);
    return _mm512_cvtsi512_si32(tmp);
#endif
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd operator-() const noexcept {
    return basic_simd(_mm512_sub_epi32(_mm512_set1_epi32(0), m_value));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit operator __m512i()
      const noexcept {
    return m_value;
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd operator~() const noexcept {
    return basic_simd(
        _mm512_andnot_epi32(m_value, basic_simd(~value_type(0)).m_value));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator+(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>>(
        _mm512_add_epi32(static_cast<__m512i>(lhs), static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator-(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>>(
        _mm512_sub_epi32(static_cast<__m512i>(lhs), static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator*(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(_mm512_mullo_epi32(static_cast<__m512i>(lhs),
                                         static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator&(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm512_and_epi32(static_cast<__m512i>(lhs), static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator|(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm512_or_epi32(static_cast<__m512i>(lhs), static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator^(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm512_xor_epi32(static_cast<__m512i>(lhs), static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator<<(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(_mm512_sllv_epi32(static_cast<__m512i>(lhs),
                                        static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator<<(
      basic_simd const& lhs, Impl::simd_size_t rhs) noexcept {
    return basic_simd(_mm512_slli_epi32(static_cast<__m512i>(lhs), rhs));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator>>(
      basic_simd const& lhs, Impl::simd_size_t rhs) noexcept {
    return basic_simd(_mm512_srai_epi32(static_cast<__m512i>(lhs), rhs));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator>>(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(_mm512_srav_epi32(static_cast<__m512i>(lhs),
                                        static_cast<__m512i>(rhs)));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator==(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmpeq_epi32_mask(static_cast<__m512i>(lhs),
                                             static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator!=(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmpneq_epi32_mask(static_cast<__m512i>(lhs),
                                              static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator>=(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmple_epi32_mask(static_cast<__m512i>(rhs),
                                             static_cast<__m512i>(lhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator<=(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmple_epi32_mask(static_cast<__m512i>(lhs),
                                             static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator>(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmplt_epi32_mask(static_cast<__m512i>(rhs),
                                             static_cast<__m512i>(lhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator<(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmplt_epi32_mask(static_cast<__m512i>(lhs),
                                             static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd impl_simd_select(
      mask_type const& mask, basic_simd const& a,
      basic_simd const& b) noexcept {
    return basic_simd(_mm512_mask_blend_epi32(static_cast<__mmask16>(mask),
                                              b.m_value, a.m_value));
  }
};

}  // namespace Experimental

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    std::int32_t, Experimental::simd_abi::avx512_fixed_size<16>>
abs(Experimental::basic_simd<
    std::int32_t, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  __m512i const rhs = static_cast<__m512i>(a);
  return Experimental::basic_simd<
      std::int32_t, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_abs_epi32(rhs));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<16>>
floor(Experimental::basic_simd<
      std::int32_t, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_cvtepi32_ps(static_cast<__m512i>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<16>>
ceil(Experimental::basic_simd<
     std::int32_t, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_cvtepi32_ps(static_cast<__m512i>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<16>>
round(Experimental::basic_simd<
      std::int32_t, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_cvtepi32_ps(static_cast<__m512i>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<16>>
trunc(Experimental::basic_simd<
      std::int32_t, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_cvtepi32_ps(static_cast<__m512i>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<std::int32_t,
                         Experimental::simd_abi::avx512_fixed_size<16>>
max(Experimental::basic_simd<
        std::int32_t, Experimental::simd_abi::avx512_fixed_size<16>> const& a,
    Experimental::basic_simd<
        std::int32_t, Experimental::simd_abi::avx512_fixed_size<16>> const& b) {
  return Experimental::basic_simd<
      std::int32_t, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_max_epi32(static_cast<__m512i>(a), static_cast<__m512i>(b)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<std::int32_t,
                         Experimental::simd_abi::avx512_fixed_size<16>>
min(Experimental::basic_simd<
        std::int32_t, Experimental::simd_abi::avx512_fixed_size<16>> const& a,
    Experimental::basic_simd<
        std::int32_t, Experimental::simd_abi::avx512_fixed_size<16>> const& b) {
  return Experimental::basic_simd<
      std::int32_t, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_min_epi32(static_cast<__m512i>(a), static_cast<__m512i>(b)));
}

namespace Experimental {

template <typename SimdType, typename... Flags>
  requires std::same_as<typename SimdType::abi_type,
                        simd_abi::avx512_fixed_size<16>>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>>
    simd_unchecked_load(const std::int32_t* ptr,
                        simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>>(ptr, flag);
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd<
    std::int32_t, simd_abi::avx512_fixed_size<16>>
simd_unchecked_load(
    const std::int32_t* ptr,
    basic_simd_mask<std::int32_t, simd_abi::avx512_fixed_size<16>> const& mask,
    simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>>(ptr, mask,
                                                                   flag);
}

template <typename SimdType, typename... Flags>
  requires std::same_as<typename SimdType::abi_type,
                        simd_abi::avx512_fixed_size<16>>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd<
    std::int32_t, simd_abi::avx512_fixed_size<16>>
simd_unchecked_load(
    const std::int32_t* ptr,
    basic_simd_mask<std::int32_t, simd_abi::avx512_fixed_size<16>> const& mask,
    simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>>(ptr, mask,
                                                                   flag);
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd<
    std::int32_t, simd_abi::avx512_fixed_size<16>>
simd_partial_load(
    const std::int32_t* ptr,
    basic_simd_mask<std::int32_t, simd_abi::avx512_fixed_size<16>> const& mask,
    simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>>(ptr, mask,
                                                                   flag);
}

template <typename SimdType, typename... Flags>
  requires std::same_as<typename SimdType::abi_type,
                        simd_abi::avx512_fixed_size<16>>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd<
    std::int32_t, simd_abi::avx512_fixed_size<16>>
simd_partial_load(
    const std::int32_t* ptr,
    basic_simd_mask<std::int32_t, simd_abi::avx512_fixed_size<16>> const& mask,
    simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>>(ptr, mask,
                                                                   flag);
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION void simd_unchecked_store(
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>> const& simd,
    std::int32_t* ptr, simd_flags<Flags...> = simd_flag_default) {
  if constexpr (std::is_same_v<simd_flags<Flags...>,
                               simd_flags<simd_alignment_vector_aligned>>) {
    _mm512_store_epi32(ptr, static_cast<__m512i>(simd));
  } else {
    typename basic_simd<std::int32_t,
                        simd_abi::avx512_fixed_size<16>>::mask_type mask(true);
    _mm512_mask_storeu_epi32(ptr, static_cast<__mmask16>(mask),
                             static_cast<__m512i>(simd));
  }
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION void simd_unchecked_store(
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>> const& simd,
    std::int32_t* ptr,
    basic_simd_mask<std::int32_t, simd_abi::avx512_fixed_size<16>> const& mask,
    simd_flags<Flags...> = simd_flag_default) {
  if constexpr (std::is_same_v<simd_flags<Flags...>,
                               simd_flags<simd_alignment_vector_aligned>>) {
    _mm512_mask_store_epi32(ptr, static_cast<__mmask16>(mask),
                            static_cast<__m512i>(simd));
  } else {
    _mm512_mask_storeu_epi32(ptr, static_cast<__mmask16>(mask),
                             static_cast<__m512i>(simd));
  }
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION void simd_partial_store(
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>> const& simd,
    std::int32_t* ptr,
    basic_simd_mask<std::int32_t, simd_abi::avx512_fixed_size<16>> const& mask,
    simd_flags<Flags...> = simd_flag_default) {
  if constexpr (std::is_same_v<simd_flags<Flags...>,
                               simd_flags<simd_alignment_vector_aligned>>) {
    _mm512_mask_store_epi32(ptr, static_cast<__mmask16>(mask),
                            static_cast<__m512i>(simd));
  } else {
    _mm512_mask_storeu_epi32(ptr, static_cast<__mmask16>(mask),
                             static_cast<__m512i>(simd));
  }
}

#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_5
KOKKOS_DEPRECATED_WITH_COMMENT("Use select instead.")
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>> condition(
    basic_simd_mask<std::int32_t, simd_abi::avx512_fixed_size<16>> const& a,
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>> const& b,
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>> const& c) {
  return basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>>(
      _mm512_mask_blend_epi32(static_cast<__mmask16>(a),
                              static_cast<__m512i>(c),
                              static_cast<__m512i>(b)));
}
#endif

template <>
class basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>> {
  __m256i m_value;

 public:
  using value_type = std::uint32_t;
  using abi_type   = simd_abi::avx512_fixed_size<8>;
  using mask_type  = basic_simd_mask<value_type, abi_type>;

  static constexpr std::integral_constant<Impl::simd_size_t, 8> size{};

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd() noexcept = default;
  template <class U>
    requires std::convertible_to<U, value_type>
  // NOLINTNEXTLINE(bugprone-forwarding-reference-overload)
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd(U&& value) noexcept
      : m_value(_mm256_set1_epi32(
            Kokkos::bit_cast<std::int32_t>(value_type(value)))) {}
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      __m256i const& value_in) noexcept
      : m_value(value_in) {}
  template <typename U>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit(
      Impl::needs_explicit_conversion_v<U, value_type>)
      basic_simd(basic_simd<U, abi_type> const& other) noexcept
      : m_value(basic_simd([&](Impl::simd_size_t i) {
          return static_cast<value_type>(other[i]);
        })) {}
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<double, abi_type> const& other) noexcept;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<float, abi_type> const& other) noexcept;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<std::int32_t, abi_type> const& other) noexcept;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<std::int64_t, abi_type> const& other) noexcept;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<std::uint64_t, abi_type> const& other) noexcept;
  template <class G>
    requires Impl::InvocableWithReturnType<
        G, value_type, std::integral_constant<Impl::simd_size_t, 0>>
  // NOLINTNEXTLINE(bugprone-forwarding-reference-overload)
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      G&& gen) noexcept
      : m_value(_mm256_setr_epi32(
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 0>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 1>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 2>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 3>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 4>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 5>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 6>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 7>())))) {}
  template <typename... Flags>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      value_type const* ptr, simd_flags<Flags...> = {}) noexcept {
    if constexpr (std::is_same_v<simd_flags<Flags...>,
                                 simd_flags<simd_alignment_vector_aligned>>) {
      m_value =
          _mm256_maskz_load_epi32(static_cast<__mmask8>(mask_type(true)), ptr);
    } else {
      m_value =
          _mm256_maskz_loadu_epi32(static_cast<__mmask8>(mask_type(true)), ptr);
    }
  }
  template <typename... Flags>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      const value_type* ptr, mask_type const& mask,
      simd_flags<Flags...> = {}) noexcept {
    if constexpr (std::is_same_v<simd_flags<Flags...>,
                                 simd_flags<simd_alignment_vector_aligned>>) {
      m_value = _mm256_maskz_load_epi32(static_cast<__mmask8>(mask), ptr);
    } else {
      m_value = _mm256_maskz_loadu_epi32(static_cast<__mmask8>(mask), ptr);
    }
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION value_type
  operator[](Impl::simd_size_t i) const {
// _mm256_cvtsi256_si32 was not added in GCC until 11
#if defined(KOKKOS_COMPILER_GNU) && (KOKKOS_COMPILER_GNU < 1100)
    value_type tmp[size()];
    _mm256_mask_storeu_epi32(tmp, static_cast<__mmask8>(mask_type(true)),
                             m_value);
    return tmp[i];
#else
    auto index = _mm256_set1_epi32(i);
    auto tmp   = _mm256_permutevar8x32_epi32(m_value, index);
    return _mm256_cvtsi256_si32(tmp);
#endif
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit operator __m256i()
      const noexcept {
    return m_value;
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd operator~() const noexcept {
    return basic_simd(
        _mm256_andnot_si256(m_value, basic_simd(~value_type(0)).m_value));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd operator-() const noexcept {
    return basic_simd(_mm256_sub_epi32(_mm256_setzero_si256(), m_value));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator+(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm256_add_epi32(static_cast<__m256i>(lhs), static_cast<__m256i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator-(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm256_sub_epi32(static_cast<__m256i>(lhs), static_cast<__m256i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator*(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(_mm256_mullo_epi32(static_cast<__m256i>(lhs),
                                         static_cast<__m256i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator&(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm256_and_si256(static_cast<__m256i>(lhs), static_cast<__m256i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator|(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm256_or_si256(static_cast<__m256i>(lhs), static_cast<__m256i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator^(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm256_xor_si256(static_cast<__m256i>(lhs), static_cast<__m256i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator<<(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(_mm256_sllv_epi32(static_cast<__m256i>(lhs),
                                        static_cast<__m256i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator>>(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(_mm256_srlv_epi32(static_cast<__m256i>(lhs),
                                        static_cast<__m256i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator<<(
      basic_simd const& lhs, Impl::simd_size_t rhs) noexcept {
    return basic_simd(_mm256_slli_epi32(static_cast<__m256i>(lhs), rhs));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator>>(
      basic_simd const& lhs, Impl::simd_size_t rhs) noexcept {
    return basic_simd(_mm256_srli_epi32(static_cast<__m256i>(lhs), rhs));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator==(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm256_cmpeq_epu32_mask(static_cast<__m256i>(lhs),
                                             static_cast<__m256i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator!=(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm256_cmpneq_epu32_mask(static_cast<__m256i>(lhs),
                                              static_cast<__m256i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator>=(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm256_cmple_epu32_mask(static_cast<__m256i>(rhs),
                                             static_cast<__m256i>(lhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator<=(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm256_cmple_epu32_mask(static_cast<__m256i>(lhs),
                                             static_cast<__m256i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator>(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm256_cmplt_epu32_mask(static_cast<__m256i>(rhs),
                                             static_cast<__m256i>(lhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator<(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm256_cmplt_epu32_mask(static_cast<__m256i>(lhs),
                                             static_cast<__m256i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd impl_simd_select(
      mask_type const& mask, basic_simd const& a,
      basic_simd const& b) noexcept {
    return basic_simd(_mm256_mask_blend_epi32(static_cast<__mmask8>(mask),
                                              b.m_value, a.m_value));
  }
};

}  // namespace Experimental

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    std::uint32_t, Experimental::simd_abi::avx512_fixed_size<8>>
abs(Experimental::basic_simd<
    std::uint32_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return a;
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
floor(Experimental::basic_simd<
      std::uint32_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_cvtepu32_pd(static_cast<__m256i>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
ceil(Experimental::basic_simd<
     std::uint32_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_cvtepu32_pd(static_cast<__m256i>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
round(Experimental::basic_simd<
      std::uint32_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_cvtepu32_pd(static_cast<__m256i>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
trunc(Experimental::basic_simd<
      std::uint32_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_cvtepu32_pd(static_cast<__m256i>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<std::uint32_t,
                         Experimental::simd_abi::avx512_fixed_size<8>>
max(Experimental::basic_simd<
        std::uint32_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a,
    Experimental::basic_simd<
        std::uint32_t, Experimental::simd_abi::avx512_fixed_size<8>> const& b) {
  return Experimental::basic_simd<std::uint32_t,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm256_max_epu32(static_cast<__m256i>(a), static_cast<__m256i>(b)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<std::uint32_t,
                         Experimental::simd_abi::avx512_fixed_size<8>>
min(Experimental::basic_simd<
        std::uint32_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a,
    Experimental::basic_simd<
        std::uint32_t, Experimental::simd_abi::avx512_fixed_size<8>> const& b) {
  return Experimental::basic_simd<std::uint32_t,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm256_min_epu32(static_cast<__m256i>(a), static_cast<__m256i>(b)));
}

namespace Experimental {

template <typename SimdType, typename... Flags>
  requires std::same_as<typename SimdType::abi_type,
                        simd_abi::avx512_fixed_size<8>>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>>
    simd_unchecked_load(const std::uint32_t* ptr,
                        simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>>(ptr, flag);
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd<std::uint32_t,
                                                 simd_abi::avx512_fixed_size<8>>
simd_unchecked_load(
    const std::uint32_t* ptr,
    basic_simd_mask<std::uint32_t, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>>(ptr, mask,
                                                                   flag);
}

template <typename SimdType, typename... Flags>
  requires std::same_as<typename SimdType::abi_type,
                        simd_abi::avx512_fixed_size<8>>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd<std::uint32_t,
                                                 simd_abi::avx512_fixed_size<8>>
simd_unchecked_load(
    const std::uint32_t* ptr,
    basic_simd_mask<std::uint32_t, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>>(ptr, mask,
                                                                   flag);
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd<std::uint32_t,
                                                 simd_abi::avx512_fixed_size<8>>
simd_partial_load(
    const std::uint32_t* ptr,
    basic_simd_mask<std::uint32_t, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>>(ptr, mask,
                                                                   flag);
}

template <typename SimdType, typename... Flags>
  requires std::same_as<typename SimdType::abi_type,
                        simd_abi::avx512_fixed_size<8>>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd<std::uint32_t,
                                                 simd_abi::avx512_fixed_size<8>>
simd_partial_load(
    const std::uint32_t* ptr,
    basic_simd_mask<std::uint32_t, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>>(ptr, mask,
                                                                   flag);
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION void simd_unchecked_store(
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>> const& simd,
    std::uint32_t* ptr, simd_flags<Flags...> = simd_flag_default) {
  using mask_type =
      basic_simd_mask<std::uint32_t, simd_abi::avx512_fixed_size<8>>;
  if constexpr (std::is_same_v<simd_flags<Flags...>,
                               simd_flags<simd_alignment_vector_aligned>>) {
    _mm256_mask_store_epi32(ptr, static_cast<__mmask8>(mask_type(true)),
                            static_cast<__m256i>(simd));
  } else {
    _mm256_mask_storeu_epi32(ptr, static_cast<__mmask8>(mask_type(true)),
                             static_cast<__m256i>(simd));
  }
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION void simd_unchecked_store(
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>> const& simd,
    std::uint32_t* ptr,
    basic_simd_mask<std::uint32_t, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> = simd_flag_default) {
  if constexpr (std::is_same_v<simd_flags<Flags...>,
                               simd_flags<simd_alignment_vector_aligned>>) {
    _mm256_mask_store_epi32(ptr, static_cast<__mmask8>(mask),
                            static_cast<__m256i>(simd));
  } else {
    _mm256_mask_storeu_epi32(ptr, static_cast<__mmask8>(mask),
                             static_cast<__m256i>(simd));
  }
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION void simd_partial_store(
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>> const& simd,
    std::uint32_t* ptr,
    basic_simd_mask<std::uint32_t, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> = simd_flag_default) {
  if constexpr (std::is_same_v<simd_flags<Flags...>,
                               simd_flags<simd_alignment_vector_aligned>>) {
    _mm256_mask_store_epi32(ptr, static_cast<__mmask8>(mask),
                            static_cast<__m256i>(simd));
  } else {
    _mm256_mask_storeu_epi32(ptr, static_cast<__mmask8>(mask),
                             static_cast<__m256i>(simd));
  }
}

#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_5
KOKKOS_DEPRECATED_WITH_COMMENT("Use select instead.")
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>> condition(
    basic_simd_mask<std::uint32_t, simd_abi::avx512_fixed_size<8>> const& a,
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>> const& b,
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>> const& c) {
  return basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>>(
      _mm256_mask_blend_epi32(static_cast<__mmask8>(a), static_cast<__m256i>(c),
                              static_cast<__m256i>(b)));
}
#endif

template <>
class basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<16>> {
  __m512i m_value;

 public:
  using value_type = std::uint32_t;
  using abi_type   = simd_abi::avx512_fixed_size<16>;
  using mask_type  = basic_simd_mask<value_type, abi_type>;

  static constexpr std::integral_constant<Impl::simd_size_t, 16> size{};

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd() noexcept = default;
  template <class U>
    requires std::convertible_to<U, value_type>
  // NOLINTNEXTLINE(bugprone-forwarding-reference-overload)
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd(U&& value) noexcept
      : m_value(_mm512_set1_epi32(
            Kokkos::bit_cast<std::int32_t>(value_type(value)))) {}
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      __m512i const& value_in) noexcept
      : m_value(value_in) {}
  template <typename U>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit(
      Impl::needs_explicit_conversion_v<U, value_type>)
      basic_simd(basic_simd<U, abi_type> const& other) noexcept
      : m_value(basic_simd([&](Impl::simd_size_t i) {
          return static_cast<value_type>(other[i]);
        })) {}
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<float, abi_type> const& other) noexcept;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<std::int32_t, abi_type> const& other) noexcept;
  template <class G>
    requires Impl::InvocableWithReturnType<
        G, value_type, std::integral_constant<Impl::simd_size_t, 0>>
  // NOLINTNEXTLINE(bugprone-forwarding-reference-overload)
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      G&& gen) noexcept
      : m_value(_mm512_setr_epi32(
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 0>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 1>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 2>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 3>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 4>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 5>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 6>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 7>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 8>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 9>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 10>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 11>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 12>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 13>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 14>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 15>())))) {}
  template <typename... Flags>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      value_type const* ptr, simd_flags<Flags...> = {}) noexcept {
    if constexpr (std::is_same_v<simd_flags<Flags...>,
                                 simd_flags<simd_alignment_vector_aligned>>) {
      m_value = _mm512_load_epi32(ptr);
    } else {
      mask_type mask(true);
      m_value = _mm512_maskz_loadu_epi32(static_cast<__mmask16>(mask), ptr);
    }
  }
  template <typename... Flags>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      const value_type* ptr, mask_type const& mask,
      simd_flags<Flags...> = {}) noexcept {
    if constexpr (std::is_same_v<simd_flags<Flags...>,
                                 simd_flags<simd_alignment_vector_aligned>>) {
      m_value = _mm512_maskz_load_epi32(static_cast<__mmask16>(mask), ptr);
    } else {
      m_value = _mm512_maskz_loadu_epi32(static_cast<__mmask16>(mask), ptr);
    }
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION value_type
  operator[](Impl::simd_size_t i) const {
// _mm512_cvtsi512_si32 was not added in GCC until 11
#if defined(KOKKOS_COMPILER_GNU) && (KOKKOS_COMPILER_GNU < 1100)
    value_type tmp[size()];
    _mm512_mask_storeu_epi32(tmp, static_cast<__mmask16>(mask_type(true)),
                             m_value);
    return tmp[i];
#else
    auto index = _mm512_set1_epi32(i);
    auto tmp   = _mm512_permutexvar_epi32(index, m_value);
    return _mm512_cvtsi512_si32(tmp);
#endif
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit operator __m512i()
      const {
    return m_value;
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd operator~() const noexcept {
    return basic_simd(
        _mm512_andnot_epi32(m_value, basic_simd(~value_type(0)).m_value));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd operator-() const noexcept {
    return basic_simd(_mm512_sub_epi32(_mm512_setzero_si512(), m_value));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator+(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm512_add_epi32(static_cast<__m512i>(lhs), static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator-(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm512_sub_epi32(static_cast<__m512i>(lhs), static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator*(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(_mm512_mullo_epi32(static_cast<__m512i>(lhs),
                                         static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator&(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm512_and_epi32(static_cast<__m512i>(lhs), static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator|(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm512_or_epi32(static_cast<__m512i>(lhs), static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator^(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm512_xor_epi32(static_cast<__m512i>(lhs), static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator<<(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(_mm512_sllv_epi32(static_cast<__m512i>(lhs),
                                        static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator>>(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(_mm512_srlv_epi32(static_cast<__m512i>(lhs),
                                        static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator<<(
      basic_simd const& lhs, Impl::simd_size_t rhs) noexcept {
    return basic_simd(_mm512_slli_epi32(static_cast<__m512i>(lhs), rhs));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator>>(
      basic_simd const& lhs, Impl::simd_size_t rhs) noexcept {
    return basic_simd(_mm512_srli_epi32(static_cast<__m512i>(lhs), rhs));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator==(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmpeq_epu32_mask(static_cast<__m512i>(lhs),
                                             static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator!=(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmpneq_epu32_mask(static_cast<__m512i>(lhs),
                                              static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator>=(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmple_epu32_mask(static_cast<__m512i>(rhs),
                                             static_cast<__m512i>(lhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator<=(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmple_epu32_mask(static_cast<__m512i>(lhs),
                                             static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator>(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmplt_epu32_mask(static_cast<__m512i>(rhs),
                                             static_cast<__m512i>(lhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator<(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmplt_epu32_mask(static_cast<__m512i>(lhs),
                                             static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd impl_simd_select(
      mask_type const& mask, basic_simd const& a,
      basic_simd const& b) noexcept {
    return basic_simd(_mm512_mask_blend_epi32(static_cast<__mmask16>(mask),
                                              b.m_value, a.m_value));
  }
};

}  // namespace Experimental

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    std::uint32_t, Experimental::simd_abi::avx512_fixed_size<16>>
abs(Experimental::basic_simd<
    std::uint32_t, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  return a;
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<16>>
floor(Experimental::basic_simd<
      std::uint32_t, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_cvtepu32_ps(static_cast<__m512i>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<16>>
ceil(Experimental::basic_simd<
     std::uint32_t, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_cvtepu32_ps(static_cast<__m512i>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<16>>
round(Experimental::basic_simd<
      std::uint32_t, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_cvtepu32_ps(static_cast<__m512i>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    float, Experimental::simd_abi::avx512_fixed_size<16>>
trunc(Experimental::basic_simd<
      std::uint32_t, Experimental::simd_abi::avx512_fixed_size<16>> const& a) {
  return Experimental::basic_simd<
      float, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_cvtepu32_ps(static_cast<__m512i>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<std::uint32_t,
                         Experimental::simd_abi::avx512_fixed_size<16>>
max(Experimental::basic_simd<
        std::uint32_t, Experimental::simd_abi::avx512_fixed_size<16>> const& a,
    Experimental::basic_simd<
        std::uint32_t, Experimental::simd_abi::avx512_fixed_size<16>> const&
        b) {
  return Experimental::basic_simd<
      std::uint32_t, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_max_epu32(static_cast<__m512i>(a), static_cast<__m512i>(b)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<std::uint32_t,
                         Experimental::simd_abi::avx512_fixed_size<16>>
min(Experimental::basic_simd<
        std::uint32_t, Experimental::simd_abi::avx512_fixed_size<16>> const& a,
    Experimental::basic_simd<
        std::uint32_t, Experimental::simd_abi::avx512_fixed_size<16>> const&
        b) {
  return Experimental::basic_simd<
      std::uint32_t, Experimental::simd_abi::avx512_fixed_size<16>>(
      _mm512_min_epu32(static_cast<__m512i>(a), static_cast<__m512i>(b)));
}

namespace Experimental {

template <typename SimdType, typename... Flags>
  requires std::same_as<typename SimdType::abi_type,
                        simd_abi::avx512_fixed_size<16>>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<16>>
    simd_unchecked_load(const std::uint32_t* ptr,
                        simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<16>>(ptr, flag);
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd<
    std::uint32_t, simd_abi::avx512_fixed_size<16>>
simd_unchecked_load(
    const std::uint32_t* ptr,
    basic_simd_mask<std::uint32_t, simd_abi::avx512_fixed_size<16>> const& mask,
    simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<16>>(ptr, mask,
                                                                    flag);
}

template <typename SimdType, typename... Flags>
  requires std::same_as<typename SimdType::abi_type,
                        simd_abi::avx512_fixed_size<16>>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd<
    std::uint32_t, simd_abi::avx512_fixed_size<16>>
simd_unchecked_load(
    const std::uint32_t* ptr,
    basic_simd_mask<std::uint32_t, simd_abi::avx512_fixed_size<16>> const& mask,
    simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<16>>(ptr, mask,
                                                                    flag);
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd<
    std::uint32_t, simd_abi::avx512_fixed_size<16>>
simd_partial_load(
    const std::uint32_t* ptr,
    basic_simd_mask<std::uint32_t, simd_abi::avx512_fixed_size<16>> const& mask,
    simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<16>>(ptr, mask,
                                                                    flag);
}

template <typename SimdType, typename... Flags>
  requires std::same_as<typename SimdType::abi_type,
                        simd_abi::avx512_fixed_size<16>>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd<
    std::uint32_t, simd_abi::avx512_fixed_size<16>>
simd_partial_load(
    const std::uint32_t* ptr,
    basic_simd_mask<std::uint32_t, simd_abi::avx512_fixed_size<16>> const& mask,
    simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<16>>(ptr, mask,
                                                                    flag);
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION void simd_unchecked_store(
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<16>> const& simd,
    std::uint32_t* ptr, simd_flags<Flags...> = simd_flag_default) {
  if constexpr (std::is_same_v<simd_flags<Flags...>,
                               simd_flags<simd_alignment_vector_aligned>>) {
    _mm512_store_epi32(ptr, static_cast<__m512i>(simd));
  } else {
    typename basic_simd<std::uint32_t,
                        simd_abi::avx512_fixed_size<16>>::mask_type mask(true);
    _mm512_mask_storeu_epi32(ptr, static_cast<__mmask16>(mask),
                             static_cast<__m512i>(simd));
  }
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION void simd_unchecked_store(
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<16>> const& simd,
    std::uint32_t* ptr,
    basic_simd_mask<std::uint32_t, simd_abi::avx512_fixed_size<16>> const& mask,
    simd_flags<Flags...> = simd_flag_default) {
  if constexpr (std::is_same_v<simd_flags<Flags...>,
                               simd_flags<simd_alignment_vector_aligned>>) {
    _mm512_mask_store_epi32(ptr, static_cast<__mmask16>(mask),
                            static_cast<__m512i>(simd));
  } else {
    _mm512_mask_storeu_epi32(ptr, static_cast<__mmask16>(mask),
                             static_cast<__m512i>(simd));
  }
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION void simd_partial_store(
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<16>> const& simd,
    std::uint32_t* ptr,
    basic_simd_mask<std::uint32_t, simd_abi::avx512_fixed_size<16>> const& mask,
    simd_flags<Flags...> = simd_flag_default) {
  if constexpr (std::is_same_v<simd_flags<Flags...>,
                               simd_flags<simd_alignment_vector_aligned>>) {
    _mm512_mask_store_epi32(ptr, static_cast<__mmask16>(mask),
                            static_cast<__m512i>(simd));
  } else {
    _mm512_mask_storeu_epi32(ptr, static_cast<__mmask16>(mask),
                             static_cast<__m512i>(simd));
  }
}

#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_5
KOKKOS_DEPRECATED_WITH_COMMENT("Use select instead.")
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd<
    std::uint32_t, simd_abi::avx512_fixed_size<16>>
condition(
    basic_simd_mask<std::uint32_t, simd_abi::avx512_fixed_size<16>> const& a,
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<16>> const& b,
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<16>> const& c) {
  return basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<16>>(
      _mm512_mask_blend_epi32(static_cast<__mmask16>(a),
                              static_cast<__m512i>(c),
                              static_cast<__m512i>(b)));
}
#endif

template <>
class basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>> {
  __m512i m_value;

 public:
  using value_type = std::int64_t;
  using abi_type   = simd_abi::avx512_fixed_size<8>;
  using mask_type  = basic_simd_mask<value_type, abi_type>;

  static constexpr std::integral_constant<Impl::simd_size_t, 8> size{};

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd() noexcept = default;
  template <class U>
    requires std::convertible_to<U, value_type>
  // NOLINTNEXTLINE(bugprone-forwarding-reference-overload)
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd(U&& value) noexcept
      : m_value(_mm512_set1_epi64(value_type(value))) {}
  template <typename U>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit(
      Impl::needs_explicit_conversion_v<U, value_type>)
      basic_simd(basic_simd<U, abi_type> const& other) noexcept
      : m_value(basic_simd([&](Impl::simd_size_t i) {
          return static_cast<value_type>(other[i]);
        })) {}
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<double, simd_abi::avx512_fixed_size<8>> const& other) noexcept;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>> const&
          other) noexcept;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<float, simd_abi::avx512_fixed_size<8>> const& other) noexcept;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd(
      basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>> const&
          other) noexcept;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd(
      basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>> const&
          other) noexcept;
  template <class G>
    requires Impl::InvocableWithReturnType<
        G, value_type, std::integral_constant<Impl::simd_size_t, 0>>
  // NOLINTNEXTLINE(bugprone-forwarding-reference-overload)
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      G&& gen) noexcept
      : m_value(_mm512_setr_epi64(
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 0>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 1>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 2>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 3>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 4>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 5>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 6>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 7>())))) {}
  template <typename... Flags>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      value_type const* ptr, simd_flags<Flags...> = {}) noexcept {
    if constexpr (std::is_same_v<simd_flags<Flags...>,
                                 simd_flags<simd_alignment_vector_aligned>>) {
      m_value = _mm512_load_si512(ptr);
    } else {
      m_value = _mm512_loadu_si512(ptr);
    }
  }
  template <typename... Flags>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      const value_type* ptr, mask_type const& mask,
      simd_flags<Flags...> = {}) noexcept {
    if constexpr (std::is_same_v<simd_flags<Flags...>,
                                 simd_flags<simd_alignment_vector_aligned>>) {
      m_value = _mm512_maskz_load_epi64(static_cast<__mmask8>(mask), ptr);
    } else {
      m_value = _mm512_maskz_loadu_epi64(static_cast<__mmask8>(mask), ptr);
    }
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr basic_simd(
      __m512i const& value_in)
      : m_value(value_in) {}
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION value_type
  operator[](Impl::simd_size_t i) const {
    value_type tmp[size()];
    _mm512_storeu_si512(tmp, m_value);
    return tmp[i];
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd operator-() const noexcept {
    return basic_simd(_mm512_sub_epi64(_mm512_set1_epi64(0), m_value));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit operator __m512i()
      const {
    return m_value;
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd operator~() const noexcept {
    return basic_simd(
        _mm512_andnot_epi64(m_value, basic_simd(~value_type(0)).m_value));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator+(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm512_add_epi64(static_cast<__m512i>(lhs), static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator-(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm512_sub_epi64(static_cast<__m512i>(lhs), static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator*(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(_mm512_mullo_epi64(static_cast<__m512i>(lhs),
                                         static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator&(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm512_and_epi64(static_cast<__m512i>(lhs), static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator|(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm512_or_epi64(static_cast<__m512i>(lhs), static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator^(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm512_xor_epi64(static_cast<__m512i>(lhs), static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator<<(
      basic_simd const& lhs, basic_simd const& rhs) {
    return basic_simd(_mm512_sllv_epi64(static_cast<__m512i>(lhs),
                                        static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator>>(
      basic_simd const& lhs, basic_simd const& rhs) {
    return basic_simd(_mm512_srav_epi64(static_cast<__m512i>(lhs),
                                        static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator<<(
      basic_simd const& lhs, Impl::simd_size_t rhs) {
    return basic_simd(_mm512_slli_epi64(static_cast<__m512i>(lhs), rhs));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator>>(
      basic_simd const& lhs, Impl::simd_size_t rhs) {
    return basic_simd(_mm512_srai_epi64(static_cast<__m512i>(lhs), rhs));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator==(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmpeq_epi64_mask(static_cast<__m512i>(lhs),
                                             static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator!=(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmpneq_epi64_mask(static_cast<__m512i>(lhs),
                                              static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator>=(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmple_epi64_mask(static_cast<__m512i>(rhs),
                                             static_cast<__m512i>(lhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator>(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmplt_epi64_mask(static_cast<__m512i>(rhs),
                                             static_cast<__m512i>(lhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator<=(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmple_epi64_mask(static_cast<__m512i>(lhs),
                                             static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator<(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmplt_epi64_mask(static_cast<__m512i>(lhs),
                                             static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd impl_simd_select(
      mask_type const& mask, basic_simd const& a,
      basic_simd const& b) noexcept {
    return basic_simd(_mm512_mask_blend_epi64(static_cast<__mmask8>(mask),
                                              b.m_value, a.m_value));
  }
};

}  // namespace Experimental

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    std::int64_t, Experimental::simd_abi::avx512_fixed_size<8>>
abs(Experimental::basic_simd<
    std::int64_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  __m512i const rhs = static_cast<__m512i>(a);
  return Experimental::basic_simd<std::int64_t,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_abs_epi64(rhs));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
floor(Experimental::basic_simd<
      std::int64_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_cvtepi64_pd(static_cast<__m512i>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
ceil(Experimental::basic_simd<
     std::int64_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_cvtepi64_pd(static_cast<__m512i>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
round(Experimental::basic_simd<
      std::int64_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_cvtepi64_pd(static_cast<__m512i>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
trunc(Experimental::basic_simd<
      std::int64_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_cvtepi64_pd(static_cast<__m512i>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<std::int64_t,
                         Experimental::simd_abi::avx512_fixed_size<8>>
max(Experimental::basic_simd<
        std::int64_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a,
    Experimental::basic_simd<
        std::int64_t, Experimental::simd_abi::avx512_fixed_size<8>> const& b) {
  return Experimental::basic_simd<std::int64_t,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_max_epi64(static_cast<__m512i>(a), static_cast<__m512i>(b)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<std::int64_t,
                         Experimental::simd_abi::avx512_fixed_size<8>>
min(Experimental::basic_simd<
        std::int64_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a,
    Experimental::basic_simd<
        std::int64_t, Experimental::simd_abi::avx512_fixed_size<8>> const& b) {
  return Experimental::basic_simd<std::int64_t,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_min_epi64(static_cast<__m512i>(a), static_cast<__m512i>(b)));
}

namespace Experimental {

template <typename SimdType, typename... Flags>
  requires std::same_as<typename SimdType::abi_type,
                        simd_abi::avx512_fixed_size<8>>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
    basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>>
    simd_unchecked_load(const std::int64_t* ptr,
                        simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>>(ptr, flag);
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd<std::int64_t,
                                                 simd_abi::avx512_fixed_size<8>>
simd_unchecked_load(
    const std::int64_t* ptr,
    basic_simd_mask<std::int64_t, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>>(ptr, mask,
                                                                  flag);
}

template <typename SimdType, typename... Flags>
  requires std::same_as<typename SimdType::abi_type,
                        simd_abi::avx512_fixed_size<8>>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd<std::int64_t,
                                                 simd_abi::avx512_fixed_size<8>>
simd_unchecked_load(
    const std::int64_t* ptr,
    basic_simd_mask<std::int64_t, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>>(ptr, mask,
                                                                  flag);
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd<std::int64_t,
                                                 simd_abi::avx512_fixed_size<8>>
simd_partial_load(
    const std::int64_t* ptr,
    basic_simd_mask<std::int64_t, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>>(ptr, mask,
                                                                  flag);
}

template <typename SimdType, typename... Flags>
  requires std::same_as<typename SimdType::abi_type,
                        simd_abi::avx512_fixed_size<8>>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd<std::int64_t,
                                                 simd_abi::avx512_fixed_size<8>>
simd_partial_load(
    const std::int64_t* ptr,
    basic_simd_mask<std::int64_t, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>>(ptr, mask,
                                                                  flag);
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION void simd_unchecked_store(
    basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>> const& simd,
    std::int64_t* ptr, simd_flags<Flags...> = simd_flag_default) {
  using mask_type =
      basic_simd_mask<std::int64_t, simd_abi::avx512_fixed_size<8>>;
  if constexpr (std::is_same_v<simd_flags<Flags...>,
                               simd_flags<simd_alignment_vector_aligned>>) {
    _mm512_mask_store_epi64(ptr, static_cast<__mmask8>(mask_type(true)),
                            static_cast<__m512i>(simd));
  } else {
    _mm512_mask_storeu_epi64(ptr, static_cast<__mmask8>(mask_type(true)),
                             static_cast<__m512i>(simd));
  }
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION void simd_unchecked_store(
    basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>> const& simd,
    std::int64_t* ptr,
    basic_simd_mask<std::int64_t, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> = simd_flag_default) {
  if constexpr (std::is_same_v<simd_flags<Flags...>,
                               simd_flags<simd_alignment_vector_aligned>>) {
    _mm512_mask_store_epi64(ptr, static_cast<__mmask8>(mask),
                            static_cast<__m512i>(simd));
  } else {
    _mm512_mask_storeu_epi64(ptr, static_cast<__mmask8>(mask),
                             static_cast<__m512i>(simd));
  }
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION void simd_partial_store(
    basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>> const& simd,
    std::int64_t* ptr,
    basic_simd_mask<std::int64_t, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> = simd_flag_default) {
  if constexpr (std::is_same_v<simd_flags<Flags...>,
                               simd_flags<simd_alignment_vector_aligned>>) {
    _mm512_mask_store_epi64(ptr, static_cast<__mmask8>(mask),
                            static_cast<__m512i>(simd));
  } else {
    _mm512_mask_storeu_epi64(ptr, static_cast<__mmask8>(mask),
                             static_cast<__m512i>(simd));
  }
}

#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_5
KOKKOS_DEPRECATED_WITH_COMMENT("Use select instead.")
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>> condition(
    basic_simd_mask<std::int64_t, simd_abi::avx512_fixed_size<8>> const& a,
    basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>> const& b,
    basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>> const& c) {
  return basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>>(
      _mm512_mask_blend_epi64(static_cast<__mmask8>(a), static_cast<__m512i>(c),
                              static_cast<__m512i>(b)));
}
#endif

template <>
class basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>> {
  __m512i m_value;

 public:
  using value_type = std::uint64_t;
  using abi_type   = simd_abi::avx512_fixed_size<8>;
  using mask_type  = basic_simd_mask<value_type, abi_type>;

  static constexpr std::integral_constant<Impl::simd_size_t, 8> size{};

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd() noexcept = default;
  template <class U>
    requires std::convertible_to<U, value_type>
  // NOLINTNEXTLINE(bugprone-forwarding-reference-overload)
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd(U&& value) noexcept
      : m_value(_mm512_set1_epi64(
            Kokkos::bit_cast<std::int64_t>(value_type(value)))) {}
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr basic_simd(
      __m512i const& value_in) noexcept
      : m_value(value_in) {}
  template <typename U>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit(
      Impl::needs_explicit_conversion_v<U, value_type>)
      basic_simd(basic_simd<U, abi_type> const& other) noexcept
      : m_value(basic_simd([&](Impl::simd_size_t i) {
          return static_cast<value_type>(other[i]);
        })) {}
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<double, simd_abi::avx512_fixed_size<8>> const& other) noexcept;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>> const&
          other) noexcept;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION explicit basic_simd(
      basic_simd<float, simd_abi::avx512_fixed_size<8>> const& other) noexcept;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd(
      basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>> const&
          other) noexcept;
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd(
      basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>> const&
          other) noexcept;
  template <class G>
    requires Impl::InvocableWithReturnType<
        G, value_type, std::integral_constant<Impl::simd_size_t, 0>>
  // NOLINTNEXTLINE(bugprone-forwarding-reference-overload)
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      G&& gen) noexcept
      : m_value(_mm512_setr_epi64(
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 0>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 1>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 2>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 3>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 4>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 5>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 6>())),
            static_cast<value_type>(
                gen(std::integral_constant<Impl::simd_size_t, 7>())))) {}
  template <typename... Flags>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      value_type const* ptr, simd_flags<Flags...> = {}) noexcept {
    if constexpr (std::is_same_v<simd_flags<Flags...>,
                                 simd_flags<simd_alignment_vector_aligned>>) {
      m_value = _mm512_load_si512(ptr);
    } else {
      m_value = _mm512_loadu_si512(ptr);
    }
  }
  template <typename... Flags>
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      const value_type* ptr, mask_type const& mask,
      simd_flags<Flags...> = {}) noexcept {
    if constexpr (std::is_same_v<simd_flags<Flags...>,
                                 simd_flags<simd_alignment_vector_aligned>>) {
      m_value = _mm512_maskz_load_epi64(static_cast<__mmask8>(mask), ptr);
    } else {
      m_value = _mm512_maskz_loadu_epi64(static_cast<__mmask8>(mask), ptr);
    }
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION value_type
  operator[](Impl::simd_size_t i) const {
    value_type tmp[size()];
    _mm512_storeu_si512(tmp, m_value);
    return tmp[i];
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit operator __m512i()
      const noexcept {
    return m_value;
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd operator~() const noexcept {
    return basic_simd(
        _mm512_andnot_epi64(m_value, basic_simd(~value_type(0)).m_value));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd operator-() const noexcept {
    return basic_simd(_mm512_sub_epi64(_mm512_setzero_si512(), m_value));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator+(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm512_add_epi64(static_cast<__m512i>(lhs), static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator-(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm512_sub_epi64(static_cast<__m512i>(lhs), static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator*(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(_mm512_mullo_epi64(static_cast<__m512i>(lhs),
                                         static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator&(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm512_and_epi64(static_cast<__m512i>(lhs), static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator|(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm512_or_epi64(static_cast<__m512i>(lhs), static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator^(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return basic_simd(
        _mm512_xor_epi64(static_cast<__m512i>(lhs), static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator>>(
      basic_simd const& lhs, Impl::simd_size_t rhs) noexcept {
    return _mm512_srli_epi64(static_cast<__m512i>(lhs), rhs);
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator>>(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return _mm512_srlv_epi64(static_cast<__m512i>(lhs),
                             static_cast<__m512i>(rhs));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator<<(
      basic_simd const& lhs, Impl::simd_size_t rhs) noexcept {
    return _mm512_slli_epi64(static_cast<__m512i>(lhs), rhs);
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd operator<<(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return _mm512_sllv_epi64(static_cast<__m512i>(lhs),
                             static_cast<__m512i>(rhs));
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator==(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmpeq_epu64_mask(static_cast<__m512i>(lhs),
                                             static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator!=(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmpneq_epu64_mask(static_cast<__m512i>(lhs),
                                              static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator>=(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmple_epu64_mask(static_cast<__m512i>(rhs),
                                             static_cast<__m512i>(lhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator<=(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmple_epu64_mask(static_cast<__m512i>(lhs),
                                             static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator>(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmplt_epu64_mask(static_cast<__m512i>(rhs),
                                             static_cast<__m512i>(lhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend mask_type operator<(
      basic_simd const& lhs, basic_simd const& rhs) noexcept {
    return mask_type(_mm512_cmplt_epu64_mask(static_cast<__m512i>(lhs),
                                             static_cast<__m512i>(rhs)));
  }
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION friend basic_simd impl_simd_select(
      mask_type const& mask, basic_simd const& a,
      basic_simd const& b) noexcept {
    return basic_simd(_mm512_mask_blend_epi64(static_cast<__mmask8>(mask),
                                              b.m_value, a.m_value));
  }
};

}  // namespace Experimental

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    std::uint64_t, Experimental::simd_abi::avx512_fixed_size<8>>
abs(Experimental::basic_simd<
    std::uint64_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return a;
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
floor(Experimental::basic_simd<
      std::uint64_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_cvtepu64_pd(static_cast<__m512i>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
ceil(Experimental::basic_simd<
     std::uint64_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_cvtepu64_pd(static_cast<__m512i>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
round(Experimental::basic_simd<
      std::uint64_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_cvtepu64_pd(static_cast<__m512i>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION Experimental::basic_simd<
    double, Experimental::simd_abi::avx512_fixed_size<8>>
trunc(Experimental::basic_simd<
      std::uint64_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a) {
  return Experimental::basic_simd<double,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_cvtepu64_pd(static_cast<__m512i>(a)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<std::uint64_t,
                         Experimental::simd_abi::avx512_fixed_size<8>>
max(Experimental::basic_simd<
        std::uint64_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a,
    Experimental::basic_simd<
        std::uint64_t, Experimental::simd_abi::avx512_fixed_size<8>> const& b) {
  return Experimental::basic_simd<std::uint64_t,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_max_epu64(static_cast<__m512i>(a), static_cast<__m512i>(b)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
Experimental::basic_simd<std::uint64_t,
                         Experimental::simd_abi::avx512_fixed_size<8>>
min(Experimental::basic_simd<
        std::uint64_t, Experimental::simd_abi::avx512_fixed_size<8>> const& a,
    Experimental::basic_simd<
        std::uint64_t, Experimental::simd_abi::avx512_fixed_size<8>> const& b) {
  return Experimental::basic_simd<std::uint64_t,
                                  Experimental::simd_abi::avx512_fixed_size<8>>(
      _mm512_min_epu64(static_cast<__m512i>(a), static_cast<__m512i>(b)));
}

namespace Experimental {

template <typename SimdType, typename... Flags>
  requires std::same_as<typename SimdType::abi_type,
                        simd_abi::avx512_fixed_size<8>>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
    basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>>
    simd_unchecked_load(const std::uint64_t* ptr,
                        simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>>(ptr, flag);
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd<std::uint64_t,
                                                 simd_abi::avx512_fixed_size<8>>
simd_unchecked_load(
    const std::uint64_t* ptr,
    basic_simd_mask<std::uint64_t, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>>(ptr, mask,
                                                                   flag);
}

template <typename SimdType, typename... Flags>
  requires std::same_as<typename SimdType::abi_type,
                        simd_abi::avx512_fixed_size<8>>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd<std::uint64_t,
                                                 simd_abi::avx512_fixed_size<8>>
simd_unchecked_load(
    const std::uint64_t* ptr,
    basic_simd_mask<std::uint64_t, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>>(ptr, mask,
                                                                   flag);
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd<std::uint64_t,
                                                 simd_abi::avx512_fixed_size<8>>
simd_partial_load(
    const std::uint64_t* ptr,
    basic_simd_mask<std::uint64_t, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>>(ptr, mask,
                                                                   flag);
}

template <typename SimdType, typename... Flags>
  requires std::same_as<typename SimdType::abi_type,
                        simd_abi::avx512_fixed_size<8>>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION basic_simd<std::uint64_t,
                                                 simd_abi::avx512_fixed_size<8>>
simd_partial_load(
    const std::uint64_t* ptr,
    basic_simd_mask<std::uint64_t, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> flag = simd_flag_default) {
  return basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>>(ptr, mask,
                                                                   flag);
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION void simd_unchecked_store(
    basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>> const& simd,
    std::uint64_t* ptr, simd_flags<Flags...> = simd_flag_default) {
  using mask_type =
      basic_simd_mask<std::uint64_t, simd_abi::avx512_fixed_size<8>>;
  if constexpr (std::is_same_v<simd_flags<Flags...>,
                               simd_flags<simd_alignment_vector_aligned>>) {
    _mm512_mask_store_epi64(ptr, static_cast<__mmask8>(mask_type(true)),
                            static_cast<__m512i>(simd));
  } else {
    _mm512_mask_storeu_epi64(ptr, static_cast<__mmask8>(mask_type(true)),
                             static_cast<__m512i>(simd));
  }
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION void simd_unchecked_store(
    basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>> const& simd,
    std::uint64_t* ptr,
    basic_simd_mask<std::uint64_t, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> = simd_flag_default) {
  if constexpr (std::is_same_v<simd_flags<Flags...>,
                               simd_flags<simd_alignment_vector_aligned>>) {
    _mm512_mask_store_epi64(ptr, static_cast<__mmask8>(mask),
                            static_cast<__m512i>(simd));
  } else {
    _mm512_mask_storeu_epi64(ptr, static_cast<__mmask8>(mask),
                             static_cast<__m512i>(simd));
  }
}

template <typename... Flags>
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION void simd_partial_store(
    basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>> const& simd,
    std::uint64_t* ptr,
    basic_simd_mask<std::uint64_t, simd_abi::avx512_fixed_size<8>> const& mask,
    simd_flags<Flags...> = simd_flag_default) {
  if constexpr (std::is_same_v<simd_flags<Flags...>,
                               simd_flags<simd_alignment_vector_aligned>>) {
    _mm512_mask_store_epi64(ptr, static_cast<__mmask8>(mask),
                            static_cast<__m512i>(simd));
  } else {
    _mm512_mask_storeu_epi64(ptr, static_cast<__mmask8>(mask),
                             static_cast<__m512i>(simd));
  }
}

#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_5
KOKKOS_DEPRECATED_WITH_COMMENT("Use select instead.")
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>> condition(
    basic_simd_mask<std::uint64_t, simd_abi::avx512_fixed_size<8>> const& a,
    basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>> const& b,
    basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>> const& c) {
  return basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>>(
      _mm512_mask_blend_epi64(static_cast<__mmask8>(a), static_cast<__m512i>(c),
                              static_cast<__m512i>(b)));
}
#endif

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<double, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<float, simd_abi::avx512_fixed_size<8>> const& other) noexcept
    : m_value(_mm512_cvtps_pd(static_cast<__m256>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<double, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>> const&
        other) noexcept
    : m_value(_mm512_cvtepi64_pd(static_cast<__m512i>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<double, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>> const&
        other) noexcept
    : m_value(_mm512_cvtepu64_pd(static_cast<__m512i>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<double, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>> const&
        other) noexcept
    : m_value(_mm512_cvtepi32_pd(static_cast<__m256i>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<double, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>> const&
        other) noexcept
    : m_value(_mm512_cvtepu32_pd(static_cast<__m256i>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<float, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<double, simd_abi::avx512_fixed_size<8>> const& other) noexcept
    : m_value(_mm512_cvtpd_ps(static_cast<__m512d>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<float, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>> const&
        other) noexcept
    : m_value(_mm512_cvtepi64_ps(static_cast<__m512i>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<float, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>> const&
        other) noexcept
    : m_value(_mm512_cvtepu64_ps(static_cast<__m512i>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<float, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>> const&
        other) noexcept
    : m_value(_mm256_cvtepi32_ps(static_cast<__m256i>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<float, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>> const&
        other) noexcept
    : m_value(_mm256_cvtepi32_ps(static_cast<__m256i>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<float, simd_abi::avx512_fixed_size<16>>::basic_simd(
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>> const&
        other) noexcept
    : m_value(_mm512_cvtepi32_ps(static_cast<__m512i>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<float, simd_abi::avx512_fixed_size<16>>::basic_simd(
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<16>> const&
        other) noexcept
    : m_value(_mm512_cvtepu32_ps(static_cast<__m512i>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<double, simd_abi::avx512_fixed_size<8>> const& other) noexcept
    : m_value(_mm512_cvtpd_epi32(static_cast<__m512d>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<float, simd_abi::avx512_fixed_size<8>> const& other) noexcept
    : m_value(_mm256_cvtps_epi32(static_cast<__m256>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>> const&
        other) noexcept
    : m_value(static_cast<__m256i>(other)) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>> const&
        other) noexcept
    : m_value(_mm512_cvtepi64_epi32(static_cast<__m512i>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>> const&
        other) noexcept
    : m_value(_mm512_cvtepi64_epi32(static_cast<__m512i>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>>::basic_simd(
    basic_simd<float, simd_abi::avx512_fixed_size<16>> const& other) noexcept
    : m_value(_mm512_cvtps_epi32(static_cast<__m512>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>>::basic_simd(
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<16>> const&
        other) noexcept
    : m_value(static_cast<__m512i>(other)) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<double, simd_abi::avx512_fixed_size<8>> const& other) noexcept
    : m_value(_mm512_cvtpd_epu32(static_cast<__m512d>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<float, simd_abi::avx512_fixed_size<8>> const& other) noexcept
    : m_value(_mm256_cvtps_epu32(static_cast<__m256>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>> const&
        other) noexcept
    : m_value(static_cast<__m256i>(other)) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>> const&
        other) noexcept
    : m_value(_mm512_cvtepi64_epi32(static_cast<__m512i>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>> const&
        other) noexcept
    : m_value(_mm512_cvtepi64_epi32(static_cast<__m512i>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<16>>::basic_simd(
    basic_simd<float, simd_abi::avx512_fixed_size<16>> const& other) noexcept
    : m_value(_mm512_cvtps_epu32(static_cast<__m512>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<16>>::basic_simd(
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>> const&
        other) noexcept
    : m_value(static_cast<__m512i>(other)) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<double, simd_abi::avx512_fixed_size<8>> const& other) noexcept
    : m_value(_mm512_cvtpd_epi64(static_cast<__m512d>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>> const&
        other) noexcept
    : m_value(static_cast<__m512i>(other)) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<float, simd_abi::avx512_fixed_size<8>> const& other) noexcept
    : m_value(_mm512_cvtps_epi64(static_cast<__m256>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>> const&
        other) noexcept
    : m_value(_mm512_cvtepi32_epi64(static_cast<__m256i>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>> const&
        other) noexcept
    : m_value(_mm512_cvtepu32_epi64(static_cast<__m256i>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<double, simd_abi::avx512_fixed_size<8>> const& other) noexcept
    : m_value(_mm512_cvtpd_epu64(static_cast<__m512d>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>> const&
        other) noexcept
    : m_value(static_cast<__m512i>(other)) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<float, simd_abi::avx512_fixed_size<8>> const& other) noexcept
    : m_value(_mm512_cvtps_epu64(static_cast<__m256>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>> const&
        other) noexcept
    : m_value(_mm512_cvtepi32_epi64(static_cast<__m256i>(other))) {}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION
basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>>::basic_simd(
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>> const&
        other) noexcept
    : m_value(_mm512_cvtepu32_epi64(static_cast<__m256i>(other))) {}

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_GATHER_FROM(
    double, simd_abi::avx512_fixed_size<8>, {
      __m256i idx = static_cast<__m256i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>{indices});
      return V(_mm512_i32gather_pd(idx, Impl::Ranges::data(in), 8));
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_GATHER_FROM_WITH_MASK(
    double, simd_abi::avx512_fixed_size<8>, {
      __m256i idx = static_cast<__m256i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>{indices});
      return V(_mm512_mask_i32gather_pd(_mm512_setzero_pd(),
                                        static_cast<__mmask8>(mask), idx,
                                        Impl::Ranges::data(in), 8));
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_GATHER_FROM(
    double, simd_abi::avx512_fixed_size<8>,
    { return unchecked_gather_from<V>(in, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_GATHER_FROM_WITH_MASK(
    double, simd_abi::avx512_fixed_size<8>,
    { return unchecked_gather_from<V>(in, mask, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_SCATTER_TO(
    double, simd_abi::avx512_fixed_size<8>, {
      __m256i idx = static_cast<__m256i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>{indices});
      _mm512_i32scatter_pd(Impl::Ranges::data(out), idx,
                           static_cast<__m512d>(v), 8);
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_SCATTER_TO_WITH_MASK(
    double, simd_abi::avx512_fixed_size<8>, {
      __m256i idx = static_cast<__m256i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>{indices});
      _mm512_mask_i32scatter_pd(Impl::Ranges::data(out),
                                static_cast<__mmask8>(mask), idx,
                                static_cast<__m512d>(v), 8);
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_SCATTER_TO(
    double, simd_abi::avx512_fixed_size<8>,
    { unchecked_scatter_to<V>(v, out, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_SCATTER_TO_WITH_MASK(
    double, simd_abi::avx512_fixed_size<8>,
    { unchecked_scatter_to<V>(v, out, mask, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_GATHER_FROM(
    float, simd_abi::avx512_fixed_size<8>, {
      __m256i idx = static_cast<__m256i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>{indices});
      return V(_mm256_i32gather_ps(Impl::Ranges::data(in), idx, 4));
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_GATHER_FROM_WITH_MASK(
    float, simd_abi::avx512_fixed_size<8>, {
      __m256i idx = static_cast<__m256i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>{indices});
      __m256 on = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
      __m256 m  = _mm256_maskz_mov_ps(static_cast<__mmask8>(mask), on);
      return V(_mm256_mask_i32gather_ps(_mm256_setzero_ps(),
                                        Impl::Ranges::data(in), idx, m, 4));
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_GATHER_FROM(
    float, simd_abi::avx512_fixed_size<8>,
    { return unchecked_gather_from<V>(in, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_GATHER_FROM_WITH_MASK(
    float, simd_abi::avx512_fixed_size<8>,
    { return unchecked_gather_from<V>(in, mask, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_SCATTER_TO(
    float, simd_abi::avx512_fixed_size<8>, {
      __m256i idx = static_cast<__m256i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>{indices});
      _mm256_i32scatter_ps(Impl::Ranges::data(out), idx, static_cast<__m256>(v),
                           4);
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_SCATTER_TO_WITH_MASK(
    float, simd_abi::avx512_fixed_size<8>, {
      __m256i idx = static_cast<__m256i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>{indices});
      _mm256_mask_i32scatter_ps(Impl::Ranges::data(out),
                                static_cast<__mmask8>(mask), idx,
                                static_cast<__m256>(v), 4);
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_SCATTER_TO(
    float, simd_abi::avx512_fixed_size<8>,
    { unchecked_scatter_to<V>(v, out, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_SCATTER_TO_WITH_MASK(
    float, simd_abi::avx512_fixed_size<8>,
    { unchecked_scatter_to<V>(v, out, mask, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_GATHER_FROM(
    float, simd_abi::avx512_fixed_size<16>, {
      __m512i idx = static_cast<__m512i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>>{indices});
      return V(_mm512_i32gather_ps(idx, Impl::Ranges::data(in), 4));
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_GATHER_FROM_WITH_MASK(
    float, simd_abi::avx512_fixed_size<16>, {
      __m512i idx = static_cast<__m512i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>>{indices});
      return V(_mm512_mask_i32gather_ps(_mm512_setzero_ps(),
                                        static_cast<__mmask16>(mask), idx,
                                        Impl::Ranges::data(in), 4));
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_GATHER_FROM(
    float, simd_abi::avx512_fixed_size<16>,
    { return unchecked_gather_from<V>(in, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_GATHER_FROM_WITH_MASK(
    float, simd_abi::avx512_fixed_size<16>,
    { return unchecked_gather_from<V>(in, mask, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_SCATTER_TO(
    float, simd_abi::avx512_fixed_size<16>, {
      __m512i idx = static_cast<__m512i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>>{indices});
      _mm512_i32scatter_ps(Impl::Ranges::data(out), idx, static_cast<__m512>(v),
                           4);
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_SCATTER_TO_WITH_MASK(
    float, simd_abi::avx512_fixed_size<16>, {
      __m512i idx = static_cast<__m512i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>>{indices});
      _mm512_mask_i32scatter_ps(Impl::Ranges::data(out),
                                static_cast<__mmask16>(mask), idx,
                                static_cast<__m512>(v), 4);
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_SCATTER_TO(
    float, simd_abi::avx512_fixed_size<16>,
    { unchecked_scatter_to<V>(v, out, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_SCATTER_TO_WITH_MASK(
    float, simd_abi::avx512_fixed_size<16>,
    { unchecked_scatter_to<V>(v, out, mask, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_GATHER_FROM(
    std::int32_t, simd_abi::avx512_fixed_size<8>, {
      __m256i idx = static_cast<__m256i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>{indices});
      return V(_mm256_i32gather_epi32(Impl::Ranges::data(in), idx, 4));
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_GATHER_FROM_WITH_MASK(
    std::int32_t, simd_abi::avx512_fixed_size<8>, {
      __m256i idx = static_cast<__m256i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>{indices});
      return V(_mm256_mmask_i32gather_epi32(_mm256_setzero_si256(),
                                            static_cast<__mmask8>(mask), idx,
                                            Impl::Ranges::data(in), 4));
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_GATHER_FROM(
    std::int32_t, simd_abi::avx512_fixed_size<8>,
    { return unchecked_gather_from<V>(in, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_GATHER_FROM_WITH_MASK(
    std::int32_t, simd_abi::avx512_fixed_size<8>,
    { return unchecked_gather_from<V>(in, mask, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_SCATTER_TO(
    std::int32_t, simd_abi::avx512_fixed_size<8>, {
      __m256i idx = static_cast<__m256i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>{indices});
      _mm256_i32scatter_epi32(Impl::Ranges::data(out), idx,
                              static_cast<__m256i>(v), 4);
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_SCATTER_TO_WITH_MASK(
    std::int32_t, simd_abi::avx512_fixed_size<8>, {
      __m256i idx = static_cast<__m256i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>{indices});
      _mm256_mask_i32scatter_epi32(Impl::Ranges::data(out),
                                   static_cast<__mmask8>(mask), idx,
                                   static_cast<__m256i>(v), 4);
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_SCATTER_TO(
    std::int32_t, simd_abi::avx512_fixed_size<8>,
    { unchecked_scatter_to<V>(v, out, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_SCATTER_TO_WITH_MASK(
    std::int32_t, simd_abi::avx512_fixed_size<8>,
    { unchecked_scatter_to<V>(v, out, mask, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_GATHER_FROM(
    std::int32_t, simd_abi::avx512_fixed_size<16>, {
      __m512i idx = static_cast<__m512i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>>{indices});
      return V(_mm512_i32gather_epi32(idx, Impl::Ranges::data(in), 4));
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_GATHER_FROM_WITH_MASK(
    std::int32_t, simd_abi::avx512_fixed_size<16>, {
      __m512i idx = static_cast<__m512i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>>{indices});
      return V(_mm512_mask_i32gather_epi32(_mm512_setzero_si512(),
                                           static_cast<__mmask16>(mask), idx,
                                           Impl::Ranges::data(in), 4));
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_GATHER_FROM(
    std::int32_t, simd_abi::avx512_fixed_size<16>,
    { return unchecked_gather_from<V>(in, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_GATHER_FROM_WITH_MASK(
    std::int32_t, simd_abi::avx512_fixed_size<16>,
    { return unchecked_gather_from<V>(in, mask, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_SCATTER_TO(
    std::int32_t, simd_abi::avx512_fixed_size<16>, {
      __m512i idx = static_cast<__m512i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>>{indices});
      _mm512_i32scatter_epi32(Impl::Ranges::data(out), idx,
                              static_cast<__m512i>(v), 4);
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_SCATTER_TO_WITH_MASK(
    std::int32_t, simd_abi::avx512_fixed_size<16>, {
      __m512i idx = static_cast<__m512i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>>{indices});
      _mm512_mask_i32scatter_epi32(Impl::Ranges::data(out),
                                   static_cast<__mmask16>(mask), idx,
                                   static_cast<__m512i>(v), 4);
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_SCATTER_TO(
    std::int32_t, simd_abi::avx512_fixed_size<16>,
    { unchecked_scatter_to<V>(v, out, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_SCATTER_TO_WITH_MASK(
    std::int32_t, simd_abi::avx512_fixed_size<16>,
    { unchecked_scatter_to<V>(v, out, mask, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_GATHER_FROM(
    std::uint32_t, simd_abi::avx512_fixed_size<8>, {
      __m256i idx = static_cast<__m256i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>{indices});
      return V(_mm256_i32gather_epi32(
          reinterpret_cast<const int*>(Impl::Ranges::data(in)), idx, 4));
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_GATHER_FROM_WITH_MASK(
    std::uint32_t, simd_abi::avx512_fixed_size<8>, {
      __m256i idx = static_cast<__m256i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>{indices});
      return V(_mm256_mmask_i32gather_epi32(_mm256_setzero_si256(),
                                            static_cast<__mmask8>(mask), idx,
                                            Impl::Ranges::data(in), 4));
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_GATHER_FROM(
    std::uint32_t, simd_abi::avx512_fixed_size<8>,
    { return unchecked_gather_from<V>(in, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_GATHER_FROM_WITH_MASK(
    std::uint32_t, simd_abi::avx512_fixed_size<8>,
    { return unchecked_gather_from<V>(in, mask, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_SCATTER_TO(
    std::uint32_t, simd_abi::avx512_fixed_size<8>, {
      __m256i idx = static_cast<__m256i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>{indices});
      _mm256_i32scatter_epi32(Impl::Ranges::data(out), idx,
                              static_cast<__m256i>(v), 4);
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_SCATTER_TO_WITH_MASK(
    std::uint32_t, simd_abi::avx512_fixed_size<8>, {
      __m256i idx = static_cast<__m256i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>{indices});
      _mm256_mask_i32scatter_epi32(Impl::Ranges::data(out),
                                   static_cast<__mmask8>(mask), idx,
                                   static_cast<__m256i>(v), 4);
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_SCATTER_TO(
    std::uint32_t, simd_abi::avx512_fixed_size<8>,
    { unchecked_scatter_to<V>(v, out, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_SCATTER_TO_WITH_MASK(
    std::uint32_t, simd_abi::avx512_fixed_size<8>,
    { unchecked_scatter_to<V>(v, out, mask, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_GATHER_FROM(
    std::uint32_t, simd_abi::avx512_fixed_size<16>, {
      __m512i idx = static_cast<__m512i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>>{indices});
      return V(_mm512_i32gather_epi32(idx, Impl::Ranges::data(in), 4));
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_GATHER_FROM_WITH_MASK(
    std::uint32_t, simd_abi::avx512_fixed_size<16>, {
      __m512i idx = static_cast<__m512i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>>{indices});
      return V(_mm512_mask_i32gather_epi32(_mm512_setzero_si512(),
                                           static_cast<__mmask16>(mask), idx,
                                           Impl::Ranges::data(in), 4));
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_GATHER_FROM(
    std::uint32_t, simd_abi::avx512_fixed_size<16>,
    { return unchecked_gather_from<V>(in, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_GATHER_FROM_WITH_MASK(
    std::uint32_t, simd_abi::avx512_fixed_size<16>,
    { return unchecked_gather_from<V>(in, mask, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_SCATTER_TO(
    std::uint32_t, simd_abi::avx512_fixed_size<16>, {
      __m512i idx = static_cast<__m512i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>>{indices});
      _mm512_i32scatter_epi32(Impl::Ranges::data(out), idx,
                              static_cast<__m512i>(v), 4);
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_SCATTER_TO_WITH_MASK(
    std::uint32_t, simd_abi::avx512_fixed_size<16>, {
      __m512i idx = static_cast<__m512i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>>{indices});
      _mm512_mask_i32scatter_epi32(Impl::Ranges::data(out),
                                   static_cast<__mmask16>(mask), idx,
                                   static_cast<__m512i>(v), 4);
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_SCATTER_TO(
    std::uint32_t, simd_abi::avx512_fixed_size<16>,
    { unchecked_scatter_to<V>(v, out, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_SCATTER_TO_WITH_MASK(
    std::uint32_t, simd_abi::avx512_fixed_size<16>,
    { unchecked_scatter_to<V>(v, out, mask, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_GATHER_FROM(
    std::int64_t, simd_abi::avx512_fixed_size<8>, {
      __m256i idx = static_cast<__m256i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>{indices});
      return V(_mm512_i32gather_epi64(idx, Impl::Ranges::data(in), 8));
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_GATHER_FROM_WITH_MASK(
    std::int64_t, simd_abi::avx512_fixed_size<8>, {
      __m256i idx = static_cast<__m256i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>{indices});
      return V(_mm512_mask_i32gather_epi64(_mm512_setzero_si512(),
                                           static_cast<__mmask8>(mask), idx,
                                           Impl::Ranges::data(in), 8));
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_GATHER_FROM(
    std::int64_t, simd_abi::avx512_fixed_size<8>,
    { return unchecked_gather_from<V>(in, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_GATHER_FROM_WITH_MASK(
    std::int64_t, simd_abi::avx512_fixed_size<8>,
    { return unchecked_gather_from<V>(in, mask, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_SCATTER_TO(
    std::int64_t, simd_abi::avx512_fixed_size<8>, {
      __m256i idx = static_cast<__m256i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>{indices});
      _mm512_i32scatter_epi64(Impl::Ranges::data(out), idx,
                              static_cast<__m512i>(v), 8);
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_SCATTER_TO_WITH_MASK(
    std::int64_t, simd_abi::avx512_fixed_size<8>, {
      __m256i idx = static_cast<__m256i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>{indices});
      _mm512_mask_i32scatter_epi64(Impl::Ranges::data(out),
                                   static_cast<__mmask8>(mask), idx,
                                   static_cast<__m512i>(v), 8);
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_SCATTER_TO(
    std::int64_t, simd_abi::avx512_fixed_size<8>,
    { unchecked_scatter_to<V>(v, out, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_SCATTER_TO_WITH_MASK(
    std::int64_t, simd_abi::avx512_fixed_size<8>,
    { unchecked_scatter_to<V>(v, out, mask, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_GATHER_FROM(
    std::uint64_t, simd_abi::avx512_fixed_size<8>, {
      __m256i idx = static_cast<__m256i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>{indices});
      return V(_mm512_i32gather_epi64(idx, Impl::Ranges::data(in), 8));
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_GATHER_FROM_WITH_MASK(
    std::uint64_t, simd_abi::avx512_fixed_size<8>, {
      __m256i idx = static_cast<__m256i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>{indices});
      return V(_mm512_mask_i32gather_epi64(_mm512_setzero_si512(),
                                           static_cast<__mmask8>(mask), idx,
                                           Impl::Ranges::data(in), 8));
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_GATHER_FROM(
    std::uint64_t, simd_abi::avx512_fixed_size<8>,
    { return unchecked_gather_from<V>(in, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_GATHER_FROM_WITH_MASK(
    std::uint64_t, simd_abi::avx512_fixed_size<8>,
    { return unchecked_gather_from<V>(in, mask, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_SCATTER_TO(
    std::uint64_t, simd_abi::avx512_fixed_size<8>, {
      __m256i idx = static_cast<__m256i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>{indices});
      _mm512_i32scatter_epi64(Impl::Ranges::data(out), idx,
                              static_cast<__m512i>(v), 8);
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_UNCHECKED_SCATTER_TO_WITH_MASK(
    std::uint64_t, simd_abi::avx512_fixed_size<8>, {
      __m256i idx = static_cast<__m256i>(
          basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>>{indices});
      _mm512_mask_i32scatter_epi64(Impl::Ranges::data(out),
                                   static_cast<__mmask8>(mask), idx,
                                   static_cast<__m512i>(v), 8);
    })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_SCATTER_TO(
    std::uint64_t, simd_abi::avx512_fixed_size<8>,
    { unchecked_scatter_to<V>(v, out, indices, flag); })

KOKKOS_SIMD_IMPL_MEMORY_PERMUTE_PARTIAL_SCATTER_TO_WITH_MASK(
    std::uint64_t, simd_abi::avx512_fixed_size<8>,
    { unchecked_scatter_to<V>(v, out, mask, indices, flag); })

// reduce min/max
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::int32_t reduce_max(
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>> const&
        v) noexcept {
  return _mm512_mask_reduce_max_epi32(
      _cvtu32_mask16((1u << 8) - 1),
      _mm512_castsi256_si512(static_cast<__m256i>(v)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::int32_t reduce_min(
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>> const&
        v) noexcept {
  return _mm512_mask_reduce_min_epi32(
      _cvtu32_mask16((1u << 8) - 1),
      _mm512_castsi256_si512(static_cast<__m256i>(v)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::int32_t reduce_max(
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>> const&
        v) noexcept {
  return _mm512_reduce_max_epi32(static_cast<__m512i>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::int32_t reduce_min(
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>> const&
        v) noexcept {
  return _mm512_reduce_min_epi32(static_cast<__m512i>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::uint32_t reduce_max(
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>> const&
        v) noexcept {
  return _mm512_mask_reduce_max_epu32(
      _cvtu32_mask16((1u << 8) - 1),
      _mm512_castsi256_si512(static_cast<__m256i>(v)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::uint32_t reduce_min(
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>> const&
        v) noexcept {
  return _mm512_mask_reduce_min_epu32(
      _cvtu32_mask16((1u << 8) - 1),
      _mm512_castsi256_si512(static_cast<__m256i>(v)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::uint32_t reduce_max(
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<16>> const&
        v) noexcept {
  return _mm512_reduce_max_epu32(static_cast<__m512i>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::uint32_t reduce_min(
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<16>> const&
        v) noexcept {
  return _mm512_reduce_min_epu32(static_cast<__m512i>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::int64_t reduce_max(
    basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>> const&
        v) noexcept {
  return _mm512_reduce_max_epi64(static_cast<__m512i>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::int64_t reduce_min(
    basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>> const&
        v) noexcept {
  return _mm512_reduce_min_epi64(static_cast<__m512i>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::uint64_t reduce_max(
    basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>> const&
        v) noexcept {
  return _mm512_reduce_max_epu64(static_cast<__m512i>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::uint64_t reduce_min(
    basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>> const&
        v) noexcept {
  return _mm512_reduce_min_epu64(static_cast<__m512i>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION double reduce_max(
    basic_simd<double, simd_abi::avx512_fixed_size<8>> const& v) noexcept {
  return _mm512_reduce_max_pd(static_cast<__m512d>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION double reduce_min(
    basic_simd<double, simd_abi::avx512_fixed_size<8>> const& v) noexcept {
  return _mm512_reduce_min_pd(static_cast<__m512d>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION float reduce_max(
    basic_simd<float, simd_abi::avx512_fixed_size<8>> const& v) noexcept {
  return _mm512_mask_reduce_max_ps(
      _cvtu32_mask16((1u << 8) - 1),
      _mm512_castps256_ps512(static_cast<__m256>(v)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION float reduce_min(
    basic_simd<float, simd_abi::avx512_fixed_size<8>> const& v) noexcept {
  return _mm512_mask_reduce_min_ps(
      _cvtu32_mask16((1u << 8) - 1),
      _mm512_castps256_ps512(static_cast<__m256>(v)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION float reduce_max(
    basic_simd<float, simd_abi::avx512_fixed_size<16>> const& v) noexcept {
  return _mm512_reduce_max_ps(static_cast<__m512>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION float reduce_min(
    basic_simd<float, simd_abi::avx512_fixed_size<16>> const& v) noexcept {
  return _mm512_reduce_min_ps(static_cast<__m512>(v));
}

// masked reduce min/max
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::int32_t reduce_max(
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>> const& v,
    basic_simd_mask<std::int32_t, simd_abi::avx512_fixed_size<8>> const&
        m) noexcept {
  if (none_of(m)) {
    return Kokkos::reduction_identity<std::int32_t>::max();
  }
  return _mm512_mask_reduce_max_epi32(
      static_cast<__mmask8>(m),
      _mm512_castsi256_si512(static_cast<__m256i>(v)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::int32_t reduce_min(
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>> const& v,
    basic_simd_mask<std::int32_t, simd_abi::avx512_fixed_size<8>> const&
        m) noexcept {
  if (none_of(m)) {
    return Kokkos::reduction_identity<std::int32_t>::min();
  }
  return _mm512_mask_reduce_min_epi32(
      static_cast<__mmask8>(m),
      _mm512_castsi256_si512(static_cast<__m256i>(v)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::int32_t reduce_max(
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>> const& v,
    basic_simd_mask<std::int32_t, simd_abi::avx512_fixed_size<16>> const&
        m) noexcept {
  if (none_of(m)) {
    return Kokkos::reduction_identity<std::int32_t>::max();
  }
  return _mm512_mask_reduce_max_epi32(static_cast<__mmask16>(m),
                                      static_cast<__m512i>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::int32_t reduce_min(
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>> const& v,
    basic_simd_mask<std::int32_t, simd_abi::avx512_fixed_size<16>> const&
        m) noexcept {
  if (none_of(m)) {
    return Kokkos::reduction_identity<std::int32_t>::min();
  }
  return _mm512_mask_reduce_min_epi32(static_cast<__mmask16>(m),
                                      static_cast<__m512i>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::uint32_t reduce_max(
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>> const& v,
    basic_simd_mask<std::uint32_t, simd_abi::avx512_fixed_size<8>> const&
        m) noexcept {
  if (none_of(m)) {
    return Kokkos::reduction_identity<std::uint32_t>::max();
  }
  return _mm512_mask_reduce_max_epu32(
      static_cast<__mmask8>(m),
      _mm512_castsi256_si512(static_cast<__m256i>(v)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::uint32_t reduce_max(
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<16>> const& v,
    basic_simd_mask<std::uint32_t, simd_abi::avx512_fixed_size<16>> const&
        m) noexcept {
  if (none_of(m)) {
    return Kokkos::reduction_identity<std::uint32_t>::max();
  }
  return _mm512_mask_reduce_max_epu32(static_cast<__mmask16>(m),
                                      static_cast<__m512i>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::uint32_t reduce_min(
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<16>> const& v,
    basic_simd_mask<std::uint32_t, simd_abi::avx512_fixed_size<16>> const&
        m) noexcept {
  if (none_of(m)) {
    return Kokkos::reduction_identity<std::uint32_t>::min();
  }
  return _mm512_mask_reduce_min_epu32(static_cast<__mmask16>(m),
                                      static_cast<__m512i>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::int64_t reduce_max(
    basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>> const& v,
    basic_simd_mask<std::int64_t, simd_abi::avx512_fixed_size<8>> const&
        m) noexcept {
  if (none_of(m)) {
    return Kokkos::reduction_identity<std::int64_t>::max();
  }
  return _mm512_mask_reduce_max_epi64(static_cast<__mmask8>(m),
                                      static_cast<__m512i>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::int64_t reduce_min(
    basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>> const& v,
    basic_simd_mask<std::int64_t, simd_abi::avx512_fixed_size<8>> const&
        m) noexcept {
  if (none_of(m)) {
    return Kokkos::reduction_identity<std::int64_t>::min();
  }
  return _mm512_mask_reduce_min_epi64(static_cast<__mmask8>(m),
                                      static_cast<__m512i>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::uint64_t reduce_max(
    basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>> const& v,
    basic_simd_mask<std::uint64_t, simd_abi::avx512_fixed_size<8>> const&
        m) noexcept {
  if (none_of(m)) {
    return Kokkos::reduction_identity<std::uint64_t>::max();
  }
  return _mm512_mask_reduce_max_epu64(static_cast<__mmask8>(m),
                                      static_cast<__m512i>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::uint64_t reduce_min(
    basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>> const& v,
    basic_simd_mask<std::uint64_t, simd_abi::avx512_fixed_size<8>> const&
        m) noexcept {
  if (none_of(m)) {
    return Kokkos::reduction_identity<std::uint64_t>::min();
  }
  return _mm512_mask_reduce_min_epu64(static_cast<__mmask8>(m),
                                      static_cast<__m512i>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION double reduce_max(
    basic_simd<double, simd_abi::avx512_fixed_size<8>> const& v,
    basic_simd_mask<double, simd_abi::avx512_fixed_size<8>> const& m) noexcept {
  if (none_of(m)) {
    return Kokkos::reduction_identity<double>::max();
  }
  return _mm512_mask_reduce_max_pd(static_cast<__mmask8>(m),
                                   static_cast<__m512d>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION double reduce_min(
    basic_simd<double, simd_abi::avx512_fixed_size<8>> const& v,
    basic_simd_mask<double, simd_abi::avx512_fixed_size<8>> const& m) noexcept {
  if (none_of(m)) {
    return Kokkos::reduction_identity<double>::min();
  }
  return _mm512_mask_reduce_min_pd(static_cast<__mmask8>(m),
                                   static_cast<__m512d>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION float reduce_max(
    basic_simd<float, simd_abi::avx512_fixed_size<8>> const& v,
    basic_simd_mask<float, simd_abi::avx512_fixed_size<8>> m) noexcept {
  if (none_of(m)) {
    return Kokkos::reduction_identity<float>::max();
  }
  return _mm512_mask_reduce_max_ps(
      static_cast<__mmask8>(m), _mm512_castps256_ps512(static_cast<__m256>(v)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION float reduce_min(
    basic_simd<float, simd_abi::avx512_fixed_size<8>> const& v,
    basic_simd_mask<float, simd_abi::avx512_fixed_size<8>> const& m) noexcept {
  if (none_of(m)) {
    return Kokkos::reduction_identity<float>::min();
  }
  return _mm512_mask_reduce_min_ps(
      static_cast<__mmask8>(m), _mm512_castps256_ps512(static_cast<__m256>(v)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION float reduce_max(
    basic_simd<float, simd_abi::avx512_fixed_size<16>> const& v,
    basic_simd_mask<float, simd_abi::avx512_fixed_size<16>> m) noexcept {
  if (none_of(m)) {
    return Kokkos::reduction_identity<float>::max();
  }
  return _mm512_mask_reduce_max_ps(static_cast<__mmask16>(m),
                                   static_cast<__m512>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION float reduce_min(
    basic_simd<float, simd_abi::avx512_fixed_size<16>> const& v,
    basic_simd_mask<float, simd_abi::avx512_fixed_size<16>> const& m) noexcept {
  if (none_of(m)) {
    return Kokkos::reduction_identity<float>::min();
  }
  return _mm512_mask_reduce_min_ps(static_cast<__mmask16>(m),
                                   static_cast<__m512>(v));
}

// reduce add
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::int32_t reduce(
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>> const& v,
    std::plus<> = {}) noexcept {
  return _mm512_reduce_add_epi32(
      _mm512_zextsi256_si512(static_cast<__m256i>(v)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::int32_t reduce(
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>> const& v,
    std::plus<> = {}) noexcept {
  return _mm512_reduce_add_epi32(static_cast<__m512i>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::uint32_t reduce(
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<8>> const& v,
    std::plus<> = {}) noexcept {
  return static_cast<std::uint32_t>(
      _mm512_reduce_add_epi32(_mm512_zextsi256_si512(static_cast<__m256i>(v))));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::uint32_t reduce(
    basic_simd<std::uint32_t, simd_abi::avx512_fixed_size<16>> const& v,
    std::plus<> = {}) noexcept {
  return static_cast<std::uint32_t>(
      _mm512_reduce_add_epi32(static_cast<__m512i>(v)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::int64_t reduce(
    basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>> const& v,
    std::plus<> = {}) noexcept {
  return _mm512_reduce_add_epi64(static_cast<__m512i>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::uint64_t reduce(
    basic_simd<std::uint64_t, simd_abi::avx512_fixed_size<8>> const& v,
    std::plus<> = {}) noexcept {
  return static_cast<std::uint64_t>(
      _mm512_reduce_add_epi64(static_cast<__m512i>(v)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION double reduce(
    basic_simd<double, simd_abi::avx512_fixed_size<8>> const& v,
    std::plus<> = {}) noexcept {
  return _mm512_reduce_add_pd(static_cast<__m512d>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION float reduce(
    basic_simd<float, simd_abi::avx512_fixed_size<8>> const& v,
    std::plus<> = {}) noexcept {
  return _mm512_reduce_add_ps(_mm512_zextps256_ps512(static_cast<__m256>(v)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION float reduce(
    basic_simd<float, simd_abi::avx512_fixed_size<16>> const& v,
    std::plus<> = {}) noexcept {
  return _mm512_reduce_add_ps(static_cast<__m512>(v));
}

// masked reduce add
KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::int32_t reduce(
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<8>> const& v,
    basic_simd_mask<std::int32_t, simd_abi::avx512_fixed_size<8>> const& m,
    std::int32_t identity, std::plus<>) noexcept {
  if (none_of(m)) {
    return identity;
  }
  return _mm512_mask_reduce_add_epi32(
      static_cast<__mmask8>(m),
      _mm512_castsi256_si512(static_cast<__m256i>(v)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::int32_t reduce(
    basic_simd<std::int32_t, simd_abi::avx512_fixed_size<16>> const& v,
    basic_simd_mask<std::int32_t, simd_abi::avx512_fixed_size<16>> const& m,
    std::int32_t identity, std::plus<>) noexcept {
  if (none_of(m)) {
    return identity;
  }
  return _mm512_mask_reduce_add_epi32(static_cast<__mmask16>(m),
                                      static_cast<__m512i>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION std::int64_t reduce(
    basic_simd<std::int64_t, simd_abi::avx512_fixed_size<8>> const& v,
    basic_simd_mask<std::int64_t, simd_abi::avx512_fixed_size<8>> const& m,
    std::int64_t identity, std::plus<>) noexcept {
  if (none_of(m)) {
    return identity;
  }
  return _mm512_mask_reduce_add_epi64(static_cast<__mmask8>(m),
                                      static_cast<__m512i>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION double reduce(
    basic_simd<double, simd_abi::avx512_fixed_size<8>> const& v,
    basic_simd_mask<double, simd_abi::avx512_fixed_size<8>> const& m,
    double identity, std::plus<>) noexcept {
  if (none_of(m)) {
    return identity;
  }
  return _mm512_mask_reduce_add_pd(static_cast<__mmask8>(m),
                                   static_cast<__m512d>(v));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION float reduce(
    basic_simd<float, simd_abi::avx512_fixed_size<8>> const& v,
    basic_simd_mask<float, simd_abi::avx512_fixed_size<8>> const& m,
    float identity, std::plus<>) noexcept {
  if (none_of(m)) {
    return identity;
  }
  return _mm512_mask_reduce_add_ps(
      static_cast<__mmask8>(m), _mm512_castps256_ps512(static_cast<__m256>(v)));
}

KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION float reduce(
    basic_simd<float, simd_abi::avx512_fixed_size<16>> const& v,
    basic_simd_mask<float, simd_abi::avx512_fixed_size<16>> const& m,
    float identity, std::plus<>) noexcept {
  if (none_of(m)) {
    return identity;
  }
  return _mm512_mask_reduce_add_ps(static_cast<__mmask16>(m),
                                   static_cast<__m512>(v));
}

}  // namespace Experimental
}  // namespace Kokkos

#endif
