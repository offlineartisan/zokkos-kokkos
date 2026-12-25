// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_TEST_SIMD_MATH_OPS_HPP
#define KOKKOS_TEST_SIMD_MATH_OPS_HPP

#include <Kokkos_Macros.hpp>
#ifdef KOKKOS_ENABLE_EXPERIMENTAL_CXX20_MODULES
import kokkos.simd;
import kokkos.simd_impl;
#else
#include <Kokkos_SIMD.hpp>
#endif
#include <SIMDTesting_Utilities.hpp>

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

template <class Abi, class Loader, class TernaryOp, class T>
void host_check_math_op_one_loader(TernaryOp ternary_op,
                                   Kokkos::Experimental::Impl::simd_size_t n,
                                   T const* first_args, T const* second_args,
                                   T const* third_args) {
  Loader loader;
  using simd_type = Kokkos::Experimental::basic_simd<T, Abi>;
  using size_type = Kokkos::Experimental::Impl::simd_size_t;

  constexpr size_type width = simd_type::size();
  for (size_type i = 0; i < n; i += width) {
    const size_type nremaining = n - i;
    const size_type nlanes     = Kokkos::min(nremaining, width);
    simd_type first_arg;
    bool const loaded_first_arg =
        loader.host_load(first_args + i, nlanes, first_arg);
    simd_type second_arg;
    bool const loaded_second_arg =
        loader.host_load(second_args + i, nlanes, second_arg);
    simd_type third_arg;
    bool const loaded_third_arg =
        loader.host_load(third_args + i, nlanes, third_arg);
    if (!(loaded_first_arg && loaded_second_arg && loaded_third_arg)) continue;

    T expected_val[width];
    for (size_type lane = 0; lane < width; ++lane) {
      expected_val[lane] = ternary_op.on_host(
          T(first_arg[lane]), T(second_arg[lane]), T(third_arg[lane]));
    }

    simd_type expected_result =
        Kokkos::Experimental::simd_unchecked_load<simd_type>(
            expected_val, Kokkos::Experimental::simd_flag_default);

    simd_type const computed_result =
        ternary_op.on_host(first_arg, second_arg, third_arg);
    host_check_equality(expected_result, computed_result, nlanes);
  }
}

template <class Abi, class Loader, class BinaryOp, class T>
void host_check_math_op_one_loader(BinaryOp binary_op,
                                   Kokkos::Experimental::Impl::simd_size_t n,
                                   T const* first_args, T const* second_args) {
  Loader loader;
  using simd_type = Kokkos::Experimental::basic_simd<T, Abi>;
  using size_type = Kokkos::Experimental::Impl::simd_size_t;

  constexpr size_type width = simd_type::size();
  for (size_type i = 0; i < n; i += width) {
    const size_type nremaining = n - i;
    const size_type nlanes     = Kokkos::min(nremaining, width);

    simd_type first_arg;
    bool const loaded_first_arg =
        loader.host_load(first_args + i, nlanes, first_arg);
    simd_type second_arg;
    bool const loaded_second_arg =
        loader.host_load(second_args + i, nlanes, second_arg);
    if (!(loaded_first_arg && loaded_second_arg)) continue;

    // The second argument of pow being negative and/or non-integer may provoke
    // a domain error
    if constexpr (std::is_same_v<BinaryOp, pow_op>) {
      second_arg = Kokkos::round(Kokkos::abs(second_arg));
    }

    T expected_val[width];
    for (size_type lane = 0; lane < width; ++lane) {
      expected_val[lane] =
          binary_op.on_host(T(first_arg[lane]), T(second_arg[lane]));
    }

    simd_type expected_result =
        Kokkos::Experimental::simd_unchecked_load<simd_type>(
            expected_val, Kokkos::Experimental::simd_flag_default);
    simd_type const computed_result = binary_op.on_host(first_arg, second_arg);
    host_check_equality(expected_result, computed_result, nlanes);
  }
}

template <class Abi, class Loader, class UnaryOp, class T>
void host_check_math_op_one_loader(UnaryOp unary_op,
                                   Kokkos::Experimental::Impl::simd_size_t n,
                                   T const* args) {
  Loader loader;
  using simd_type = Kokkos::Experimental::basic_simd<T, Abi>;
  using size_type = Kokkos::Experimental::Impl::simd_size_t;

  constexpr size_type width = simd_type::size();
  for (size_type i = 0; i < n; i += width) {
    const size_type nremaining = n - i;
    const size_type nlanes     = Kokkos::min(nremaining, width);
    simd_type arg;
    bool const loaded_arg = loader.host_load(args + i, nlanes, arg);
    if (!loaded_arg) continue;

    if constexpr (std::is_same_v<UnaryOp, sqrt_op>) {
      arg = Kokkos::abs(arg);
    }

    if constexpr (std::is_same_v<UnaryOp, log_op> ||
                  std::is_same_v<UnaryOp, log10_op> ||
                  std::is_same_v<UnaryOp, log2_op> ||
                  std::is_same_v<UnaryOp, tgamma_op> ||
                  std::is_same_v<UnaryOp, lgamma_op>) {
      arg = Kokkos::abs(arg) + simd_type(0.1);
    }

    // These functions are defined for -1 < x < 1
    if constexpr (std::is_same_v<UnaryOp, asin_op> ||
                  std::is_same_v<UnaryOp, acos_op> ||
                  std::is_same_v<UnaryOp, atanh_op>) {
      arg /= simd_type(10.1);
    }

    // acosh is defined for x >= 1
    if constexpr (std::is_same_v<UnaryOp, acosh_op>) {
      arg = Kokkos::abs(arg) + simd_type(1.0);
    }

    auto unary_op_result   = unary_op.on_host(arg);
    using result_simd_type = decltype(unary_op_result);

    typename result_simd_type::value_type expected_val[width];
    for (size_type lane = 0; lane < width; ++lane) {
      expected_val[lane] = unary_op.on_host_serial(T(arg[lane]));
    }

    result_simd_type expected_result =
        Kokkos::Experimental::simd_unchecked_load<result_simd_type>(
            expected_val, Kokkos::Experimental::simd_flag_default);
    auto computed_result = unary_op.on_host(arg);
    host_check_equality(expected_result, computed_result, nlanes);
  }
}

template <class Abi, class Op, class... T>
inline void host_check_math_op_all_loaders(
    Op op, Kokkos::Experimental::Impl::simd_size_t n, T const*... args) {
  host_check_math_op_one_loader<Abi, load_element_aligned>(op, n, args...);
  host_check_math_op_one_loader<Abi, load_masked>(op, n, args...);
  host_check_math_op_one_loader<Abi, load_as_scalars>(op, n, args...);
  host_check_math_op_one_loader<Abi, load_vector_aligned>(op, n, args...);
}

template <typename Abi, typename DataType, size_t n>
inline void host_check_all_math_ops(const DataType (&first_args)[n],
                                    const DataType (&second_args)[n],
                                    const DataType (&third_args)[n]) {
  host_check_math_op_all_loaders<Abi>(absolutes(), n, first_args);

  host_check_math_op_all_loaders<Abi>(floors(), n, first_args);
  host_check_math_op_all_loaders<Abi>(ceils(), n, first_args);
  host_check_math_op_all_loaders<Abi>(rounds(), n, first_args);
  host_check_math_op_all_loaders<Abi>(truncates(), n, first_args);

  host_check_math_op_all_loaders<Abi>(minimum(), n, first_args, second_args);
  host_check_math_op_all_loaders<Abi>(maximum(), n, first_args, second_args);

  // TODO: Place fallback implementations for all simd integer types
  if constexpr (std::is_floating_point_v<DataType>) {
    host_check_math_op_all_loaders<Abi>(abs_op(), n, first_args);
    host_check_math_op_all_loaders<Abi>(exp_op(), n, first_args);
    host_check_math_op_all_loaders<Abi>(exp2_op(), n, first_args);
    host_check_math_op_all_loaders<Abi>(log_op(), n, first_args);
    host_check_math_op_all_loaders<Abi>(log10_op(), n, first_args);
    host_check_math_op_all_loaders<Abi>(log2_op(), n, first_args);
    host_check_math_op_all_loaders<Abi>(sqrt_op(), n, first_args);
    host_check_math_op_all_loaders<Abi>(cbrt_op(), n, first_args);
    host_check_math_op_all_loaders<Abi>(sin_op(), n, first_args);
    host_check_math_op_all_loaders<Abi>(cos_op(), n, first_args);
    host_check_math_op_all_loaders<Abi>(tan_op(), n, first_args);
    host_check_math_op_all_loaders<Abi>(asin_op(), n, first_args);
    host_check_math_op_all_loaders<Abi>(acos_op(), n, first_args);
    host_check_math_op_all_loaders<Abi>(atan_op(), n, first_args);
    host_check_math_op_all_loaders<Abi>(sinh_op(), n, first_args);
    host_check_math_op_all_loaders<Abi>(cosh_op(), n, first_args);
    host_check_math_op_all_loaders<Abi>(tanh_op(), n, first_args);
    host_check_math_op_all_loaders<Abi>(asinh_op(), n, first_args);
    host_check_math_op_all_loaders<Abi>(acosh_op(), n, first_args);
    host_check_math_op_all_loaders<Abi>(atanh_op(), n, first_args);
    host_check_math_op_all_loaders<Abi>(erf_op(), n, first_args);
    host_check_math_op_all_loaders<Abi>(erfc_op(), n, first_args);
    host_check_math_op_all_loaders<Abi>(tgamma_op(), n, first_args);
    host_check_math_op_all_loaders<Abi>(lgamma_op(), n, first_args);

    host_check_math_op_all_loaders<Abi>(pow_op(), n, first_args, second_args);
    host_check_math_op_all_loaders<Abi>(hypot_op(), n, first_args, second_args);
    host_check_math_op_all_loaders<Abi>(atan2_op(), n, first_args, second_args);
    host_check_math_op_all_loaders<Abi>(copysign_op(), n, first_args,
                                        second_args);

    host_check_math_op_all_loaders<Abi>(fma_op(), n, first_args, second_args,
                                        third_args);
    host_check_math_op_all_loaders<Abi>(ternary_hypot_op(), n, first_args,
                                        second_args, third_args);
  }
}

template <typename Abi, typename DataType>
inline void host_check_abi_size() {
  using simd_type = Kokkos::Experimental::basic_simd<DataType, Abi>;
  using mask_type = typename simd_type::mask_type;
  static_assert(simd_type::size() == mask_type::size());
}

template <typename Abi, typename DataType>
inline void host_check_math_ops() {
  if constexpr (is_simd_avail_v<DataType, Abi>) {
    constexpr size_t alignment =
        Kokkos::Experimental::basic_simd<DataType, Abi>::size() *
        sizeof(DataType);

    host_check_abi_size<Abi, DataType>();

    if constexpr (!std::is_integral_v<DataType>) {
      alignas(alignment) DataType const first_args[] = {
          0.1, 0.4, 0.5,  0.7, 1.0, 1.5,  -2.0, 10.0,
          0.0, 1.2, -2.8, 3.0, 4.0, -0.1, 5.0,  -0.2};
      alignas(alignment) DataType const second_args[] = {
          1.0,  0.2,  1.1,  1.8, -0.1,  -3.0, -2.4, 1.0,
          13.0, -3.2, -2.1, 3.0, -15.0, -0.5, -0.2, -0.2};
      alignas(alignment) DataType const third_args[] = {
          3.7,  2.6,  9.8, 9.3,  9.9, -5.3, 8.5,  1.6,
          -3.8, -0.4, 6.1, -5.3, 6.1, -8.9, -2.5, -5.2};
      host_check_all_math_ops<Abi>(first_args, second_args, third_args);
    } else {
      if constexpr (std::is_signed_v<DataType>) {
        alignas(alignment) DataType const first_args[] = {
            1, 2, -1, 10, 0, 1, -2, 10, 0, 1, -2, -3, 7, 4, -9, -15};
        alignas(alignment) DataType const second_args[] = {
            1, 2, 1, 1, 1, -3, -2, 1, 13, -3, -2, 10, -15, 7, 2, -10};
        alignas(alignment) DataType const third_args[] = {
            20, 3, -18, 3, 19, 11, 4, 20, 8, -8, 13, -18, -2, -5, -1, 11};
        host_check_all_math_ops<Abi>(first_args, second_args, third_args);
      } else {
        alignas(alignment) DataType const first_args[] = {
            1, 2, 1, 10, 0, 1, 2, 10, 0, 1, 2, 11, 5, 8, 2, 14};
        alignas(alignment) DataType const second_args[] = {
            1, 2, 1, 1, 1, 3, 2, 1, 13, 3, 2, 3, 6, 20, 5, 14};
        alignas(alignment) DataType const third_args[] = {
            10, 10, 6, 6, 16, 14, 18, 9, 19, 7, 0, 6, 2, 15, 10, 16};
        host_check_all_math_ops<Abi>(first_args, second_args, third_args);
      }
    }
  }
}

template <typename Abi, typename... DataTypes>
inline void host_check_math_ops_all_types(
    Kokkos::Experimental::Impl::data_types<DataTypes...>) {
  (host_check_math_ops<Abi, DataTypes>(), ...);
}

template <typename... Abis>
inline void host_check_math_ops_all_abis(
    Kokkos::Experimental::Impl::abi_set<Abis...>) {
  using DataTypes = Kokkos::Experimental::Impl::data_type_set;
  (host_check_math_ops_all_types<Abis>(DataTypes()), ...);
}

template <typename Abi, typename Loader, typename TernaryOp, typename T>
KOKKOS_INLINE_FUNCTION void device_check_math_op_one_loader(
    TernaryOp ternary_op, Kokkos::Experimental::Impl::simd_size_t n,
    T const* first_args, T const* second_args, T const* third_args) {
  Loader loader;
  using simd_type = Kokkos::Experimental::basic_simd<T, Abi>;
  using size_type = Kokkos::Experimental::Impl::simd_size_t;

  constexpr size_type width = simd_type::size();
  for (size_type i = 0; i < n; i += width) {
    const size_type nremaining = n - i;
    const size_type nlanes     = Kokkos::min(nremaining, width);
    simd_type first_arg;
    bool const loaded_first_arg =
        loader.device_load(first_args + i, nlanes, first_arg);
    simd_type second_arg;
    bool const loaded_second_arg =
        loader.device_load(second_args + i, nlanes, second_arg);
    simd_type third_arg;
    bool const loaded_third_arg =
        loader.device_load(third_args + i, nlanes, third_arg);
    if (!(loaded_first_arg && loaded_second_arg && loaded_third_arg)) continue;

    simd_type expected_result(KOKKOS_LAMBDA(size_type lane) {
      return ternary_op.on_device(first_arg[lane], second_arg[lane],
                                  third_arg[lane]);
    });

    simd_type const computed_result =
        ternary_op.on_device(first_arg, second_arg, third_arg);
    device_check_equality(expected_result, computed_result, nlanes);
  }
}

template <typename Abi, typename Loader, typename BinaryOp, typename T>
KOKKOS_INLINE_FUNCTION void device_check_math_op_one_loader(
    BinaryOp binary_op, Kokkos::Experimental::Impl::simd_size_t n,
    T const* first_args, T const* second_args) {
  Loader loader;
  using simd_type           = Kokkos::Experimental::basic_simd<T, Abi>;
  using size_type           = Kokkos::Experimental::Impl::simd_size_t;
  constexpr size_type width = simd_type::size();
  for (size_type i = 0; i < n; i += width) {
    const size_type nremaining = n - i;
    const size_type nlanes     = Kokkos::min(nremaining, width);

    simd_type first_arg;
    bool const loaded_first_arg =
        loader.device_load(first_args + i, nlanes, first_arg);
    simd_type second_arg;
    bool const loaded_second_arg =
        loader.device_load(second_args + i, nlanes, second_arg);
    if (!(loaded_first_arg && loaded_second_arg)) continue;

    // The second argument of pow being negative and/or non-integer may provoke
    // a domain error
    if constexpr (std::is_same_v<BinaryOp, pow_op>) {
      second_arg = Kokkos::round(Kokkos::abs(second_arg));
    }

    simd_type expected_result(KOKKOS_LAMBDA(size_type lane) {
      return binary_op.on_device(first_arg[lane], second_arg[lane]);
    });

    simd_type const computed_result =
        binary_op.on_device(first_arg, second_arg);
    device_check_equality(expected_result, computed_result, nlanes);
  }
}

template <typename Abi, typename Loader, typename UnaryOp, typename T>
KOKKOS_INLINE_FUNCTION void device_check_math_op_one_loader(
    UnaryOp unary_op, Kokkos::Experimental::Impl::simd_size_t n,
    T const* args) {
  Loader loader;
  using simd_type           = Kokkos::Experimental::basic_simd<T, Abi>;
  using size_type           = Kokkos::Experimental::Impl::simd_size_t;
  constexpr size_type width = simd_type::size();
  for (size_type i = 0; i < n; i += width) {
    const size_type nremaining = n - i;
    const size_type nlanes     = Kokkos::min(nremaining, width);
    simd_type arg;
    bool const loaded_arg = loader.device_load(args + i, nlanes, arg);
    if (!loaded_arg) continue;

    if constexpr (std::is_same_v<UnaryOp, sqrt_op>) {
      arg = Kokkos::abs(arg);
    }

    if constexpr (std::is_same_v<UnaryOp, log_op> ||
                  std::is_same_v<UnaryOp, log10_op> ||
                  std::is_same_v<UnaryOp, log2_op> ||
                  std::is_same_v<UnaryOp, tgamma_op> ||
                  std::is_same_v<UnaryOp, lgamma_op>) {
      arg = Kokkos::abs(arg) + simd_type(0.1);
    }

    // These functions are defined for -1 < x < 1
    if constexpr (std::is_same_v<UnaryOp, asin_op> ||
                  std::is_same_v<UnaryOp, acos_op> ||
                  std::is_same_v<UnaryOp, atanh_op>) {
      arg /= simd_type(10.1);
    }

    // acosh is defined for x >= 1
    if constexpr (std::is_same_v<UnaryOp, acosh_op>) {
      arg = Kokkos::abs(arg) + simd_type(1.0);
    }

    auto computed_result = unary_op.on_device(arg);

    decltype(computed_result) expected_result(KOKKOS_LAMBDA(size_type lane) {
      return unary_op.on_device_serial(arg[lane]);
    });

    device_check_equality(expected_result, computed_result, nlanes);
  }
}

template <typename Abi, typename Op, typename... T>
KOKKOS_INLINE_FUNCTION void device_check_math_op_all_loaders(
    Op op, Kokkos::Experimental::Impl::simd_size_t n, T const*... args) {
  device_check_math_op_one_loader<Abi, load_element_aligned>(op, n, args...);
  device_check_math_op_one_loader<Abi, load_masked>(op, n, args...);
  device_check_math_op_one_loader<Abi, load_as_scalars>(op, n, args...);
  device_check_math_op_one_loader<Abi, load_vector_aligned>(op, n, args...);
}

template <typename Abi, typename DataType, size_t n>
KOKKOS_INLINE_FUNCTION void device_check_all_math_ops(
    const DataType (&first_args)[n], const DataType (&second_args)[n],
    const DataType (&third_args)[n]) {
  device_check_math_op_all_loaders<Abi>(absolutes(), n, first_args);

  device_check_math_op_all_loaders<Abi>(floors(), n, first_args);
  device_check_math_op_all_loaders<Abi>(ceils(), n, first_args);
  device_check_math_op_all_loaders<Abi>(rounds(), n, first_args);
  device_check_math_op_all_loaders<Abi>(truncates(), n, first_args);

  device_check_math_op_all_loaders<Abi>(minimum(), n, first_args, second_args);
  device_check_math_op_all_loaders<Abi>(maximum(), n, first_args, second_args);

  if constexpr (std::is_floating_point_v<DataType>) {
    device_check_math_op_all_loaders<Abi>(abs_op(), n, first_args);
    device_check_math_op_all_loaders<Abi>(exp_op(), n, first_args);
    device_check_math_op_all_loaders<Abi>(exp2_op(), n, first_args);
    device_check_math_op_all_loaders<Abi>(log_op(), n, first_args);
    device_check_math_op_all_loaders<Abi>(log10_op(), n, first_args);
    device_check_math_op_all_loaders<Abi>(log2_op(), n, first_args);
    device_check_math_op_all_loaders<Abi>(sqrt_op(), n, first_args);
    device_check_math_op_all_loaders<Abi>(cbrt_op(), n, first_args);
    device_check_math_op_all_loaders<Abi>(sin_op(), n, first_args);
    device_check_math_op_all_loaders<Abi>(cos_op(), n, first_args);
    device_check_math_op_all_loaders<Abi>(tan_op(), n, first_args);
    device_check_math_op_all_loaders<Abi>(asin_op(), n, first_args);
    device_check_math_op_all_loaders<Abi>(acos_op(), n, first_args);
    device_check_math_op_all_loaders<Abi>(atan_op(), n, first_args);
    device_check_math_op_all_loaders<Abi>(sinh_op(), n, first_args);
    device_check_math_op_all_loaders<Abi>(cosh_op(), n, first_args);
    device_check_math_op_all_loaders<Abi>(tanh_op(), n, first_args);
    device_check_math_op_all_loaders<Abi>(asinh_op(), n, first_args);
    device_check_math_op_all_loaders<Abi>(acosh_op(), n, first_args);
    device_check_math_op_all_loaders<Abi>(atanh_op(), n, first_args);
    device_check_math_op_all_loaders<Abi>(erf_op(), n, first_args);
    device_check_math_op_all_loaders<Abi>(erfc_op(), n, first_args);
    device_check_math_op_all_loaders<Abi>(tgamma_op(), n, first_args);
    device_check_math_op_all_loaders<Abi>(lgamma_op(), n, first_args);

    device_check_math_op_all_loaders<Abi>(pow_op(), n, first_args, second_args);
    device_check_math_op_all_loaders<Abi>(hypot_op(), n, first_args,
                                          second_args);
    device_check_math_op_all_loaders<Abi>(atan2_op(), n, first_args,
                                          second_args);
    device_check_math_op_all_loaders<Abi>(copysign_op(), n, first_args,
                                          second_args);

    device_check_math_op_all_loaders<Abi>(fma_op(), n, first_args, second_args,
                                          third_args);
    device_check_math_op_all_loaders<Abi>(ternary_hypot_op(), n, first_args,
                                          second_args, third_args);
  }
}

template <typename Abi, typename DataType>
KOKKOS_INLINE_FUNCTION void device_check_abi_size() {
  using simd_type = Kokkos::Experimental::basic_simd<DataType, Abi>;
  using mask_type = typename simd_type::mask_type;
  static_assert(simd_type::size() == mask_type::size());
}

template <typename Abi, typename DataType>
KOKKOS_INLINE_FUNCTION void device_check_math_ops() {
  if constexpr (is_type_v<Kokkos::Experimental::basic_simd<DataType, Abi>>) {
    device_check_abi_size<Abi, DataType>();

    if constexpr (!std::is_integral_v<DataType>) {
      DataType const first_args[]  = {0.1,  0.4,  0.5, 0.7, 1.0,  1.5,
                                      -2.0, 10.0, 0.0, 1.2, -2.8, 3.0,
                                      4.0,  -0.1, 5.0, -0.2};
      DataType const second_args[] = {1.0,   0.2,  1.1,  1.8,  -0.1, -3.0,
                                      -2.4,  1.0,  13.0, -3.2, -2.1, 3.0,
                                      -15.0, -0.5, -0.2, -0.2};
      DataType const third_args[]  = {3.7, 2.6,  9.8,  9.3,  9.9, -5.3,
                                      8.5, 1.6,  -3.8, -0.4, 6.1, -5.3,
                                      6.1, -8.9, -2.5, -5.2};
      device_check_all_math_ops<Abi>(first_args, second_args, third_args);
    } else {
      if constexpr (std::is_signed_v<DataType>) {
        DataType const first_args[]  = {1, 2, -1, 10, 0, 1, -2, 10,
                                        0, 1, -2, -3, 7, 4, -9, -15};
        DataType const second_args[] = {1,  2,  1,  1,  1,   -3, -2, 1,
                                        13, -3, -2, 10, -15, 7,  2,  -10};
        DataType const third_args[]  = {20, 3,  -18, 3,   19, 11, 4,  20,
                                        8,  -8, 13,  -18, -2, -5, -1, 11};
        device_check_all_math_ops<Abi>(first_args, second_args, third_args);
      } else {
        DataType const first_args[]  = {1, 2, 1, 10, 0, 1, 2, 10,
                                        0, 1, 2, 11, 5, 8, 2, 14};
        DataType const second_args[] = {1,  2, 1, 1, 1, 3,  2, 1,
                                        13, 3, 2, 3, 6, 20, 5, 14};
        DataType const third_args[]  = {10, 10, 6, 6, 16, 14, 18, 9,
                                        19, 7,  0, 6, 2,  15, 10, 16};
        device_check_all_math_ops<Abi>(first_args, second_args, third_args);
      }
    }
  }
}

template <typename Abi, typename... DataTypes>
KOKKOS_INLINE_FUNCTION void device_check_math_ops_all_types(
    Kokkos::Experimental::Impl::data_types<DataTypes...>) {
  (device_check_math_ops<Abi, DataTypes>(), ...);
}

template <typename... Abis>
KOKKOS_INLINE_FUNCTION void device_check_math_ops_all_abis(
    Kokkos::Experimental::Impl::abi_set<Abis...>) {
  using DataTypes = Kokkos::Experimental::Impl::data_type_set;
  (device_check_math_ops_all_types<Abis>(DataTypes()), ...);
}

class simd_device_math_ops_functor {
 public:
  KOKKOS_INLINE_FUNCTION void operator()(int) const {
    device_check_math_ops_all_abis(test_device_abi_set());
  }
};

TEST(KOKKOS_SIMD_TEST_SUITE, host_math_ops) {
  host_check_math_ops_all_abis(test_host_abi_set());
}

inline std::uint32_t host_ulp_distance_float(float a, float b) {
  auto const ua = std::bit_cast<std::uint32_t>(a);
  auto const ub = std::bit_cast<std::uint32_t>(b);
  auto const ia = (ua & 0x80000000u) != 0u
                      ? static_cast<std::int32_t>(0x80000000u - ua)
                      : static_cast<std::int32_t>(ua);
  auto const ib = (ub & 0x80000000u) != 0u
                      ? static_cast<std::int32_t>(0x80000000u - ub)
                      : static_cast<std::int32_t>(ub);
  auto const d  = static_cast<std::int64_t>(ia) - static_cast<std::int64_t>(ib);
  return static_cast<std::uint32_t>(d < 0 ? -d : d);
}

inline void host_check_float_ulp(float got, double ref_d, std::uint32_t max_ulp,
                                 bool check_zero_sign, char const* op_name,
                                 float x, float y = 0.0f) {
  float const ref = static_cast<float>(ref_d);
  if (std::isnan(ref)) {
    EXPECT_TRUE(std::isnan(got))
        << op_name << "(" << x << ", " << y << "): expected NaN, got " << got;
  } else if (std::isinf(ref)) {
    // Allow finite rounding to +-FLT_MAX only when the exact double reference
    // is finite and within max_ulp of FLT_MAX (1 ULP at FLT_MAX is 2^104).
    constexpr double flt_max_d =
        static_cast<double>(std::numeric_limits<float>::max());
    constexpr double ulp_at_flt_max = 0x1p+104;
    bool const near_overflow_boundary =
        std::isfinite(ref_d) &&
        (std::abs(ref_d) <=
         flt_max_d + static_cast<double>(max_ulp) * ulp_at_flt_max);
    if (near_overflow_boundary && !std::isinf(got)) {
      EXPECT_FALSE(std::isnan(got))
          << op_name << "(" << x << ", " << y << "): unexpected NaN";
      EXPECT_EQ(std::signbit(got), std::signbit(ref))
          << op_name << "(" << x << ", " << y << "): overflow sign mismatch";
      EXPECT_LE(host_ulp_distance_float(got, ref), max_ulp)
          << op_name << "(" << x << ", " << y << "): got " << got << " vs ref "
          << ref << " (ulp=" << host_ulp_distance_float(got, ref) << ")";
    } else {
      EXPECT_TRUE(std::isinf(got))
          << op_name << "(" << x << ", " << y << "): expected Inf, got " << got;
      EXPECT_EQ(std::signbit(got), std::signbit(ref))
          << op_name << "(" << x << ", " << y << "): Inf sign mismatch";
    }
  } else if (ref == 0.0f) {
    EXPECT_EQ(got, 0.0f) << op_name << "(" << x << ", " << y
                         << "): expected 0, got " << got;
    if (check_zero_sign) {
      EXPECT_EQ(std::signbit(got), std::signbit(ref))
          << op_name << "(" << x << ", " << y << "): zero sign mismatch";
    }
  } else {
    ASSERT_FALSE(std::isnan(got))
        << op_name << "(" << x << ", " << y << "): unexpected NaN";
    ASSERT_FALSE(std::isinf(got))
        << op_name << "(" << x << ", " << y << "): unexpected Inf";
    EXPECT_LE(host_ulp_distance_float(got, ref), max_ulp)
        << op_name << "(" << x << ", " << y << "): got " << got << " vs ref "
        << ref << " (ulp=" << host_ulp_distance_float(got, ref) << ")";
  }
}

template <typename Abi>
inline void host_check_float_transcendental_edge_cases() {
  if constexpr (is_simd_avail_v<float, Abi>) {
    using simd_type           = Kokkos::Experimental::basic_simd<float, Abi>;
    using size_type           = Kokkos::Experimental::Impl::simd_size_t;
    constexpr size_type width = simd_type::size();

    float const qnan = std::numeric_limits<float>::quiet_NaN();
    float const snan = std::numeric_limits<float>::signaling_NaN();
    float const pinf = std::numeric_limits<float>::infinity();
    float const ninf = -pinf;
    float const fmax = std::numeric_limits<float>::max();
    float const fmin = std::numeric_limits<float>::min();
    float const fden = std::numeric_limits<float>::denorm_min();

    auto run_unary =
        [&](auto simd_fn, auto ref_fn, std::vector<float> const& inputs,
            std::uint32_t max_ulp, bool check_zero_sign, char const* name) {
          for (std::size_t i = 0; i < inputs.size(); i += width) {
            float buf[width];
            std::size_t const nlanes =
                Kokkos::min<std::size_t>(width, inputs.size() - i);
            for (std::size_t lane = 0; lane < width; ++lane) {
              buf[lane] = (lane < nlanes) ? inputs[i + lane] : 0.0f;
            }
            simd_type const vx(buf, Kokkos::Experimental::simd_flag_default);
            simd_type const vr = simd_fn(vx);
            for (std::size_t lane = 0; lane < nlanes; ++lane) {
              double const ref_d = ref_fn(static_cast<double>(buf[lane]));
              host_check_float_ulp(vr[static_cast<size_type>(lane)], ref_d,
                                   max_ulp, check_zero_sign, name, buf[lane]);
            }
          }
        };

    // 1. exp(float): <= 1 ULP across all finite floats + exact edge cases
    {
      std::vector<float> exp_in = {
          0.0f,         -0.0f,       1.0f,         -1.0f,        0.5f,
          -0.5f,        1.0e-7f,     -1.0e-7f,     fden,         -fden,
          1.0e-42f,     -1.0e-42f,   fmin,         -fmin,        0.34657359f,
          -0.34657359f, 0.69314718f, -0.69314718f, 10.0f,        -10.0f,
          50.0f,        -50.0f,      -87.336548f,  -88.0f,       -92.5f,
          -98.0f,       -103.0f,     -103.5f,      -103.972076f, -103.972084f,
          -104.0f,      -105.0f,     -200.0f,      -1.0e30f,     -fmax,
          ninf,         88.0f,       88.7228317f,  88.7228394f,  89.5f,
          100.0f,       1.0e30f,     fmax,         pinf,         qnan,
          -qnan,        snan};
      for (int i = 0; i <= 1024; ++i) {
        double const t = static_cast<double>(i) / 1024.0;
        exp_in.push_back(static_cast<float>(-0.35 + 0.70 * t));
      }
      for (int i = 0; i <= 4096; ++i) {
        double const t = static_cast<double>(i) / 4096.0;
        exp_in.push_back(static_cast<float>(-104.0 + 192.72 * t));
      }
      run_unary([](simd_type const& v) { return Kokkos::exp(v); },
                [](double x) { return std::exp(x); }, exp_in, 1u, true, "exp");
    }

    // 2. tanh(float): <= 2 ULP across all finite floats + exact sign of +-0
    {
      std::vector<float> tanh_in = {
          0.0f,      -0.0f,      fden,      -fden,      1.0e-42f, -1.0e-42f,
          1.0e-20f,  -1.0e-20f,  1.0e-6f,   -1.0e-6f,   0.1f,     -0.1f,
          0.5f,      -0.5f,      0.6249f,   -0.6249f,   0.625f,   -0.625f,
          0.6251f,   -0.6251f,   1.0f,      -1.0f,      2.0f,     -2.0f,
          4.0f,      -4.0f,      8.5f,      -8.5f,      9.0f,     -9.0f,
          9.010912f, -9.010912f, 9.010914f, -9.010914f, 9.5f,     -9.5f,
          20.0f,     -20.0f,     100.0f,    -100.0f,    fmax,     -fmax,
          pinf,      ninf,       qnan,      -qnan,      snan};
      for (int i = 0; i <= 2048; ++i) {
        double const t = static_cast<double>(i) / 2048.0;
        tanh_in.push_back(static_cast<float>(-0.625 + 1.25 * t));
      }
      for (int i = 0; i <= 4096; ++i) {
        double const t = static_cast<double>(i) / 4096.0;
        tanh_in.push_back(static_cast<float>(-10.0 + 20.0 * t));
      }
      run_unary([](simd_type const& v) { return Kokkos::tanh(v); },
                [](double x) { return std::tanh(x); }, tanh_in, 2u, true,
                "tanh");
    }

    // 3. log(float): <= 1 ULP across positive normal & subnormal + exact edges
    {
      std::vector<float> log_in = {0.0f,           -0.0f,
                                   -fden,          -1.0e-38f,
                                   -1.0f,          -fmax,
                                   ninf,           pinf,
                                   qnan,           -qnan,
                                   snan,           fden,
                                   2.0f * fden,    1.0e-42f,
                                   0x1p-130f,      0x1.fffffcp-127f,
                                   fmin,           0x1p-125f,
                                   0.5f,           0.70710671f,
                                   0x1.6a09e6p-1f, 0x1.7ffffep-1f,
                                   0.75f,          0x1.800002p-1f,
                                   0x1.fffffep-1f, 1.0f,
                                   0x1.000002p+0f, 1.41421342f,
                                   0x1.6a09e6p+0f, 0x1.7ffffep+0f,
                                   1.5f,           0x1.800002p+0f,
                                   2.0f,           fmax};
      for (int i = 0; i <= 2048; ++i) {
        double const t = static_cast<double>(i) / 2048.0;
        log_in.push_back(static_cast<float>(0.707 + 0.708 * t));
      }
      for (int e = -149; e <= 127; ++e) {
        float const p2 = std::ldexp(1.0f, e);
        log_in.push_back(p2);
        if (e > -149) log_in.push_back(std::ldexp(1.375f, e));
        if (e < 127) log_in.push_back(std::ldexp(1.75f, e));
      }
      run_unary([](simd_type const& v) { return Kokkos::log(v); },
                [](double x) { return std::log(x); }, log_in, 1u, true, "log");
    }

    // 4. hypot(float, float): <= 2 ULP, overflow/underflow-safe, IEEE-754 edges
    {
      std::vector<float> hx = {0.0f,
                               0.0f,
                               -0.0f,
                               -0.0f,
                               3.0f,
                               -3.0f,
                               3.0f,
                               -3.0f,
                               5.0f,
                               8.0f,
                               0.0f,
                               -5.0f,
                               2.0e38f,
                               3.0e38f,
                               1.0e38f,
                               fmax,
                               0.0f,
                               0x1.6a09e4p+127f,
                               0x1.6a09e6p+127f,
                               0x1.6a09e8p+127f,
                               3.0e38f,
                               fmax,
                               1.0e-38f,
                               fmin,
                               1.0e-42f,
                               3.0f * fden,
                               fden,
                               1.0e38f,
                               pinf,
                               ninf,
                               qnan,
                               qnan,
                               pinf,
                               0.0f,
                               pinf,
                               qnan,
                               1.0f,
                               qnan,
                               0.0f,
                               qnan,
                               snan};
      std::vector<float> hy = {0.0f,
                               -0.0f,
                               0.0f,
                               -0.0f,
                               4.0f,
                               4.0f,
                               -4.0f,
                               -4.0f,
                               12.0f,
                               15.0f,
                               5.0f,
                               0.0f,
                               2.0e38f,
                               1.0e38f,
                               3.0e38f,
                               0.0f,
                               -fmax,
                               0x1.6a09e4p+127f,
                               0x1.6a09e6p+127f,
                               0x1.6a09e8p+127f,
                               3.0e38f,
                               fmax,
                               1.0e-38f,
                               fmin,
                               1.0e-42f,
                               4.0f * fden,
                               fden,
                               1.0e-38f,
                               qnan,
                               qnan,
                               pinf,
                               ninf,
                               0.0f,
                               ninf,
                               ninf,
                               1.0f,
                               qnan,
                               0.0f,
                               qnan,
                               qnan,
                               1.0f};
      ASSERT_EQ(hx.size(), hy.size());
      // Fast-path threshold boundaries (around 2^-50 and 2^50) and asymmetric
      // scale pairs.
      float const boundary_x[] = {0x1p-51f,  0x1p-50f,  0x1p-49f,  0x1p+49f,
                                  0x1p+50f,  0x1p+51f,  0x1p-50f,  0x1p-50f,
                                  0x1p-140f, 0x1p+120f, -0x1p+49f, -0x1p-50f};
      float const boundary_y[] = {0x1p-51f,  0x1p-50f,  0x1p-49f, 0x1p+49f,
                                  0x1p+50f,  0x1p+51f,  0x1p-63f, 0x1p-64f,
                                  0x1p+120f, 0x1p-140f, 0x1p+49f, -0x1p-50f};
      for (std::size_t k = 0; k < sizeof(boundary_x) / sizeof(float); ++k) {
        hx.push_back(boundary_x[k]);
        hy.push_back(boundary_y[k]);
      }
      // Pad to full vector alignment before adding pure-fast-path and mixed
      // fast+cold vectors so all-normal and single-cold-lane triggers are
      // always exercised regardless of SIMD width.
      while (hx.size() % static_cast<std::size_t>(width) != 0) {
        hx.push_back(3.0f);
        hy.push_back(4.0f);
      }
      for (int i = 0; i < 2048; ++i) {
        double const t = static_cast<double>(i) / 2047.0;
        hx.push_back(static_cast<float>(-1000.0 + 2000.0 * t));
        hy.push_back(static_cast<float>(
            1000.0 - 2000.0 * static_cast<double>((i * 7919) % 2048) / 2048.0));
      }
      // Mixed fast+cold vectors: width-1 normal lanes + 1 special lane.
      float const special_x[] = {0.0f, fden, fmax, pinf, qnan, pinf, qnan};
      float const special_y[] = {0.0f, fden, fmax, 1.0f, 1.0f, qnan, ninf};
      for (std::size_t s = 0; s < sizeof(special_x) / sizeof(float); ++s) {
        for (std::size_t lane = 0; lane < static_cast<std::size_t>(width);
             ++lane) {
          if (lane == s % static_cast<std::size_t>(width)) {
            hx.push_back(special_x[s]);
            hy.push_back(special_y[s]);
          } else {
            hx.push_back(3.0f + static_cast<float>(lane));
            hy.push_back(4.0f + static_cast<float>(lane));
          }
        }
      }
      for (std::size_t i = 0; i < hx.size(); i += width) {
        float bx[width];
        float by[width];
        std::size_t const nlanes =
            Kokkos::min<std::size_t>(width, hx.size() - i);
        for (std::size_t lane = 0; lane < width; ++lane) {
          bx[lane] = (lane < nlanes) ? hx[i + lane] : 0.0f;
          by[lane] = (lane < nlanes) ? hy[i + lane] : 0.0f;
        }
        simd_type const vx(bx, Kokkos::Experimental::simd_flag_default);
        simd_type const vy(by, Kokkos::Experimental::simd_flag_default);
        simd_type const vr = Kokkos::hypot(vx, vy);
        for (std::size_t lane = 0; lane < nlanes; ++lane) {
          double const ref_d = std::hypot(static_cast<double>(bx[lane]),
                                          static_cast<double>(by[lane]));
          host_check_float_ulp(vr[static_cast<size_type>(lane)], ref_d, 2u,
                               true, "hypot", bx[lane], by[lane]);
        }
      }
    }
  }
}

template <typename... Abis>
inline void host_check_float_transcendental_edge_cases_all_abis(
    Kokkos::Experimental::Impl::abi_set<Abis...>) {
  (host_check_float_transcendental_edge_cases<Abis>(), ...);
}

TEST(KOKKOS_SIMD_TEST_SUITE, host_float_math_edge_cases) {
  host_check_float_transcendental_edge_cases_all_abis(test_host_abi_set());
}

template <typename Abi>
inline void host_check_float_math_invariants() {
  if constexpr (is_simd_avail_v<float, Abi>) {
    using simd_type           = Kokkos::Experimental::basic_simd<float, Abi>;
    using size_type           = Kokkos::Experimental::Impl::simd_size_t;
    constexpr size_type width = simd_type::size();

    float const pinf = std::numeric_limits<float>::infinity();
    float const ninf = -pinf;
    float const qnan = std::numeric_limits<float>::quiet_NaN();
    float const snan = std::numeric_limits<float>::signaling_NaN();
    float const fmax = std::numeric_limits<float>::max();
    float const fmin = std::numeric_limits<float>::min();
    float const fden = std::numeric_limits<float>::denorm_min();

    auto eval_unary = [&](auto simd_fn, std::vector<float> const& inputs) {
      std::vector<float> outputs(inputs.size());
      for (std::size_t i = 0; i < inputs.size(); i += width) {
        float buf[width];
        std::size_t const nlanes =
            Kokkos::min<std::size_t>(width, inputs.size() - i);
        for (std::size_t lane = 0; lane < width; ++lane) {
          buf[lane] = (lane < nlanes) ? inputs[i + lane] : inputs[i];
        }
        simd_type const vx(buf, Kokkos::Experimental::simd_flag_default);
        simd_type const vr = simd_fn(vx);
        for (std::size_t lane = 0; lane < nlanes; ++lane) {
          outputs[i + lane] = vr[static_cast<size_type>(lane)];
        }
      }
      return outputs;
    };

    auto make_ulp_window = [](float center, int half_steps, float lo_clamp,
                              float hi_clamp) {
      std::vector<float> vals;
      float cur = center;
      for (int i = 0; i < half_steps; ++i) {
        float const prev = std::nextafter(cur, lo_clamp);
        if (prev < lo_clamp) break;
        cur = prev;
      }
      vals.push_back(cur);
      for (int i = 0; i < 2 * half_steps; ++i) {
        float const nxt = std::nextafter(cur, hi_clamp);
        if (nxt > hi_clamp || nxt == cur) break;
        cur = nxt;
        vals.push_back(cur);
      }
      return vals;
    };

    // 1. exp(float): exact +-0 -> 1, non-negativity, monotonicity across
    //    Cody-Waite bin boundaries and underflow/overflow thresholds.
    {
      auto const sp =
          eval_unary([](simd_type const& v) { return Kokkos::exp(v); },
                     {0.0f, -0.0f, pinf, ninf});
      EXPECT_EQ(std::bit_cast<std::uint32_t>(sp[0]),
                std::bit_cast<std::uint32_t>(1.0f));
      EXPECT_EQ(std::bit_cast<std::uint32_t>(sp[1]),
                std::bit_cast<std::uint32_t>(1.0f));
      EXPECT_EQ(std::bit_cast<std::uint32_t>(sp[2]),
                std::bit_cast<std::uint32_t>(pinf));
      EXPECT_EQ(std::bit_cast<std::uint32_t>(sp[3]),
                std::bit_cast<std::uint32_t>(0.0f));

      float const exp_anchors[] = {-103.97208f, -87.33655f,  -10.0f,
                                   -1.0397208f, -0.6931472f, -0.34657326f,
                                   0.0f,        0.34657359f, 0.6931472f,
                                   10.0f,       88.72284f};
      for (float anchor : exp_anchors) {
        auto const xs = make_ulp_window(anchor, 64, -fmax, fmax);
        auto const ys =
            eval_unary([](simd_type const& v) { return Kokkos::exp(v); }, xs);
        for (std::size_t i = 0; i < ys.size(); ++i) {
          EXPECT_FALSE(std::isnan(ys[i])) << "exp(" << xs[i] << ")";
          EXPECT_FALSE(std::signbit(ys[i])) << "exp(" << xs[i] << ")";
          if (i > 0) {
            EXPECT_LE(ys[i - 1], ys[i])
                << "exp monotonicity violated at " << xs[i - 1] << " -> "
                << ys[i - 1] << " vs " << xs[i] << " -> " << ys[i];
          }
        }
      }
    }

    // 2. tanh(float): |tanh(x)| <= 1, exact odd symmetry & +-0 sign, and
    //    monotonicity across 0.625 crossover, exp(2|x|) bin edges, and
    //    saturation threshold.
    {
      auto const sp =
          eval_unary([](simd_type const& v) { return Kokkos::tanh(v); },
                     {0.0f, -0.0f, pinf, ninf});
      EXPECT_EQ(std::bit_cast<std::uint32_t>(sp[0]),
                std::bit_cast<std::uint32_t>(0.0f));
      EXPECT_EQ(std::bit_cast<std::uint32_t>(sp[1]),
                std::bit_cast<std::uint32_t>(-0.0f));
      EXPECT_EQ(std::bit_cast<std::uint32_t>(sp[2]),
                std::bit_cast<std::uint32_t>(1.0f));
      EXPECT_EQ(std::bit_cast<std::uint32_t>(sp[3]),
                std::bit_cast<std::uint32_t>(-1.0f));

      float const tanh_anchors[] = {
          -9.010913f, -2.0f,       -0.9999816f, -0.9721726f, -0.6931472f,
          -0.625f,    -0.3465736f, 0.0f,        0.3465736f,  0.625f,
          0.6931472f, 0.9721726f,  0.9999816f,  2.0f,        9.010913f};
      for (float anchor : tanh_anchors) {
        auto const xs = make_ulp_window(anchor, 64, -fmax, fmax);
        std::vector<float> neg_xs(xs.size());
        for (std::size_t i = 0; i < xs.size(); ++i) neg_xs[i] = -xs[i];
        auto const ys =
            eval_unary([](simd_type const& v) { return Kokkos::tanh(v); }, xs);
        auto const nys = eval_unary(
            [](simd_type const& v) { return Kokkos::tanh(v); }, neg_xs);
        for (std::size_t i = 0; i < ys.size(); ++i) {
          EXPECT_FALSE(std::isnan(ys[i])) << "tanh(" << xs[i] << ")";
          EXPECT_LE(std::fabs(ys[i]), 1.0f) << "tanh(" << xs[i] << ")";
          EXPECT_EQ(std::bit_cast<std::uint32_t>(nys[i]),
                    std::bit_cast<std::uint32_t>(ys[i]) ^ 0x80000000u)
              << "tanh odd symmetry violated at " << xs[i];
          if (i > 0) {
            EXPECT_LE(ys[i - 1], ys[i])
                << "tanh monotonicity violated at " << xs[i - 1] << " -> "
                << ys[i - 1] << " vs " << xs[i] << " -> " << ys[i];
          }
        }
      }
    }

    // 3. log(float): exact log(1) == +0, special domains, and monotonicity
    //    across subnormal/normal and mantissa-normalization boundaries.
    {
      auto const sp =
          eval_unary([](simd_type const& v) { return Kokkos::log(v); },
                     {1.0f, 0.0f, -0.0f, pinf, -1.0f, ninf});
      EXPECT_EQ(std::bit_cast<std::uint32_t>(sp[0]),
                std::bit_cast<std::uint32_t>(0.0f));
      EXPECT_EQ(std::bit_cast<std::uint32_t>(sp[1]),
                std::bit_cast<std::uint32_t>(ninf));
      EXPECT_EQ(std::bit_cast<std::uint32_t>(sp[2]),
                std::bit_cast<std::uint32_t>(ninf));
      EXPECT_EQ(std::bit_cast<std::uint32_t>(sp[3]),
                std::bit_cast<std::uint32_t>(pinf));
      EXPECT_TRUE(std::isnan(sp[4]));
      EXPECT_TRUE(std::isnan(sp[5]));

      float const log_anchors[] = {
          64.0f * fden, fmin,           0.5f, 0x1.6a09e6p-1f, 0.75f,
          1.0f,         0x1.6a09e6p+0f, 1.5f, 2.0f,           fmax};
      for (float anchor : log_anchors) {
        auto const xs = make_ulp_window(anchor, 64, fden, fmax);
        auto const ys =
            eval_unary([](simd_type const& v) { return Kokkos::log(v); }, xs);
        for (std::size_t i = 0; i < ys.size(); ++i) {
          EXPECT_TRUE(std::isfinite(ys[i])) << "log(" << xs[i] << ")";
          if (i > 0) {
            EXPECT_LE(ys[i - 1], ys[i])
                << "log monotonicity violated at " << xs[i - 1] << " -> "
                << ys[i - 1] << " vs " << xs[i] << " -> " << ys[i];
          }
        }
      }
    }

    // 4. hypot(float, float): exact hypot(x, +-0) == |x|, exact commutativity
    //    hypot(a, b) == hypot(b, a), lower bound hypot(x, y) >= max(|x|, |y|),
    //    and IEEE-754 special values across fast-path and cold-path vectors.
    {
      // 4a. Exact hypot(x, +-0) == |x| and hypot(+-0, x) == |x| across
      //     subnormals, fast-path [2^-50, 2^50], huge floats, and +-Inf.
      std::vector<float> zero_xs = {0.0f,  -0.0f, fden,  -fden, fmin,
                                    -fmin, fmax,  -fmax, pinf,  ninf};
      for (int e = -149; e <= 127; ++e) {
        float const p = std::ldexp(1.0f, e);
        zero_xs.push_back(p);
        zero_xs.push_back(-p);
        if (e >= -126 && e < 127) {
          zero_xs.push_back(std::nextafter(p, 0.0f));
          zero_xs.push_back(std::nextafter(p, fmax));
          zero_xs.push_back(std::ldexp(1.375f, e));
          zero_xs.push_back(-std::ldexp(1.75f, e));
        }
      }
      // Pad with pure fast-path vectors to exercise all-fast-path mn == 0.
      while (zero_xs.size() % static_cast<std::size_t>(width) != 0) {
        zero_xs.push_back(1.0f);
      }
      for (int i = 0; i < 64 * static_cast<int>(width); ++i) {
        float const val =
            std::ldexp(1.0f + static_cast<float>(i) * 0x1p-10f, (i % 97) - 48);
        zero_xs.push_back((i & 1) ? -val : val);
      }

      simd_type const vp0(0.0f);
      simd_type const vn0(-0.0f);
      for (std::size_t i = 0; i < zero_xs.size(); i += width) {
        float buf[width];
        std::size_t const nlanes =
            Kokkos::min<std::size_t>(width, zero_xs.size() - i);
        for (std::size_t lane = 0; lane < width; ++lane) {
          buf[lane] = (lane < nlanes) ? zero_xs[i + lane] : 1.0f;
        }
        simd_type const vx(buf, Kokkos::Experimental::simd_flag_default);
        simd_type const r_xp0 = Kokkos::hypot(vx, vp0);
        simd_type const r_xn0 = Kokkos::hypot(vx, vn0);
        simd_type const r_p0x = Kokkos::hypot(vp0, vx);
        simd_type const r_n0x = Kokkos::hypot(vn0, vx);
        for (std::size_t lane = 0; lane < nlanes; ++lane) {
          std::uint32_t const want =
              std::bit_cast<std::uint32_t>(std::fabs(buf[lane]));
          auto const li = static_cast<size_type>(lane);
          EXPECT_EQ(std::bit_cast<std::uint32_t>(r_xp0[li]), want)
              << "hypot(" << buf[lane] << ", +0)";
          EXPECT_EQ(std::bit_cast<std::uint32_t>(r_xn0[li]), want)
              << "hypot(" << buf[lane] << ", -0)";
          EXPECT_EQ(std::bit_cast<std::uint32_t>(r_p0x[li]), want)
              << "hypot(+0, " << buf[lane] << ")";
          EXPECT_EQ(std::bit_cast<std::uint32_t>(r_n0x[li]), want)
              << "hypot(-0, " << buf[lane] << ")";
        }
      }

      // 4b. Commutativity, lower bound >= max(|x|, |y|), and IEEE-754 specials
      //     across regression pairs, asymmetric scales, and boundary matrix.
      std::vector<float> px = {-2.03936324e-05f,
                               -6.17046103e-09f,
                               -1.00441994e+12f,
                               -32136.9375f,
                               1.85121181e-07f,
                               0x1p-50f,
                               0x1p+50f,
                               0x1p-63f,
                               0x1p+63f,
                               fmax,
                               fmin,
                               fden,
                               0.0f,
                               -0.0f,
                               pinf,
                               ninf,
                               qnan,
                               qnan,
                               qnan,
                               snan};
      std::vector<float> py = {-0.000363158324f,
                               2.9541404e-11f,
                               -3.21333179e+13f,
                               -24.3675823f,
                               -6.65119433e-06f,
                               0x1p-63f,
                               0x1p+37f,
                               0x1p-50f,
                               0x1p+50f,
                               1.0f,
                               fden,
                               fmin,
                               -0.0f,
                               -0.0f,
                               qnan,
                               qnan,
                               pinf,
                               ninf,
                               1.0f,
                               1.0f};
      // Asymmetric fast-path pairs (x, x * 2^-k) stressing lower-bound & FMA
      // rounding order.
      for (int k = 0; k <= 28; ++k) {
        float const big   = std::ldexp(1.2345679f, (k % 40) - 20);
        float const small = std::ldexp(1.7654321f, (k % 40) - 20 - k);
        px.push_back(big);
        py.push_back(small);
        px.push_back(-small);
        py.push_back(big);
      }
      ASSERT_EQ(px.size(), py.size());
      for (std::size_t i = 0; i < px.size(); ++i) {
        // Test as pure broadcast vector (exercises fast path whenever finite
        // pair is in fast range) AND mixed with a cold lane (0, 0).
        for (int mode = 0; mode < 2; ++mode) {
          float bx[width];
          float by[width];
          for (std::size_t lane = 0; lane < width; ++lane) {
            if (mode == 1 && lane == 1) {
              bx[lane] = 0.0f;
              by[lane] = 0.0f;
            } else {
              bx[lane] = px[i];
              by[lane] = py[i];
            }
          }
          simd_type const vx(bx, Kokkos::Experimental::simd_flag_default);
          simd_type const vy(by, Kokkos::Experimental::simd_flag_default);
          float const r_xy   = Kokkos::hypot(vx, vy)[0];
          float const r_yx   = Kokkos::hypot(vy, vx)[0];
          bool const any_inf = std::isinf(px[i]) || std::isinf(py[i]);
          bool const any_nan = std::isnan(px[i]) || std::isnan(py[i]);
          if (any_inf) {
            EXPECT_EQ(std::bit_cast<std::uint32_t>(r_xy),
                      std::bit_cast<std::uint32_t>(pinf));
            EXPECT_EQ(std::bit_cast<std::uint32_t>(r_yx),
                      std::bit_cast<std::uint32_t>(pinf));
          } else if (any_nan) {
            EXPECT_TRUE(std::isnan(r_xy));
            EXPECT_TRUE(std::isnan(r_yx));
          } else {
            float const m = Kokkos::max(std::fabs(px[i]), std::fabs(py[i]));
            EXPECT_FALSE(std::signbit(r_xy));
            EXPECT_GE(r_xy, m)
                << "hypot(" << px[i] << ", " << py[i] << ") < max";
            EXPECT_EQ(std::bit_cast<std::uint32_t>(r_xy),
                      std::bit_cast<std::uint32_t>(r_yx))
                << "hypot commutativity violated for (" << px[i] << ", "
                << py[i] << ")";
          }
        }
      }
    }
  }
}

template <typename... Abis>
inline void host_check_float_math_invariants_all_abis(
    Kokkos::Experimental::Impl::abi_set<Abis...>) {
  (host_check_float_math_invariants<Abis>(), ...);
}

TEST(KOKKOS_SIMD_TEST_SUITE, host_float_math_invariants) {
  host_check_float_math_invariants_all_abis(test_host_abi_set());
}

KOKKOS_SIMD_DEVICE_TEST(KOKKOS_SIMD_TEST_SUITE, device_math_ops) {
#if defined(KOKKOS_IMPL_32BIT)
  // FIXME_GCC: Floating point comparisons fail in a 32-bit build
  // See https://github.com/kokkos/kokkos/pull/7912#issuecomment-2747713935
  GTEST_SKIP()
      << "skipping due to a GCC bug associated with the computation of "
         "floating-point values in a 32-bit build.";
#endif
  Kokkos::parallel_for(1, simd_device_math_ops_functor());
  Kokkos::fence();
}

}  // namespace

#endif
