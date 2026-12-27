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

inline std::uint64_t host_ulp_distance_double(double a, double b) {
  auto const ua = std::bit_cast<std::uint64_t>(a);
  auto const ub = std::bit_cast<std::uint64_t>(b);
  auto const ia = (ua & 0x8000000000000000ull) != 0ull
                      ? static_cast<std::int64_t>(0x8000000000000000ull - ua)
                      : static_cast<std::int64_t>(ua);
  auto const ib = (ub & 0x8000000000000000ull) != 0ull
                      ? static_cast<std::int64_t>(0x8000000000000000ull - ub)
                      : static_cast<std::int64_t>(ub);
  return ia >= ib ? static_cast<std::uint64_t>(ia - ib)
                  : static_cast<std::uint64_t>(ib - ia);
}

inline void host_check_double_ulp(double got, long double ref_ld,
                                  std::uint64_t max_ulp, bool check_zero_sign,
                                  char const* op_name, double x,
                                  double y = 0.0) {
  double const ref = static_cast<double>(ref_ld);
  if (std::isnan(ref)) {
    EXPECT_TRUE(std::isnan(got))
        << op_name << "(" << x << ", " << y << "): expected NaN, got " << got;
  } else if (std::isinf(ref)) {
    constexpr long double dbl_max_ld =
        static_cast<long double>(std::numeric_limits<double>::max());
    constexpr long double ulp_at_dbl_max = 0x1p+971L;
    bool const near_overflow_boundary =
        std::isfinite(ref_ld) &&
        (std::fabs(ref_ld) <=
         dbl_max_ld + static_cast<long double>(max_ulp) * ulp_at_dbl_max);
    if (near_overflow_boundary && !std::isinf(got)) {
      EXPECT_FALSE(std::isnan(got))
          << op_name << "(" << x << ", " << y << "): unexpected NaN";
      EXPECT_EQ(std::signbit(got), std::signbit(ref))
          << op_name << "(" << x << ", " << y << "): overflow sign mismatch";
      EXPECT_LE(host_ulp_distance_double(got, ref), max_ulp)
          << op_name << "(" << x << ", " << y << "): got " << got << " vs ref "
          << ref << " (ulp=" << host_ulp_distance_double(got, ref) << ")";
    } else {
      EXPECT_TRUE(std::isinf(got))
          << op_name << "(" << x << ", " << y << "): expected Inf, got " << got;
      EXPECT_EQ(std::signbit(got), std::signbit(ref))
          << op_name << "(" << x << ", " << y << "): Inf sign mismatch";
    }
  } else if (ref == 0.0) {
    EXPECT_EQ(got, 0.0) << op_name << "(" << x << ", " << y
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
    EXPECT_LE(host_ulp_distance_double(got, ref), max_ulp)
        << op_name << "(" << x << ", " << y << "): got " << got << " vs ref "
        << ref << " (ulp=" << host_ulp_distance_double(got, ref) << ")";
  }
}

template <typename Abi>
inline void host_check_double_transcendental_edge_cases() {
  if constexpr (is_simd_avail_v<double, Abi>) {
    using simd_type           = Kokkos::Experimental::basic_simd<double, Abi>;
    using size_type           = Kokkos::Experimental::Impl::simd_size_t;
    constexpr size_type width = simd_type::size();

    double const qnan = std::numeric_limits<double>::quiet_NaN();
    double const snan = std::numeric_limits<double>::signaling_NaN();
    double const pinf = std::numeric_limits<double>::infinity();
    double const ninf = -pinf;
    double const dmax = std::numeric_limits<double>::max();
    double const dmin = std::numeric_limits<double>::min();
    double const dden = std::numeric_limits<double>::denorm_min();

    auto run_unary =
        [&](auto simd_fn, auto ref_fn, std::vector<double> const& inputs,
            std::uint64_t max_ulp, bool check_zero_sign, char const* name) {
          for (std::size_t i = 0; i < inputs.size(); i += width) {
            double buf[width];
            std::size_t const nlanes =
                Kokkos::min<std::size_t>(width, inputs.size() - i);
            for (std::size_t lane = 0; lane < width; ++lane) {
              buf[lane] = (lane < nlanes) ? inputs[i + lane] : 0.0;
            }
            simd_type const vx(buf, Kokkos::Experimental::simd_flag_default);
            simd_type const vr = simd_fn(vx);
            for (std::size_t lane = 0; lane < nlanes; ++lane) {
              long double const ref_ld =
                  ref_fn(static_cast<long double>(buf[lane]));
              host_check_double_ulp(vr[static_cast<size_type>(lane)], ref_ld,
                                    max_ulp, check_zero_sign, name, buf[lane]);
            }
          }
        };

    // 1. exp(double): <= 1 ULP across finite doubles + exact edge cases
    {
      std::vector<double> exp_in = {0.0,
                                    -0.0,
                                    1.0,
                                    -1.0,
                                    0.5,
                                    -0.5,
                                    1.0e-15,
                                    -1.0e-15,
                                    dden,
                                    -dden,
                                    1.0e-315,
                                    -1.0e-315,
                                    dmin,
                                    -dmin,
                                    0.34657359027997264,
                                    -0.34657359027997264,
                                    0.6931471805599453,
                                    -0.6931471805599453,
                                    10.0,
                                    -10.0,
                                    500.0,
                                    -500.0,
                                    -708.3964185322641,
                                    -709.0,
                                    -720.5,
                                    -744.4400719213812,
                                    -745.1332191019412,
                                    -745.2,
                                    -746.0,
                                    -1000.0,
                                    -1.0e100,
                                    -dmax,
                                    ninf,
                                    709.0,
                                    709.78271289338397,
                                    709.78271289338409,
                                    710.0,
                                    1000.0,
                                    1.0e100,
                                    dmax,
                                    pinf,
                                    qnan,
                                    -qnan,
                                    snan};
      for (int i = 0; i <= 1024; ++i) {
        double const t = static_cast<double>(i) / 1024.0;
        exp_in.push_back(-0.35 + 0.70 * t);
      }
      for (int i = 0; i <= 4096; ++i) {
        double const t = static_cast<double>(i) / 4096.0;
        exp_in.push_back(-745.2 + 1455.0 * t);
      }
      run_unary([](simd_type const& v) { return Kokkos::exp(v); },
                [](long double x) { return std::exp(x); }, exp_in, 1u, true,
                "exp");
    }

    // 2. exp2(double): <= 1 ULP + bit-exact integer powers of 2
    {
      std::vector<double> exp2_in = {
          0.0,     -0.0,     1.0,     -1.0,    0.5,     -0.5,
          1.0e-15, -1.0e-15, dden,    -dden,   dmin,    -dmin,
          -1022.0, -1022.5,  -1074.0, -1074.5, -1075.0, -1076.0,
          -2000.0, -dmax,    ninf,    1023.0,  1023.5,  1023.9999999999999,
          1024.0,  1025.0,   2000.0,  dmax,    pinf,    qnan,
          -qnan,   snan};
      for (int i = 0; i <= 1024; ++i) {
        double const t = static_cast<double>(i) / 1024.0;
        exp2_in.push_back(-0.5 + t);
      }
      for (int i = 0; i <= 4096; ++i) {
        double const t = static_cast<double>(i) / 4096.0;
        exp2_in.push_back(-1075.0 + 2099.0 * t);
      }
      run_unary([](simd_type const& v) { return Kokkos::exp2(v); },
                [](long double x) { return std::exp2(x); }, exp2_in, 1u, true,
                "exp2");
    }

    // 3. tanh(double): <= 1 ULP across finite doubles + exact sign of +-0
    {
      std::vector<double> tanh_in = {0.0,
                                     -0.0,
                                     dden,
                                     -dden,
                                     1.0e-315,
                                     -1.0e-315,
                                     1.0e-100,
                                     -1.0e-100,
                                     1.0e-12,
                                     -1.0e-12,
                                     0.1,
                                     -0.1,
                                     0.5,
                                     -0.5,
                                     0.9999,
                                     -0.9999,
                                     1.0,
                                     -1.0,
                                     1.0001,
                                     -1.0001,
                                     2.0,
                                     -2.0,
                                     8.0,
                                     -8.0,
                                     18.5,
                                     -18.5,
                                     19.061547465398495,
                                     -19.061547465398495,
                                     19.061547465398502,
                                     -19.061547465398502,
                                     20.0,
                                     -20.0,
                                     100.0,
                                     -100.0,
                                     dmax,
                                     -dmax,
                                     pinf,
                                     ninf,
                                     qnan,
                                     -qnan,
                                     snan};
      for (int i = 0; i <= 2048; ++i) {
        double const t = static_cast<double>(i) / 2048.0;
        tanh_in.push_back(-1.0 + 2.0 * t);
      }
      for (int i = 0; i <= 4096; ++i) {
        double const t = static_cast<double>(i) / 4096.0;
        tanh_in.push_back(-20.0 + 40.0 * t);
      }
      run_unary([](simd_type const& v) { return Kokkos::tanh(v); },
                [](long double x) { return std::tanh(x); }, tanh_in, 1u, true,
                "tanh");
    }

    // 4. log(double) and log2(double): <= 1 ULP across normals, subnormals,
    //    and IEEE-754 edge cases
    {
      std::vector<double> log_in = {0.0,
                                    -0.0,
                                    -dden,
                                    -1.0e-300,
                                    -1.0,
                                    -dmax,
                                    ninf,
                                    pinf,
                                    qnan,
                                    -qnan,
                                    snan,
                                    dden,
                                    2.0 * dden,
                                    1.0e-315,
                                    0x1p-1050,
                                    0x1.fffffffffffffp-1023,
                                    dmin,
                                    0x1p-1021,
                                    0.5,
                                    0x1.6a09e667f3bccp-1,
                                    0x1.6a09e667f3bcdp-1,
                                    0x1.7ffffffffffffp-1,
                                    0.75,
                                    0x1.8000000000001p-1,
                                    0x1.fffffffffffffp-1,
                                    1.0,
                                    0x1.0000000000001p+0,
                                    0x1.6a09e667f3bccp+0,
                                    0x1.6a09e667f3bcdp+0,
                                    0x1.7ffffffffffffp+0,
                                    1.5,
                                    0x1.8000000000001p+0,
                                    2.0,
                                    dmax};
      for (int i = 0; i <= 2048; ++i) {
        double const t = static_cast<double>(i) / 2048.0;
        log_in.push_back(0.707 + 0.80 * t);
      }
      for (int e = -1074; e <= 1023; e += 3) {
        double const p2 = std::ldexp(1.0, e);
        log_in.push_back(p2);
        if (e > -1074) log_in.push_back(std::ldexp(1.375, e));
        if (e < 1023) log_in.push_back(std::ldexp(1.75, e));
      }
      run_unary([](simd_type const& v) { return Kokkos::log(v); },
                [](long double x) { return std::log(x); }, log_in, 1u, true,
                "log");
      run_unary([](simd_type const& v) { return Kokkos::log2(v); },
                [](long double x) { return std::log2(x); }, log_in, 1u, true,
                "log2");
    }

    // 5. hypot(double, double): <= 1 ULP, overflow/underflow-safe, IEEE-754
    {
      std::vector<double> hx = {0.0,
                                0.0,
                                -0.0,
                                -0.0,
                                3.0,
                                -3.0,
                                3.0,
                                -3.0,
                                5.0,
                                8.0,
                                0.0,
                                -5.0,
                                1.0e308,
                                1.5e308,
                                0.5e308,
                                dmax,
                                0.0,
                                0x1.6a09e667f3bccp+1023,
                                0x1.6a09e667f3bcdp+1023,
                                0x1.6a09e667f3bcep+1023,
                                1.5e308,
                                dmax,
                                1.0e-308,
                                dmin,
                                1.0e-315,
                                3.0 * dden,
                                dden,
                                1.0e308,
                                pinf,
                                ninf,
                                qnan,
                                qnan,
                                pinf,
                                0.0,
                                pinf,
                                qnan,
                                1.0,
                                qnan,
                                0.0,
                                qnan,
                                snan};
      std::vector<double> hy = {0.0,
                                -0.0,
                                0.0,
                                -0.0,
                                4.0,
                                4.0,
                                -4.0,
                                -4.0,
                                12.0,
                                15.0,
                                5.0,
                                0.0,
                                1.0e308,
                                0.5e308,
                                1.5e308,
                                0.0,
                                -dmax,
                                0x1.6a09e667f3bccp+1023,
                                0x1.6a09e667f3bcdp+1023,
                                0x1.6a09e667f3bcep+1023,
                                1.5e308,
                                dmax,
                                1.0e-308,
                                dmin,
                                1.0e-315,
                                4.0 * dden,
                                dden,
                                1.0e-308,
                                qnan,
                                qnan,
                                pinf,
                                ninf,
                                0.0,
                                ninf,
                                ninf,
                                1.0,
                                qnan,
                                0.0,
                                qnan,
                                qnan,
                                1.0};
      ASSERT_EQ(hx.size(), hy.size());
      // Fast-path threshold boundaries (around 2^-450 and 2^450) and asymmetric
      // scale pairs.
      double const boundary_x[] = {0x1p-451,  0x1p-450,  0x1p-449,  0x1p+449,
                                   0x1p+450,  0x1p+451,  0x1p-450,  0x1p-450,
                                   0x1p-1050, 0x1p+1000, -0x1p+449, -0x1p-450};
      double const boundary_y[] = {0x1p-451,  0x1p-450,  0x1p-449, 0x1p+449,
                                   0x1p+450,  0x1p+451,  0x1p-512, 0x1p-520,
                                   0x1p+1000, 0x1p-1050, 0x1p+449, -0x1p-450};
      for (std::size_t k = 0; k < sizeof(boundary_x) / sizeof(double); ++k) {
        hx.push_back(boundary_x[k]);
        hy.push_back(boundary_y[k]);
      }
      while (hx.size() % static_cast<std::size_t>(width) != 0) {
        hx.push_back(3.0);
        hy.push_back(4.0);
      }
      for (int i = 0; i < 2048; ++i) {
        double const t = static_cast<double>(i) / 2047.0;
        hx.push_back(-1000.0 + 2000.0 * t);
        hy.push_back(1000.0 -
                     2000.0 * static_cast<double>((i * 7919) % 2048) / 2048.0);
      }
      // Mixed fast+cold vectors: width-1 normal lanes + 1 special lane.
      double const special_x[] = {0.0, dden, dmax, pinf, qnan, pinf, qnan};
      double const special_y[] = {0.0, dden, dmax, 1.0, 1.0, qnan, ninf};
      for (std::size_t s = 0; s < sizeof(special_x) / sizeof(double); ++s) {
        for (std::size_t lane = 0; lane < static_cast<std::size_t>(width);
             ++lane) {
          if (lane == s % static_cast<std::size_t>(width)) {
            hx.push_back(special_x[s]);
            hy.push_back(special_y[s]);
          } else {
            hx.push_back(3.0 + static_cast<double>(lane));
            hy.push_back(4.0 + static_cast<double>(lane));
          }
        }
      }
      for (std::size_t i = 0; i < hx.size(); i += width) {
        double bx[width];
        double by[width];
        std::size_t const nlanes =
            Kokkos::min<std::size_t>(width, hx.size() - i);
        for (std::size_t lane = 0; lane < width; ++lane) {
          bx[lane] = (lane < nlanes) ? hx[i + lane] : 0.0;
          by[lane] = (lane < nlanes) ? hy[i + lane] : 0.0;
        }
        simd_type const vx(bx, Kokkos::Experimental::simd_flag_default);
        simd_type const vy(by, Kokkos::Experimental::simd_flag_default);
        simd_type const vr = Kokkos::hypot(vx, vy);
        for (std::size_t lane = 0; lane < nlanes; ++lane) {
          long double const ref_ld =
              std::hypot(static_cast<long double>(bx[lane]),
                         static_cast<long double>(by[lane]));
          host_check_double_ulp(vr[static_cast<size_type>(lane)], ref_ld, 1u,
                                true, "hypot", bx[lane], by[lane]);
        }
      }
    }
  }
}

template <typename... Abis>
inline void host_check_double_transcendental_edge_cases_all_abis(
    Kokkos::Experimental::Impl::abi_set<Abis...>) {
  (host_check_double_transcendental_edge_cases<Abis>(), ...);
}

TEST(KOKKOS_SIMD_TEST_SUITE, host_double_math_edge_cases) {
  host_check_double_transcendental_edge_cases_all_abis(test_host_abi_set());
}

template <typename Abi>
inline void host_check_double_math_invariants() {
  if constexpr (is_simd_avail_v<double, Abi>) {
    using simd_type           = Kokkos::Experimental::basic_simd<double, Abi>;
    using size_type           = Kokkos::Experimental::Impl::simd_size_t;
    constexpr size_type width = simd_type::size();

    double const pinf = std::numeric_limits<double>::infinity();
    double const ninf = -pinf;
    double const qnan = std::numeric_limits<double>::quiet_NaN();
    double const snan = std::numeric_limits<double>::signaling_NaN();
    double const dmax = std::numeric_limits<double>::max();
    double const dmin = std::numeric_limits<double>::min();
    double const dden = std::numeric_limits<double>::denorm_min();

    auto eval_unary = [&](auto simd_fn, std::vector<double> const& inputs) {
      std::vector<double> outputs(inputs.size());
      for (std::size_t i = 0; i < inputs.size(); i += width) {
        double buf[width];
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

    auto make_ulp_window = [](double center, int half_steps, double lo_clamp,
                              double hi_clamp) {
      std::vector<double> vals;
      double cur = center;
      for (int i = 0; i < half_steps; ++i) {
        double const prev = std::nextafter(cur, lo_clamp);
        if (prev < lo_clamp) break;
        cur = prev;
      }
      vals.push_back(cur);
      for (int i = 0; i < 2 * half_steps; ++i) {
        double const nxt = std::nextafter(cur, hi_clamp);
        if (nxt > hi_clamp || nxt == cur) break;
        cur = nxt;
        vals.push_back(cur);
      }
      return vals;
    };

    // 1. exp(double): exact +-0 -> 1, non-negativity, monotonicity across
    //    Cody-Waite bin boundaries and underflow/overflow thresholds.
    {
      auto const sp =
          eval_unary([](simd_type const& v) { return Kokkos::exp(v); },
                     {0.0, -0.0, pinf, ninf});
      EXPECT_EQ(std::bit_cast<std::uint64_t>(sp[0]),
                std::bit_cast<std::uint64_t>(1.0));
      EXPECT_EQ(std::bit_cast<std::uint64_t>(sp[1]),
                std::bit_cast<std::uint64_t>(1.0));
      EXPECT_EQ(std::bit_cast<std::uint64_t>(sp[2]),
                std::bit_cast<std::uint64_t>(pinf));
      EXPECT_EQ(std::bit_cast<std::uint64_t>(sp[3]),
                std::bit_cast<std::uint64_t>(0.0));

      double const exp_anchors[] = {-745.1332191019412,
                                    -708.3964185322641,
                                    -10.0,
                                    -1.039720770839918,
                                    -0.6931471805599453,
                                    -0.34657359027997264,
                                    0.0,
                                    0.34657359027997264,
                                    0.6931471805599453,
                                    10.0,
                                    709.782712893384};
      for (double anchor : exp_anchors) {
        auto const xs = make_ulp_window(anchor, 64, -dmax, dmax);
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

    // 2. exp2(double): exact integer powers of 2, monotonicity across k + 0.5
    {
      std::vector<double> int_ks;
      for (int k = -1074; k <= 1023; k += 13) {
        int_ks.push_back(static_cast<double>(k));
      }
      int_ks.push_back(-1074.0);
      int_ks.push_back(-1022.0);
      int_ks.push_back(-1.0);
      int_ks.push_back(0.0);
      int_ks.push_back(-0.0);
      int_ks.push_back(1.0);
      int_ks.push_back(1023.0);
      auto const int_ys = eval_unary(
          [](simd_type const& v) { return Kokkos::exp2(v); }, int_ks);
      for (std::size_t i = 0; i < int_ks.size(); ++i) {
        double const want = std::ldexp(1.0, static_cast<int>(int_ks[i]));
        EXPECT_EQ(std::bit_cast<std::uint64_t>(int_ys[i]),
                  std::bit_cast<std::uint64_t>(want))
            << "exp2(" << int_ks[i] << ") not bit-exact";
      }

      double const exp2_anchors[] = {-1074.5, -1022.5, -10.5, -1.5, -0.5,
                                     0.0,     0.5,     1.5,   10.5, 1023.5};
      for (double anchor : exp2_anchors) {
        auto const xs = make_ulp_window(anchor, 64, -dmax, dmax);
        auto const ys =
            eval_unary([](simd_type const& v) { return Kokkos::exp2(v); }, xs);
        for (std::size_t i = 0; i < ys.size(); ++i) {
          EXPECT_FALSE(std::isnan(ys[i])) << "exp2(" << xs[i] << ")";
          EXPECT_FALSE(std::signbit(ys[i])) << "exp2(" << xs[i] << ")";
          if (i > 0) {
            EXPECT_LE(ys[i - 1], ys[i])
                << "exp2 monotonicity violated at " << xs[i - 1] << " -> "
                << ys[i - 1] << " vs " << xs[i] << " -> " << ys[i];
          }
        }
      }
    }

    // 3. tanh(double): |tanh(x)| <= 1, exact odd symmetry & +-0 sign, and
    //    monotonicity across 1.0 crossover, exp(2|x|) bin edges, and
    //    saturation threshold.
    {
      auto const sp =
          eval_unary([](simd_type const& v) { return Kokkos::tanh(v); },
                     {0.0, -0.0, pinf, ninf});
      EXPECT_EQ(std::bit_cast<std::uint64_t>(sp[0]),
                std::bit_cast<std::uint64_t>(0.0));
      EXPECT_EQ(std::bit_cast<std::uint64_t>(sp[1]),
                std::bit_cast<std::uint64_t>(-0.0));
      EXPECT_EQ(std::bit_cast<std::uint64_t>(sp[2]),
                std::bit_cast<std::uint64_t>(1.0));
      EXPECT_EQ(std::bit_cast<std::uint64_t>(sp[3]),
                std::bit_cast<std::uint64_t>(-1.0));

      double const tanh_anchors[] = {
          -19.061547465398498, -2.0, -1.039720770839918, -1.0,
          -0.6931471805599453, 0.0,  0.6931471805599453, 1.0,
          1.039720770839918,   2.0,  19.061547465398498};
      for (double anchor : tanh_anchors) {
        auto const xs = make_ulp_window(anchor, 64, -dmax, dmax);
        std::vector<double> neg_xs(xs.size());
        for (std::size_t i = 0; i < xs.size(); ++i) neg_xs[i] = -xs[i];
        auto const ys =
            eval_unary([](simd_type const& v) { return Kokkos::tanh(v); }, xs);
        auto const nys = eval_unary(
            [](simd_type const& v) { return Kokkos::tanh(v); }, neg_xs);
        for (std::size_t i = 0; i < ys.size(); ++i) {
          EXPECT_FALSE(std::isnan(ys[i])) << "tanh(" << xs[i] << ")";
          EXPECT_LE(std::fabs(ys[i]), 1.0) << "tanh(" << xs[i] << ")";
          EXPECT_EQ(std::bit_cast<std::uint64_t>(nys[i]),
                    std::bit_cast<std::uint64_t>(ys[i]) ^ 0x8000000000000000ull)
              << "tanh odd symmetry violated at " << xs[i];
          if (i > 0) {
            EXPECT_LE(ys[i - 1], ys[i])
                << "tanh monotonicity violated at " << xs[i - 1] << " -> "
                << ys[i - 1] << " vs " << xs[i] << " -> " << ys[i];
          }
        }
      }
    }

    // 4. log(double) and log2(double): exact log(1) == +0, exact log2(2^k) ==
    //    k, special domains, and monotonicity across normalization boundaries.
    {
      auto const sp =
          eval_unary([](simd_type const& v) { return Kokkos::log(v); },
                     {1.0, 0.0, -0.0, pinf, -1.0, ninf});
      EXPECT_EQ(std::bit_cast<std::uint64_t>(sp[0]),
                std::bit_cast<std::uint64_t>(0.0));
      EXPECT_EQ(std::bit_cast<std::uint64_t>(sp[1]),
                std::bit_cast<std::uint64_t>(ninf));
      EXPECT_EQ(std::bit_cast<std::uint64_t>(sp[2]),
                std::bit_cast<std::uint64_t>(ninf));
      EXPECT_EQ(std::bit_cast<std::uint64_t>(sp[3]),
                std::bit_cast<std::uint64_t>(pinf));
      EXPECT_TRUE(std::isnan(sp[4]));
      EXPECT_TRUE(std::isnan(sp[5]));

      std::vector<double> pow2_xs;
      std::vector<double> pow2_es;
      for (int e = -1074; e <= 1023; e += 13) {
        pow2_xs.push_back(std::ldexp(1.0, e));
        pow2_es.push_back(static_cast<double>(e));
      }
      pow2_xs.push_back(1.0);
      pow2_es.push_back(0.0);
      auto const l2_pow2 = eval_unary(
          [](simd_type const& v) { return Kokkos::log2(v); }, pow2_xs);
      for (std::size_t i = 0; i < pow2_xs.size(); ++i) {
        EXPECT_EQ(std::bit_cast<std::uint64_t>(l2_pow2[i]),
                  std::bit_cast<std::uint64_t>(pow2_es[i]))
            << "log2(2^" << pow2_es[i] << ") not bit-exact";
      }

      double const log_anchors[] = {64.0 * dden,
                                    dmin,
                                    0.5,
                                    0x1.6a09e667f3bcdp-1,
                                    0.75,
                                    1.0,
                                    0x1.6a09e667f3bcdp+0,
                                    1.5,
                                    2.0,
                                    dmax};
      for (double anchor : log_anchors) {
        auto const xs = make_ulp_window(anchor, 64, dden, dmax);
        auto const ys_log =
            eval_unary([](simd_type const& v) { return Kokkos::log(v); }, xs);
        auto const ys_log2 =
            eval_unary([](simd_type const& v) { return Kokkos::log2(v); }, xs);
        for (std::size_t i = 0; i < xs.size(); ++i) {
          EXPECT_TRUE(std::isfinite(ys_log[i])) << "log(" << xs[i] << ")";
          EXPECT_TRUE(std::isfinite(ys_log2[i])) << "log2(" << xs[i] << ")";
          if (i > 0) {
            EXPECT_LE(ys_log[i - 1], ys_log[i])
                << "log monotonicity violated at " << xs[i - 1] << " -> "
                << ys_log[i - 1] << " vs " << xs[i] << " -> " << ys_log[i];
            EXPECT_LE(ys_log2[i - 1], ys_log2[i])
                << "log2 monotonicity violated at " << xs[i - 1] << " -> "
                << ys_log2[i - 1] << " vs " << xs[i] << " -> " << ys_log2[i];
          }
        }
      }
    }

    // 5. hypot(double, double): exact hypot(x, +-0) == |x|, exact commutativity
    //    hypot(a, b) == hypot(b, a), lower bound hypot(x, y) >= max(|x|, |y|),
    //    and IEEE-754 special values across fast-path and cold-path vectors.
    {
      std::vector<double> zero_xs = {0.0,   -0.0, dden,  -dden, dmin,
                                     -dmin, dmax, -dmax, pinf,  ninf};
      for (int e = -1074; e <= 1023; e += 7) {
        double const p = std::ldexp(1.0, e);
        zero_xs.push_back(p);
        zero_xs.push_back(-p);
        if (e >= -1022 && e < 1023) {
          zero_xs.push_back(std::nextafter(p, 0.0));
          zero_xs.push_back(std::nextafter(p, dmax));
          zero_xs.push_back(std::ldexp(1.375, e));
          zero_xs.push_back(-std::ldexp(1.75, e));
        }
      }
      while (zero_xs.size() % static_cast<std::size_t>(width) != 0) {
        zero_xs.push_back(1.0);
      }
      for (int i = 0; i < 64 * static_cast<int>(width); ++i) {
        double const val =
            std::ldexp(1.0 + static_cast<double>(i) * 0x1p-10, (i % 800) - 400);
        zero_xs.push_back((i & 1) ? -val : val);
      }

      simd_type const vp0(0.0);
      simd_type const vn0(-0.0);
      for (std::size_t i = 0; i < zero_xs.size(); i += width) {
        double buf[width];
        std::size_t const nlanes =
            Kokkos::min<std::size_t>(width, zero_xs.size() - i);
        for (std::size_t lane = 0; lane < width; ++lane) {
          buf[lane] = (lane < nlanes) ? zero_xs[i + lane] : 1.0;
        }
        simd_type const vx(buf, Kokkos::Experimental::simd_flag_default);
        simd_type const r_xp0 = Kokkos::hypot(vx, vp0);
        simd_type const r_xn0 = Kokkos::hypot(vx, vn0);
        simd_type const r_p0x = Kokkos::hypot(vp0, vx);
        simd_type const r_n0x = Kokkos::hypot(vn0, vx);
        for (std::size_t lane = 0; lane < nlanes; ++lane) {
          std::uint64_t const want =
              std::bit_cast<std::uint64_t>(std::fabs(buf[lane]));
          auto const li = static_cast<size_type>(lane);
          EXPECT_EQ(std::bit_cast<std::uint64_t>(r_xp0[li]), want)
              << "hypot(" << buf[lane] << ", +0)";
          EXPECT_EQ(std::bit_cast<std::uint64_t>(r_xn0[li]), want)
              << "hypot(" << buf[lane] << ", -0)";
          EXPECT_EQ(std::bit_cast<std::uint64_t>(r_p0x[li]), want)
              << "hypot(+0, " << buf[lane] << ")";
          EXPECT_EQ(std::bit_cast<std::uint64_t>(r_n0x[li]), want)
              << "hypot(-0, " << buf[lane] << ")";
        }
      }

      std::vector<double> px = {-2.03936324e-05,
                                -6.17046103e-09,
                                -1.00441994e+12,
                                -32136.9375,
                                1.85121181e-07,
                                0x1p-450,
                                0x1p+450,
                                0x1p-512,
                                0x1p+512,
                                dmax,
                                dmin,
                                dden,
                                0.0,
                                -0.0,
                                pinf,
                                ninf,
                                qnan,
                                qnan,
                                qnan,
                                snan};
      std::vector<double> py = {-0.000363158324,
                                2.9541404e-11,
                                -3.21333179e+13,
                                -24.3675823,
                                -6.65119433e-06,
                                0x1p-512,
                                0x1p+400,
                                0x1p-450,
                                0x1p+450,
                                1.0,
                                dden,
                                dmin,
                                -0.0,
                                -0.0,
                                qnan,
                                qnan,
                                pinf,
                                ninf,
                                1.0,
                                1.0};
      for (int k = 0; k <= 56; ++k) {
        double const big   = std::ldexp(1.234567890123456, (k % 80) - 40);
        double const small = std::ldexp(1.765432109876543, (k % 80) - 40 - k);
        px.push_back(big);
        py.push_back(small);
        px.push_back(-small);
        py.push_back(big);
      }
      ASSERT_EQ(px.size(), py.size());
      for (std::size_t i = 0; i < px.size(); ++i) {
        for (int mode = 0; mode < 2; ++mode) {
          double bx[width];
          double by[width];
          for (std::size_t lane = 0; lane < width; ++lane) {
            if (mode == 1 && lane == 1) {
              bx[lane] = 0.0;
              by[lane] = 0.0;
            } else {
              bx[lane] = px[i];
              by[lane] = py[i];
            }
          }
          simd_type const vx(bx, Kokkos::Experimental::simd_flag_default);
          simd_type const vy(by, Kokkos::Experimental::simd_flag_default);
          double const r_xy  = Kokkos::hypot(vx, vy)[0];
          double const r_yx  = Kokkos::hypot(vy, vx)[0];
          bool const any_inf = std::isinf(px[i]) || std::isinf(py[i]);
          bool const any_nan = std::isnan(px[i]) || std::isnan(py[i]);
          if (any_inf) {
            EXPECT_EQ(std::bit_cast<std::uint64_t>(r_xy),
                      std::bit_cast<std::uint64_t>(pinf));
            EXPECT_EQ(std::bit_cast<std::uint64_t>(r_yx),
                      std::bit_cast<std::uint64_t>(pinf));
          } else if (any_nan) {
            EXPECT_TRUE(std::isnan(r_xy));
            EXPECT_TRUE(std::isnan(r_yx));
          } else {
            double const m = Kokkos::max(std::fabs(px[i]), std::fabs(py[i]));
            EXPECT_FALSE(std::signbit(r_xy));
            EXPECT_GE(r_xy, m)
                << "hypot(" << px[i] << ", " << py[i] << ") < max";
            EXPECT_EQ(std::bit_cast<std::uint64_t>(r_xy),
                      std::bit_cast<std::uint64_t>(r_yx))
                << "hypot commutativity violated for (" << px[i] << ", "
                << py[i] << ")";
          }
        }
      }
    }
  }
}

template <typename... Abis>
inline void host_check_double_math_invariants_all_abis(
    Kokkos::Experimental::Impl::abi_set<Abis...>) {
  (host_check_double_math_invariants<Abis>(), ...);
}

TEST(KOKKOS_SIMD_TEST_SUITE, host_double_math_invariants) {
  host_check_double_math_invariants_all_abis(test_host_abi_set());
}

template <typename Abi>
inline void host_check_float_trig_cbrt_invariants() {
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

    // 1. sin & cos: <= 1 ULP across small, medium, Cody-Waite boundary (25000),
    //    Payne-Hanek large range (up to FLT_MAX), mixed fast/cold vectors,
    //    bit-exact odd/even symmetry, |val| <= 1, and exact +-0 / +-Inf / NaN.
    {
      std::vector<float> trig_in = {0.0f,
                                    -0.0f,
                                    fden,
                                    -fden,
                                    1.0e-20f,
                                    -1.0e-20f,
                                    fmin,
                                    -fmin,
                                    0.1f,
                                    -0.1f,
                                    0.5f,
                                    -0.5f,
                                    0.785398185f,
                                    -0.785398185f,
                                    1.57079637f,
                                    -1.57079637f,
                                    3.14159274f,
                                    -3.14159274f,
                                    6.28318548f,
                                    -6.28318548f,
                                    100.0f,
                                    -100.0f,
                                    1000.0f,
                                    -1000.0f,
                                    24999.0f,
                                    -24999.0f,
                                    24999.998f,
                                    -24999.998f,
                                    25000.0f,
                                    -25000.0f,
                                    25000.002f,
                                    -25000.002f,
                                    65536.0f,
                                    -65536.0f,
                                    1.0e6f,
                                    -1.0e6f,
                                    4194304.0f,
                                    -4194304.0f,
                                    8388607.5f,
                                    -8388607.5f,
                                    8388608.0f,
                                    -8388608.0f,
                                    16777216.0f,
                                    -16777216.0f,
                                    0x1.6a8822p+22f,
                                    -0x1.6a8822p+22f,
                                    1.0e10f,
                                    -1.0e10f,
                                    1.0e20f,
                                    -1.0e20f,
                                    1.0e30f,
                                    -1.0e30f,
                                    0x1.d971b6p+127f,
                                    -0x1.d971b6p+127f,
                                    fmax,
                                    -fmax,
                                    pinf,
                                    ninf,
                                    qnan,
                                    -qnan,
                                    snan};
      // Dense sweep around multiples of pi/2 up to the Cody-Waite crossover
      for (int k = 0; k <= 160; ++k) {
        float const base =
            static_cast<float>(static_cast<double>(k) * 1.5707963267948966);
        trig_in.push_back(std::nextafter(base, -pinf));
        trig_in.push_back(base);
        trig_in.push_back(std::nextafter(base, pinf));
      }
      for (int i = 0; i <= 256; ++i) {
        float const x = 24990.0f + static_cast<float>(i) * 0.08f;
        trig_in.push_back(x);
        trig_in.push_back(-x);
      }

      auto check_trig_vec = [&](std::vector<float> const& xs) {
        for (std::size_t i = 0; i < xs.size(); i += width) {
          float buf[width];
          float nbuf[width];
          std::size_t const nlanes =
              Kokkos::min<std::size_t>(width, xs.size() - i);
          for (std::size_t lane = 0; lane < width; ++lane) {
            float const x = (lane < nlanes) ? xs[i + lane] : 0.25f;
            buf[lane]     = x;
            nbuf[lane]    = -x;
          }
          simd_type const vx(buf, Kokkos::Experimental::simd_flag_default);
          simd_type const vnx(nbuf, Kokkos::Experimental::simd_flag_default);
          simd_type const vs  = Kokkos::sin(vx);
          simd_type const vns = Kokkos::sin(vnx);
          simd_type const vc  = Kokkos::cos(vx);
          simd_type const vnc = Kokkos::cos(vnx);
          for (std::size_t lane = 0; lane < nlanes; ++lane) {
            auto const li = static_cast<size_type>(lane);
            float const x = buf[lane];
            float const s = vs[li];
            float const c = vc[li];
            host_check_float_ulp(s, std::sin(static_cast<double>(x)), 1u, true,
                                 "sin", x);
            host_check_float_ulp(c, std::cos(static_cast<double>(x)), 1u, true,
                                 "cos", x);
            if (std::isfinite(x)) {
              EXPECT_LE(std::fabs(s), 1.0f) << "sin(" << x << ") out of [-1,1]";
              EXPECT_LE(std::fabs(c), 1.0f) << "cos(" << x << ") out of [-1,1]";
              EXPECT_EQ(std::bit_cast<std::uint32_t>(vns[li]),
                        std::bit_cast<std::uint32_t>(s) ^ 0x80000000u)
                  << "sin odd symmetry violated at " << x;
              EXPECT_EQ(std::bit_cast<std::uint32_t>(vnc[li]),
                        std::bit_cast<std::uint32_t>(c))
                  << "cos even symmetry violated at " << x;
            }
          }
        }
      };

      check_trig_vec(trig_in);

      // Explicitly test mixed fast-path and cold-path lanes in the same vector.
      std::vector<float> mixed = {
          0.0f,     -0.0f,    fden, -fden, 0.5f, -1.25f, 100.0f, 1.0e20f,
          -24999.f, 25000.0f, fmax, -fmax, pinf, ninf,   qnan,   3.14159274f};
      check_trig_vec(mixed);
    }

    // 2. atan(float): <= 1 ULP, odd symmetry, |atan(x)| <= pi/2, exact
    //    atan(+-Inf) == +-pi/2, and strict monotonicity across region seams.
    {
      std::vector<float> atan_in = {
          0.0f,          -0.0f,         fden,         -fden,
          1.0e-10f,      -1.0e-10f,     fmin,         -fmin,
          0.414213538f,  0.414213568f,  0.414213598f, 0.414213806f,
          -0.414213568f, -0.414213806f, 1.0f,         -1.0f,
          2.41421342f,   2.41421366f,   2.41421390f,  -2.41421366f,
          10.0f,         -10.0f,        1.0e4f,       -1.0e4f,
          1.0e8f,        -1.0e8f,       fmax,         -fmax,
          pinf,          ninf,          qnan,         -qnan,
          snan};
      constexpr float pi2_f = 0x1.921fb6p+0f;
      for (std::size_t i = 0; i < atan_in.size(); i += width) {
        float buf[width];
        float nbuf[width];
        std::size_t const nlanes =
            Kokkos::min<std::size_t>(width, atan_in.size() - i);
        for (std::size_t lane = 0; lane < width; ++lane) {
          float const x = (lane < nlanes) ? atan_in[i + lane] : 0.0f;
          buf[lane]     = x;
          nbuf[lane]    = -x;
        }
        simd_type const vx(buf, Kokkos::Experimental::simd_flag_default);
        simd_type const vnx(nbuf, Kokkos::Experimental::simd_flag_default);
        simd_type const va  = Kokkos::atan(vx);
        simd_type const vna = Kokkos::atan(vnx);
        for (std::size_t lane = 0; lane < nlanes; ++lane) {
          auto const li = static_cast<size_type>(lane);
          float const x = buf[lane];
          float const y = va[li];
          host_check_float_ulp(y, std::atan(static_cast<double>(x)), 1u, true,
                               "atan", x);
          if (!std::isnan(x)) {
            EXPECT_LE(std::fabs(y), pi2_f) << "atan(" << x << ") > pi/2";
            EXPECT_EQ(std::bit_cast<std::uint32_t>(vna[li]),
                      std::bit_cast<std::uint32_t>(y) ^ 0x80000000u)
                << "atan odd symmetry violated at " << x;
          }
        }
      }

      float const atan_centers[] = {0.0f,           0x1.a8279ap-2f, 1.0f,
                                    0x1.3504f4p+1f, 10.0f,          1.0e7f};
      for (float center : atan_centers) {
        std::vector<float> xs;
        float cur = center;
        for (int s = 0; s < 64; ++s) cur = std::nextafter(cur, -pinf);
        for (int s = 0; s < 129; ++s) {
          xs.push_back(cur);
          cur = std::nextafter(cur, pinf);
        }
        std::vector<float> ys(xs.size());
        for (std::size_t i = 0; i < xs.size(); i += width) {
          float buf[width];
          std::size_t const nlanes =
              Kokkos::min<std::size_t>(width, xs.size() - i);
          for (std::size_t lane = 0; lane < width; ++lane) {
            buf[lane] = (lane < nlanes) ? xs[i + lane] : xs.back();
          }
          simd_type const vr = Kokkos::atan(
              simd_type(buf, Kokkos::Experimental::simd_flag_default));
          for (std::size_t lane = 0; lane < nlanes; ++lane) {
            ys[i + lane] = vr[static_cast<size_type>(lane)];
          }
        }
        for (std::size_t i = 1; i < xs.size(); ++i) {
          EXPECT_LE(ys[i - 1], ys[i])
              << "atan monotonicity violated at " << xs[i - 1] << " -> "
              << ys[i - 1] << " vs " << xs[i] << " -> " << ys[i];
        }
      }
    }

    // 3. cbrt(float): <= 1 ULP across subnormals/normals/FLT_MAX, odd symmetry,
    //    exact +-0 / +-Inf / NaN, and strict monotonicity across exponent
    //    seams.
    {
      std::vector<float> cbrt_in = {0.0f,
                                    -0.0f,
                                    fden,
                                    -fden,
                                    fden * 8.f,
                                    -fden * 8.f,
                                    std::nextafter(fmin, 0.0f),
                                    fmin,
                                    -fmin,
                                    0.125f,
                                    -0.125f,
                                    0.5f,
                                    -0.5f,
                                    0.75f,
                                    -0.75f,
                                    1.0f,
                                    -1.0f,
                                    2.0f,
                                    -2.0f,
                                    4.0f,
                                    -4.0f,
                                    8.0f,
                                    -8.0f,
                                    27.0f,
                                    -27.0f,
                                    1.0e20f,
                                    -1.0e20f,
                                    fmax,
                                    -fmax,
                                    pinf,
                                    ninf,
                                    qnan,
                                    -qnan,
                                    snan};
      for (int e = -149; e <= 127; e += 3) {
        float const v = std::ldexp(1.0f, e);
        cbrt_in.push_back(v);
        cbrt_in.push_back(-v);
      }
      for (std::size_t i = 0; i < cbrt_in.size(); i += width) {
        float buf[width];
        float nbuf[width];
        std::size_t const nlanes =
            Kokkos::min<std::size_t>(width, cbrt_in.size() - i);
        for (std::size_t lane = 0; lane < width; ++lane) {
          float const x = (lane < nlanes) ? cbrt_in[i + lane] : 1.0f;
          buf[lane]     = x;
          nbuf[lane]    = -x;
        }
        simd_type const vx(buf, Kokkos::Experimental::simd_flag_default);
        simd_type const vnx(nbuf, Kokkos::Experimental::simd_flag_default);
        simd_type const vc  = Kokkos::cbrt(vx);
        simd_type const vnc = Kokkos::cbrt(vnx);
        for (std::size_t lane = 0; lane < nlanes; ++lane) {
          auto const li = static_cast<size_type>(lane);
          float const x = buf[lane];
          float const y = vc[li];
          host_check_float_ulp(y, std::cbrt(static_cast<double>(x)), 1u, true,
                               "cbrt", x);
          if (!std::isnan(x)) {
            EXPECT_EQ(std::bit_cast<std::uint32_t>(vnc[li]),
                      std::bit_cast<std::uint32_t>(y) ^ 0x80000000u)
                << "cbrt odd symmetry violated at " << x;
          }
        }
      }

      float const cbrt_centers[] = {0.0f,  fmin, 0.125f, 0.25f, 0.5f,
                                    0.75f, 1.0f, 2.0f,   4.0f,  8.0f};
      for (float center : cbrt_centers) {
        std::vector<float> xs;
        float cur = center;
        for (int s = 0; s < 64; ++s) cur = std::nextafter(cur, -pinf);
        for (int s = 0; s < 129; ++s) {
          xs.push_back(cur);
          cur = std::nextafter(cur, pinf);
        }
        std::vector<float> ys(xs.size());
        for (std::size_t i = 0; i < xs.size(); i += width) {
          float buf[width];
          std::size_t const nlanes =
              Kokkos::min<std::size_t>(width, xs.size() - i);
          for (std::size_t lane = 0; lane < width; ++lane) {
            buf[lane] = (lane < nlanes) ? xs[i + lane] : xs.back();
          }
          simd_type const vr = Kokkos::cbrt(
              simd_type(buf, Kokkos::Experimental::simd_flag_default));
          for (std::size_t lane = 0; lane < nlanes; ++lane) {
            ys[i + lane] = vr[static_cast<size_type>(lane)];
          }
        }
        for (std::size_t i = 1; i < xs.size(); ++i) {
          EXPECT_LE(ys[i - 1], ys[i])
              << "cbrt monotonicity violated at " << xs[i - 1] << " -> "
              << ys[i - 1] << " vs " << xs[i] << " -> " << ys[i];
        }
      }
    }
  }
}

template <typename... Abis>
inline void host_check_float_trig_cbrt_invariants_all_abis(
    Kokkos::Experimental::Impl::abi_set<Abis...>) {
  (host_check_float_trig_cbrt_invariants<Abis>(), ...);
}

TEST(KOKKOS_SIMD_TEST_SUITE, host_float_trig_cbrt_invariants) {
  host_check_float_trig_cbrt_invariants_all_abis(test_host_abi_set());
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
