// Wires TCAPICT conformance tests into doctest via the bulk-registration
// adapter. Each `TCAPICT_DOCTEST_REGISTER_*` line expands into one `TEST_CASE`
// per applicable conformance test; see the tcapict adapter header for the
// suite categorization.

#include <doctest/doctest.h>
#include <tcapi/tcapi.h>
#include <tcapict/adapters/doctest.h>

#include <cstddef>
#include <tuple>
#include <type_traits>

using CytnxRealF = tcapi::CytnxTensor<cytnx::cytnx_float>;
using CytnxRealD = tcapi::CytnxTensor<cytnx::cytnx_double>;
using CytnxCplxF = tcapi::CytnxTensor<cytnx::cytnx_complex64>;
using CytnxCplxD = tcapi::CytnxTensor<cytnx::cytnx_complex128>;

TCAPICT_DOCTEST_REGISTER_REAL(float, CytnxRealF)
TCAPICT_DOCTEST_REGISTER_REAL(double, CytnxRealD)
TCAPICT_DOCTEST_REGISTER_CPLX(cfloat, CytnxCplxF)
TCAPICT_DOCTEST_REGISTER_CPLX(cdouble, CytnxCplxD)

namespace {

  template <typename T, typename... Ts> constexpr std::size_t type_count() {
    return (std::size_t{0} + ... + static_cast<std::size_t>(std::is_same_v<T, Ts>));
  }

  // True when the two tuples hold the same types in any order. Counting in both
  // directions also rejects a type listed twice in either of them.
  template <typename Lhs, typename Rhs> struct SameTypeSet : std::false_type {};

  template <typename... Lhs, typename... Rhs>
  struct SameTypeSet<std::tuple<Lhs...>, std::tuple<Rhs...>>
      : std::bool_constant<((type_count<Lhs, Rhs...>() == 1) && ...)
                           && ((type_count<Rhs, Lhs...>() == 1) && ...)> {};

  // The types registered above. The registration macros name the type only inside
  // function bodies, where it cannot be read back, so a line added or removed there
  // must be repeated here by hand.
  using RegisteredTenTypes = std::tuple<CytnxRealF, CytnxRealD, CytnxCplxF, CytnxCplxD>;

  static_assert(SameTypeSet<RegisteredTenTypes, tcapi::supported_ten_types_t>::value,
                "conformance_runner.cpp registered types must match tcapi::supported_ten_types_t; "
                "update the TCAPICT_DOCTEST_REGISTER_* lines and RegisteredTenTypes here, or "
                "tcapi::supported_ten_types_t in include/tcapi/cytnx_tensor_traits.h.");

}  // namespace
