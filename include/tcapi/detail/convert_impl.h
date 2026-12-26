#pragma once

#include <cstddef>
#include <cytnx.hpp>
#include <sstream>
#include <string>
#include <type_traits>

#include "tcapi/cytnx_tensor_traits.h"
#include "tcapi/cytnx_typed_tensor.h"
#include "tcapi/debugging.h"
#include "tcapi/tensor_traits.h"

namespace tcapi {

  /**
   * @brief Convert between different CytnxTensor<ElemT> specializations
   *
   * Primary use case: Element type casting between different types
   * (e.g., CytnxTensor<double> -> CytnxTensor<std::complex<double>>). Casting complex elements
   * to a real element type throws; tcapi::real and tcapi::imag take that role.
   *
   * t2 is on ctx2's device whatever device t1 is on, and shares no storage with t1. A
   * default-constructed t1 makes t2 default-constructed, whatever device ctx2 names.
   *
   * @tparam ElemT1 Source element type
   * @tparam ElemT2 Target element type
   * @param ctx1 Source context; it does not affect t2, and t1 need not be on its device
   * @param t1 Source tensor
   * @param ctx2 Target context, whose device t2 is put on
   * @param t2 Target tensor (output)
   */
  template <typename ElemT1, typename ElemT2>
  void convert(context_handle_t<CytnxTensor<ElemT1>>& ctx1, const CytnxTensor<ElemT1>& t1,
               context_handle_t<CytnxTensor<ElemT2>>& ctx2, CytnxTensor<ElemT2>& t2) {
    // A default-constructed source converts to a default-constructed target. A
    // zeroth-order source also has an empty shape, but a non-Void dtype, so it
    // is converted below.
    if (t1.backend.dtype() == cytnx::Type.Void) {
      t2.backend = cytnx::Tensor();
      return;
    }

    // Create tensor info string for profiling
    std::ostringstream info;
    auto shape = t1.backend.shape();
    info << "shape=[";
    for (size_t i = 0; i < shape.size(); ++i) {
      if (i > 0) {
        info << ",";
      }
      info << shape[i];
    }
    info << "], ElemT1=" << detail::dtype_name<ElemT1>()
         << " -> ElemT2=" << detail::dtype_name<ElemT2>() << ", ctx1=" << ctx1.get()
         << " -> ctx2=" << ctx2.get();

    TCAPI_TIME_FUNCTION_WITH_INFO("tcapi::convert", info.str());

    // If same type, clone to ensure deep copy
    cytnx::Tensor converted;
    if constexpr (std::is_same_v<ElemT1, ElemT2>) {
      converted = t1.backend.clone();
    } else {
      // Convert element type using Cytnx's astype
      converted = t1.backend.astype(cytnx::Type_class::cy_typeid_v<ElemT2>);
    }

    // to() returns the tensor itself when it is already on ctx2's device.
    t2.backend = converted.to(ctx2.get());
  }

}  // namespace tcapi