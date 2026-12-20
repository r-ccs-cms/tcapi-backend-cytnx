#pragma once

// Builds second-order tensors for the backend tests element by element, and
// transposes contiguous ones without moving their elements.

#include <doctest/doctest.h>
#include <tcapi/tcapi.h>

#include <cstddef>

namespace tcapi_test {

  // Returns a `rows` x `cols` tensor, built with zeros and set_elem, holding
  // value_at(i, j) at (i, j).
  template <typename TenT, typename ValueAt> TenT matrix_from(tcapi::context_handle_t<TenT>& ctx,
                                                              std::size_t rows, std::size_t cols,
                                                              ValueAt value_at) {
    using Coor = tcapi::elem_coor_t<TenT>;
    TenT m = tcapi::zeros<TenT>(ctx, {rows, cols});
    for (std::size_t i = 0; i < rows; ++i) {
      for (std::size_t j = 0; j < cols; ++j) {
        tcapi::set_elem(ctx, m,
                        tcapi::elem_coors_t<TenT>{static_cast<Coor>(i), static_cast<Coor>(j)},
                        static_cast<tcapi::elem_t<TenT>>(value_at(i, j)));
      }
    }
    return m;
  }

  // Takes a second-order `m` that is contiguous and returns it transposed with
  // order {1, 0}. tcapi::transpose reorders the bonds without moving the
  // elements, so the result is not contiguous: its storage keeps the order of
  // `m`'s.
  template <typename TenT> TenT lazily_transposed(tcapi::context_handle_t<TenT>& ctx, TenT m) {
    REQUIRE(m.backend.is_contiguous());
    tcapi::transpose(ctx, m, {1, 0});
    REQUIRE_FALSE(m.backend.is_contiguous());
    return m;
  }

}  // namespace tcapi_test
