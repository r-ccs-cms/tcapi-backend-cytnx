#pragma once

// Builds second-order tensors element by element for the backend tests.

#include <tcapi/tcapi.h>

#include <cstddef>

// Returns a `rows` x `cols` tensor, built with zeros and set_elem, holding
// value_at(i, j) at (i, j).
template <typename TenT, typename ValueAt> TenT matrix_from(tcapi::context_handle_t<TenT>& ctx,
                                                            std::size_t rows, std::size_t cols,
                                                            ValueAt value_at) {
  using Coor = tcapi::elem_coor_t<TenT>;
  TenT m = tcapi::zeros<TenT>(ctx, {rows, cols});
  for (std::size_t i = 0; i < rows; ++i) {
    for (std::size_t j = 0; j < cols; ++j) {
      tcapi::set_elem(ctx, m, tcapi::elem_coors_t<TenT>{static_cast<Coor>(i), static_cast<Coor>(j)},
                      static_cast<tcapi::elem_t<TenT>>(value_at(i, j)));
    }
  }
  return m;
}
