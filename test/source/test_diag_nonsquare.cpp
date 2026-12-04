// Regression coverage for diag extracting the main diagonal of a non-square
// second-order tensor, contiguous or permuted by tcapi::transpose. TCAPI V1
// gives a second-order input of shape {M, N} the main diagonal of length
// min(M, N), defined by logical elements, not by storage.
//
// Element (i, j) of each input is d_i on the diagonal and the distinct
// 0.25 + N * i + j off it, N being the column count, so a read of any other
// element gives a value no diagonal element holds.
//
// The wide and tall inputs reject reading (i, i) of a contiguous {M, N}
// matrix at storage offset i * (M + 1). The transposed input, a {3, 2} matrix
// transposed to {2, 3}, keeps the {3, 2} storage, where (i, i) sits at
// offset 3 * i; it rejects reading that storage at offset i * (N + 1) = 4 * i
// without first making it contiguous.

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <cytnx.hpp>
#include <vector>

#include "tcapi/tcapi.h"

namespace {

  using Tensor = tcapi::CytnxTensor<cytnx::cytnx_double>;
  using Elem = tcapi::elem_t<Tensor>;
  using ElemCoor = tcapi::elem_coor_t<Tensor>;
  using ElemCoors = tcapi::elem_coors_t<Tensor>;

  // Element (i, j) of an input with `cols` columns and main diagonal `diagonal`.
  Elem input_value(const std::vector<Elem>& diagonal, std::size_t cols, std::size_t i,
                   std::size_t j) {
    return i == j ? diagonal[i] : 0.25 + static_cast<Elem>(cols * i + j);
  }

  Tensor make_input(tcapi::context_handle_t<Tensor>& ctx, std::size_t rows, std::size_t cols,
                    const std::vector<Elem>& diagonal) {
    REQUIRE(diagonal.size() == std::min(rows, cols));
    Tensor m = tcapi::zeros<Tensor>(ctx, {rows, cols});
    for (std::size_t i = 0; i < rows; ++i) {
      for (std::size_t j = 0; j < cols; ++j) {
        tcapi::set_elem(ctx, m, ElemCoors{static_cast<ElemCoor>(i), static_cast<ElemCoor>(j)},
                        input_value(diagonal, cols, i, j));
      }
    }
    return m;
  }

  // The {2, 3} transpose of a {3, 2} input with main diagonal `diagonal`, left
  // non-contiguous by tcapi::transpose.
  Tensor make_transposed_input(tcapi::context_handle_t<Tensor>& ctx,
                               const std::vector<Elem>& diagonal) {
    Tensor m = make_input(ctx, 3, 2, diagonal);
    tcapi::transpose(ctx, m, {1, 0});
    REQUIRE_FALSE(m.backend.is_contiguous());
    return m;
  }

  void check_diagonal(tcapi::context_handle_t<Tensor>& ctx, const Tensor& v,
                      const std::vector<Elem>& diagonal) {
    REQUIRE(tcapi::shape(ctx, v).size() == 1);
    REQUIRE(tcapi::shape(ctx, v)[0] == diagonal.size());
    for (std::size_t i = 0; i < diagonal.size(); ++i) {
      CHECK(tcapi::get_elem(ctx, v, ElemCoors{static_cast<ElemCoor>(i)}) == diagonal[i]);
    }
  }

  const std::vector<Elem> wide_diagonal = {7.5, -8.5};
  const std::vector<Elem> tall_diagonal = {4.5, -5.5};
  const std::vector<Elem> transposed_diagonal = {1.5, -2.5};

}  // namespace

TEST_CASE("diag extracts the diagonal of a wide {2, 3} tensor in place") {
  tcapi::context_handle_t<Tensor> ctx;
  tcapi::create_context(ctx);
  Tensor m = make_input(ctx, 2, 3, wide_diagonal);
  tcapi::diag(ctx, m);
  check_diagonal(ctx, m, wide_diagonal);
  tcapi::destroy_context(ctx);
}

TEST_CASE("diag extracts the diagonal of a wide {2, 3} tensor out of place") {
  tcapi::context_handle_t<Tensor> ctx;
  tcapi::create_context(ctx);
  const Tensor m = make_input(ctx, 2, 3, wide_diagonal);
  Tensor v;
  tcapi::diag(ctx, m, v);
  check_diagonal(ctx, v, wide_diagonal);
  tcapi::destroy_context(ctx);
}

TEST_CASE("diag extracts the diagonal of a tall {3, 2} tensor in place") {
  tcapi::context_handle_t<Tensor> ctx;
  tcapi::create_context(ctx);
  Tensor m = make_input(ctx, 3, 2, tall_diagonal);
  tcapi::diag(ctx, m);
  check_diagonal(ctx, m, tall_diagonal);
  tcapi::destroy_context(ctx);
}

TEST_CASE("diag extracts the diagonal of a tall {3, 2} tensor out of place") {
  tcapi::context_handle_t<Tensor> ctx;
  tcapi::create_context(ctx);
  const Tensor m = make_input(ctx, 3, 2, tall_diagonal);
  Tensor v;
  tcapi::diag(ctx, m, v);
  check_diagonal(ctx, v, tall_diagonal);
  tcapi::destroy_context(ctx);
}

TEST_CASE("diag extracts the diagonal of a transposed (non-contiguous) tensor in place") {
  tcapi::context_handle_t<Tensor> ctx;
  tcapi::create_context(ctx);
  Tensor m = make_transposed_input(ctx, transposed_diagonal);
  tcapi::diag(ctx, m);
  check_diagonal(ctx, m, transposed_diagonal);
  tcapi::destroy_context(ctx);
}

TEST_CASE("diag extracts the diagonal of a transposed (non-contiguous) tensor out of place") {
  tcapi::context_handle_t<Tensor> ctx;
  tcapi::create_context(ctx);
  const Tensor m = make_transposed_input(ctx, transposed_diagonal);
  Tensor v;
  tcapi::diag(ctx, m, v);
  check_diagonal(ctx, v, transposed_diagonal);
  tcapi::destroy_context(ctx);
}
