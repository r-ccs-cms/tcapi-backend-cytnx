// Regression coverage for diag extracting the main diagonal of a non-square
// second-order tensor, contiguous or permuted by tcapi::transpose. TCAPI V1
// gives a second-order input of shape {M, N} the main diagonal of length
// min(M, N), defined by logical elements, not by storage.
//
// Element (i, j) of each matrix make_input builds is d_i on the diagonal and
// the distinct 0.25 + N * i + j off it, N being the column count; the
// transposed input holds the (j, i) of such a {3, 2} matrix at (i, j). Off the
// diagonal every value ends in .25 and on it in .5, so a read of an
// off-diagonal element gives a value no diagonal element holds; the diagonal
// values differ from each other too, so neither does a read of another
// diagonal element.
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

#include "matrix_fill.h"
#include "tcapi/tcapi.h"
#include "tcapict/fixture.h"

namespace {

  using Tensor = tcapi::CytnxTensor<cytnx::cytnx_double>;
  using Elem = tcapi::elem_t<Tensor>;
  using ElemCoor = tcapi::elem_coor_t<Tensor>;
  using ElemCoors = tcapi::elem_coors_t<Tensor>;
  using Fixture = tcapict::tcapi_test_fixture<Tensor>;

  // Element (i, j) of the `cols`-column matrix make_input builds with main diagonal `diagonal`.
  Elem input_value(const std::vector<Elem>& diagonal, std::size_t cols, std::size_t i,
                   std::size_t j) {
    return i == j ? diagonal[i] : 0.25 + static_cast<Elem>(cols * i + j);
  }

  Tensor make_input(tcapi::context_handle_t<Tensor>& ctx, std::size_t rows, std::size_t cols,
                    const std::vector<Elem>& diagonal) {
    REQUIRE(diagonal.size() == std::min(rows, cols));
    return matrix_from<Tensor>(ctx, rows, cols, [&](std::size_t i, std::size_t j) {
      return input_value(diagonal, cols, i, j);
    });
  }

  // A second-order input of shape {rows, cols} with main diagonal `diagonal`.
  // A transposed one is the transpose of the {cols, rows} input with that
  // diagonal, left non-contiguous by tcapi::transpose.
  struct Input {
    std::size_t rows;
    std::size_t cols;
    std::vector<Elem> diagonal;
    bool transposed;
  };

  Tensor make(tcapi::context_handle_t<Tensor>& ctx, const Input& in) {
    if (!in.transposed) {
      return make_input(ctx, in.rows, in.cols, in.diagonal);
    }
    return lazily_transposed(ctx, make_input(ctx, in.cols, in.rows, in.diagonal));
  }

  void check_diagonal(tcapi::context_handle_t<Tensor>& ctx, const Tensor& v,
                      const std::vector<Elem>& diagonal) {
    REQUIRE(tcapi::shape(ctx, v).size() == 1);
    REQUIRE(tcapi::shape(ctx, v)[0] == diagonal.size());
    for (std::size_t i = 0; i < diagonal.size(); ++i) {
      CHECK(tcapi::get_elem(ctx, v, ElemCoors{static_cast<ElemCoor>(i)}) == diagonal[i]);
    }
  }

  void check_inplace(tcapi::context_handle_t<Tensor>& ctx, const Input& in) {
    Tensor m = make(ctx, in);
    tcapi::diag(ctx, m);
    check_diagonal(ctx, m, in.diagonal);
  }

  void check_input_unchanged(tcapi::context_handle_t<Tensor>& ctx, const Tensor& m,
                             const Input& in) {
    CHECK(m.backend.is_contiguous() == !in.transposed);
    REQUIRE(tcapi::shape(ctx, m) == tcapi::shape_t<Tensor>{in.rows, in.cols});
    for (std::size_t i = 0; i < in.rows; ++i) {
      for (std::size_t j = 0; j < in.cols; ++j) {
        const Elem expected = in.transposed ? input_value(in.diagonal, in.rows, j, i)
                                            : input_value(in.diagonal, in.cols, i, j);
        CHECK(tcapi::get_elem(ctx, m, ElemCoors{static_cast<ElemCoor>(i), static_cast<ElemCoor>(j)})
              == expected);
      }
    }
  }

  void check_outofplace(tcapi::context_handle_t<Tensor>& ctx, const Input& in) {
    const Tensor m = make(ctx, in);
    Tensor v;
    tcapi::diag(ctx, m, v);
    check_diagonal(ctx, v, in.diagonal);
    CHECK_FALSE(v.backend.same_data(m.backend));
    check_input_unchanged(ctx, m, in);
  }

  const Input wide = {2, 3, {7.5, -8.5}, false};
  const Input tall = {3, 2, {4.5, -5.5}, false};
  const Input transposed = {2, 3, {1.5, -2.5}, true};

}  // namespace

TEST_CASE_FIXTURE(Fixture, "diag extracts the diagonal of a wide {2, 3} tensor in place") {
  check_inplace(ctx, wide);
}

TEST_CASE_FIXTURE(Fixture, "diag extracts the diagonal of a wide {2, 3} tensor out of place") {
  check_outofplace(ctx, wide);
}

TEST_CASE_FIXTURE(Fixture, "diag extracts the diagonal of a tall {3, 2} tensor in place") {
  check_inplace(ctx, tall);
}

TEST_CASE_FIXTURE(Fixture, "diag extracts the diagonal of a tall {3, 2} tensor out of place") {
  check_outofplace(ctx, tall);
}

TEST_CASE_FIXTURE(Fixture,
                  "diag extracts the diagonal of a transposed (non-contiguous) tensor in place") {
  check_inplace(ctx, transposed);
}

TEST_CASE_FIXTURE(
    Fixture, "diag extracts the diagonal of a transposed (non-contiguous) tensor out of place") {
  check_outofplace(ctx, transposed);
}
