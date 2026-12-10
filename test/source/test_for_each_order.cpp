// Pins the order in which tcapi::for_each visits elements. TCAPI V1 leaves
// that order implementation-defined; this backend documents it as the order of
// the backend's storage, which is row-major only for a contiguous tensor.
//
// Every case starts from the {2, 3} matrix A holding 3r + c at (r, c), whose
// storage holds 0 1 2 3 4 5. Transposing A in place with {1, 0} gives the
// {3, 2} tensor T with T(i, j) = 3j + i over the same storage, so storage
// order reads 0 1 2 3 4 5 where row-major order would read 0 3 1 4 2 5.
//
// The mutable cases write 100 + k into the k-th element visited. Every written
// value exceeds every value A holds, so a write that does not reach the tensor
// leaves a value below 100 in place. On T, storage order leaves 100 + 3j + i at
// (i, j) and row-major order would leave 100 + 2i + j; the two agree only
// where i = 2j, at (0, 0) and (2, 1), so the check tells them apart.

#include <doctest/doctest.h>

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

  // The {2, 3} matrix A, holding 3r + c at (r, c).
  Tensor make_a(tcapi::context_handle_t<Tensor>& ctx) {
    return matrix_from<Tensor>(
        ctx, 2, 3, [](std::size_t r, std::size_t c) { return static_cast<Elem>(3 * r + c); });
  }

  // A transposed in place with {1, 0}, which leaves it non-contiguous.
  Tensor make_transposed(tcapi::context_handle_t<Tensor>& ctx) {
    Tensor t = make_a(ctx);
    tcapi::transpose(ctx, t, {1, 0});
    REQUIRE_FALSE(t.backend.is_contiguous());
    return t;
  }

  // The values the const for_each passes to its callable, in the order it passes them.
  std::vector<Elem> visited(tcapi::context_handle_t<Tensor>& ctx, const Tensor& t) {
    std::vector<Elem> values;
    tcapi::for_each(ctx, t, [&values](const Elem& elem) { values.push_back(elem); });
    return values;
  }

  // Writes 100 + k into the k-th element the mutable for_each visits, and
  // returns how many times it called the callable.
  std::size_t number_visits(tcapi::context_handle_t<Tensor>& ctx, Tensor& t) {
    std::size_t k = 0;
    tcapi::for_each(ctx, t, [&k](Elem& elem) { elem = 100.0 + static_cast<Elem>(k++); });
    return k;
  }

  // Checks that `t` has shape {rows, cols} and holds expected(i, j) at each (i, j).
  template <typename Expected> void check_values(tcapi::context_handle_t<Tensor>& ctx,
                                                 const Tensor& t, std::size_t rows,
                                                 std::size_t cols, Expected expected) {
    const auto shape = tcapi::shape(ctx, t);
    REQUIRE(shape.size() == 2);
    REQUIRE(shape[0] == rows);
    REQUIRE(shape[1] == cols);
    for (std::size_t i = 0; i < rows; ++i) {
      for (std::size_t j = 0; j < cols; ++j) {
        CAPTURE(i);
        CAPTURE(j);
        CHECK(tcapi::get_elem(ctx, t, ElemCoors{static_cast<ElemCoor>(i), static_cast<ElemCoor>(j)})
              == expected(i, j));
      }
    }
  }

}  // namespace

TEST_CASE_FIXTURE(Fixture, "const for_each visits a contiguous tensor in row-major order") {
  const Tensor a = make_a(ctx);
  CHECK(visited(ctx, a) == std::vector<Elem>{0, 1, 2, 3, 4, 5});
}

TEST_CASE_FIXTURE(Fixture, "mutable for_each visits a contiguous tensor in row-major order") {
  Tensor a = make_a(ctx);
  CHECK(number_visits(ctx, a) == 6);
  check_values(ctx, a, 2, 3,
               [](std::size_t r, std::size_t c) { return 100.0 + static_cast<Elem>(3 * r + c); });
}

TEST_CASE_FIXTURE(Fixture, "const for_each visits a transposed tensor in storage order") {
  const Tensor t = make_transposed(ctx);
  CHECK(visited(ctx, t) == std::vector<Elem>{0, 1, 2, 3, 4, 5});
}

TEST_CASE_FIXTURE(Fixture, "mutable for_each visits a transposed tensor in storage order") {
  Tensor t = make_transposed(ctx);
  CHECK(number_visits(ctx, t) == 6);
  check_values(ctx, t, 3, 2,
               [](std::size_t i, std::size_t j) { return 100.0 + static_cast<Elem>(3 * j + i); });
}
