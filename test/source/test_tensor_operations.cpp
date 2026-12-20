#include <doctest/doctest.h>
#include <tcapi/tcapi.h>
#include <tcapict/elem_sweep.h>
#include <tcapict/fixture.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cytnx.hpp>
#include <functional>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "diagonal_check.h"
#include "matrix_fill.h"

using tcapi_test::lazily_transposed;
using tcapi_test::matrix_from;
using tcapi_test::require_diagonal;

namespace {

  // Calls f(i, j) for every coordinate of a {2, 3} tensor.
  template <typename F> void each_coor(F f) {
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 3; ++j) f(i, j);
    }
  }

  // Calls check(ins, i) for input lists holding a default-constructed tensor alone, beside
  // another, and before and after `a`; i is the position of the first default-constructed input,
  // which the error must name.
  template <typename Ten, typename Check>
  void for_default_constructed_inputs(const Ten& a, Check check) {
    Ten v;
    Ten w;
    check(tcapi::List<tcapi::CRef<Ten>>{std::cref(v)}, 0);
    check(tcapi::List<tcapi::CRef<Ten>>{std::cref(v), std::cref(w)}, 0);
    check(tcapi::List<tcapi::CRef<Ten>>{std::cref(v), std::cref(a)}, 0);
    check(tcapi::List<tcapi::CRef<Ten>>{std::cref(a), std::cref(v)}, 1);
  }

  // The message of the error `what` throws when input i is default-constructed.
  std::string default_constructed_message(const std::string& what, std::size_t i) {
    return what + ": input " + std::to_string(i) + " is a default-constructed tensor";
  }

  // Returns a tensor of shape `shape` holding value_at(coors) at every coordinate coors.
  template <typename TenT, typename ValueAt> TenT tensor_from(tcapi::context_handle_t<TenT>& ctx,
                                                              const tcapi::shape_t<TenT>& shape,
                                                              ValueAt value_at) {
    TenT t = tcapi::zeros<TenT>(ctx, shape);
    tcapi::for_each_with_coors(ctx, t, [&](auto& elem, const tcapi::elem_coors_t<TenT>& coors) {
      elem = static_cast<tcapi::elem_t<TenT>>(value_at(coors));
    });
    return t;
  }

  // Checks that `actual` has the same shape and element values as `expected`.
  template <typename TenT> void check_same_elements(tcapict::tcapi_test_fixture<TenT>& fix,
                                                    const TenT& actual, const TenT& expected) {
    auto& ctx = fix.context();
    TCAPICT_EXPECT_ELEMS(
        fix, actual, tcapi::shape(ctx, expected),
        [&](const tcapi::elem_coors_t<TenT>& coors) {
          return tcapi::get_elem<TenT>(ctx, expected, coors);
        },
        tcapict::tol_category::exact);
  }

  // Calls op(in, out) with a default-constructed `out`, checks that `in` keeps its shape and
  // elements and does not share storage with `out`, and returns `out`.
  template <typename TenT, typename Op>
  TenT run_out_of_place(tcapict::tcapi_test_fixture<TenT>& fix, const TenT& in, Op op) {
    const TenT before = tcapi::copy<TenT>(fix.context(), in);
    TenT out;
    op(in, out);
    CHECK_FALSE(out.backend.same_data(in.backend));
    check_same_elements(fix, in, before);
    return out;
  }

  // Traces `in` over `pairs` out of place through run_out_of_place, then in place, and returns the
  // two results in that order.
  template <typename TenT>
  std::array<TenT, 2> traced_both_ways(tcapict::tcapi_test_fixture<TenT>& fix, TenT in,
                                       const tcapi::bond_idx_pairs_t<TenT>& pairs) {
    auto& ctx = fix.context();
    TenT out = run_out_of_place(
        fix, in, [&](const TenT& t, TenT& result) { tcapi::trace<TenT>(ctx, t, pairs, result); });
    tcapi::trace<TenT>(ctx, in, pairs);
    return {std::move(out), std::move(in)};
  }

}  // namespace

TEST_CASE("TCAPI Trace Operations") {
  tcapi::context_handle_t<tcapi::CytnxTensor<cytnx::cytnx_complex128>> ctx;
  tcapi::create_context(ctx);

  SUBCASE("Matrix trace calculation") {
    tcapi::shape_t<tcapi::CytnxTensor<cytnx::cytnx_complex128>> shape = {3, 3};
    auto matrix = tcapi::zeros<tcapi::CytnxTensor<cytnx::cytnx_complex128>>(ctx, shape);

    tcapi::set_elem(ctx, matrix, {0, 0}, cytnx::cytnx_complex128(2.0, 0.0));
    tcapi::set_elem(ctx, matrix, {1, 1}, cytnx::cytnx_complex128(3.0, 0.0));
    tcapi::set_elem(ctx, matrix, {2, 2}, cytnx::cytnx_complex128(4.0, 0.0));
    tcapi::set_elem(ctx, matrix, {0, 1}, cytnx::cytnx_complex128(5.0, 0.0));
    tcapi::set_elem(ctx, matrix, {1, 2}, cytnx::cytnx_complex128(6.0, 0.0));

    tcapi::bond_idx_pairs_t<tcapi::CytnxTensor<cytnx::cytnx_complex128>> pairs = {{0, 1}};
    tcapi::trace(ctx, matrix, pairs);

    CHECK(tcapi::order(ctx, matrix) == 0);
    CHECK(std::abs(tcapi::real(tcapi::get_elem(ctx, matrix, {})) - 9.0) < 1e-10);
  }

  tcapi::destroy_context(ctx);
}

TEST_CASE_FIXTURE(tcapict::tcapi_test_fixture<tcapi::CytnxTensor<cytnx::cytnx_double>>,
                  "TCAPI trace - axis pairs") {
  using Ten = tcapi::CytnxTensor<cytnx::cytnx_double>;
  using Pairs = tcapi::bond_idx_pairs_t<Ten>;

  const auto matrix_value
      = [](std::size_t i, std::size_t j) { return static_cast<double>(10 * i + j + 1); };

  SUBCASE("Second-order tensor") {
    for (const auto& pairs : {Pairs{{1, 0}}, Pairs{{0, 1}}}) {
      CAPTURE(pairs[0].first);
      for (const Ten& result :
           traced_both_ways<Ten>(*this, matrix_from<Ten>(ctx, 3, 3, matrix_value), pairs)) {
        CHECK(tcapi::order(ctx, result) == 0);
        CHECK(tcapi::get_elem<Ten>(ctx, result, {}) == doctest::Approx(36.0));
      }
    }
  }

  SUBCASE("Third-order tensor") {
    const auto value_at = [](const tcapi::elem_coors_t<Ten>& c) {
      return static_cast<double>(100 * c[0] + 10 * c[1] + c[2] + 1);
    };

    // Axes 0 and 2 traced, leaving the middle axis.
    for (const auto& pairs : {Pairs{{2, 0}}, Pairs{{0, 2}}}) {
      CAPTURE(pairs[0].first);
      for (const Ten& result :
           traced_both_ways<Ten>(*this, tensor_from<Ten>(ctx, {2, 3, 2}, value_at), pairs)) {
        REQUIRE(tcapi::shape(ctx, result) == tcapi::shape_t<Ten>{3});
        for (std::size_t j = 0; j < 3; ++j) {
          CHECK(tcapi::get_elem<Ten>(ctx, result, {j})
                == doctest::Approx(value_at({0, j, 0}) + value_at({1, j, 1})));
        }
      }
    }

    // Axes 0 and 1 traced, leaving the last axis.
    for (const auto& pairs : {Pairs{{1, 0}}, Pairs{{0, 1}}}) {
      CAPTURE(pairs[0].first);
      for (const Ten& result :
           traced_both_ways<Ten>(*this, tensor_from<Ten>(ctx, {2, 2, 3}, value_at), pairs)) {
        REQUIRE(tcapi::shape(ctx, result) == tcapi::shape_t<Ten>{3});
        for (std::size_t k = 0; k < 3; ++k) {
          CHECK(tcapi::get_elem<Ten>(ctx, result, {k})
                == doctest::Approx(value_at({0, 0, k}) + value_at({1, 1, k})));
        }
      }
    }
  }

  SUBCASE("Fourth-order tensor traced with two pairs") {
    const auto value_at = [](const tcapi::elem_coors_t<Ten>& c) {
      return static_cast<double>(1000 * c[0] + 100 * c[1] + 10 * c[2] + c[3] + 1);
    };
    double expected = 0.0;
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 3; ++j) expected += value_at({i, j, i, j});
    }

    for (const auto& pairs : {Pairs{{2, 0}, {3, 1}}, Pairs{{0, 2}, {1, 3}}}) {
      CAPTURE(pairs[0].first);
      for (const Ten& result :
           traced_both_ways<Ten>(*this, tensor_from<Ten>(ctx, {2, 3, 2, 3}, value_at), pairs)) {
        CHECK(tcapi::order(ctx, result) == 0);
        CHECK(tcapi::get_elem<Ten>(ctx, result, {}) == doctest::Approx(expected));
      }
    }
  }

  SUBCASE("Axis mapping stays accurate after a reversed pair removes an interior axis") {
    // Both pairs name axis 3, so whichever runs first traces it and the other must be rejected.
    // Both also name their larger axis first, so were the wrong entry erased after the first,
    // axis 3 would stay mapped and the second pair would trace axis 4 instead.
    auto t = tcapi::zeros<Ten>(ctx, {2, 2, 2, 2, 2, 2});
    CHECK_THROWS_WITH_AS(tcapi::trace<Ten>(ctx, t, {{3, 1}, {3, 0}}),
                         "trace: axis index not found in mapping", std::invalid_argument);
  }

  SUBCASE("Tracing an axis with itself is rejected") {
    auto t = tcapi::zeros<Ten>(ctx, {2, 2});
    CHECK_THROWS_WITH_AS(tcapi::trace<Ten>(ctx, t, {{1, 1}}),
                         "trace: cannot trace an axis with itself", std::invalid_argument);
  }

  SUBCASE("No pairs returns an independent copy") {
    const auto in = matrix_from<Ten>(ctx, 2, 3, matrix_value);
    const Ten out = run_out_of_place(
        *this, in, [&](const Ten& t, Ten& result) { tcapi::trace<Ten>(ctx, t, {}, result); });
    check_same_elements(*this, out, in);
  }

  SUBCASE("Out-of-place trace leaves input and output unchanged on a rejected pair") {
    const auto in = matrix_from<Ten>(ctx, 2, 2, matrix_value);
    const Ten in_before = tcapi::copy<Ten>(ctx, in);
    Ten out = tcapi::fill<Ten>(ctx, {4}, 7.0);
    const Ten out_before = tcapi::copy<Ten>(ctx, out);

    CHECK_THROWS_WITH_AS(tcapi::trace<Ten>(ctx, in, {{1, 1}}, out),
                         "trace: cannot trace an axis with itself", std::invalid_argument);
    CHECK_FALSE(out.backend.same_data(in.backend));
    check_same_elements(*this, out, out_before);
    check_same_elements(*this, in, in_before);

    CHECK_THROWS_WITH_AS(tcapi::trace<Ten>(ctx, in, {{0, 5}}, out),
                         "trace: axis index not found in mapping", std::invalid_argument);
    CHECK_FALSE(out.backend.same_data(in.backend));
    check_same_elements(*this, out, out_before);
    check_same_elements(*this, in, in_before);
  }
}

TEST_CASE_FIXTURE(tcapict::tcapi_test_fixture<tcapi::CytnxTensor<cytnx::cytnx_double>>,
                  "TCAPI out-of-place diag") {
  using Ten = tcapi::CytnxTensor<cytnx::cytnx_double>;
  const auto diag = [&](const Ten& in, Ten& out) { tcapi::diag<Ten>(ctx, in, out); };

  SUBCASE("First-order tensor builds a diagonal matrix") {
    const std::vector<double> values = {1.5, -2.5, 4.0};
    const auto in = tensor_from<Ten>(
        ctx, {values.size()}, [&](const tcapi::elem_coors_t<Ten>& c) { return values[c[0]]; });
    CHECK(require_diagonal(ctx, run_out_of_place(*this, in, diag)) == values);
  }

  SUBCASE("Zeroth-order tensor returns an independent copy") {
    const Ten in = tcapi::fill<Ten>(ctx, {}, 3.5);
    check_same_elements(*this, run_out_of_place(*this, in, diag), in);
  }

  SUBCASE("Third-order tensor returns an independent copy") {
    const tcapi::shape_t<Ten> shape = {2, 2, 2};
    const auto in = tensor_from<Ten>(ctx, shape, tcapict::ramp_over<Ten>(shape, 1.0));
    check_same_elements(*this, run_out_of_place(*this, in, diag), in);
  }
}

// Checks the elements that reshape and transpose give out of place, and that a result has its own
// storage where Cytnx would let it share `in`'s.
TEST_CASE_FIXTURE(tcapict::tcapi_test_fixture<tcapi::CytnxTensor<cytnx::cytnx_double>>,
                  "TCAPI out-of-place reshape and transpose") {
  using Ten = tcapi::CytnxTensor<cytnx::cytnx_double>;
  using Coors = tcapi::elem_coors_t<Ten>;
  using Order = std::vector<tcapi::bond_idx_t<Ten>>;

  const auto reshaped = [&](const Ten& in, const tcapi::shape_t<Ten>& shape) {
    return run_out_of_place(
        *this, in, [&](const Ten& t, Ten& out) { tcapi::reshape<Ten>(ctx, t, shape, out); });
  };
  const auto transposed = [&](const Ten& in, const Order& order) {
    return run_out_of_place(
        *this, in, [&](const Ten& t, Ten& out) { tcapi::transpose<Ten>(ctx, t, order, out); });
  };
  // The elements of the {2, 3} inputs, and of their {3, 2} transposes.
  const auto value = tcapict::ramp_over<Ten>({2, 3}, 1.0);
  const auto transposed_value = [&](const Coors& c) { return value({c[1], c[0]}); };
  const auto check_reshaped = [&](const Ten& t) {
    const tcapi::shape_t<Ten> shape = {3, 2};
    TCAPICT_EXPECT_ELEMS(*this, t, shape, tcapict::ramp_over<Ten>(shape, 1.0),
                         tcapict::tol_category::exact);
  };
  const auto check_transposed = [&](const Ten& t) {
    TCAPICT_EXPECT_ELEMS(*this, t, {3, 2}, transposed_value, tcapict::tol_category::exact);
  };
  const auto check_both = [&](const Ten& in) {
    const Ten before = tcapi::copy<Ten>(ctx, in);
    Ten r = reshaped(in, {3, 2});
    check_reshaped(r);
    Ten t = transposed(in, {1, 0});
    check_transposed(t);
    check_same_elements(*this, transposed(in, {0, 1}), before);
    // Writing to a result leaves the input as it was.
    tcapi::set_elem<Ten>(ctx, r, {0, 0}, -1.0);
    tcapi::set_elem<Ten>(ctx, t, {0, 0}, -1.0);
    check_same_elements(*this, in, before);
  };

  SUBCASE("a contiguous input") { check_both(tensor_from<Ten>(ctx, {2, 3}, value)); }

  SUBCASE("a transposed input") {
    check_both(lazily_transposed(ctx, tensor_from<Ten>(ctx, {3, 2}, transposed_value)));
  }

  SUBCASE("zero-size inputs, contiguous and transposed") {
    // Cytnx's reshape keeps the storage of a zero-size tensor even when it is not contiguous.
    const Ten z = tcapi::zeros<Ten>(ctx, {0, 3});
    const Ten z_t = lazily_transposed(ctx, tcapi::zeros<Ten>(ctx, {0, 3}));
    CHECK(tcapi::shape(ctx, reshaped(z, {0, 5})) == tcapi::shape_t<Ten>{0, 5});
    CHECK(tcapi::shape(ctx, transposed(z, {1, 0})) == tcapi::shape_t<Ten>{3, 0});
    CHECK(tcapi::shape(ctx, reshaped(z_t, {0, 5})) == tcapi::shape_t<Ten>{0, 5});
    CHECK(tcapi::shape(ctx, transposed(z_t, {1, 0})) == tcapi::shape_t<Ten>{0, 3});
  }

  SUBCASE("an error leaves out as it was") {
    const Ten in = tensor_from<Ten>(ctx, {2, 3}, value);
    Ten out = tcapi::fill<Ten>(ctx, {4}, 7.0);
    const Ten before = tcapi::copy<Ten>(ctx, out);
    CHECK_THROWS(tcapi::reshape<Ten>(ctx, in, {2, 2}, out));
    check_same_elements(*this, out, before);
    CHECK_THROWS(tcapi::transpose<Ten>(ctx, in, {0, 2}, out));
    check_same_elements(*this, out, before);
  }

  SUBCASE("the same tensor as input and output") {
    Ten a = tensor_from<Ten>(ctx, {2, 3}, value);
    tcapi::reshape<Ten>(ctx, a, {3, 2}, a);
    check_reshaped(a);
    a = tensor_from<Ten>(ctx, {2, 3}, value);
    tcapi::transpose<Ten>(ctx, a, {1, 0}, a);
    check_transposed(a);
  }
}

TEST_CASE("TCAPI Contract - duplicate label validation") {
  tcapi::context_handle_t<tcapi::CytnxTensor<cytnx::cytnx_complex128>> ctx;
  tcapi::create_context(ctx);

  SUBCASE("Duplicate labels within single tensor should throw") {
    tcapi::shape_t<tcapi::CytnxTensor<cytnx::cytnx_complex128>> shape_a = {3, 3, 4};
    tcapi::shape_t<tcapi::CytnxTensor<cytnx::cytnx_complex128>> shape_b = {5};
    tcapi::CytnxTensor<cytnx::cytnx_complex128> a, b, c;
    a = tcapi::zeros<tcapi::CytnxTensor<cytnx::cytnx_complex128>>(ctx, shape_a);
    b = tcapi::zeros<tcapi::CytnxTensor<cytnx::cytnx_complex128>>(ctx, shape_b);

    CHECK_THROWS_AS(tcapi::contract(ctx, a, "iij", b, "k", c, "jk"), std::invalid_argument);

    tcapi::shape_t<tcapi::CytnxTensor<cytnx::cytnx_complex128>> shape_b2 = {5, 5};
    auto b2 = tcapi::zeros<tcapi::CytnxTensor<cytnx::cytnx_complex128>>(ctx, shape_b2);
    CHECK_THROWS_AS(tcapi::contract(ctx, a, "ijk", b2, "kk", c, "ij"), std::invalid_argument);

    tcapi::List<tcapi::bond_label_t<tcapi::CytnxTensor<cytnx::cytnx_complex128>>> bd_labs_a_dup
        = {1, 1, 2};
    tcapi::List<tcapi::bond_label_t<tcapi::CytnxTensor<cytnx::cytnx_complex128>>> bd_labs_b_single
        = {3};
    tcapi::List<tcapi::bond_label_t<tcapi::CytnxTensor<cytnx::cytnx_complex128>>> bd_labs_c_out
        = {2, 3};
    CHECK_THROWS_AS(tcapi::contract(ctx, a, bd_labs_a_dup, b, bd_labs_b_single, c, bd_labs_c_out),
                    std::invalid_argument);
  }

  tcapi::destroy_context(ctx);
}

TEST_CASE_FIXTURE(tcapict::tcapi_test_fixture<tcapi::CytnxTensor<cytnx::cytnx_double>>,
                  "TCAPI Contract - every bond is contracted or kept") {
  using Ten = tcapi::CytnxTensor<cytnx::cytnx_double>;
  using Labels = tcapi::List<tcapi::bond_label_t<Ten>>;

  const char* const label_count = "contract: each operand needs one label per bond";
  const char* const unaccounted
      = "contract: every bond of each operand must be contracted or named in the output labels";

  const auto rejects = [&](const tcapi::shape_t<Ten>& shape_a, const auto& labs_a,
                           const tcapi::shape_t<Ten>& shape_b, const auto& labs_b,
                           const auto& labs_c, const char* message) {
    auto a = tcapi::zeros<Ten>(ctx, shape_a);
    auto b = tcapi::zeros<Ten>(ctx, shape_b);
    Ten c;
    CHECK_THROWS_WITH_AS(tcapi::contract<Ten>(ctx, a, labs_a, b, labs_b, c, labs_c), message,
                         std::invalid_argument);
  };

  SUBCASE("A label in neither the other operand nor the output") {
    rejects({2, 2}, "ij", {2}, "j", "", unaccounted);
    rejects({1, 2}, "ij", {2}, "j", "", unaccounted);
    rejects({2, 3}, "ij", {3, 4}, "jk", "i", unaccounted);
  }

  SUBCASE("Outer products into an empty output") {
    rejects({2}, "i", {2}, "j", "", unaccounted);
    rejects({}, "", {3}, "j", "", unaccounted);
  }

  SUBCASE("Fewer labels than bonds") {
    rejects({2, 2}, "i", {2}, "i", "", label_count);
    rejects({2, 2}, Labels{7}, {2}, Labels{7}, Labels{}, label_count);
  }

  SUBCASE("More labels than bonds") {
    rejects({2}, "ij", {3}, "k", "jk", label_count);
    rejects({2}, Labels{1, 2}, {3}, Labels{3}, Labels{2, 3}, label_count);
    rejects({2}, "i", {2}, "ik", "", label_count);
  }

  SUBCASE("A label in all three lists") {
    rejects({2, 3}, "ij", {3, 4}, "jk", "ijk",
            "contract: label '106' appears in first tensor, second tensor, and output labels");
    rejects({2, 3}, Labels{1, 2}, {3, 4}, Labels{2, 3}, Labels{1, 2, 3},
            "contract: label '2' appears in first tensor, second tensor, and output labels");
    rejects({2, 3}, "ij", {2, 3}, "ij", "i",
            "contract: label '105' appears in first tensor, second tensor, and output labels");
  }

  SUBCASE("A repeated output label") {
    rejects({2, 3}, "ij", {3, 4}, "jk", "ikk",
            "contract: repeated label '107' within output labels");
    rejects({2, 3}, Labels{1, 2}, {3, 4}, Labels{2, 3}, Labels{1, 3, 3},
            "contract: repeated label '3' within output labels");
  }

  SUBCASE("An output label in neither input") {
    const char* const unknown = "contract: output label not found in free axes";
    rejects({2, 3}, "ij", {3, 4}, "jk", "ikm", unknown);
    rejects({2, 3}, "ij", {3, 4}, "jk", "im", unknown);
    rejects({3}, Labels{1}, {3}, Labels{1}, Labels{9}, unknown);
  }

  SUBCASE("All lists empty on operands with bonds") {
    rejects({2, 3}, "", {4}, "", "", label_count);
    rejects({2}, "", {}, "", "", label_count);
    rejects({}, "", {2}, "", "", label_count);
  }

  SUBCASE("Short in-range integer lists") {
    rejects({2, 2}, Labels{0}, {2}, Labels{0}, Labels{}, label_count);
    rejects({3, 4, 5}, Labels{2}, {5, 6, 7}, Labels{0}, Labels{0, 1, 2, 3}, label_count);
    rejects({2, 3}, Labels{}, {4}, Labels{}, Labels{}, label_count);
  }

  // The calls below are valid. Their output orders, except the matrix product's at the end, are not
  // their own inverses, so applying the inverse of the right permutation fails as well.
  const auto a_val = [](std::size_t i, std::size_t j) { return 10.0 * i + j + 1.0; };
  const auto b_val
      = [](std::size_t j, std::size_t k, std::size_t l) { return 100.0 * j + 10.0 * k + l + 1.0; };
  const auto a = matrix_from<Ten>(ctx, 2, 3, a_val);
  const auto b = tensor_from<Ten>(
      ctx, {3, 4, 5}, [&](const tcapi::elem_coors_t<Ten>& c) { return b_val(c[0], c[1], c[2]); });
  // a(i, j) and b(j, k, l) summed over j, with the bonds in the order k, l, i.
  const auto product = tensor_from<Ten>(ctx, {4, 5, 2}, [&](const tcapi::elem_coors_t<Ten>& c) {
    double sum = 0.0;
    for (std::size_t j = 0; j < 3; ++j) sum += a_val(c[2], j) * b_val(j, c[0], c[1]);
    return sum;
  });
  // a(i, j) times b(k, l, m), with the bonds in the order k, i, j, l, m.
  const auto outer = tensor_from<Ten>(ctx, {3, 2, 3, 4, 5}, [&](const tcapi::elem_coors_t<Ten>& c) {
    return a_val(c[1], c[2]) * b_val(c[0], c[3], c[4]);
  });

  SUBCASE("An output order that permutes the free bonds") {
    Ten c;
    tcapi::contract<Ten>(ctx, a, "ij", b, "jkl", c, "kli");
    check_same_elements(*this, c, product);
    tcapi::contract<Ten>(ctx, a, Labels{0, 1}, b, Labels{1, 2, 3}, c, Labels{2, 3, 0});
    check_same_elements(*this, c, product);
    tcapi::contract<Ten>(ctx, a, "ij", b, "klm", c, "kijlm");
    check_same_elements(*this, c, outer);
  }

  // TCAPI V1 guarantees a correct result when the output is also an input.
  SUBCASE("An output that is also an input") {
    auto c = tcapi::copy<Ten>(ctx, a);
    tcapi::contract<Ten>(ctx, c, "ij", b, "jkl", c, "kli");
    check_same_elements(*this, c, product);
    c = tcapi::copy<Ten>(ctx, b);
    tcapi::contract<Ten>(ctx, a, "ij", c, "jkl", c, "kli");
    check_same_elements(*this, c, product);
    c = tcapi::copy<Ten>(ctx, a);
    tcapi::contract<Ten>(ctx, c, "ij", b, "klm", c, "kijlm");
    check_same_elements(*this, c, outer);

    // The transpose of a matrix multiplied by itself.
    c = matrix_from<Ten>(ctx, 2, 2, a_val);
    tcapi::contract<Ten>(ctx, c, "ij", c, "jk", c, "ki");
    check_same_elements(
        *this, c, tensor_from<Ten>(ctx, {2, 2}, [&](const tcapi::elem_coors_t<Ten>& k_i) {
          return a_val(k_i[1], 0) * a_val(0, k_i[0]) + a_val(k_i[1], 1) * a_val(1, k_i[0]);
        }));
  }
}

TEST_CASE("TCAPI linear_combine - zeroth-order inputs") {
  using Ten = tcapi::CytnxTensor<cytnx::cytnx_complex128>;
  using Elem = cytnx::cytnx_complex128;
  tcapi::context_handle_t<Ten> ctx;
  tcapi::create_context(ctx);

  auto s = tcapi::fill<Ten>(ctx, {}, Elem(2.0, -1.0));
  auto t = tcapi::fill<Ten>(ctx, {}, Elem(0.5, 3.0));

  SUBCASE("Zeroth-order inputs combine into a zeroth-order result") {
    auto sum = tcapi::linear_combine<Ten>(ctx, {std::cref(s), std::cref(t)});
    CHECK(tcapi::order(ctx, sum) == 0);
    CHECK(tcapi::get_elem(ctx, sum, {}) == Elem(2.5, 2.0));

    auto weighted = tcapi::linear_combine<Ten>(ctx, {std::cref(s), std::cref(t)},
                                               {Elem(0.0, 1.0), Elem(2.0)});
    CHECK(tcapi::order(ctx, weighted) == 0);
    CHECK(tcapi::get_elem(ctx, weighted, {}) == Elem(0.0, 1.0) * Elem(2.0, -1.0) + Elem(1.0, 6.0));
  }

  SUBCASE("A zeroth-order input beside another shape or a default-constructed tensor is rejected") {
    auto one = tcapi::fill<Ten>(ctx, {1}, Elem(2.0, -1.0));
    auto three = tcapi::fill<Ten>(ctx, {3}, Elem(1.0));
    Ten empty;
    CHECK_THROWS_AS(tcapi::linear_combine<Ten>(ctx, {std::cref(s), std::cref(one)}),
                    std::invalid_argument);
    CHECK_THROWS_AS(tcapi::linear_combine<Ten>(ctx, {std::cref(three), std::cref(s)}),
                    std::invalid_argument);
    CHECK_THROWS_AS(
        tcapi::linear_combine<Ten>(ctx, {std::cref(s), std::cref(empty)}, {Elem(1.0), Elem(1.0)}),
        std::invalid_argument);
  }

  tcapi::destroy_context(ctx);
}

// linear_combine accumulates into one buffer it owns. These cases pin what that
// must not change: no input is written, the result shares storage with none of
// them, and inputs of different shapes are rejected rather than broadcast. They
// also pin the rejection of a coefficient count other than the input count, of
// an empty input list, and of a default-constructed input. The result's layout
// is unspecified, so no case checks it.
TEST_CASE_TEMPLATE("TCAPI linear_combine - accumulation into an owned buffer", Ten,
                   tcapi::CytnxTensor<cytnx::cytnx_float>, tcapi::CytnxTensor<cytnx::cytnx_double>,
                   tcapi::CytnxTensor<cytnx::cytnx_complex64>,
                   tcapi::CytnxTensor<cytnx::cytnx_complex128>) {
  using Elem = tcapi::elem_t<Ten>;
  using Coor = tcapi::elem_coor_t<Ten>;
  using Coors = tcapi::elem_coors_t<Ten>;
  using Coefs = std::vector<tcapi::elem_t<Ten>>;
  tcapi::context_handle_t<Ten> ctx;
  tcapi::create_context(ctx);

  // Element (i, j) of a {2, 3} input built from `base`.
  const auto ramp_value = [](double base, Coor i, Coor j) { return base + 3.0 * i + j; };
  // ramp_value(base, i, j) as a function of (i, j).
  const auto ramp_at
      = [=](double base) { return [=](Coor i, Coor j) { return ramp_value(base, i, j); }; };
  // A contiguous {2, 3} tensor holding ramp_value(base, i, j).
  const auto ramp = [&](double base) {
    auto t = tcapi::zeros<Ten>(ctx, {2, 3});
    each_coor(
        [&](Coor i, Coor j) { tcapi::set_elem(ctx, t, Coors{i, j}, ramp_value(base, i, j)); });
    return t;
  };
  // The same values, as a transpose of a {3, 2} tensor, so the backend is non-contiguous.
  const auto transposed_ramp = [&](double base) {
    auto t = tcapi::zeros<Ten>(ctx, {3, 2});
    each_coor(
        [&](Coor i, Coor j) { tcapi::set_elem(ctx, t, Coors{j, i}, ramp_value(base, i, j)); });
    return lazily_transposed(ctx, std::move(t));
  };
  // Every element of the {2, 3} tensor `t` equals expected(i, j).
  const auto check_elems = [&](const Ten& t, auto expected) {
    REQUIRE(tcapi::shape(ctx, t) == tcapi::shape_t<Ten>{2, 3});
    each_coor([&](Coor i, Coor j) {
      CHECK(tcapi::get_elem(ctx, t, Coors{i, j}) == Elem(expected(i, j)));
    });
  };
  const auto check_ramp = [&](const Ten& t, double base) { check_elems(t, ramp_at(base)); };
  // `result` shares storage with none of `inputs`.
  const auto check_unshared = [](const Ten& result, std::initializer_list<const Ten*> inputs) {
    for (const Ten* in : inputs) CHECK_FALSE(result.backend.same_data(in->backend));
  };
  // `result` holds expected(i, j) and shares storage with none of `inputs`.
  const auto check_result
      = [&](const Ten& result, auto expected, std::initializer_list<const Ten*> inputs) {
          check_elems(result, expected);
          check_unshared(result, inputs);
        };
  // Both overloads reject `ins`, the weighted one given one coefficient per input.
  const auto rejects_inputs = [&](const tcapi::List<tcapi::CRef<Ten>>& ins) {
    CHECK_THROWS_AS(tcapi::linear_combine<Ten>(ctx, ins), std::invalid_argument);
    CHECK_THROWS_AS(tcapi::linear_combine<Ten>(ctx, ins, Coefs(ins.size(), 1.0)),
                    std::invalid_argument);
  };

  SUBCASE("Repeated and distinct contiguous inputs") {
    auto a = ramp(1.0);
    auto b = ramp(10.0);
    const auto av = ramp_at(1.0);
    const auto bv = ramp_at(10.0);

    check_result(tcapi::linear_combine<Ten>(ctx, {std::cref(a)}), av, {&a});
    check_result(tcapi::linear_combine<Ten>(ctx, {std::cref(a), std::cref(b)}),
                 [&](Coor i, Coor j) { return av(i, j) + bv(i, j); }, {&a, &b});
    auto triple = tcapi::linear_combine<Ten>(ctx, {std::cref(a), std::cref(a), std::cref(a)});
    check_result(triple, [&](Coor i, Coor j) { return 3.0 * av(i, j); }, {&a});
    check_result(tcapi::linear_combine<Ten>(ctx, {std::cref(a), std::cref(b), std::cref(a)}),
                 [&](Coor i, Coor j) { return 2.0 * av(i, j) + bv(i, j); }, {&a, &b});
    check_result(tcapi::linear_combine<Ten>(ctx, {std::cref(a)}, Coefs{0.5}),
                 [&](Coor i, Coor j) { return 0.5 * av(i, j); }, {&a});
    check_result(tcapi::linear_combine<Ten>(ctx, {std::cref(a), std::cref(b), std::cref(a)},
                                            Coefs{0.5, -2.0, 0.25}),
                 [&](Coor i, Coor j) { return 0.75 * av(i, j) - 2.0 * bv(i, j); }, {&a, &b});

    // Writing to a result leaves the inputs as they were.
    tcapi::set_elem(ctx, triple, Coors{0, 0}, -100.0);
    check_ramp(a, 1.0);
    check_ramp(b, 10.0);
  }

  SUBCASE("A transposed first input") {
    auto p = transposed_ramp(1.0);
    auto b = ramp(10.0);
    const auto pv = ramp_at(1.0);
    const auto bv = ramp_at(10.0);

    check_result(tcapi::linear_combine<Ten>(ctx, {std::cref(p), std::cref(b)}),
                 [&](Coor i, Coor j) { return pv(i, j) + bv(i, j); }, {&p, &b});
    check_result(tcapi::linear_combine<Ten>(ctx, {std::cref(p), std::cref(b), std::cref(p)}),
                 [&](Coor i, Coor j) { return 2.0 * pv(i, j) + bv(i, j); }, {&p, &b});
    check_result(tcapi::linear_combine<Ten>(ctx, {std::cref(p), std::cref(b)}, Coefs{0.5, 2.0}),
                 [&](Coor i, Coor j) { return 0.5 * pv(i, j) + 2.0 * bv(i, j); }, {&p, &b});
    check_result(tcapi::linear_combine<Ten>(ctx, {std::cref(p), std::cref(b), std::cref(p)},
                                            Coefs{0.5, 2.0, -1.0}),
                 [&](Coor i, Coor j) { return -0.5 * pv(i, j) + 2.0 * bv(i, j); }, {&p, &b});

    check_result(tcapi::linear_combine<Ten>(ctx, {std::cref(p)}), pv, {&p});
    check_result(tcapi::linear_combine<Ten>(ctx, {std::cref(p)}, Coefs{2.0}),
                 [&](Coor i, Coor j) { return 2.0 * pv(i, j); }, {&p});

    check_ramp(p, 1.0);
    check_ramp(b, 10.0);
  }

  SUBCASE("A transposed later input") {
    auto a = ramp(1.0);
    auto q = transposed_ramp(10.0);
    const auto av = ramp_at(1.0);
    const auto qv = ramp_at(10.0);

    check_result(tcapi::linear_combine<Ten>(ctx, {std::cref(a), std::cref(q)}),
                 [&](Coor i, Coor j) { return av(i, j) + qv(i, j); }, {&a, &q});
    check_result(tcapi::linear_combine<Ten>(ctx, {std::cref(a), std::cref(q)}, Coefs{-1.0, 0.5}),
                 [&](Coor i, Coor j) { return -av(i, j) + 0.5 * qv(i, j); }, {&a, &q});

    check_ramp(a, 1.0);
    check_ramp(q, 10.0);
  }

  SUBCASE("Zero-size inputs, contiguous and transposed") {
    // Both overloads on {z, z} give `shape` and share no storage with z.
    const auto check_zero_size = [&](const Ten& z, const tcapi::shape_t<Ten>& shape) {
      auto sum = tcapi::linear_combine<Ten>(ctx, {std::cref(z), std::cref(z)});
      CHECK(tcapi::shape(ctx, sum) == shape);
      check_unshared(sum, {&z});
      auto weighted
          = tcapi::linear_combine<Ten>(ctx, {std::cref(z), std::cref(z)}, Coefs{1.0, 2.0});
      CHECK(tcapi::shape(ctx, weighted) == shape);
      check_unshared(weighted, {&z});
    };
    auto z = tcapi::zeros<Ten>(ctx, {0, 3});
    check_zero_size(z, {0, 3});
    // Cytnx's contiguous() keeps the storage of a zero-size non-contiguous tensor.
    z = lazily_transposed(ctx, std::move(z));
    check_zero_size(z, {3, 0});
  }

  SUBCASE("Inputs of different shapes are rejected, in either order") {
    const auto rejects
        = [&](const tcapi::shape_t<Ten>& shape_x, const tcapi::shape_t<Ten>& shape_y) {
            auto x = tcapi::zeros<Ten>(ctx, shape_x);
            auto y = tcapi::zeros<Ten>(ctx, shape_y);
            rejects_inputs({std::cref(x), std::cref(y)});
            rejects_inputs({std::cref(y), std::cref(x)});
          };
    // A one-element input beside another shape; Cytnx's addition broadcasts a one-element operand.
    rejects({1}, {3});
    rejects({1}, {1, 1});
    rejects({1, 1}, {2, 3});
    rejects({1}, {0});
    // The same element count, and a different rank.
    rejects({2, 3}, {3, 2});
    rejects({2, 3}, {6});

    // The message names the input that differs and both shapes.
    auto x = tcapi::zeros<Ten>(ctx, {2, 3});
    auto y = tcapi::zeros<Ten>(ctx, {3, 2});
    CHECK_THROWS_WITH_AS(
        tcapi::linear_combine<Ten>(ctx, {std::cref(x), std::cref(x), std::cref(y)}),
        "linear_combine: input 2 has shape {3, 2}, but input 0 has shape {2, 3}; every input "
        "must have the same shape",
        std::invalid_argument);
  }

  SUBCASE("A coefficient count other than the input count is rejected") {
    auto a = ramp(1.0);
    auto b = ramp(10.0);
    CHECK_THROWS_WITH_AS(tcapi::linear_combine<Ten>(ctx, {std::cref(a), std::cref(b)}, Coefs{1.0}),
                         "linear_combine: needs one coefficient per input", std::invalid_argument);
    CHECK_THROWS_AS(
        tcapi::linear_combine<Ten>(ctx, {std::cref(a), std::cref(b)}, Coefs{1.0, 1.0, 1.0}),
        std::invalid_argument);
    CHECK_THROWS_WITH_AS(tcapi::linear_combine<Ten>(ctx, {}, Coefs{1.0}),
                         "linear_combine: needs one coefficient per input", std::invalid_argument);
  }

  SUBCASE("An empty input list is rejected") {
    CHECK_THROWS_WITH_AS(tcapi::linear_combine<Ten>(ctx, {}),
                         "Cannot linear_combine empty list of tensors", std::invalid_argument);
    CHECK_THROWS_WITH_AS(tcapi::linear_combine<Ten>(ctx, {}, Coefs{}),
                         "Cannot linear_combine empty list of tensors", std::invalid_argument);
  }

  SUBCASE("Default-constructed inputs") {
    // A default-constructed input is rejected wherever it appears, alone included, and the
    // message names the input.
    for_default_constructed_inputs(
        ramp(1.0), [&](const tcapi::List<tcapi::CRef<Ten>>& ins, std::size_t i) {
          rejects_inputs(ins);
          const auto message = default_constructed_message("linear_combine", i);
          CHECK_THROWS_WITH_AS(tcapi::linear_combine<Ten>(ctx, ins), message.c_str(),
                               std::invalid_argument);
        });
  }

  tcapi::destroy_context(ctx);
}

TEST_CASE("TCAPI Stack Operations") {
  using Ten = tcapi::CytnxTensor<cytnx::cytnx_complex128>;
  tcapi::context_handle_t<Ten> ctx;
  tcapi::create_context(ctx);

  SUBCASE("Stack three 2x4 tensors along axis 1") {
    tcapi::shape_t<Ten> shape = {2, 4};
    Ten a, b, c;
    a = tcapi::zeros<Ten>(ctx, shape);
    b = tcapi::zeros<Ten>(ctx, shape);
    c = tcapi::zeros<Ten>(ctx, shape);

    tcapi::set_elem(ctx, a, {0, 0}, cytnx::cytnx_complex128(1.0, 0.0));
    tcapi::set_elem(ctx, b, {0, 0}, cytnx::cytnx_complex128(2.0, 0.0));
    tcapi::set_elem(ctx, c, {0, 0}, cytnx::cytnx_complex128(3.0, 0.0));

    auto d = tcapi::stack<Ten>(ctx, {std::cref(a), std::cref(b), std::cref(c)}, 1);

    auto result_shape = tcapi::shape(ctx, d);
    CHECK(result_shape.size() == 3);
    CHECK(result_shape[0] == 2);
    CHECK(result_shape[1] == 3);
    CHECK(result_shape[2] == 4);

    auto el_a = tcapi::get_elem(ctx, a, {0, 0});
    auto el_d_a = tcapi::get_elem(ctx, d, {0, 0, 0});
    CHECK(std::abs(tcapi::real(el_a) - tcapi::real(el_d_a)) < 1e-10);

    auto el_b = tcapi::get_elem(ctx, b, {0, 0});
    auto el_d_b = tcapi::get_elem(ctx, d, {0, 1, 0});
    CHECK(std::abs(tcapi::real(el_b) - tcapi::real(el_d_b)) < 1e-10);
  }

  SUBCASE("Stack two 3x3 tensors along axis 0") {
    tcapi::shape_t<Ten> shape = {3, 3};
    Ten a, b;
    a = tcapi::zeros<Ten>(ctx, shape);
    b = tcapi::zeros<Ten>(ctx, shape);

    tcapi::set_elem(ctx, a, {1, 1}, cytnx::cytnx_complex128(5.0, 0.0));
    tcapi::set_elem(ctx, b, {2, 2}, cytnx::cytnx_complex128(6.0, 0.0));

    auto result = tcapi::stack<Ten>(ctx, {std::cref(a), std::cref(b)}, 0);

    auto result_shape = tcapi::shape(ctx, result);
    CHECK(result_shape.size() == 3);
    CHECK(result_shape[0] == 2);
    CHECK(result_shape[1] == 3);
    CHECK(result_shape[2] == 3);

    auto el_a11 = tcapi::get_elem(ctx, result, {0, 1, 1});
    auto el_b22 = tcapi::get_elem(ctx, result, {1, 2, 2});
    CHECK(std::abs(tcapi::real(el_a11) - 5.0) < 1e-10);
    CHECK(std::abs(tcapi::real(el_b22) - 6.0) < 1e-10);
  }

  SUBCASE("Stack along last dimension (axis 2)") {
    tcapi::shape_t<Ten> shape = {2, 3};
    Ten a, b;
    a = tcapi::zeros<Ten>(ctx, shape);
    b = tcapi::zeros<Ten>(ctx, shape);

    tcapi::set_elem(ctx, a, {1, 2}, cytnx::cytnx_complex128(7.0, 0.0));
    tcapi::set_elem(ctx, b, {1, 2}, cytnx::cytnx_complex128(8.0, 0.0));

    auto result = tcapi::stack<Ten>(ctx, {std::cref(a), std::cref(b)}, 2);

    auto result_shape = tcapi::shape(ctx, result);
    CHECK(result_shape.size() == 3);
    CHECK(result_shape[0] == 2);
    CHECK(result_shape[1] == 3);
    CHECK(result_shape[2] == 2);

    auto el_a = tcapi::get_elem(ctx, result, {1, 2, 0});
    auto el_b = tcapi::get_elem(ctx, result, {1, 2, 1});
    CHECK(std::abs(tcapi::real(el_a) - 7.0) < 1e-10);
    CHECK(std::abs(tcapi::real(el_b) - 8.0) < 1e-10);
  }

  SUBCASE("Error handling: empty tensor list") {
    CHECK_THROWS_WITH_AS(tcapi::stack<Ten>(ctx, {}, 0), "Cannot stack empty list of tensors",
                         std::invalid_argument);
  }

  SUBCASE("Error handling: mismatched tensor shapes") {
    Ten a, b, c;
    a = tcapi::zeros<Ten>(ctx, {2, 3});
    b = tcapi::zeros<Ten>(ctx, {2, 4});
    c = tcapi::zeros<Ten>(ctx, {3, 2});

    CHECK_THROWS_WITH_AS(
        tcapi::stack<Ten>(ctx, {std::cref(a), std::cref(b)}, 0),
        "stack: input 1 has shape {2, 4}, but input 0 has shape {2, 3}; every input must have the "
        "same shape",
        std::invalid_argument);
    CHECK_THROWS_WITH_AS(
        tcapi::stack<Ten>(ctx, {std::cref(a), std::cref(a), std::cref(c)}, 0),
        "stack: input 2 has shape {3, 2}, but input 0 has shape {2, 3}; every input must have the "
        "same shape",
        std::invalid_argument);
  }

  SUBCASE("Error handling: bond index exceeds tensor order") {
    auto a = tcapi::zeros<Ten>(ctx, {2, 3});
    auto b = tcapi::zeros<Ten>(ctx, {2, 3});
    const tcapi::List<tcapi::CRef<Ten>> ins = {std::cref(a), std::cref(b)};

    // Bond index 2 equals the order and appends the new bond; 3 and larger exceed the order.
    CHECK_THROWS_WITH_AS(tcapi::stack<Ten>(ctx, ins, 3),
                         "stack: bond index 3 exceeds tensor order 2", std::invalid_argument);
    CHECK_THROWS_WITH_AS(tcapi::stack<Ten>(ctx, ins, 5),
                         "stack: bond index 5 exceeds tensor order 2", std::invalid_argument);

    auto s = tcapi::zeros<Ten>(ctx, {});
    CHECK_THROWS_WITH_AS(tcapi::stack<Ten>(ctx, {std::cref(s), std::cref(s)}, 1),
                         "stack: bond index 1 exceeds tensor order 0", std::invalid_argument);
  }

  SUBCASE("Error handling: default-constructed inputs") {
    const auto rejects = [&](const tcapi::List<tcapi::CRef<Ten>>& ins, std::size_t i) {
      const auto message = default_constructed_message("stack", i);
      CHECK_THROWS_WITH_AS(tcapi::stack<Ten>(ctx, ins, 0), message.c_str(), std::invalid_argument);
    };
    for_default_constructed_inputs(tcapi::zeros<Ten>(ctx, {2, 3}), rejects);
    // A default-constructed tensor has an empty shape like a zeroth-order tensor, so the shape
    // check alone would let it reach Cytnx.
    for_default_constructed_inputs(tcapi::zeros<Ten>(ctx, {}), rejects);
  }

  tcapi::destroy_context(ctx);
}

TEST_CASE("TCAPI Concatenate Operations") {
  using Ten = tcapi::CytnxTensor<cytnx::cytnx_double>;
  tcapi::context_handle_t<Ten> ctx;
  tcapi::create_context(ctx);

  SUBCASE("Concatenate along bond 1") {
    auto a = tcapi::zeros<Ten>(ctx, {2, 3});
    auto b = tcapi::zeros<Ten>(ctx, {2, 4});
    auto out = tcapi::concatenate<Ten>(ctx, {std::cref(a), std::cref(b)}, 1);
    CHECK(tcapi::shape(ctx, out) == tcapi::shape_t<Ten>{2, 7});
  }

  SUBCASE("Error handling: empty tensor list") {
    CHECK_THROWS_WITH_AS(tcapi::concatenate<Ten>(ctx, {}, 0),
                         "Cannot concatenate empty list of tensors", std::invalid_argument);
  }

  SUBCASE("Error handling: default-constructed inputs") {
    // A default-constructed input 0 must be reported as such rather than failing the bond index
    // check.
    const auto rejects = [&](const tcapi::List<tcapi::CRef<Ten>>& ins, std::size_t i) {
      const auto message = default_constructed_message("concatenate", i);
      CHECK_THROWS_WITH_AS(tcapi::concatenate<Ten>(ctx, ins, 0), message.c_str(),
                           std::invalid_argument);
    };
    for_default_constructed_inputs(tcapi::zeros<Ten>(ctx, {2, 3}), rejects);
    for_default_constructed_inputs(tcapi::zeros<Ten>(ctx, {}), rejects);
  }

  SUBCASE("Error handling: mismatched tensor shapes") {
    auto a = tcapi::zeros<Ten>(ctx, {2, 3});
    auto wrong_order = tcapi::zeros<Ten>(ctx, {2, 3, 1});
    auto wrong_bond = tcapi::zeros<Ten>(ctx, {2, 4});

    CHECK_THROWS_WITH_AS(
        tcapi::concatenate<Ten>(ctx, {std::cref(a), std::cref(a), std::cref(wrong_order)}, 0),
        "concatenate: input 2 has shape {2, 3, 1}, but input 0 has shape {2, 3}; every input must "
        "have the same order",
        std::invalid_argument);
    CHECK_THROWS_WITH_AS(
        tcapi::concatenate<Ten>(ctx, {std::cref(a), std::cref(a), std::cref(wrong_bond)}, 0),
        "concatenate: input 2 has shape {2, 4}, but input 0 has shape {2, 3}; every input must "
        "have the same shape except along bond 0",
        std::invalid_argument);
  }

  SUBCASE("Error handling: bond index not less than tensor order") {
    auto a = tcapi::zeros<Ten>(ctx, {2, 3});
    auto b = tcapi::zeros<Ten>(ctx, {2, 3});
    const tcapi::List<tcapi::CRef<Ten>> ins = {std::cref(a), std::cref(b)};
    CHECK_THROWS_WITH_AS(tcapi::concatenate<Ten>(ctx, ins, 2),
                         "concatenate: bond index 2 is not less than tensor order 2",
                         std::invalid_argument);
    CHECK_THROWS_WITH_AS(tcapi::concatenate<Ten>(ctx, ins, 5),
                         "concatenate: bond index 5 is not less than tensor order 2",
                         std::invalid_argument);
  }

  tcapi::destroy_context(ctx);
}

// An out-of-place expand, shrink or extract_sub must leave `in` as it was and must not make `out`
// share `in`'s storage, whether it succeeds or rejects its arguments, or a later in-place write to
// `out` would change `in`. What `out` holds after an error is otherwise unspecified, except after
// the rejection of a default-constructed `in`, which the next test case pins.
TEST_CASE("TCAPI out-of-place expand, shrink and extract_sub do not make out share in") {
  using Ten = tcapi::CytnxTensor<cytnx::cytnx_double>;
  tcapi::context_handle_t<Ten> ctx;
  tcapi::create_context(ctx);

  auto in = tcapi::zeros<Ten>(ctx, {2, 3});
  auto in_value = [](std::size_t i, std::size_t j) { return static_cast<double>(10 * i + j + 1); };
  each_coor(
      [&](std::size_t i, std::size_t j) { tcapi::set_elem<Ten>(ctx, in, {i, j}, in_value(i, j)); });
  auto out = tcapi::zeros<Ten>(ctx, {4});

  SUBCASE("expand with a bond index past the order") {
    CHECK_THROWS_AS(tcapi::expand<Ten>(ctx, in, {{5, 1}}, out), std::invalid_argument);
  }

  SUBCASE("shrink with a bond index past the order") {
    CHECK_THROWS_AS(tcapi::shrink<Ten>(ctx, in, {{5, {0, 1}}}, out), std::invalid_argument);
  }

  SUBCASE("extract_sub with fewer coordinate pairs than the order") {
    CHECK_THROWS_AS(tcapi::extract_sub<Ten>(ctx, in, {{0, 1}}, out), std::invalid_argument);
  }

  SUBCASE("expand that succeeds") {
    tcapi::expand<Ten>(ctx, in, {{0, 1}}, out);
    CHECK(tcapi::shape(ctx, out) == tcapi::shape_t<Ten>{3, 3});
  }

  SUBCASE("shrink that succeeds") {
    tcapi::shrink<Ten>(ctx, in, {{1, {0, 2}}}, out);
    CHECK(tcapi::shape(ctx, out) == tcapi::shape_t<Ten>{2, 2});
  }

  SUBCASE("extract_sub that succeeds") {
    tcapi::extract_sub<Ten>(ctx, in, {{0, 1}, {0, 3}}, out);
    CHECK(tcapi::shape(ctx, out) == tcapi::shape_t<Ten>{1, 3});
  }

  SUBCASE("an in-place step that keeps the backend it is given") {
    tcapi::detail::out_of_place(in, out, [](Ten&) {});
    CHECK(tcapi::shape(ctx, out) == tcapi::shape_t<Ten>{2, 3});
  }

  CHECK_FALSE(out.backend.same_data(in.backend));
  REQUIRE(tcapi::shape(ctx, in) == tcapi::shape_t<Ten>{2, 3});
  each_coor([&](std::size_t i, std::size_t j) {
    CHECK(tcapi::get_elem<Ten>(ctx, in, {i, j}) == in_value(i, j));
  });

  tcapi::destroy_context(ctx);
}

// A default-constructed tensor holds Cytnx dtype Void rather than an element array. Each of these
// entries must reject it with std::invalid_argument naming the entry and the input, whatever its
// other arguments, before validating them or reading the input's shape or elements, and its
// out-of-place overload must leave out unchanged. A zeroth-order tensor, whose shape is also empty,
// must still be accepted.
TEST_CASE("TCAPI expand, shrink, extract_sub and replace_sub reject a default-constructed input") {
  using Ten = tcapi::CytnxTensor<cytnx::cytnx_double>;
  tcapi::context_handle_t<Ten> ctx;
  tcapi::create_context(ctx);

  auto out = tcapi::fill<Ten>(ctx, {2}, 7.0);
  auto check_out_unchanged = [&] {
    REQUIRE(tcapi::shape(ctx, out) == tcapi::shape_t<Ten>{2});
    CHECK(tcapi::get_elem<Ten>(ctx, out, {0}) == 7.0);
    CHECK(tcapi::get_elem<Ten>(ctx, out, {1}) == 7.0);
  };

  SUBCASE("expand") {
    Ten t;
    const char* msg = "expand: input 0 is a default-constructed tensor";
    CHECK_THROWS_WITH_AS(tcapi::expand<Ten>(ctx, t, {}), msg, std::invalid_argument);
    CHECK_THROWS_WITH_AS(tcapi::expand<Ten>(ctx, t, {{0, 1}}), msg, std::invalid_argument);
    CHECK(t.backend.is_void());

    CHECK_THROWS_WITH_AS(tcapi::expand<Ten>(ctx, t, {}, out), msg, std::invalid_argument);
    check_out_unchanged();
    CHECK_THROWS_WITH_AS(tcapi::expand<Ten>(ctx, t, {{0, 1}}, out), msg, std::invalid_argument);
    check_out_unchanged();
    CHECK(t.backend.is_void());
  }

  SUBCASE("shrink") {
    Ten t;
    const char* msg = "shrink: input 0 is a default-constructed tensor";
    CHECK_THROWS_WITH_AS(tcapi::shrink<Ten>(ctx, t, {}), msg, std::invalid_argument);
    CHECK_THROWS_WITH_AS(tcapi::shrink<Ten>(ctx, t, {{0, {0, 1}}}), msg, std::invalid_argument);
    CHECK(t.backend.is_void());

    CHECK_THROWS_WITH_AS(tcapi::shrink<Ten>(ctx, t, {}, out), msg, std::invalid_argument);
    check_out_unchanged();
    CHECK_THROWS_WITH_AS(tcapi::shrink<Ten>(ctx, t, {{0, {0, 1}}}, out), msg,
                         std::invalid_argument);
    check_out_unchanged();
    CHECK(t.backend.is_void());
  }

  SUBCASE("extract_sub") {
    Ten t;
    const char* msg = "extract_sub: input 0 is a default-constructed tensor";
    CHECK_THROWS_WITH_AS(tcapi::extract_sub<Ten>(ctx, t, {}), msg, std::invalid_argument);
    CHECK_THROWS_WITH_AS(tcapi::extract_sub<Ten>(ctx, t, {{0, 1}}), msg, std::invalid_argument);
    CHECK(t.backend.is_void());

    CHECK_THROWS_WITH_AS(tcapi::extract_sub<Ten>(ctx, t, {}, out), msg, std::invalid_argument);
    check_out_unchanged();
    CHECK_THROWS_WITH_AS(tcapi::extract_sub<Ten>(ctx, t, {{0, 1}}, out), msg,
                         std::invalid_argument);
    check_out_unchanged();
    CHECK(t.backend.is_void());
  }

  SUBCASE("replace_sub") {
    Ten t;
    auto s = tcapi::fill<Ten>(ctx, {}, 3.5);
    const char* msg0 = "replace_sub: input 0 is a default-constructed tensor";
    const char* msg1 = "replace_sub: input 1 is a default-constructed tensor";

    CHECK_THROWS_WITH_AS(tcapi::replace_sub<Ten>(ctx, t, s, {}), msg0, std::invalid_argument);
    CHECK_THROWS_WITH_AS(tcapi::replace_sub<Ten>(ctx, t, s, {0}), msg0, std::invalid_argument);
    CHECK(t.backend.is_void());
    CHECK_THROWS_WITH_AS(tcapi::replace_sub<Ten>(ctx, s, t, {}), msg1, std::invalid_argument);
    CHECK_THROWS_WITH_AS(tcapi::replace_sub<Ten>(ctx, s, t, {0}), msg1, std::invalid_argument);
    CHECK(tcapi::get_elem<Ten>(ctx, s, {}) == 3.5);

    CHECK_THROWS_WITH_AS(tcapi::replace_sub<Ten>(ctx, t, s, {}, out), msg0, std::invalid_argument);
    check_out_unchanged();
    CHECK_THROWS_WITH_AS(tcapi::replace_sub<Ten>(ctx, s, t, {}, out), msg1, std::invalid_argument);
    check_out_unchanged();
  }

  SUBCASE("A zeroth-order tensor is still accepted") {
    auto s = tcapi::fill<Ten>(ctx, {}, 3.5);
    Ten r;

    tcapi::expand<Ten>(ctx, s, {}, r);
    CHECK(tcapi::shape(ctx, r).empty());
    CHECK_FALSE(r.backend.same_data(s.backend));
    CHECK(tcapi::get_elem<Ten>(ctx, r, {}) == 3.5);
    CHECK_THROWS_AS(tcapi::expand<Ten>(ctx, s, {{0, 1}}), std::invalid_argument);

    tcapi::expand<Ten>(ctx, s, {});
    tcapi::shrink<Ten>(ctx, s, {});
    tcapi::extract_sub<Ten>(ctx, s, {});
    CHECK(tcapi::shape(ctx, s).empty());
    CHECK(tcapi::get_elem<Ten>(ctx, s, {}) == 3.5);

    auto v = tcapi::fill<Ten>(ctx, {}, 1.25);
    tcapi::replace_sub<Ten>(ctx, s, v, {}, r);
    CHECK(tcapi::shape(ctx, r).empty());
    CHECK(tcapi::get_elem<Ten>(ctx, r, {}) == 1.25);
    CHECK(tcapi::get_elem<Ten>(ctx, s, {}) == 3.5);

    tcapi::replace_sub<Ten>(ctx, s, v, {});
    CHECK(tcapi::shape(ctx, s).empty());
    CHECK(tcapi::get_elem<Ten>(ctx, s, {}) == 1.25);
  }

  tcapi::destroy_context(ctx);
}
