#include <doctest/doctest.h>
#include <tcapi/tcapi.h>
#include <tcapict/fixture.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <cytnx.hpp>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "detected.h"
#include "diagonal_check.h"
#include "matrix_fill.h"

using tcapi_test::matrix_from;
using tcapi_test::require_diagonal;

TEST_CASE("TCAPI Eigenvalue - invalid num_of_bds_as_row") {
  tcapi::context_handle_t<tcapi::CytnxTensor<cytnx::cytnx_complex128>> ctx;
  tcapi::create_context(ctx);

  SUBCASE("eigvals with num_of_bds_as_row=2 on 2D tensor should throw") {
    auto diagonal = tcapi::eye<tcapi::CytnxTensor<cytnx::cytnx_complex128>>(ctx, 3);
    tcapi::set_elem(ctx, diagonal, {1, 1}, cytnx::cytnx_complex128(2.0, 0.0));
    tcapi::set_elem(ctx, diagonal, {2, 2}, cytnx::cytnx_complex128(3.0, 0.0));

    tcapi::CytnxTensor<cytnx::cytnx_complex128> eigenvals;
    CHECK_THROWS_AS(tcapi::eigvals(ctx, diagonal, 2, eigenvals), std::invalid_argument);
  }

  SUBCASE("eigvalsh with num_of_bds_as_row=2 on 2D tensor should throw") {
    auto symmetric = tcapi::zeros<tcapi::CytnxTensor<cytnx::cytnx_complex128>>(ctx, {2, 2});
    tcapi::set_elem(ctx, symmetric, {0, 0}, cytnx::cytnx_complex128(1.0, 0.0));
    tcapi::set_elem(ctx, symmetric, {0, 1}, cytnx::cytnx_complex128(2.0, 0.0));
    tcapi::set_elem(ctx, symmetric, {1, 0}, cytnx::cytnx_complex128(2.0, 0.0));
    tcapi::set_elem(ctx, symmetric, {1, 1}, cytnx::cytnx_complex128(3.0, 0.0));

    tcapi::real_ten_t<tcapi::CytnxTensor<cytnx::cytnx_complex128>> eigenvals;
    CHECK_THROWS_AS(tcapi::eigvalsh(ctx, symmetric, 2, eigenvals), std::invalid_argument);
  }

  tcapi::destroy_context(ctx);
}

TEST_CASE("TCAPI Matrix exponential - complex64 dtype preservation") {
  tcapi::context_handle_t<tcapi::CytnxTensor<cytnx::cytnx_complex64>> ctx;
  tcapi::create_context(ctx);

  // Test that complex64 tensors preserve their dtype through anti-Hermitian path
  auto anti_herm_f = tcapi::zeros<tcapi::CytnxTensor<cytnx::cytnx_complex64>>(ctx, {2, 2});
  tcapi::set_elem(ctx, anti_herm_f, {0, 1}, cytnx::cytnx_complex64(1.0f, 0.0f));
  tcapi::set_elem(ctx, anti_herm_f, {1, 0}, cytnx::cytnx_complex64(-1.0f, 0.0f));

  tcapi::CytnxTensor<cytnx::cytnx_complex64> exp_h_f;
  tcapi::exp(ctx, anti_herm_f, 1, exp_h_f);

  // Verify dtype is preserved (Cytnx-specific check)
  CHECK(exp_h_f.backend.dtype() == cytnx::Type.ComplexFloat);

  // exp(anti_herm_f) is the rotation [[cos 1, sin 1], [-sin 1, cos 1]]. Every entry is
  // compared at a float32 tolerance.
  constexpr float tol = 1e-5f;
  const float c = std::cos(1.0f);
  const float s = std::sin(1.0f);
  CHECK(std::abs(tcapi::get_elem(ctx, exp_h_f, {0, 0}) - cytnx::cytnx_complex64(c, 0.0f)) < tol);
  CHECK(std::abs(tcapi::get_elem(ctx, exp_h_f, {0, 1}) - cytnx::cytnx_complex64(s, 0.0f)) < tol);
  CHECK(std::abs(tcapi::get_elem(ctx, exp_h_f, {1, 0}) - cytnx::cytnx_complex64(-s, 0.0f)) < tol);
  CHECK(std::abs(tcapi::get_elem(ctx, exp_h_f, {1, 1}) - cytnx::cytnx_complex64(c, 0.0f)) < tol);

  tcapi::destroy_context(ctx);
}

TEST_CASE("TCAPI Matrix exponential - in-place real dtype preservation (double)") {
  // Regression for: in-place tcapi::exp on a real-typed tensor must return a real
  // backend so tcapi::get_elem reads correct values via at<double>. The
  // out-of-place tcapict conformance tests do not exercise the in-place overload,
  // and the eigendecomposition path returns a complex tensor that previously
  // leaked into the user's real backend.
  tcapi::context_handle_t<tcapi::CytnxTensor<cytnx::cytnx_double>> ctx;
  tcapi::create_context(ctx);

  auto diagonal = tcapi::zeros<tcapi::CytnxTensor<cytnx::cytnx_double>>(ctx, {2, 2});
  tcapi::set_elem(ctx, diagonal, {0, 0}, 1.0);
  tcapi::set_elem(ctx, diagonal, {1, 1}, 2.0);

  tcapi::exp(ctx, diagonal, 1);

  CHECK(diagonal.backend.dtype() == cytnx::Type.Double);
  CHECK(std::abs(tcapi::get_elem(ctx, diagonal, {0, 0}) - std::exp(1.0)) < 1e-10);
  CHECK(std::abs(tcapi::get_elem(ctx, diagonal, {1, 1}) - std::exp(2.0)) < 1e-10);
  CHECK(std::abs(tcapi::get_elem(ctx, diagonal, {0, 1})) < 1e-10);
  CHECK(std::abs(tcapi::get_elem(ctx, diagonal, {1, 0})) < 1e-10);

  tcapi::destroy_context(ctx);
}

TEST_CASE("TCAPI Matrix exponential - in-place real dtype preservation (float)") {
  // Regression for the float-specific failure mode: the previous implementation
  // hit `astype(Float)` on a complex result inside the anti-Hermitian path,
  // which Cytnx rejects ("not support type with dtype=4"). The unified
  // post-block now takes the real part first so the precision-aligning cast is
  // real-to-real and never throws. Numerical correctness for cytnx_float is
  // checked by the conformance suite's exp tests.
  tcapi::context_handle_t<tcapi::CytnxTensor<cytnx::cytnx_float>> ctx;
  tcapi::create_context(ctx);

  auto anti_herm = tcapi::zeros<tcapi::CytnxTensor<cytnx::cytnx_float>>(ctx, {2, 2});
  tcapi::set_elem(ctx, anti_herm, {0, 1}, 1.0f);
  tcapi::set_elem(ctx, anti_herm, {1, 0}, -1.0f);

  CHECK_NOTHROW(tcapi::exp(ctx, anti_herm, 1));
  CHECK(anti_herm.backend.dtype() == cytnx::Type.Float);

  tcapi::destroy_context(ctx);
}

TEST_CASE("TCAPI Matrix inverse - singular matrix error") {
  tcapi::context_handle_t<tcapi::CytnxTensor<cytnx::cytnx_complex128>> ctx;
  tcapi::create_context(ctx);

  auto singular = tcapi::zeros<tcapi::CytnxTensor<cytnx::cytnx_complex128>>(ctx, {2, 2});
  tcapi::set_elem(ctx, singular, {0, 0}, cytnx::cytnx_complex128(1.0, 0.0));
  tcapi::set_elem(ctx, singular, {0, 1}, cytnx::cytnx_complex128(2.0, 0.0));
  tcapi::set_elem(ctx, singular, {1, 0}, cytnx::cytnx_complex128(2.0, 0.0));
  tcapi::set_elem(ctx, singular, {1, 1}, cytnx::cytnx_complex128(4.0, 0.0));

  std::cout << "\n[Expected Cytnx Error] Testing singular matrix - Cytnx will output LAPACK "
               "error (zgetrf INFO=2). This is expected behavior.\n"
            << std::endl;

  tcapi::CytnxTensor<cytnx::cytnx_complex128> tmp;
  CHECK_THROWS_AS(tcapi::inverse(ctx, singular, 1, tmp), std::runtime_error);

  tcapi::destroy_context(ctx);
}

TEST_CASE_TEMPLATE_DEFINE("TCAPI normalize - a norm of 0 throws and changes nothing", Ten,
                          normalize_zero_norm) {
  tcapict::tcapi_test_fixture<Ten> fixture;
  auto& ctx = fixture.context();

  // The norm of a zero-size tensor is 0 too.
  for (const auto& shape : {tcapi::shape_t<Ten>{2, 2}, tcapi::shape_t<Ten>{0, 3}}) {
    CAPTURE(shape.front());
    Ten in = tcapi::zeros<Ten>(ctx, shape);
    const Ten in_before = tcapi::copy<Ten>(ctx, in);
    Ten out = tcapi::fill<Ten>(ctx, {4}, 7.0);
    const Ten out_before = tcapi::copy<Ten>(ctx, out);

    CHECK_THROWS_WITH_AS(tcapi::normalize(ctx, in, out), "normalize: the norm is 0",
                         std::domain_error);
    CHECK(tcapi::close(ctx, out, out_before, 0));
    CHECK_THROWS_WITH_AS(tcapi::normalize(ctx, in), "normalize: the norm is 0", std::domain_error);
    CHECK(tcapi::close(ctx, in, in_before, 0));
  }
}

TEST_CASE_TEMPLATE_APPLY(normalize_zero_norm, tcapi::supported_ten_types_t);

TEST_CASE_TEMPLATE_DEFINE("TCAPI normalize - a NaN norm reaches every element", Ten,
                          normalize_nan_norm) {
  tcapict::tcapi_test_fixture<Ten> fixture;
  auto& ctx = fixture.context();
  const auto check_all_nan = [&ctx](Ten& t) {
    CHECK(tcapi::shape(ctx, t) == tcapi::shape_t<Ten>{3});
    tcapi::for_each(ctx, t,
                    [](const tcapi::elem_t<Ten>& elem) { CHECK(std::isnan(std::abs(elem))); });
  };

  Ten in = tcapi::zeros<Ten>(ctx, {3});
  tcapi::set_elem(ctx, in, {0}, std::numeric_limits<tcapi::real_t<Ten>>::quiet_NaN());
  tcapi::set_elem(ctx, in, {1}, 1);
  Ten out;

  CHECK(std::isnan(tcapi::normalize(ctx, in, out)));
  check_all_nan(out);
  CHECK(std::isnan(tcapi::normalize(ctx, in)));
  check_all_nan(in);
}

TEST_CASE_TEMPLATE_APPLY(normalize_nan_norm, tcapi::supported_ten_types_t);

// diag(svs) truncated to chi_max, then to whatever `target` allows. Returns
// how many singular values survived both, and the error trunc_svd reports for
// that choice.
template <typename Ten> std::pair<cytnx::cytnx_uint64, tcapi::real_t<Ten>> trunc_svd_diag(
    tcapi::context_handle_t<Ten>& ctx, const std::vector<tcapi::real_t<Ten>>& svs, int chi_max,
    double target) {
  const auto n = static_cast<cytnx::cytnx_uint64>(svs.size());
  Ten a = tcapi::zeros<Ten>(ctx, {n, n});
  for (cytnx::cytnx_uint64 i = 0; i < n; ++i) {
    tcapi::set_elem(ctx, a, {i, i}, svs[i]);
  }

  Ten u, v_dag;
  tcapi::real_ten_t<Ten> s_diag;
  tcapi::real_t<Ten> trunc_err;
  tcapi::trunc_svd(ctx, a, 1, u, s_diag, v_dag, trunc_err,
                   static_cast<tcapi::bond_dim_t<Ten>>(chi_max),
                   static_cast<tcapi::real_t<Ten>>(0.0), static_cast<tcapi::bond_dim_t<Ten>>(1),
                   static_cast<tcapi::real_t<Ten>>(target));
  const auto kept = require_diagonal(ctx, s_diag);
  return {static_cast<cytnx::cytnx_uint64>(kept.size()), trunc_err};
}

// trunc_svd(ctx, a, num_of_bds_as_row, u, s_diag, v_dag, trunc_err, tail...) with every argument
// an lvalue of the stated type, as a caller's variables are, and TenT left to deduction.
template <typename Ten, typename... Tail> using trunc_svd_call = decltype(tcapi::trunc_svd(
    std::declval<tcapi::context_handle_t<Ten>&>(), std::declval<const Ten&>(),
    std::declval<tcapi::order_t<Ten>&>(), std::declval<Ten&>(),
    std::declval<tcapi::real_ten_t<Ten>&>(), std::declval<Ten&>(),
    std::declval<tcapi::real_t<Ten>&>(), std::declval<Tail&>()...));

// The same call spelled trunc_svd<Ten>(...).
template <typename Ten, typename... Tail> using explicit_trunc_svd_call
    = decltype(tcapi::trunc_svd<Ten>(
        std::declval<tcapi::context_handle_t<Ten>&>(), std::declval<const Ten&>(),
        std::declval<tcapi::order_t<Ten>&>(), std::declval<Ten&>(),
        std::declval<tcapi::real_ten_t<Ten>&>(), std::declval<Ten&>(),
        std::declval<tcapi::real_t<Ten>&>(), std::declval<Tail&>()...));

template <typename Ten, typename... Tail> inline constexpr bool trunc_svd_accepts_v
    = tcapi_test::detected<trunc_svd_call, Ten, Tail...>::value;

template <typename Ten, typename... Tail> inline constexpr bool explicit_trunc_svd_accepts_v
    = tcapi_test::detected<explicit_trunc_svd_call, Ten, Tail...>::value;

// The two trailing arguments of trunc_svd's 9-argument form are (chi_max, s_min), and nothing
// else. A floating-point first one is rejected rather than converted to chi_max, so a call
// shaped (target_trunc_err, s_min) does not compile; chi_max given as an integer, with s_min of
// either kind, does. No other argument count binds the pre-specification shapes (s_min) and
// (chi_max, target_trunc_err, s_min), and the general form keeps compiling.
TEST_CASE_TEMPLATE_DEFINE("TCAPI trunc_svd - trailing arguments the overload set accepts", Ten,
                          trunc_svd_trailing_arguments) {
  using Bond = tcapi::bond_dim_t<Ten>;
  using Real = tcapi::real_t<Ten>;

  static_assert(!trunc_svd_accepts_v<Ten, double, double>);
  static_assert(!trunc_svd_accepts_v<Ten, double, int>);
  static_assert(!trunc_svd_accepts_v<Ten, Real, Real>);
  static_assert(!explicit_trunc_svd_accepts_v<Ten, double, double>);
  static_assert(!explicit_trunc_svd_accepts_v<Ten, double, int>);

  static_assert(trunc_svd_accepts_v<Ten, int, double>);
  static_assert(trunc_svd_accepts_v<Ten, Bond, double>);
  static_assert(trunc_svd_accepts_v<Ten, Bond, int>);
  static_assert(trunc_svd_accepts_v<Ten, Bond, Real>);
  static_assert(explicit_trunc_svd_accepts_v<Ten, Bond, Real>);

  static_assert(!trunc_svd_accepts_v<Ten, Real>);
  static_assert(!trunc_svd_accepts_v<Ten, Bond, Real, Real>);
  static_assert(trunc_svd_accepts_v<Ten, Bond, Real, Bond, Real>);
}

TEST_CASE_TEMPLATE_APPLY(trunc_svd_trailing_arguments, tcapi::supported_ten_types_t);

// Backend-specific coverage for the precision of epsilon in single precision.
//
// trunc_svd assembles epsilon from the singular values alone, in double. What
// it must not do is measure the discarded weight against a separately computed
// ||A||_F: Norm follows the input dtype, so on a float instantiation that norm
// carries ~1e-7 relative error, which enters epsilon as an absolute error and
// leaves any target below it decided by the rounding rather than by the data.
//
// Each fixture is diagonal with its trailing singular values sized to put the
// discarded weight at that scale, and each pair of targets brackets the true
// epsilon(chi=1) from either side -- which pins where the selection boundary
// lies rather than only bounding it. The first two leave chi_max at the full
// rank, so every discarded value is one the selection dropped; the third puts
// chi_max below it so the SVD cuts one first, which is the only path that reads
// the discarded values Cytnx returns.
//
// The reported trunc_err is checked alongside the retained chi, since it is
// assembled from the same terms and is the only place the SVD-cut weight
// becomes observable to a caller.
//
// The precision of ||A||_F is a cytnx-backend detail, not a TCAPI spec form, so
// this is covered here rather than in the conformance suite.
TEST_CASE("TCAPI trunc_svd - float epsilon survives the norm's own rounding") {
  using Ten = tcapi::CytnxTensor<cytnx::cytnx_float>;
  tcapi::context_handle_t<Ten> ctx;
  tcapi::create_context(ctx);

  SUBCASE("a tail larger than the rounding is still measured, not swallowed") {
    // epsilon(chi=1) is 9.99999e-7, an order above the rounding, so the bound
    // must be read off the tail itself rather than off anything the norm's
    // error can move by 4.6%.
    auto [kept_lo, err_lo] = trunc_svd_diag<Ten>(ctx, {1.0f, 1e-3f}, 2, 9.8e-7);
    CHECK(kept_lo == 2);
    CHECK(err_lo == doctest::Approx(0.0));

    auto [kept_hi, err_hi] = trunc_svd_diag<Ten>(ctx, {1.0f, 1e-3f}, 2, 1.1e-6);
    CHECK(kept_hi == 1);
    CHECK(err_hi > 9.9e-7);
    CHECK(err_hi < 1.01e-6);
  }

  SUBCASE("a tail the size of the rounding is not confused with it") {
    // epsilon(chi=1) is 1.19212e-7, placed deliberately at the float rounding
    // of ||A||_F^2 itself (2^-23 = 1.192e-7): a formulation deriving the
    // discarded weight from that norm answers with the rounding here, in
    // whichever direction the norm happens to round.
    auto [kept_hi, err_hi] = trunc_svd_diag<Ten>(ctx, {1.0f, 0.000345271f}, 2, 1.5e-7);
    CHECK(kept_hi == 1);
    CHECK(err_hi > 1.1e-7);
    CHECK(err_hi < 1.3e-7);

    auto [kept_lo, err_lo] = trunc_svd_diag<Ten>(ctx, {1.0f, 0.000345271f}, 2, 1.0e-7);
    CHECK(kept_lo == 2);
    CHECK(err_lo == doctest::Approx(0.0));
  }

  SUBCASE("weight the SVD itself cut still counts toward epsilon") {
    // chi_max = 2 makes the SVD drop 1e-4 before trunc_svd sees it, so this is
    // the one path that reads the discarded values Cytnx returns. That weight
    // is 1e-8 of the total, below the rounding and therefore unrecoverable from
    // the norm, and it is what separates epsilon(chi=1) = 1.00999e-6 from the
    // 9.99999e-7 the returned values alone account for.
    //
    // Retaining both returned values still discards that 1e-8, so trunc_err is
    // 1e-8 rather than zero -- the assertion that the cut weight reached the
    // caller at all.
    auto [kept_lo, err_lo] = trunc_svd_diag<Ten>(ctx, {1.0f, 1e-3f, 1e-4f}, 2, 1.005e-6);
    CHECK(kept_lo == 2);
    CHECK(err_lo > 0.5e-8);
    CHECK(err_lo < 2e-8);

    auto [kept_hi, err_hi] = trunc_svd_diag<Ten>(ctx, {1.0f, 1e-3f, 1e-4f}, 2, 1.02e-6);
    CHECK(kept_hi == 1);
    CHECK(err_hi > 1.0e-6);
    CHECK(err_hi < 1.02e-6);
  }

  tcapi::destroy_context(ctx);
}

// The same precision concern one level down, where only double reaches.
//
// A discarded weight derived as a difference of two sums over the whole array
// vanishes once it falls below the accumulation's ~1e-16 of the total, because
// both sums round to the same double. diag(1, 1e-9) is past that edge: the
// total rounds to exactly the retained sum, so the difference is 0 where
// epsilon(chi=1) is 1e-18, and every positive target is then met at chi = 1.
// Summing the dropped values directly keeps the tail representable, since 1e-18
// is a fine double on its own -- it is only unrepresentable as an increment to
// 1. The targets bracket 1e-18.
TEST_CASE("TCAPI trunc_svd - a tail below the accumulation's resolution still counts") {
  using Ten = tcapi::CytnxTensor<cytnx::cytnx_double>;
  tcapi::context_handle_t<Ten> ctx;
  tcapi::create_context(ctx);

  auto [kept_lo, err_lo] = trunc_svd_diag<Ten>(ctx, {1.0, 1e-9}, 2, 1e-20);
  CHECK(kept_lo == 2);
  CHECK(err_lo == doctest::Approx(0.0));

  auto [kept_hi, err_hi] = trunc_svd_diag<Ten>(ctx, {1.0, 1e-9}, 2, 1e-17);
  CHECK(kept_hi == 1);
  CHECK(err_hi > 0.9e-18);
  CHECK(err_hi < 1.1e-18);

  tcapi::destroy_context(ctx);
}

// Scale invariance is a property the criterion is defined by, not a range it
// happens to cover: epsilon is a ratio, so scaling `a` by any constant must
// leave both the retained chi and the reported error alone. Squaring singular
// values as they come breaks that at the ends of the double range -- at scale
// 1e-200 the fixture's diag(2e-200, 1e-200) squares to 4e-400 and 1e-400, both
// of which underflow to zero, so the total does too and the matrix is taken
// for a zero one. epsilon(chi=1) is 0.2 whatever the scale.
TEST_CASE("TCAPI trunc_svd - the relative criterion holds at extreme scales") {
  using Ten = tcapi::CytnxTensor<cytnx::cytnx_double>;
  tcapi::context_handle_t<Ten> ctx;
  tcapi::create_context(ctx);

  // epsilon(chi=1) = 1 / (4 + 1) = 0.2 at every scale.
  for (double scale : {1.0, 1e-200, 1e200}) {
    auto [kept_hi, err_hi] = trunc_svd_diag<Ten>(ctx, {2.0 * scale, 1.0 * scale}, 2, 0.3);
    CHECK(kept_hi == 1);
    CHECK(err_hi == doctest::Approx(0.2));

    auto [kept_lo, err_lo] = trunc_svd_diag<Ten>(ctx, {2.0 * scale, 1.0 * scale}, 2, 0.1);
    CHECK(kept_lo == 2);
    CHECK(err_lo == doctest::Approx(0.0));
  }

  tcapi::destroy_context(ctx);
}

// Backend-specific coverage for the gesdd fast path.
//
// tcapi::svd / tcapi::trunc_svd route through the gesdd (divide-and-conquer)
// backend routine only when the smaller matrix dimension is >= kGesddMinDim
// (64), and only when the build-time TCAPICYTNX_USE_GESDD capability is enabled.
// The conformance fixtures are all small (<= 4x6) and therefore only ever
// exercise the gesvd path.  This is a cytnx-backend implementation detail, not
// part of the TCAPI spec, so the >= 64 case is covered here rather than in the
// conformance suite.
//
// A 64x64 identity has all singular values exactly 1, giving a deterministic
// check.  Under TCAPICYTNX_USE_GESDD=ON (the OpenBLAS/MKL default) this drives
// the gesdd branch; under OFF it drives gesvd.  The assertions hold either way,
// so the test is valid in both build configurations while adding the missing
// gesdd-branch coverage on the default development build.
TEST_CASE("TCAPI SVD - large matrix exercises gesdd path (64x64 identity)") {
  using Ten = tcapi::CytnxTensor<cytnx::cytnx_double>;
  tcapi::context_handle_t<Ten> ctx;
  tcapi::create_context(ctx);

  // n == kGesddMinDim: the smallest dimension that takes the gesdd branch.
  constexpr int n = 64;
  Ten a = tcapi::eye<Ten>(ctx, n);

  SUBCASE("full svd: identity has 64 singular values all equal to 1") {
    Ten u, v_dag;
    tcapi::real_ten_t<Ten> s_diag;
    tcapi::svd(ctx, a, 1, u, s_diag, v_dag);

    const auto svs = require_diagonal(ctx, s_diag);
    CHECK(svs.size() == n);
    for (const double s : svs) {
      CHECK(s == doctest::Approx(1.0));
    }
  }

  SUBCASE("trunc svd: keep all 64, singular values all 1, zero truncation error") {
    Ten u, v_dag;
    tcapi::real_ten_t<Ten> s_diag;
    tcapi::real_t<Ten> trunc_err;
    tcapi::trunc_svd(ctx, a, 1, u, s_diag, v_dag, trunc_err, static_cast<tcapi::bond_dim_t<Ten>>(n),
                     static_cast<tcapi::real_t<Ten>>(0.0));

    const auto svs = require_diagonal(ctx, s_diag);
    CHECK(svs.size() == n);
    for (const double s : svs) {
      CHECK(s == doctest::Approx(1.0));
    }
    CHECK(trunc_err == doctest::Approx(0.0));
  }

  tcapi::destroy_context(ctx);
}

namespace {

  template <typename Ten> Ten diagonal_matrix(tcapi::context_handle_t<Ten>& ctx,
                                              const std::vector<tcapi::real_t<Ten>>& values) {
    return matrix_from<Ten>(ctx, values.size(), values.size(), [&](std::size_t i, std::size_t j) {
      return i == j ? values[i] : tcapi::real_t<Ten>{0};
    });
  }

  // Truncates diag(values) and checks that the singular values kept are the first `kept` of
  // `values`, that u, s_diag and v_dag have matching shapes and multiply back to the diagonal
  // matrix of those values, and that trunc_err is `expected_err`. `tail` is what follows trunc_err
  // in the call, so that it selects the overload.
  template <typename Ten, typename... Tail>
  void check_truncation(tcapi::context_handle_t<Ten>& ctx,
                        const std::vector<tcapi::real_t<Ten>>& values, std::size_t kept,
                        double expected_err, Tail... tail) {
    using Real = tcapi::real_t<Ten>;
    const std::size_t n = values.size();
    const Ten a = diagonal_matrix<Ten>(ctx, values);
    Ten u, v_dag;
    tcapi::real_ten_t<Ten> s_diag;
    Real trunc_err = -1;
    tcapi::trunc_svd(ctx, a, 1, u, s_diag, v_dag, trunc_err, tail...);

    REQUIRE(tcapi::shape(ctx, u) == tcapi::shape_t<Ten>{n, kept});
    REQUIRE(tcapi::shape(ctx, v_dag) == tcapi::shape_t<Ten>{kept, n});
    const std::vector<double> s = require_diagonal(ctx, s_diag);
    REQUIRE(s.size() == kept);
    std::vector<Real> truncated(values);
    for (std::size_t i = 0; i < n; ++i) {
      if (i < kept) {
        CHECK(s[i] == doctest::Approx(static_cast<double>(values[i])));
        // Approx takes 0 for a tiny value.
        CHECK((s[i] > 0.0) == (values[i] > 0));
        // Scale the columns of u by sigma, so that one contraction gives the product.
        for (std::size_t row = 0; row < n; ++row) {
          tcapi::set_elem(ctx, u, {row, i},
                          tcapi::get_elem(ctx, u, {row, i}) * static_cast<Real>(s[i]));
        }
      } else {
        truncated[i] = 0;
      }
    }
    Ten product;
    tcapi::contract(ctx, u, "ik", v_dag, "kj", product, "ij");
    CHECK(tcapi::close(ctx, product, diagonal_matrix<Ten>(ctx, truncated), Real(1e-5)));
    CHECK(trunc_err == doctest::Approx(expected_err));
  }

}  // namespace

// A target of 0 admits every chi whose discarded weight is exactly 0, in the general form and in
// the (chi_max, s_min) form, which TCAPI V1 defines as the general one with chi_min = 1 and a
// target of 0. The inputs with zeros are diagonal, because the SVD of a general rank-deficient
// matrix returns rounding noise in place of the zeros; the first subcase requires exact ones.
TEST_CASE_TEMPLATE_DEFINE("TCAPI trunc_svd - a target_trunc_err of 0", Ten, trunc_svd_zero_target) {
  using Bond = tcapi::bond_dim_t<Ten>;
  using Real = tcapi::real_t<Ten>;
  tcapict::tcapi_test_fixture<Ten> fixture;
  auto& ctx = fixture.context();

  SUBCASE("drops exact zeros down to chi_min") {
    const std::vector<Real> rank_two = {3, 1, 0, 0};
    Ten u, v_dag;
    tcapi::real_ten_t<Ten> s_diag;
    tcapi::svd(ctx, diagonal_matrix<Ten>(ctx, rank_two), 1, u, s_diag, v_dag);
    REQUIRE(require_diagonal(ctx, s_diag)[2] == 0.0);

    check_truncation<Ten>(ctx, rank_two, 2, 0.0, Bond{4}, Real{0});
    check_truncation<Ten>(ctx, rank_two, 2, 0.0, Bond{4}, Real{0}, Bond{1}, Real{0});
    check_truncation<Ten>(ctx, rank_two, 3, 0.0, Bond{4}, Real{0}, Bond{3}, Real{0});
  }

  SUBCASE("keeps chi_min values of a zero matrix, at least 1, and no more than chi_max left") {
    const std::vector<Real> zeros = {0, 0, 0};
    check_truncation<Ten>(ctx, zeros, 1, 0.0, Bond{3}, Real{0});
    check_truncation<Ten>(ctx, zeros, 2, 0.0, Bond{3}, Real{0}, Bond{2}, Real{0});
    check_truncation<Ten>(ctx, zeros, 1, 0.0, Bond{1}, Real{0}, Bond{2}, Real{0});
    check_truncation<Ten>(ctx, zeros, 1, 0.0, Bond{3}, Real{0}, Bond{0}, Real{0});
    // A target above 0 admits whatever a target of 0 does.
    check_truncation<Ten>(ctx, zeros, 1, 0.0, Bond{3}, Real{0}, Bond{1}, Real(1e-3));
  }

  SUBCASE("drops nothing more once chi_max or s_min has cut some weight") {
    const std::vector<Real> values = {3, 2, 1};
    check_truncation<Ten>(ctx, values, 2, 1.0 / 14.0, Bond{2}, Real{0});
    check_truncation<Ten>(ctx, values, 2, 1.0 / 14.0, Bond{3}, Real{1.5}, Bond{1}, Real{0});
  }

  SUBCASE("drops nothing when the largest singular value overflows to infinity") {
    const Real big = std::numeric_limits<Real>::max();
    const Ten a = matrix_from<Ten>(
        ctx, 2, 2, [&](std::size_t i, std::size_t j) { return i + j == 2 ? -big / 3 : big; });
    Ten u, v_dag;
    tcapi::real_ten_t<Ten> s_diag;
    Real trunc_err = -1;
    tcapi::trunc_svd(ctx, a, 1, u, s_diag, v_dag, trunc_err, Bond{2}, Real{0});
    const std::vector<double> s = require_diagonal(ctx, s_diag);
    REQUIRE(s.size() == 2);
    REQUIRE(std::isinf(s[0]));
    CHECK(s[1] > 0.0);
  }

  SUBCASE("is not what a negative or NaN target means") {
    const Real nan = std::numeric_limits<Real>::quiet_NaN();
    check_truncation<Ten>(ctx, {3, 1, 0}, 3, 0.0, Bond{3}, Real{0}, Bond{1}, Real{-1});
    check_truncation<Ten>(ctx, {3, 1, 0}, 3, 0.0, Bond{3}, Real{0}, Bond{1}, nan);
  }
}

TEST_CASE_TEMPLATE_APPLY(trunc_svd_zero_target, tcapi::supported_ten_types_t);

// (1e-25)^2 is 0 as a float but not as a double, the type the weight is summed in, so the value
// carries weight and stays, while the exact 0 after it goes.
TEST_CASE_TEMPLATE("TCAPI trunc_svd - a target_trunc_err of 0 keeps weights below float's range",
                   Ten, tcapi::CytnxTensor<cytnx::cytnx_float>,
                   tcapi::CytnxTensor<cytnx::cytnx_complex64>) {
  using Bond = tcapi::bond_dim_t<Ten>;
  tcapict::tcapi_test_fixture<Ten> fixture;
  auto& ctx = fixture.context();
  check_truncation<Ten>(ctx, {1.0F, 1e-25F, 0.0F}, 2, 0.0, Bond{3}, 0.0F);
  check_truncation<Ten>(ctx, {1.0F, 1e-25F, 0.0F}, 2, 0.0, Bond{3}, 0.0F, Bond{1}, 0.0F);
}

// (1e-170)^2 is 0 as a double too, so the value carries no weight and goes.
TEST_CASE_TEMPLATE("TCAPI trunc_svd - a target_trunc_err of 0 drops weights below double's range",
                   Ten, tcapi::CytnxTensor<cytnx::cytnx_double>,
                   tcapi::CytnxTensor<cytnx::cytnx_complex128>) {
  using Bond = tcapi::bond_dim_t<Ten>;
  tcapict::tcapi_test_fixture<Ten> fixture;
  check_truncation<Ten>(fixture.context(), {1.0, 1e-170}, 1, 0.0, Bond{2}, 0.0);
}
