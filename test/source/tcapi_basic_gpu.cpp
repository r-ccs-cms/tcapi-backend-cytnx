#include <doctest/doctest.h>
#include <tcapi/tcapi.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cytnx.hpp>
#include <functional>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

  // True, after reporting the skip, when no CUDA device is available.
  bool skip_without_gpu() {
    if (cytnx::Device.Ngpus > 0) return false;
    MESSAGE("Skipping GPU tests - no CUDA devices available");
    return true;
  }

}  // namespace

TEST_CASE("TCAPI Context Management") {
  tcapi::context_handle_t<tcapi::CytnxTensor<cytnx::cytnx_complex128>> ctx;

  SUBCASE("Create and destroy context") {
    CHECK_NOTHROW(tcapi::create_context(ctx));
    CHECK_NOTHROW(tcapi::destroy_context(ctx));
  }

  SUBCASE("Create GPU context") {
    if (cytnx::Device.Ngpus > 0) {
      CHECK_NOTHROW(tcapi::create_context(ctx, 0));  // GPU 0
      CHECK(ctx.get() == cytnx::Device.cuda + 0);
      CHECK_NOTHROW(tcapi::destroy_context(ctx));
    }
  }

  SUBCASE("Create context with different GPU IDs") {
    if (cytnx::Device.Ngpus > 1) {
      CHECK_NOTHROW(tcapi::create_context(ctx, 1));  // GPU 1
      CHECK(ctx.get() == cytnx::Device.cuda + 1);
      CHECK_NOTHROW(tcapi::destroy_context(ctx));
    }
  }

  SUBCASE("GPU context error handling") {
    if (cytnx::Device.Ngpus == 0) {
      // No GPU available - should throw
      CHECK_THROWS_AS(tcapi::create_context(ctx, 0), std::runtime_error);
    } else {
      // GPU available - test out of range
      CHECK_THROWS_AS(tcapi::create_context(ctx, cytnx::Device.Ngpus), std::out_of_range);
      CHECK_THROWS_AS(tcapi::create_context(ctx, -1), std::out_of_range);
    }
  }
}

TEST_CASE("TCAPI GPU Tensor Operations") {
  // Skip test if no GPU available
  if (skip_without_gpu()) return;

  tcapi::context_handle_t<tcapi::CytnxTensor<cytnx::cytnx_double>> ctx;
  tcapi::create_context(ctx, 0);  // GPU 0

  SUBCASE("Create tensor on GPU") {
    tcapi::shape_t<tcapi::CytnxTensor<cytnx::cytnx_double>> shape = {2, 3};
    tcapi::CytnxTensor<cytnx::cytnx_double> tensor;

    CHECK_NOTHROW(tensor = tcapi::zeros<tcapi::CytnxTensor<cytnx::cytnx_double>>(ctx, shape));
    CHECK(tcapi::order(ctx, tensor) == 2);
    CHECK(tcapi::shape(ctx, tensor) == shape);
  }

  SUBCASE("GPU tensor element operations") {
    tcapi::shape_t<tcapi::CytnxTensor<cytnx::cytnx_double>> shape = {2, 2};
    auto tensor = tcapi::zeros<tcapi::CytnxTensor<cytnx::cytnx_double>>(ctx, shape);

    // Set and get element on GPU
    tcapi::elem_coors_t<tcapi::CytnxTensor<cytnx::cytnx_double>> coord = {0, 0};
    CHECK_NOTHROW(tcapi::set_elem(ctx, tensor, coord, 42.0));

    auto elem = tcapi::get_elem(ctx, tensor, coord);
    CHECK(std::abs(elem - 42.0) < 1e-10);
  }

  tcapi::destroy_context(ctx);
}

TEST_CASE("TCAPI linear_combine - inputs on different devices") {
  if (skip_without_gpu()) return;

  using Ten = tcapi::CytnxTensor<cytnx::cytnx_double>;
  // A default-constructed handle targets the CPU; create_context without a GPU id would pick
  // GPU 0 here, because this test runs only where a GPU exists.
  tcapi::context_handle_t<Ten> cpu_ctx;
  tcapi::context_handle_t<Ten> gpu_ctx;
  tcapi::create_context(gpu_ctx, 0);  // GPU 0

  // Zeroth-order inputs: some of Cytnx's additions accept a one-element CPU operand
  // beside a GPU tensor, so without the device check some orders would be summed.
  auto on_cpu = tcapi::zeros<Ten>(cpu_ctx, {});
  auto on_gpu = tcapi::zeros<Ten>(gpu_ctx, {});
  const tcapi::List<tcapi::CRef<Ten>> gpu_first = {std::cref(on_gpu), std::cref(on_cpu)};
  const tcapi::List<tcapi::CRef<Ten>> cpu_first = {std::cref(on_cpu), std::cref(on_gpu)};
  // Tensors with more than one element.
  auto matrix_on_cpu = tcapi::zeros<Ten>(cpu_ctx, {2, 3});
  auto matrix_on_gpu = tcapi::zeros<Ten>(gpu_ctx, {2, 3});
  const tcapi::List<tcapi::CRef<Ten>> matrix_gpu_first
      = {std::cref(matrix_on_gpu), std::cref(matrix_on_cpu)};
  const tcapi::List<tcapi::CRef<Ten>> matrix_cpu_first
      = {std::cref(matrix_on_cpu), std::cref(matrix_on_gpu)};
  for (const Ten* t : {&on_cpu, &matrix_on_cpu}) REQUIRE(t->backend.device() == cytnx::Device.cpu);
  for (const Ten* t : {&on_gpu, &matrix_on_gpu}) REQUIRE(t->backend.device() == cytnx::Device.cuda);
  for (const auto* ins : {&gpu_first, &cpu_first, &matrix_gpu_first, &matrix_cpu_first}) {
    CHECK_THROWS_AS(tcapi::linear_combine<Ten>(gpu_ctx, *ins), std::invalid_argument);
    CHECK_THROWS_AS(tcapi::linear_combine<Ten>(gpu_ctx, *ins, {1.0, 1.0}), std::invalid_argument);
  }
  // The message names the input on the other device.
  CHECK_THROWS_WITH_AS(tcapi::linear_combine<Ten>(gpu_ctx, gpu_first),
                       "linear_combine: input 1 is on a device other than input 0's",
                       std::invalid_argument);

  tcapi::destroy_context(gpu_ctx);
}

TEST_CASE("TCAPI stack and concatenate - inputs on different devices") {
  if (skip_without_gpu()) return;

  using Ten = tcapi::CytnxTensor<cytnx::cytnx_double>;
  // A default-constructed handle targets the CPU; create_context without a GPU id would pick
  // GPU 0 here, because this test runs only where a GPU exists.
  tcapi::context_handle_t<Ten> cpu_ctx;
  tcapi::context_handle_t<Ten> gpu_ctx;
  tcapi::create_context(gpu_ctx, 0);  // GPU 0

  auto on_cpu = tcapi::zeros<Ten>(cpu_ctx, {2, 3});
  auto on_gpu = tcapi::zeros<Ten>(gpu_ctx, {2, 3});
  const tcapi::List<tcapi::CRef<Ten>> gpu_first = {std::cref(on_gpu), std::cref(on_cpu)};
  const tcapi::List<tcapi::CRef<Ten>> cpu_first = {std::cref(on_cpu), std::cref(on_gpu)};
  REQUIRE(on_cpu.backend.device() == cytnx::Device.cpu);
  REQUIRE(on_gpu.backend.device() == cytnx::Device.cuda);

  for (const auto* ins : {&gpu_first, &cpu_first}) {
    CHECK_THROWS_AS(tcapi::stack<Ten>(gpu_ctx, *ins, 0), std::invalid_argument);
    CHECK_THROWS_AS(tcapi::concatenate<Ten>(gpu_ctx, *ins, 0), std::invalid_argument);
  }
  // The message names the input on the other device.
  CHECK_THROWS_WITH_AS(tcapi::stack<Ten>(gpu_ctx, gpu_first, 0),
                       "stack: input 1 is on a device other than input 0's", std::invalid_argument);
  CHECK_THROWS_WITH_AS(tcapi::concatenate<Ten>(gpu_ctx, gpu_first, 0),
                       "concatenate: input 1 is on a device other than input 0's",
                       std::invalid_argument);

  tcapi::destroy_context(gpu_ctx);
}

TEST_CASE("TCAPI linear_combine - accumulation on a GPU") {
  if (skip_without_gpu()) return;

  using Ten = tcapi::CytnxTensor<cytnx::cytnx_double>;
  tcapi::context_handle_t<Ten> ctx;
  tcapi::create_context(ctx, 0);  // GPU 0

  // a(i, j) = 3 i + j. b is a {3, 2} tensor with b(r, c) = 10 + 2 r + c, transposed on the GPU,
  // so b(i, j) = 10 + 2 j + i and its backend is non-contiguous.
  Ten a(cytnx::arange(6).astype(cytnx::Type.Double).reshape({2, 3}).to(cytnx::Device.cuda));
  Ten b((cytnx::arange(6) + 10.0)
            .astype(cytnx::Type.Double)
            .reshape({3, 2})
            .to(cytnx::Device.cuda)
            .permute({1, 0}));
  REQUIRE_FALSE(b.backend.is_contiguous());

  // Every element (i, j) of the {2, 3} GPU tensor `t` equals expected(i, j).
  // `expected` is a function pointer rather than `auto`: inside a generic lambda, GCC (seen with
  // 13.3 and 16.2) rejects `cytnx::Device.cuda` as the right operand of the REQUIRE below, though
  // the code is valid C++ and GCC accepts the same REQUIRE outside a template.
  const auto check_elems = [](const Ten& t, double (*expected)(double, double)) {
    REQUIRE(t.backend.device() == cytnx::Device.cuda);
    REQUIRE(t.backend.shape() == std::vector<cytnx::cytnx_uint64>{2, 3});
    const cytnx::Tensor host = t.backend.to(cytnx::Device.cpu);
    for (cytnx::cytnx_uint64 i = 0; i < 2; ++i) {
      for (cytnx::cytnx_uint64 j = 0; j < 3; ++j) {
        CHECK(host.at<cytnx::cytnx_double>({i, j})
              == expected(static_cast<double>(i), static_cast<double>(j)));
      }
    }
  };

  // A transposed later input, and a transposed first input.
  const tcapi::List<tcapi::CRef<Ten>> a_then_b = {std::cref(a), std::cref(b)};
  const tcapi::List<tcapi::CRef<Ten>> b_then_a = {std::cref(b), std::cref(a)};
  for (const auto* ins : {&a_then_b, &b_then_a}) {
    check_elems(tcapi::linear_combine<Ten>(ctx, *ins),
                [](double i, double j) { return 4.0 * i + 3.0 * j + 10.0; });
  }
  check_elems(tcapi::linear_combine<Ten>(ctx, a_then_b, {0.5, 2.0}),
              [](double i, double j) { return 0.5 * (3.0 * i + j) + 2.0 * (10.0 + 2.0 * j + i); });
  check_elems(tcapi::linear_combine<Ten>(ctx, b_then_a, {2.0, 0.5}),
              [](double i, double j) { return 2.0 * (10.0 + 2.0 * j + i) + 0.5 * (3.0 * i + j); });

  tcapi::destroy_context(ctx);
}

// host_values reads a tensor's storage without synchronizing the GPU, so it accepts only a tensor
// on the CPU and throws for one on a GPU.
TEST_CASE("TCAPI host_values - accepts a CPU tensor and rejects a GPU one") {
  const cytnx::Tensor on_cpu = cytnx::arange(3).astype(cytnx::Type.Double);
  const auto values = tcapi::detail::host_values<double>(on_cpu);
  REQUIRE(values.size() == 3);
  CHECK(values[2] == 2.0);

  if (skip_without_gpu()) return;
  const cytnx::Tensor on_gpu = on_cpu.to(cytnx::Device.cuda);
  CHECK_THROWS_AS(tcapi::detail::host_values<double>(on_gpu), std::logic_error);
}

// The combinations include two handles that name the same device, with t1 on another.
TEST_CASE_TEMPLATE("TCAPI convert - the output is on the target context's device", Out,
                   tcapi::CytnxTensor<cytnx::cytnx_double>,
                   tcapi::CytnxTensor<cytnx::cytnx_complex128>) {
  if (skip_without_gpu()) return;

  using In = tcapi::CytnxTensor<cytnx::cytnx_double>;
  // A default-constructed handle targets the CPU.
  std::array<tcapi::CytnxContextHandle, 2> contexts;
  tcapi::create_context(contexts[1], 0);  // GPU 0

  const cytnx::Tensor matrix = cytnx::arange(6).astype(cytnx::Type.Double).reshape({2, 3});
  const cytnx::Tensor permuted = matrix.permute({1, 0});
  REQUIRE_FALSE(permuted.is_contiguous());
  const cytnx::Tensor zeroth_order = cytnx::ones({}, cytnx::Type.Double);
  const cytnx::Tensor zero_size = cytnx::zeros({0, 3}, cytnx::Type.Double);

  for (const cytnx::Tensor* values : {&matrix, &permuted, &zeroth_order, &zero_size}) {
    const cytnx::Tensor expected = values->contiguous();
    for (const auto& source : contexts) {
      for (auto& ctx1 : contexts) {
        for (auto& ctx2 : contexts) {
          CAPTURE(values->shape().size());
          CAPTURE(source.get());
          CAPTURE(ctx1.get());
          CAPTURE(ctx2.get());
          const In t1(values->to(source.get()));
          Out t2;
          tcapi::convert(ctx1, t1, ctx2, t2);

          CHECK(t1.backend.device() == source.get());
          CHECK(t2.backend.device() == ctx2.get());
          CHECK_FALSE(t2.backend.same_data(t1.backend));
          CHECK(t2.backend.shape() == values->shape());
          const cytnx::Tensor host = t2.backend.to(cytnx::Device.cpu).contiguous();
          CHECK(std::ranges::equal(tcapi::detail::host_values<tcapi::elem_t<Out>>(host),
                                   tcapi::detail::host_values<double>(expected)));
        }
      }
    }
  }
}

TEST_CASE("TCAPI convert - a default-constructed input") {
  using In = tcapi::CytnxTensor<cytnx::cytnx_double>;
  using Out = tcapi::CytnxTensor<cytnx::cytnx_complex128>;
  tcapi::CytnxContextHandle cpu_ctx;
  tcapi::CytnxContextHandle default_ctx;
  tcapi::create_context(default_ctx);  // GPU 0 when there is a GPU

  for (auto* ctx : {&cpu_ctx, &default_ctx}) {
    const In t1;
    Out t2 = tcapi::zeros<Out>(*ctx, {2});
    tcapi::convert(*ctx, t1, *ctx, t2);
    CHECK(t2.backend.is_void());
  }
}

// close copies up to 64 KiB of magnitudes to the host and reduces more than that on the GPU. Both
// ways give the same result, so the sizes on either side of the limit are tested, and the choice
// itself separately below.
TEST_CASE_TEMPLATE_DEFINE("TCAPI close - differences copied to the host or reduced on a GPU", Ten,
                          close_on_gpu) {
  if (skip_without_gpu()) return;

  using Elem = tcapi::elem_t<Ten>;
  using Real = tcapi::real_t<Ten>;
  constexpr Real kInf = std::numeric_limits<Real>::infinity();
  constexpr Real kNaN = std::numeric_limits<Real>::quiet_NaN();
  constexpr std::size_t kLimit = std::size_t{64} * 1024 / sizeof(Real);
  tcapi::context_handle_t<Ten> ctx;
  tcapi::create_context(ctx, 0);  // GPU 0

  for (const std::size_t n : {kLimit, kLimit + 1, std::size_t{600000}}) {
    CAPTURE(n);
    const Ten zero = tcapi::zeros<Ten>(ctx, {n});
    CHECK(tcapi::close(ctx, zero, zero, Real{0}));
    CHECK(tcapi::close(ctx, zero, zero, Real{-1}));
    CHECK_FALSE(tcapi::close(ctx, zero, zero, kNaN));

    for (const std::size_t position : {std::size_t{0}, n / 2, n - 1}) {
      CAPTURE(position);
      const auto differing_by = [&](Real difference) {
        Ten t = tcapi::zeros<Ten>(ctx, {n});
        tcapi::set_elem(ctx, t, {position}, Elem(difference));
        return t;
      };
      const Ten half = differing_by(Real{0.5});
      CHECK(tcapi::close(ctx, zero, half, Real{0.5}));
      CHECK_FALSE(tcapi::close(ctx, zero, half, Real{0.4375}));

      const Ten infinite = differing_by(kInf);
      CHECK(tcapi::close(ctx, zero, infinite, kInf));
      CHECK_FALSE(tcapi::close(ctx, zero, infinite, std::numeric_limits<Real>::max()));

      Ten nan = differing_by(kNaN);
      CHECK_FALSE(tcapi::close(ctx, zero, nan, Real{0.5}));
      CHECK_FALSE(tcapi::close(ctx, zero, nan, kInf));
      if (position + 1 < n) {
        tcapi::set_elem(ctx, nan, {position + 1}, Elem(kInf));
        CHECK_FALSE(tcapi::close(ctx, zero, nan, kInf));
      }
    }
  }
  tcapi::destroy_context(ctx);
}

TEST_CASE_TEMPLATE_APPLY(close_on_gpu, tcapi::supported_ten_types_t);

TEST_CASE("TCAPI reduces_on_device - more than 64 KiB on a GPU") {
  const cytnx::Tensor at_limit = cytnx::zeros({8192}, cytnx::Type.Double);
  const cytnx::Tensor above_limit = cytnx::zeros({8193}, cytnx::Type.Double);
  CHECK_FALSE(tcapi::detail::reduces_on_device<double>(at_limit));
  CHECK_FALSE(tcapi::detail::reduces_on_device<double>(above_limit));

  if (skip_without_gpu()) return;
  CHECK_FALSE(tcapi::detail::reduces_on_device<double>(at_limit.to(cytnx::Device.cuda)));
  CHECK(tcapi::detail::reduces_on_device<double>(above_limit.to(cytnx::Device.cuda)));
}

TEST_CASE("TCAPI close - zero-size tensors are close") {
  using Ten = tcapi::CytnxTensor<cytnx::cytnx_double>;
  tcapi::CytnxContextHandle cpu_ctx;
  tcapi::CytnxContextHandle default_ctx;
  tcapi::create_context(default_ctx);  // GPU 0 when there is a GPU
  for (auto* ctx : {&cpu_ctx, &default_ctx}) {
    const Ten empty = tcapi::zeros<Ten>(*ctx, {0, 3});
    CHECK(tcapi::close(*ctx, empty, empty, 0.0));
  }
}
