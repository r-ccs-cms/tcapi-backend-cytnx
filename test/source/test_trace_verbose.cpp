// Process-isolated regression test for tcapi::trace verbose logging under
// TCAPI_VERBOSE (unset, "0", and "1"), covering both in-place and out-of-place
// overloads and the read-once process caching contract of
// tcapi::debug::get_verbose_level().

#include <tcapi/tcapi.h>

#include <cstdlib>
#include <cytnx.hpp>
#include <iostream>
#include <string>
#include <string_view>

#if defined(__unix__) || defined(__APPLE__)
#  include <stdlib.h>
#endif

#include "cerr_capture.h"

namespace {

  using Tensor = tcapi::CytnxTensor<cytnx::cytnx_double>;

  struct ScopedContext {
    tcapi::context_handle_t<Tensor> handle{};
    ScopedContext() { tcapi::create_context(handle); }
    ScopedContext(const ScopedContext&) = delete;
    ScopedContext& operator=(const ScopedContext&) = delete;
    ScopedContext(ScopedContext&&) = delete;
    ScopedContext& operator=(ScopedContext&&) = delete;
    ~ScopedContext() { tcapi::destroy_context(handle); }
  };

  int fail(std::string_view message) {
    std::cerr << "test_trace_verbose: " << message << '\n';
    return 1;
  }

  std::string capture_inplace_trace(tcapi::context_handle_t<Tensor>& ctx) {
    Tensor a = tcapi::zeros<Tensor>(ctx, {2, 2});
    const CerrCapture capture;
    tcapi::trace(ctx, a, {{0, 1}});
    return capture.str();
  }

  std::string capture_outofplace_trace(tcapi::context_handle_t<Tensor>& ctx) {
    const Tensor b = tcapi::zeros<Tensor>(ctx, {2, 2});
    Tensor out;
    const CerrCapture capture;
    tcapi::trace(ctx, b, {{0, 1}}, out);
    return capture.str();
  }

}  // namespace

int main(int argc, char* argv[]) {
  if (argc != 2) {
    return fail("expected exactly 1 mode argument ('unset', 'zero', or 'one'), got "
                + std::to_string(argc - 1));
  }

  const std::string_view mode = argv[1];
  const char* expected_env = nullptr;
  int expected_level = 0;
  std::string_view expected_output;

  if (mode == "unset") {
    expected_env = nullptr;
    expected_level = 0;
    expected_output = "";
  } else if (mode == "zero") {
    expected_env = "0";
    expected_level = 0;
    expected_output = "";
  } else if (mode == "one") {
    expected_env = "1";
    expected_level = 1;
    expected_output = "trace: orig(0,1) -> curr(0,1) rank=2\n";
  } else {
    return fail("unknown mode '" + std::string(mode) + "' (expected 'unset', 'zero', or 'one')");
  }

  // Verify the raw environment before calling tcapi::trace or get_verbose_level(),
  // so a CTest property mistake cannot silently alias 'zero' to 'unset'.
  const char* actual_env = std::getenv("TCAPI_VERBOSE");
  if (expected_env == nullptr) {
    if (actual_env != nullptr) {
      return fail("expected TCAPI_VERBOSE to be unset, got '" + std::string(actual_env) + "'");
    }
  } else {
    if (actual_env == nullptr || std::string_view(actual_env) != expected_env) {
      return fail(
          "expected TCAPI_VERBOSE='" + std::string(expected_env) + "', got "
          + (actual_env == nullptr ? std::string("<unset>") : "'" + std::string(actual_env) + "'"));
    }
  }

  ScopedContext ctx;

  // Call trace before get_verbose_level() so trace itself triggers the initial
  // read-once cache initialization via tcapi::debug::is_verbose(1).
  const std::string inplace_out = capture_inplace_trace(ctx.handle);
  if (inplace_out != expected_output) {
    return fail("in-place trace stderr mismatch: expected '" + std::string(expected_output)
                + "', got '" + inplace_out + "'");
  }

  const std::string outofplace_out = capture_outofplace_trace(ctx.handle);
  if (outofplace_out != expected_output) {
    return fail("out-of-place trace stderr mismatch: expected '" + std::string(expected_output)
                + "', got '" + outofplace_out + "'");
  }

  const int actual_level = tcapi::debug::get_verbose_level();
  if (actual_level != expected_level) {
    return fail("expected get_verbose_level() == " + std::to_string(expected_level) + ", got "
                + std::to_string(actual_level));
  }

#if defined(__unix__) || defined(__APPLE__)
  // Flip TCAPI_VERBOSE in-process after trace initialized the cache and verify
  // both get_verbose_level() and subsequent trace calls keep the cached level.
  const char* flipped_env = (expected_level == 0) ? "1" : "0";
  if (::setenv("TCAPI_VERBOSE", flipped_env, 1) != 0) {
    return fail("setenv failed");
  }

  const int level_after_setenv = tcapi::debug::get_verbose_level();
  if (level_after_setenv != expected_level) {
    return fail("expected cached get_verbose_level() == " + std::to_string(expected_level)
                + " after setenv, got " + std::to_string(level_after_setenv));
  }

  const std::string post_setenv_out = capture_inplace_trace(ctx.handle);
  if (post_setenv_out != expected_output) {
    return fail("expected cached trace stderr after setenv: expected '"
                + std::string(expected_output) + "', got '" + post_setenv_out + "'");
  }
#endif

  return 0;
}
