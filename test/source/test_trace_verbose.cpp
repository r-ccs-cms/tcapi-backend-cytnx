// Process-isolated regression test for tcapi::trace verbose logging under
// TCAPI_VERBOSE (unset, "0", "abc", "1", and "2"), covering both in-place and
// out-of-place overloads and the read-once process caching contract of
// tcapi::debug::get_verbose_level().

#include <tcapi/tcapi.h>

#include <array>
#include <cstdlib>
#include <cytnx.hpp>
#include <iostream>
#include <string>
#include <string_view>

#if defined(__unix__) || defined(__APPLE__)
#  include <stdlib.h>
#endif

#include <tcapict/fixture.h>

#include "cerr_capture.h"

using tcapi_test::CerrCapture;

namespace {

  using Tensor = tcapi::CytnxTensor<cytnx::cytnx_double>;

  struct ModeSpec {
    std::string_view mode;
    const char* expected_env;
    int expected_level;
    std::string_view expected_output;
  };

  constexpr std::string_view kTraceLine = "trace: orig(0,1) -> curr(0,1) rank=2\n";
  constexpr std::string_view kModes = "'unset', 'zero', 'text', 'one', or 'two'";
  constexpr std::array<ModeSpec, 5> kModeSpecs{{
      {"unset", nullptr, 0, ""},
      {"zero", "0", 0, ""},
      {"text", "abc", 0, ""},
      {"one", "1", 1, kTraceLine},
      {"two", "2", 2, kTraceLine},
  }};

  const ModeSpec* find_mode(std::string_view mode) {
    for (const auto& spec : kModeSpecs) {
      if (spec.mode == mode) {
        return &spec;
      }
    }
    return nullptr;
  }

  int fail(std::string_view message) {
    std::cerr << "test_trace_verbose: " << message << '\n';
    return 1;
  }

  bool check_stderr(std::string_view label, std::string_view actual, std::string_view expected) {
    if (actual != expected) {
      fail(std::string(label) + ": expected '" + std::string(expected) + "', got '"
           + std::string(actual) + "'");
      return false;
    }
    return true;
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
    return fail("expected exactly 1 mode argument (" + std::string(kModes) + "), got "
                + std::to_string(argc - 1));
  }

  const std::string_view mode = argv[1];
  const ModeSpec* spec = find_mode(mode);
  if (spec == nullptr) {
    return fail("unknown mode '" + std::string(mode) + "' (expected " + std::string(kModes) + ")");
  }

  // Verify the raw environment before calling tcapi::trace or get_verbose_level(),
  // so a CTest property mistake cannot silently alias 'zero' to 'unset'.
  const char* actual_env = std::getenv("TCAPI_VERBOSE");
  if (spec->expected_env == nullptr) {
    if (actual_env != nullptr) {
      return fail("expected TCAPI_VERBOSE to be unset, got '" + std::string(actual_env) + "'");
    }
  } else {
    if (actual_env == nullptr || std::string_view(actual_env) != spec->expected_env) {
      return fail(
          "expected TCAPI_VERBOSE='" + std::string(spec->expected_env) + "', got "
          + (actual_env == nullptr ? std::string("<unset>") : "'" + std::string(actual_env) + "'"));
    }
  }

  tcapict::tcapi_test_fixture<Tensor> fixture;

  // Call trace before get_verbose_level() so trace itself triggers the initial
  // read-once cache initialization via tcapi::debug::is_verbose(1).
  if (!check_stderr("in-place trace stderr mismatch", capture_inplace_trace(fixture.ctx),
                    spec->expected_output)) {
    return 1;
  }

  if (!check_stderr("out-of-place trace stderr mismatch", capture_outofplace_trace(fixture.ctx),
                    spec->expected_output)) {
    return 1;
  }

  const int actual_level = tcapi::debug::get_verbose_level();
  if (actual_level != spec->expected_level) {
    return fail("expected get_verbose_level() == " + std::to_string(spec->expected_level) + ", got "
                + std::to_string(actual_level));
  }

#if defined(__unix__) || defined(__APPLE__)
  // Flip TCAPI_VERBOSE in-process after trace initialized the cache and verify
  // both get_verbose_level() and subsequent trace calls keep the cached level.
  const char* flipped_env = (spec->expected_level == 0) ? "1" : "0";
  if (::setenv("TCAPI_VERBOSE", flipped_env, 1) != 0) {
    return fail("setenv failed");
  }

  const int level_after_setenv = tcapi::debug::get_verbose_level();
  if (level_after_setenv != spec->expected_level) {
    return fail("expected cached get_verbose_level() == " + std::to_string(spec->expected_level)
                + " after setenv, got " + std::to_string(level_after_setenv));
  }

  if (!check_stderr("cached trace stderr mismatch after setenv", capture_inplace_trace(fixture.ctx),
                    spec->expected_output)) {
    return 1;
  }
#endif

  return 0;
}
