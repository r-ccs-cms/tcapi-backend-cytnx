#include <doctest/doctest.h>
#include <tcapi/tcapi.h>

#include <cerrno>
#include <complex>
#include <string>
#include <type_traits>
#include <vector>

TEST_CASE("TCAPI_VERBOSE Environment Variable Support") {
  using namespace tcapi::debug;

  SUBCASE("Default verbose level (no environment variable)") {
    CHECK(get_verbose_level() >= 0);
    CHECK(get_verbose_level() <= 2);
  }

  SUBCASE("Verbose level functions") {
    int level = get_verbose_level();

    CHECK(is_verbose(0) == (level >= 0));
    CHECK(is_verbose(1) == (level >= 1));
    CHECK(is_verbose(2) == (level >= 2));
    CHECK(is_verbose(3) == false);
  }

  SUBCASE("Parsing a TCAPI_VERBOSE value") {
    CHECK(tcapi::detail::parse_verbose_level(nullptr) == 0);
    CHECK(tcapi::detail::parse_verbose_level("0") == 0);
    CHECK(tcapi::detail::parse_verbose_level("1") == 1);
    CHECK(tcapi::detail::parse_verbose_level("2") == 2);
    CHECK(tcapi::detail::parse_verbose_level(" 2x") == 2);
    CHECK(tcapi::detail::parse_verbose_level("") == 0);
    CHECK(tcapi::detail::parse_verbose_level("verbose") == 0);
    CHECK(tcapi::detail::parse_verbose_level("7") == 2);
    CHECK(tcapi::detail::parse_verbose_level("-3") == 0);
    // Past the range of a 32-bit int, then of a 64-bit long.
    CHECK(tcapi::detail::parse_verbose_level("4294967297") == 2);
    CHECK(tcapi::detail::parse_verbose_level("99999999999999999999999") == 2);
    CHECK(tcapi::detail::parse_verbose_level("-99999999999999999999999") == 0);
    // A value beyond the range of long leaves errno as it was.
    errno = EDOM;
    CHECK(tcapi::detail::parse_verbose_level("99999999999999999999999") == 2);
    CHECK(errno == EDOM);
  }

  SUBCASE("Timer functionality") {
    CHECK_NOTHROW({ Timer t("test_timer"); });
    // Each Timer reports at most once, when its scope ends, so none is copied or moved.
    static_assert(!std::is_copy_constructible_v<Timer>);
    static_assert(!std::is_copy_assignable_v<Timer>);
    static_assert(!std::is_move_constructible_v<Timer>);
    static_assert(!std::is_move_assignable_v<Timer>);
  }

  SUBCASE("Timing macros on separate lines of one block") {
    // Each invocation declares its own Timer, so the two macros can share a block and a nested
    // block can invoke one again.
    CHECK_NOTHROW({
      TCAPI_TIME_FUNCTION("first");
      TCAPI_TIME_FUNCTION_WITH_INFO("second", std::string("info"));
      {
        TCAPI_TIME_FUNCTION("nested");
      }
    });
  }

  SUBCASE("Timing macros with a name that expands to a comma, inside a macro argument") {
    // The comma stays inside parentheses, so the macro that CHECK_NOTHROW_MESSAGE passes its
    // expanded first argument on to still sees two arguments.
#define UTILITIES_TESTS_COMMA_NAME std::string{"comma", 5}
    CHECK_NOTHROW_MESSAGE(
        {
          TCAPI_TIME_FUNCTION(UTILITIES_TESTS_COMMA_NAME);
          TCAPI_TIME_FUNCTION_WITH_INFO(UTILITIES_TESTS_COMMA_NAME, "info");
        },
        "timing macros");
#undef UTILITIES_TESTS_COMMA_NAME
  }

  SUBCASE("Function entry logging") {
    CHECK_NOTHROW(print_function_entry("test_function"));
    CHECK_NOTHROW(print_function_entry("test_function", "additional_info"));
  }
}

TEST_CASE("Integration with TCAPI_VERBOSE") {
  using Ten = tcapi::CytnxTensor<cytnx::cytnx_complex128>;
  using namespace tcapi;

  context_handle_t<Ten> ctx;
  create_context(ctx);

  SUBCASE("Verbose instrumentation in miscellaneous functions") {
    Ten a = eye<Ten>(ctx, 2);

    CHECK_NOTHROW(show(ctx, a));

    Ten b = eye<Ten>(ctx, 2);
    CHECK(close(ctx, a, b, 1e-10));

    Ten c;
    context_handle_t<Ten> ctx2;
    create_context(ctx2);
    CHECK_NOTHROW(convert(ctx, a, ctx2, c));

    std::vector<std::complex<double>> container(4);
    auto row_major_map
        = [](const elem_coors_t<Ten>& coors) -> std::ptrdiff_t { return coors[0] * 2 + coors[1]; };
    CHECK_NOTHROW(to_range(ctx, a, container.begin(), row_major_map));

    destroy_context(ctx2);
  }

  destroy_context(ctx);
}
