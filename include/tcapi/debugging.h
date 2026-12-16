#pragma once

#include <chrono>
#include <string>

namespace tcapi::detail {

  /**
   * @brief Read a TCAPI_VERBOSE value as a verbose level, as debug::get_verbose_level does
   *
   * @param value The variable's value, or null when it is unset
   * @return int The leading base-10 integer of `value`, after any whitespace, clamped to [0, 2];
   * 0 when `value` is null or has no such integer. A value beyond the range of long clamps like
   * any other.
   */
  int parse_verbose_level(const char* value);

}  // namespace tcapi::detail

namespace tcapi::debug {

  /**
   * @brief Get the cached TCAPI_VERBOSE level read from the environment
   *
   * Reads TCAPI_VERBOSE once on the first call that reaches this function
   * (including via is_verbose()) and caches the parsed level for the lifetime
   * of the process; later in-process environment changes are not observed.
   *
   * @return int Verbose level: 0 = no output, 1 = function calls, 2 = timing info
   */
  int get_verbose_level();

  /**
   * @brief Check if verbose output is enabled at or above `level`
   *
   * Uses the cached level from get_verbose_level().
   *
   * @param level Minimum level required for output
   * @return bool True if verbose output should be shown
   */
  bool is_verbose(int level = 1);

  /**
   * @brief Print function entry information
   *
   * @param function_name Name of the function being called
   * @param tensor_info Optional tensor information string
   */
  void print_function_entry(const std::string& function_name, const std::string& tensor_info = "");

  /**
   * @brief RAII timer for measuring function execution time
   *
   * Not copyable or movable: each Timer reports at most once, when the scope it times ends.
   */
  class Timer {
  public:
    explicit Timer(std::string name);
    Timer(const Timer&) = delete;
    Timer& operator=(const Timer&) = delete;
    Timer(Timer&&) = delete;
    Timer& operator=(Timer&&) = delete;
    ~Timer();

  private:
    std::string name_;
    std::chrono::high_resolution_clock::time_point start_time_;
  };

#define TCAPI_DETAIL_CONCAT_IMPL(a, b) a##b
// NOLINTNEXTLINE(cppcoreguidelines-macro-usage): macro-expands a and b, such as __LINE__, before TCAPI_DETAIL_CONCAT_IMPL pastes them
#define TCAPI_DETAIL_CONCAT(a, b) TCAPI_DETAIL_CONCAT_IMPL(a, b)

/**
 * @brief Macro that prints a function-entry line when TCAPI_VERBOSE >= 1 and times the rest of the
 * enclosing block, printing the time when TCAPI_VERBOSE >= 2
 *
 * Each invocation declares its own Timer, which lives until the end of the enclosing block. The
 * Timer variable's name is built from the invocation's line, and a statement after the declaration
 * names the variable again. Two rules follow:
 * - No two invocations of this macro or TCAPI_TIME_FUNCTION_WITH_INFO may be on the same line,
 *   where invocations written in another macro's definition all count as on the line that macro
 *   is invoked on. Invocations on separate lines may share a block or nest, and so may
 *   invocations on separate lines of one macro argument, which Clang and GCC number by those
 *   lines.
 * - An invocation must be a statement of a block. As the unbraced body of an if, else, for or
 *   while it does not compile. Breaking the first rule as well can hide that error, and the
 *   invocation then misbehaves.
 */
// Both macros initialize the Timer from a Timer prvalue, so that name is always read as a
// constructor argument, even std::string() or a braced list, never as part of a declarator, and a
// comma that name expands to stays inside parentheses, where a macro that the invocation is an
// argument of does not split it. TCAPI_TIME_FUNCTION repeats the body instead of passing name on to
// TCAPI_TIME_FUNCTION_WITH_INFO, because passing it on would split such a comma or, parenthesized,
// reject a braced list.
// NOLINTNEXTLINE(cppcoreguidelines-macro-usage): declares a Timer in the caller's scope
#define TCAPI_TIME_FUNCTION(name)                                                              \
  tcapi::debug::Timer TCAPI_DETAIL_CONCAT(tcapi_timer_, __LINE__) = tcapi::debug::Timer(name); \
  static_cast<void>(TCAPI_DETAIL_CONCAT(tcapi_timer_, __LINE__));                              \
  if (tcapi::debug::is_verbose(1)) {                                                           \
    tcapi::debug::print_function_entry(name);                                                  \
  }

/**
 * @brief TCAPI_TIME_FUNCTION with tensor information appended to the function-entry line, as
 * " - <info>", when that information is not empty
 *
 * Each invocation declares its own Timer, as TCAPI_TIME_FUNCTION does, and follows the two rules
 * TCAPI_TIME_FUNCTION's comment states: no two invocations on one line, and each a statement of a
 * block.
 */
// NOLINTNEXTLINE(cppcoreguidelines-macro-usage): declares a Timer in the caller's scope
#define TCAPI_TIME_FUNCTION_WITH_INFO(name, info)                                              \
  tcapi::debug::Timer TCAPI_DETAIL_CONCAT(tcapi_timer_, __LINE__) = tcapi::debug::Timer(name); \
  static_cast<void>(TCAPI_DETAIL_CONCAT(tcapi_timer_, __LINE__));                              \
  if (tcapi::debug::is_verbose(1)) {                                                           \
    tcapi::debug::print_function_entry(name, info);                                            \
  }

}  // namespace tcapi::debug
