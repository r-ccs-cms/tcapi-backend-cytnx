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

/**
 * @brief Macro for automatic function timing when TCAPI_VERBOSE >= 2
 */
// NOLINTNEXTLINE(cppcoreguidelines-macro-usage): declares a Timer in the caller's scope
#define TCAPI_TIME_FUNCTION(name)             \
  tcapi::debug::Timer timer(name);            \
  if (tcapi::debug::is_verbose(1)) {          \
    tcapi::debug::print_function_entry(name); \
  }

/**
 * @brief Macro for timing with tensor information
 */
// NOLINTNEXTLINE(cppcoreguidelines-macro-usage): declares a Timer in the caller's scope
#define TCAPI_TIME_FUNCTION_WITH_INFO(name, info)   \
  tcapi::debug::Timer timer(name);                  \
  if (tcapi::debug::is_verbose(1)) {                \
    tcapi::debug::print_function_entry(name, info); \
  }

}  // namespace tcapi::debug
