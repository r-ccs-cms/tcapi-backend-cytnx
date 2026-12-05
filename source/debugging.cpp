#include "tcapi/debugging.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <ratio>
#include <string>
#include <utility>

namespace tcapi::detail {

  int parse_verbose_level(const char* value) {
    if (value == nullptr) {
      return 0;
    }
    // strtol returns 0 when there is no integer to read, and LONG_MAX or LONG_MIN for one beyond
    // the range of long, for which it also sets errno to ERANGE. The caller's errno is restored,
    // since this runs inside whichever TCAPI call first reads the level.
    const int saved_errno = errno;
    const long parsed = std::strtol(value, nullptr, 10);
    errno = saved_errno;
    return static_cast<int>(std::clamp(parsed, 0L, 2L));
  }

}  // namespace tcapi::detail

namespace tcapi::debug {

  int get_verbose_level() {
    // Read once, on the first call; the initialization of a static local is thread-safe.
    static const int kVerboseLevel = detail::parse_verbose_level(std::getenv("TCAPI_VERBOSE"));
    return kVerboseLevel;
  }

  bool is_verbose(int level) { return get_verbose_level() >= level; }

  void print_function_entry(const std::string& function_name, const std::string& tensor_info) {
    if (!is_verbose(1)) {
      return;
    }

    std::cout << "[TCAPI] " << function_name;
    if (!tensor_info.empty()) {
      std::cout << " - " << tensor_info;
    }
    // Flushed, so that the trace is out before a later crash.
    std::cout << '\n' << std::flush;
  }

  Timer::Timer(std::string name)
      : name_(std::move(name)), start_time_(std::chrono::high_resolution_clock::now()) {}

  Timer::~Timer() {
    if (is_verbose(2)) {
      auto end_time = std::chrono::high_resolution_clock::now();
      const std::chrono::duration<double, std::milli> duration
          = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time_);

      std::cout << "[TCAPI] " << name_ << " took " << std::fixed << std::setprecision(3)
                << duration.count() << " ms" << '\n'
                << std::flush;
    }
  }

}  // namespace tcapi::debug
