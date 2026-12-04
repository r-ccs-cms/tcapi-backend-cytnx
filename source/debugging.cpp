#include "tcapi/debugging.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <ratio>
#include <string>
#include <utility>

namespace tcapi::debug {

  int get_verbose_level() {
    static int verbose_level = -1;  // Cache the result

    if (verbose_level == -1) {
      const char* env_var = std::getenv("TCAPI_VERBOSE");
      if (env_var) {
        // strtol, as atoi did, reads a leading integer and gives 0 when there is none; unlike
        // atoi, it saturates instead of overflowing on a value out of range.
        const long parsed = std::strtol(env_var, nullptr, 10);
        // Clamp to valid range [0, 2]
        verbose_level = static_cast<int>(std::clamp(parsed, 0L, 2L));
      } else {
        verbose_level = 0;  // Default: no verbose output
      }
    }

    return verbose_level;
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
    // Flushed, as std::endl did, so that the trace is out before a later crash.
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
