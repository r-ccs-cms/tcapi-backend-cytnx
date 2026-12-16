// Process-isolated test of what TCAPI_TIME_FUNCTION and TCAPI_TIME_FUNCTION_WITH_INFO print on
// std::cout under TCAPI_VERBOSE "0", "1" and "2". The level is read once per process, so each level
// runs as its own test; the argument names the level the environment sets.

#include <tcapi/debugging.h>

#include <cstddef>
#include <iostream>
#include <sstream>
#include <streambuf>
#include <string>
#include <string_view>
#include <vector>

namespace {

  // Collects what is written to std::cout while it is in scope.
  class CoutCapture {
  public:
    CoutCapture() : previous_(std::cout.rdbuf(captured_.rdbuf())) {}
    CoutCapture(const CoutCapture&) = delete;
    CoutCapture& operator=(const CoutCapture&) = delete;
    CoutCapture(CoutCapture&&) = delete;
    CoutCapture& operator=(CoutCapture&&) = delete;
    ~CoutCapture() { std::cout.rdbuf(previous_); }
    std::string str() const { return captured_.str(); }

  private:
    std::ostringstream captured_;
    std::streambuf* previous_;
  };

  // Invocations on separate lines of one block, one with empty information, and one in a nested
  // block.
  void timed_blocks() {
    TCAPI_TIME_FUNCTION("first");
    TCAPI_TIME_FUNCTION_WITH_INFO("second", "info");
    TCAPI_TIME_FUNCTION_WITH_INFO("third", "");
    {
      TCAPI_TIME_FUNCTION("nested");
    }
  }

// A name whose expansion holds a comma outside parentheses.
#define TIMING_MACROS_COMMA_NAME std::string{"comma", 5}

  // Names that are not plain literals: one that would otherwise declare a function, a braced list,
  // and one that expands to a comma outside parentheses, each given to both macros.
  void name_forms() {
    TCAPI_TIME_FUNCTION(std::string());
    TCAPI_TIME_FUNCTION_WITH_INFO(std::string(), "info");
    TCAPI_TIME_FUNCTION({"braced"});
    TCAPI_TIME_FUNCTION_WITH_INFO({"braced"}, "info");
    TCAPI_TIME_FUNCTION(TIMING_MACROS_COMMA_NAME);
    TCAPI_TIME_FUNCTION_WITH_INFO(TIMING_MACROS_COMMA_NAME, "info");
  }

  struct Case {
    std::string label;
    void (*run)();
    std::vector<std::string> entry_lines;
    // In the order the Timers report: each when its block ends, so the innermost and the latest
    // declared first.
    std::vector<std::string_view> timed_names;
  };

  std::vector<std::string> lines_of(const std::string& text) {
    std::vector<std::string> lines;
    std::istringstream stream(text);
    for (std::string line; std::getline(stream, line);) {
      lines.push_back(line);
    }
    return lines;
  }

  // Whether `line` is "[TCAPI] <name> took <time> ms", <time> being a non-empty run of digits and
  // points, after a minus sign or not: the Timer's clock may be one the system can set back.
  bool is_timing_line(std::string_view line, std::string_view name) {
    const std::string prefix = "[TCAPI] " + std::string(name) + " took ";
    constexpr std::string_view suffix = " ms";
    if (line.size() <= prefix.size() + suffix.size() || !line.starts_with(prefix)
        || !line.ends_with(suffix)) {
      return false;
    }
    std::string_view number
        = line.substr(prefix.size(), line.size() - prefix.size() - suffix.size());
    if (number.starts_with('-')) {
      number.remove_prefix(1);
    }
    return !number.empty() && number.find_first_not_of("0123456789.") == std::string_view::npos;
  }

  int fail(const std::string& message, const std::string& output) {
    std::cerr << "test_timing_macros: " << message << "; output was:\n" << output;
    return 1;
  }

}  // namespace

int main(int argc, char* argv[]) {
  if (argc != 2) {
    std::cerr << "test_timing_macros: expected 1 argument, the level '0', '1' or '2'\n";
    return 1;
  }
  const std::string_view level = argv[1];
  if (level != "0" && level != "1" && level != "2") {
    std::cerr << "test_timing_macros: unknown level '" << level << "'\n";
    return 1;
  }

  const std::vector<Case> cases = {
      {"timed_blocks",
       timed_blocks,
       {"[TCAPI] first", "[TCAPI] second - info", "[TCAPI] third", "[TCAPI] nested"},
       {"nested", "third", "second", "first"}},
      {"name_forms",
       name_forms,
       {"[TCAPI] ", "[TCAPI]  - info", "[TCAPI] braced", "[TCAPI] braced - info", "[TCAPI] comma",
        "[TCAPI] comma - info"},
       {"comma", "comma", "braced", "braced", "", ""}},
  };

  for (const Case& c : cases) {
    std::string output;
    {
      const CoutCapture capture;
      c.run();
      output = capture.str();
    }
    const std::vector<std::string> lines = lines_of(output);

    if (level == "0") {
      if (!output.empty()) {
        return fail(c.label + ": expected no output at level 0", output);
      }
      continue;
    }
    if (level == "1") {
      if (lines != c.entry_lines) {
        return fail(c.label + ": expected only the entry lines at level 1", output);
      }
      continue;
    }
    if (lines.size() != c.entry_lines.size() + c.timed_names.size()) {
      return fail(c.label + ": expected the entry lines and one timing line per Timer at level 2",
                  output);
    }
    for (std::size_t i = 0; i < c.entry_lines.size(); ++i) {
      if (lines[i] != c.entry_lines[i]) {
        return fail(c.label + ": entry line " + std::to_string(i) + " differs at level 2", output);
      }
    }
    for (std::size_t i = 0; i < c.timed_names.size(); ++i) {
      if (!is_timing_line(lines[c.entry_lines.size() + i], c.timed_names[i])) {
        return fail(
            c.label + ": expected a timing line for '" + std::string(c.timed_names[i]) + "'",
            output);
      }
    }
  }
  return 0;
}
