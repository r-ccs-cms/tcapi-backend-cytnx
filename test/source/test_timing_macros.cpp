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
#include <utility>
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

  // Invocations on separate lines of one block, one with empty information, one in a nested block,
  // and one after that block, so the nested Timer reports when its own block ends, before the
  // function does.
  void timed_blocks() {
    TCAPI_TIME_FUNCTION("first");
    TCAPI_TIME_FUNCTION_WITH_INFO("second", "info");
    TCAPI_TIME_FUNCTION_WITH_INFO("third", "");
    {
      TCAPI_TIME_FUNCTION("nested");
    }
    TCAPI_TIME_FUNCTION("after");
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

  // One line of expected output: an entry line, compared whole, or the timing line of the Timer
  // with the given name, whose time varies.
  struct Expected {
    bool timing;
    std::string text;
  };

  Expected entry(std::string line) { return {false, std::move(line)}; }
  Expected timing(std::string name) { return {true, std::move(name)}; }

  struct Case {
    std::string label;
    void (*run)();
    // The output at level 2; level 1 prints the entry lines alone, level 0 nothing.
    std::vector<Expected> expected;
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
       {entry("[TCAPI] first"), entry("[TCAPI] second - info"), entry("[TCAPI] third"),
        entry("[TCAPI] nested"), timing("nested"), entry("[TCAPI] after"), timing("after"),
        timing("third"), timing("second"), timing("first")}},
      {"name_forms",
       name_forms,
       {entry("[TCAPI] "), entry("[TCAPI]  - info"), entry("[TCAPI] braced"),
        entry("[TCAPI] braced - info"), entry("[TCAPI] comma"), entry("[TCAPI] comma - info"),
        timing("comma"), timing("comma"), timing("braced"), timing("braced"), timing(""),
        timing("")}},
  };

  for (const Case& c : cases) {
    std::string output;
    {
      const CoutCapture capture;
      c.run();
      output = capture.str();
    }
    const std::vector<std::string> lines = lines_of(output);

    std::vector<Expected> expected;
    if (level != "0") {
      for (const Expected& e : c.expected) {
        if (level == "2" || !e.timing) {
          expected.push_back(e);
        }
      }
    }
    if (lines.size() != expected.size()) {
      return fail(c.label + ": expected " + std::to_string(expected.size()) + " lines at level "
                      + std::string(level),
                  output);
    }
    for (std::size_t i = 0; i < expected.size(); ++i) {
      const bool matches = expected[i].timing ? is_timing_line(lines[i], expected[i].text)
                                              : lines[i] == expected[i].text;
      if (!matches) {
        return fail(
            c.label + ": line " + std::to_string(i) + " differs at level " + std::string(level),
            output);
      }
    }
  }
  return 0;
}
