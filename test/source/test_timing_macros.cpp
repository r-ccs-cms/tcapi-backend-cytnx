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

  // Two invocations on separate lines of one block, and one in a nested block.
  void timed_blocks() {
    TCAPI_TIME_FUNCTION("first");
    TCAPI_TIME_FUNCTION_WITH_INFO("second", "info");
    {
      TCAPI_TIME_FUNCTION("nested");
    }
  }

  std::vector<std::string> lines_of(const std::string& text) {
    std::vector<std::string> lines;
    std::istringstream stream(text);
    for (std::string line; std::getline(stream, line);) {
      lines.push_back(line);
    }
    return lines;
  }

  // Whether `line` is "[TCAPI] <name> took <number> ms".
  bool is_timing_line(std::string_view line, std::string_view name) {
    const std::string prefix = "[TCAPI] " + std::string(name) + " took ";
    constexpr std::string_view suffix = " ms";
    if (line.size() <= prefix.size() + suffix.size() || !line.starts_with(prefix)
        || !line.ends_with(suffix)) {
      return false;
    }
    const std::string_view number
        = line.substr(prefix.size(), line.size() - prefix.size() - suffix.size());
    return number.find_first_not_of("0123456789.") == std::string_view::npos;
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

  std::string output;
  {
    const CoutCapture capture;
    timed_blocks();
    output = capture.str();
  }

  const std::vector<std::string> entry_lines
      = {"[TCAPI] first", "[TCAPI] second - info", "[TCAPI] nested"};
  const std::vector<std::string> lines = lines_of(output);

  if (level == "0") {
    return output.empty() ? 0 : fail("expected no output at level 0", output);
  }
  if (level == "1") {
    return lines == entry_lines ? 0 : fail("expected the three entry lines at level 1", output);
  }
  if (level == "2") {
    // Each Timer reports when its block ends: the nested one first, then the outer ones in
    // reverse order of declaration.
    const std::vector<std::string_view> timed_names = {"nested", "second", "first"};
    if (lines.size() != entry_lines.size() + timed_names.size()) {
      return fail("expected three entry lines and three timing lines at level 2", output);
    }
    for (std::size_t i = 0; i < entry_lines.size(); ++i) {
      if (lines[i] != entry_lines[i]) {
        return fail("entry line " + std::to_string(i) + " differs at level 2", output);
      }
    }
    for (std::size_t i = 0; i < timed_names.size(); ++i) {
      if (!is_timing_line(lines[entry_lines.size() + i], timed_names[i])) {
        return fail("expected a timing line for '" + std::string(timed_names[i]) + "'", output);
      }
    }
    return 0;
  }
  std::cerr << "test_timing_macros: unknown level '" << level << "'\n";
  return 1;
}
