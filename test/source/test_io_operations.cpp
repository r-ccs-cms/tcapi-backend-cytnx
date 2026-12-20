#include <doctest/doctest.h>
#include <tcapi/tcapi.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <cytnx.hpp>
#include <exception>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <ios>
#include <iterator>
#include <new>
#include <random>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <system_error>
#include <utility>

#if defined(__unix__) || defined(__APPLE__)
#  include <stdlib.h>
#  include <sys/resource.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

#include <tcapict/fixture.h>

#include "cerr_capture.h"
#include "message_check.h"
#include "sample_tensor.h"

using tcapi_test::CerrCapture;
using tcapi_test::check_contains;
using tcapi_test::check_real_sample;
using tcapi_test::make_sample;
using tcapi_test::thrown_message;

TEST_CASE("tcapi::save file creation verification") {
  tcapi::context_handle_t<tcapi::CytnxTensor<cytnx::cytnx_complex128>> ctx;
  tcapi::create_context(ctx);

  SUBCASE("Save creates file on disk") {
    auto tensor = tcapi::eye<tcapi::CytnxTensor<cytnx::cytnx_complex128>>(ctx, 2);

    std::string filepath = "/tmp/claude/test_tensor.cytnx";
    CHECK_NOTHROW(tcapi::save(ctx, tensor, filepath));
    CHECK(std::filesystem::exists(filepath));
  }

  tcapi::destroy_context(ctx);
}

TEST_CASE("tcapi::load error handling") {
  tcapi::context_handle_t<tcapi::CytnxTensor<cytnx::cytnx_complex128>> ctx;
  tcapi::create_context(ctx);

  SUBCASE("Load nonexistent file throws with message") {
    std::string filepath = "/tmp/claude/nonexistent_tensor.cytnx";
    CHECK_THROWS_WITH(tcapi::load<tcapi::CytnxTensor<cytnx::cytnx_complex128>>(ctx, filepath),
                      doctest::Contains("could not find file"));
  }

  tcapi::destroy_context(ctx);
}

// Cytnx fails to write a default-constructed tensor only after the target file
// has been opened and truncated, so tcapi::save rejects one before opening
// anything.
TEST_CASE("tcapi::save rejects a default-constructed tensor") {
  using Tensor = tcapi::CytnxTensor<cytnx::cytnx_double>;
  tcapi::context_handle_t<Tensor> ctx;
  tcapi::create_context(ctx);
  const Tensor empty;

  SUBCASE("to a path, leaving an existing file intact") {
    const auto path
        = (std::filesystem::temp_directory_path() / "tcapi_test_save_default_constructed.cytn")
              .string();
    tcapi::save(ctx, make_sample<Tensor>(ctx), path);

    CHECK_THROWS_WITH_AS(tcapi::save(ctx, empty, path), doctest::Contains("default-constructed"),
                         std::runtime_error);

    const Tensor loaded = tcapi::load<Tensor>(ctx, path);
    check_real_sample(ctx, loaded);
    std::filesystem::remove(path);
  }

  SUBCASE("to an output stream, writing nothing") {
    std::ostringstream out;
    CHECK_THROWS_WITH_AS(tcapi::save(ctx, empty, out), doctest::Contains("default-constructed"),
                         std::runtime_error);
    CHECK(out.str().empty());
  }

  tcapi::destroy_context(ctx);
}

namespace {

  using SaveTensor = tcapi::CytnxTensor<cytnx::cytnx_double>;

  // A fresh, empty directory under the system temporary directory, removed
  // with everything in it when the guard goes out of scope. Its name is `stem`
  // followed by a tag that a per-process counter keeps distinct within this
  // process and std::random_device and the clock make unlikely to recur in
  // another, so that test runs sharing the temporary directory do not remove
  // each other's files. Should the name be taken all the same, the constructor
  // throws, so a guard never removes a directory it did not create.
  class ScratchDir {
  public:
    explicit ScratchDir(const std::string& stem)
        : path_(std::filesystem::temp_directory_path() / (stem + "_" + unique_tag())) {
      if (!std::filesystem::create_directories(path_)) {
        throw std::runtime_error("scratch directory already exists: " + path_.string());
      }
    }
    ScratchDir(const ScratchDir&) = delete;
    ScratchDir& operator=(const ScratchDir&) = delete;
    ~ScratchDir() {
      std::error_code ec;
      std::filesystem::remove_all(path_, ec);
    }
    const std::filesystem::path& path() const { return path_; }

  private:
    static std::string unique_tag() {
      static std::atomic<unsigned long> counter{0};
      static const auto process_draw = std::random_device{}();
      return std::to_string(process_draw) + "_"
             + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "_"
             + std::to_string(counter++);
    }

    std::filesystem::path path_;
  };

  // Checks that `dir` holds exactly one entry, named `name`.
  void check_only_entry(const std::filesystem::path& dir, const std::string& name) {
    std::size_t count = 0;
    std::string found;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
      ++count;
      found = entry.path().filename().string();
    }
    CHECK(count == 1);
    CHECK(found == name);
  }

  std::string file_bytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  }

  void write_file(const std::filesystem::path& path, const std::string& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << bytes;
  }

  struct WriteRefused {};

  struct ReadFailed {};

  // A stream buffer that serves an initial prefix of bytes and throws
  // ReadFailed on the next read.
  class FailingInputBuffer : public std::streambuf {
  public:
    explicit FailingInputBuffer(std::string prefix) : prefix_(std::move(prefix)) {
      setg(prefix_.data(), prefix_.data(), prefix_.data() + prefix_.size());
    }

  protected:
    int_type underflow() override {
      if (gptr() < egptr()) {
        return traits_type::to_int_type(*gptr());
      }
      throw ReadFailed{};
    }

  private:
    std::string prefix_;
  };

  struct OutOfMemoryBuffer : std::streambuf {
    int_type underflow() override { throw std::bad_alloc{}; }
  };

  // A stream buffer that throws WriteRefused on every write. A stream catches
  // it and reports the failure instead, unless its exception mask holds the
  // state bit the failing operation sets.
  struct RefusingBuffer : std::streambuf {
    int_type overflow(int_type) override { throw WriteRefused{}; }
    std::streamsize xsputn(const char*, std::streamsize) override { throw WriteRefused{}; }
  };

  // A stream buffer that accepts its first `capacity` bytes and refuses the
  // rest, as a full device would.
  class LimitedBuffer : public std::streambuf {
  public:
    explicit LimitedBuffer(std::size_t capacity) : capacity_(capacity) {}
    std::size_t accepted() const { return accepted_; }

  protected:
    int_type overflow(int_type ch) override {
      if (traits_type::eq_int_type(ch, traits_type::eof())) {
        return traits_type::not_eof(ch);
      }
      if (accepted_ == capacity_) {
        return traits_type::eof();
      }
      ++accepted_;
      return ch;
    }

  private:
    std::size_t capacity_;
    std::size_t accepted_ = 0;
  };

  // A context and make_sample's tensor, for the save tests below.
  struct SaveFixture : tcapict::tcapi_test_fixture<SaveTensor> {
    const SaveTensor sample = make_sample<SaveTensor>(ctx);

    // The bytes a stream save of `sample` writes.
    std::string saved_sample() {
      std::ostringstream out;
      tcapi::save(ctx, sample, out);
      return out.str();
    }
  };

}  // namespace

// tcapi::load reads exactly the path it is given, so tcapi::save writes exactly
// that path too, whatever its extension, and no other file. The bytes written
// are Cytnx's, which tcapi::save never inspects, so one sample tensor serves
// every path.
TEST_CASE_FIXTURE(SaveFixture, "tcapi::save writes exactly the path it is given") {
  for (const std::string name : {"noext", "x.cytn", "x.ten", "a.b.cytn"}) {
    CAPTURE(name);
    const ScratchDir dir("tcapi_test_save_exact_path");
    const auto path = dir.path() / name;
    tcapi::save(ctx, sample, path);
    check_only_entry(dir.path(), name);
    SaveTensor loaded;
    REQUIRE_NOTHROW(loaded = tcapi::load<SaveTensor>(ctx, path));
    check_real_sample(ctx, loaded);
  }
}

TEST_CASE_FIXTURE(SaveFixture, "tcapi::save creates missing parents and replaces a longer file") {
  const ScratchDir dir("tcapi_test_save_parents_and_replace");

  SUBCASE("missing parent directories") {
    const auto path = dir.path() / "fresh" / "sub" / "x.ten";
    tcapi::save(ctx, sample, path);
    check_only_entry(path.parent_path(), "x.ten");
    check_real_sample(ctx, tcapi::load<SaveTensor>(ctx, path));
  }

  SUBCASE("an existing file longer than the tensor") {
    const auto path = dir.path() / "x.ten";
    const std::string longer(4096, 'z');
    write_file(path, longer);
    tcapi::save(ctx, sample, path);
    CHECK(file_bytes(path).size() < longer.size());
    check_real_sample(ctx, tcapi::load<SaveTensor>(ctx, path));
  }
}

TEST_CASE_FIXTURE(SaveFixture,
                  "tcapi::save to a path without an extension leaves <path>.cytn alone") {
  const ScratchDir dir("tcapi_test_save_leaves_cytn");
  const auto unrelated = dir.path() / "p.cytn";
  write_file(unrelated, "unrelated");

  tcapi::save(ctx, sample, dir.path() / "p");

  CHECK(file_bytes(unrelated) == "unrelated");
}

TEST_CASE_FIXTURE(SaveFixture, "tcapi::save prints nothing to std::cerr") {
  const ScratchDir dir("tcapi_test_save_no_warning");

  for (const std::string name : {"x.cytn", "noext"}) {
    CAPTURE(name);
    std::string printed;
    {
      const CerrCapture capture;
      tcapi::save(ctx, sample, dir.path() / name);
      printed = capture.str();
    }
    CHECK(printed.empty());
  }
}

TEST_CASE_FIXTURE(SaveFixture, "tcapi::save and tcapi::load round-trip through streams") {
  std::ostringstream out;
  std::string printed;
  {
    const CerrCapture capture;
    tcapi::save(ctx, sample, out);
    printed = capture.str();
  }
  CHECK(printed.empty());

  // std::istream::read sets failbit when it reaches the end, so a load that
  // used it would throw here, or leave the stream failed.
  std::istringstream in(out.str());
  in.exceptions(std::ios::failbit | std::ios::badbit);
  SaveTensor loaded;
  REQUIRE_NOTHROW(loaded = tcapi::load<SaveTensor>(ctx, in));
  check_real_sample(ctx, loaded);
  CHECK_FALSE(in.fail());
}

// A tensor larger than the block the stream save copies in reaches the stream
// whole.
TEST_CASE_FIXTURE(SaveFixture, "tcapi::save streams a tensor larger than one copy block") {
  // 20000 doubles, about 160 KB, spanning three 64 KiB blocks.
  const tcapi::elem_coors_t<SaveTensor> last = {19999};
  SaveTensor large = tcapi::zeros<SaveTensor>(ctx, {20000});
  tcapi::set_elem(ctx, large, {0}, 1.5);
  tcapi::set_elem(ctx, large, last, -2.5);

  std::ostringstream out;
  tcapi::save(ctx, large, out);
  std::istringstream in(out.str());
  const SaveTensor loaded = tcapi::load<SaveTensor>(ctx, in);

  CHECK(tcapi::shape(ctx, loaded) == tcapi::shape(ctx, large));
  CHECK(tcapi::get_elem(ctx, loaded, {0}) == 1.5);
  CHECK(tcapi::get_elem(ctx, loaded, last) == -2.5);
}

TEST_CASE_FIXTURE(SaveFixture, "tcapi::save names a path it cannot open") {
  const ScratchDir dir("tcapi_test_save_cannot_open");

  SUBCASE("a path naming a directory") {
    const auto target = dir.path() / "isdir.ten";
    std::filesystem::create_directory(target);
    const std::string message
        = thrown_message<std::runtime_error>([&] { tcapi::save(ctx, sample, target); });
    check_contains(message, {"could not open file for writing", target.string()});
  }

  SUBCASE("a path whose parent is a regular file") {
    write_file(dir.path() / "file", "not a directory");
    const auto target = dir.path() / "file" / "child.ten";
    const std::string message
        = thrown_message<std::runtime_error>([&] { tcapi::save(ctx, sample, target); });
    check_contains(message, {"failed to create directories", target.string()});
  }
}

// A saved tensor is never empty, so finding the temporary file empty when it
// is copied to the stream is reported rather than passed on as nothing.
TEST_CASE("copy_file_to_stream rejects an empty temporary file") {
  const ScratchDir dir("tcapi_test_save_empty_temporary");
  const auto path = dir.path() / "empty.cytn";
  write_file(path, "");
  std::ostringstream out;

  const std::string message
      = thrown_message<std::runtime_error>([&] { tcapi::detail::copy_file_to_stream(path, out); });
  check_contains(message, {"read nothing from the temporary file"});
  CHECK(out.str().empty());
}

// Cytnx throws while writing a default-constructed tensor; the stream is
// closed all the same, so a caller can remove the partial file, and the error
// is a std::runtime_error naming the file.
TEST_CASE("write_and_close closes its file and names it when Cytnx throws") {
  const ScratchDir dir("tcapi_test_save_write_throws");
  const auto path = dir.path() / "x.ten";
  auto out = tcapi::detail::open_for_save(path);
  const cytnx::Tensor empty;

  const std::string message = thrown_message<std::runtime_error>(
      [&] { tcapi::detail::write_and_close(empty, out, path); });
  check_contains(message, {"failed while writing", path.string()});
  CHECK_FALSE(out.is_open());
}

#if defined(__unix__) || defined(__APPLE__)

namespace {

  // Lowers the process's file size limit to `bytes` and ignores SIGXFSZ, so a
  // write past the limit fails with EFBIG instead of ending the process, and
  // restores both when it goes out of scope. The limit binds every file the
  // process writes, so no assertion may run while it is in scope.
  class FileSizeLimit {
  public:
    explicit FileSizeLimit(rlim_t bytes) {
      if (getrlimit(RLIMIT_FSIZE, &previous_limit_) != 0) {
        return;
      }
      previous_handler_ = std::signal(SIGXFSZ, SIG_IGN);
      rlimit lowered = previous_limit_;
      lowered.rlim_cur = bytes;
      active_ = setrlimit(RLIMIT_FSIZE, &lowered) == 0;
    }
    FileSizeLimit(const FileSizeLimit&) = delete;
    FileSizeLimit& operator=(const FileSizeLimit&) = delete;
    ~FileSizeLimit() {
      if (active_) {
        setrlimit(RLIMIT_FSIZE, &previous_limit_);
      }
      if (previous_handler_ != SIG_ERR) {
        std::signal(SIGXFSZ, previous_handler_);
      }
    }
    bool active() const { return active_; }

  private:
    rlimit previous_limit_{};
    void (*previous_handler_)(int) = SIG_ERR;
    bool active_ = false;
  };

  // The message of the std::runtime_error `f` throws while no file may grow
  // past 16 bytes, fewer than the header alone of a saved tensor takes.
  template <typename F> std::string message_at_size_limit(F&& f) {
    bool limited = false;
    std::string message;
    {
      const FileSizeLimit limit(16);
      limited = limit.active();
      message = thrown_message<std::runtime_error>(std::forward<F>(f));
    }
    REQUIRE(limited);
    return message;
  }

  // Points TMPDIR, the first variable std::filesystem::temp_directory_path
  // reads, at `dir` while in scope, and restores its previous value after.
  class TemporaryDirectoryOverride {
  public:
    explicit TemporaryDirectoryOverride(const std::filesystem::path& dir) {
      if (const char* previous = ::getenv("TMPDIR")) {
        had_previous_ = true;
        previous_ = previous;
      }
      ::setenv("TMPDIR", dir.c_str(), 1);
    }
    TemporaryDirectoryOverride(const TemporaryDirectoryOverride&) = delete;
    TemporaryDirectoryOverride& operator=(const TemporaryDirectoryOverride&) = delete;
    ~TemporaryDirectoryOverride() {
      if (had_previous_) {
        ::setenv("TMPDIR", previous_.c_str(), 1);
      } else {
        ::unsetenv("TMPDIR");
      }
    }

  private:
    bool had_previous_ = false;
    std::string previous_;
  };

}  // namespace

// A stream that reports a failure as the tensor is copied to it makes the save
// throw, and the temporary directory is left empty.
TEST_CASE_FIXTURE(SaveFixture, "tcapi::save reports a stream that fails") {
  const ScratchDir private_temporary("tcapi_test_save_stream_fails");
  const TemporaryDirectoryOverride redirect(private_temporary.path());

  SUBCASE("refusing every byte") {
    RefusingBuffer refusing;
    std::ostream out(&refusing);
    const std::string message
        = thrown_message<std::runtime_error>([&] { tcapi::save(ctx, sample, out); });
    check_contains(message, {"failed while streaming tensor contents"});
  }

  // Inserting a whole stream buffer reports no failure once some bytes went
  // through, so this case catches a copy that relies on that.
  SUBCASE("accepting only the first bytes") {
    LimitedBuffer limited(10);
    std::ostream out(&limited);
    const std::string message
        = thrown_message<std::runtime_error>([&] { tcapi::save(ctx, sample, out); });
    check_contains(message, {"failed while streaming tensor contents"});
    CHECK(limited.accepted() == 10);
  }

  CHECK(std::filesystem::is_empty(private_temporary.path()));
}

// When the temporary directory is not usable, the stream save fails without
// writing to the stream or touching unrelated files.
TEST_CASE_FIXTURE(SaveFixture, "tcapi::save to a stream removes nothing it did not create") {
  const ScratchDir private_temporary("tcapi_test_save_private_temporary");
  const auto blocker = private_temporary.path() / "not_a_dir";
  write_file(blocker, "keep");
  const TemporaryDirectoryOverride redirect(blocker);
  std::ostringstream out;

  const std::string message
      = thrown_message<std::runtime_error>([&] { tcapi::save(ctx, sample, out); });
  check_contains(message, {"temporary directory"});
  CHECK(out.str().empty());
  CHECK(file_bytes(blocker) == "keep");
  check_only_entry(private_temporary.path(), "not_a_dir");
}

TEST_CASE_FIXTURE(SaveFixture, "a stream needs a temporary directory it can write to") {
  const ScratchDir private_temporary("tcapi_test_unwritable_temporary");
  const TemporaryDirectoryOverride redirect(private_temporary.path());
  std::istringstream in(saved_sample());
  std::ostringstream out;
  std::filesystem::permissions(private_temporary.path(), std::filesystem::perms::owner_read
                                                             | std::filesystem::perms::owner_exec);
  if (std::ofstream(private_temporary.path() / "probe").is_open()) {
    MESSAGE("Skipping: this user can write to a write-protected directory");
    return;
  }

  const std::string from_save
      = thrown_message<std::runtime_error>([&] { tcapi::save(ctx, sample, out); });
  const std::string from_load
      = thrown_message<std::runtime_error>([&] { tcapi::load<SaveTensor>(ctx, in); });
  check_contains(from_save, {"tcapi::save failed to create temporary directory"});
  check_contains(from_load, {"tcapi::load failed to create temporary directory"});
  CHECK(out.str().empty());
}

// A save whose write fails partway reports it, naming the file, and a stream
// save removes its temporary and passes nothing on.
TEST_CASE_FIXTURE(SaveFixture, "tcapi::save names a path it could not fully write") {
  const ScratchDir dir("tcapi_test_save_write_failure");
  const ScratchDir private_temporary("tcapi_test_save_write_failure_tmp");
  const TemporaryDirectoryOverride redirect(private_temporary.path());
  const auto target = dir.path() / "x.ten";
  std::ostringstream out;

  const std::string to_path = message_at_size_limit([&] { tcapi::save(ctx, sample, target); });
  const std::string to_stream = message_at_size_limit([&] { tcapi::save(ctx, sample, out); });

  check_contains(to_path, {"failed while writing", target.string()});
  check_contains(to_stream, {"failed while writing"});
  CHECK(out.str().empty());
  CHECK(std::filesystem::is_empty(dir.path()));
  CHECK(std::filesystem::is_empty(private_temporary.path()));
}

// An exception other than cytnx::error passes through unchanged, and the file
// is closed. Writes go to a RefusingBuffer, and badbit in the exception mask
// makes std::ostream rethrow its WriteRefused rather than swallow it. The file
// buffer still holds a byte that the zero size limit keeps from being flushed,
// so the close fails, and with the mask still set would throw in place of
// WriteRefused.
TEST_CASE("write_and_close passes other exceptions through") {
  const ScratchDir dir("tcapi_test_save_write_other_exception");
  const auto path = dir.path() / "x.ten";
  const cytnx::Tensor tensor = cytnx::zeros({2}, cytnx::Type.Double);
  RefusingBuffer refusing;
  auto out = tcapi::detail::open_for_save(path);
  out << 'x';
  static_cast<std::ios&>(out).rdbuf(&refusing);
  out.exceptions(std::ios::badbit);

  bool limited = false;
  bool passed_through = false;
  {
    const FileSizeLimit limit(0);
    limited = limit.active();
    try {
      tcapi::detail::write_and_close(tensor, out, path);
    } catch (const WriteRefused&) {
      passed_through = true;
    } catch (...) {
    }
  }

  REQUIRE(limited);
  CHECK(passed_through);
  CHECK_FALSE(out.is_open());
}

TEST_CASE_FIXTURE(SaveFixture, "tcapi::load names a path that holds no tensor") {
  const ScratchDir dir("tcapi_test_load_invalid_paths");

  SUBCASE("a path that does not hold a tensor") {
    const auto path = dir.path() / "not_a_tensor.ten";
    write_file(path, "not a cytnx tensor");
    const std::string message
        = thrown_message<std::runtime_error>([&] { tcapi::load<SaveTensor>(ctx, path); });
    check_contains(message, {"failed to read", path.string()});
  }

  // An order too large for a std::vector makes it throw std::length_error,
  // which is not a cytnx::error.
  SUBCASE("a tensor whose order is corrupt") {
    const auto path = dir.path() / "corrupt.ten";
    tcapi::save(ctx, sample, path);
    std::string bytes = file_bytes(path);
    // The order follows the magic number and the format version, 4 bytes each.
    bytes.replace(8, 8, 8, '\xff');
    write_file(path, bytes);
    const std::string message
        = thrown_message<std::runtime_error>([&] { tcapi::load<SaveTensor>(ctx, path); });
    check_contains(message, {"failed to read", path.string()});
  }

  SUBCASE("a file that cannot be opened") {
    const auto path = dir.path() / "unreadable.ten";
    tcapi::save(ctx, sample, path);
    std::filesystem::permissions(path, std::filesystem::perms::none);
    if (std::ifstream(path).is_open()) {
      MESSAGE("Skipping: this user can read a file without read permission");
      return;
    }
    const std::string message
        = thrown_message<std::runtime_error>([&] { tcapi::load<SaveTensor>(ctx, path); });
    check_contains(message, {"failed to read", path.string()});
  }

  SUBCASE("a file in a directory that cannot be searched") {
    const auto parent = dir.path() / "closed";
    const auto path = parent / "x.ten";
    tcapi::save(ctx, sample, path);
    std::filesystem::permissions(parent, std::filesystem::perms::none);
    if (std::ifstream(path).is_open()) {
      MESSAGE("Skipping: this user can search a directory without permission");
      return;
    }
    const std::string message
        = thrown_message<std::runtime_error>([&] { tcapi::load<SaveTensor>(ctx, path); });
    // Restored before any check, so that ScratchDir can remove the directory.
    std::filesystem::permissions(parent, std::filesystem::perms::owner_all);
    check_contains(message, {"could not inspect file", path.string()});
  }

  SUBCASE("a directory") {
    const auto target = dir.path() / "subdir";
    std::filesystem::create_directory(target);
    const std::string message
        = thrown_message<std::runtime_error>([&] { tcapi::load<SaveTensor>(ctx, target); });
    check_contains(message, {"regular file", target.string()});
  }

  SUBCASE("a FIFO") {
    const auto fifo = dir.path() / "pipe.ten";
    REQUIRE(::mkfifo(fifo.c_str(), 0600) == 0);
    const std::string message
        = thrown_message<std::runtime_error>([&] { tcapi::load<SaveTensor>(ctx, fifo); });
    check_contains(message, {"regular file", fifo.string()});
  }
}

TEST_CASE_FIXTURE(SaveFixture, "tcapi::load from a stream reports errors and cleans up") {
  const ScratchDir private_temporary("tcapi_test_load_stream_errors");
  const TemporaryDirectoryOverride redirect(private_temporary.path());

  SUBCASE("an empty source stream") {
    std::istringstream in;
    const std::string message
        = thrown_message<std::runtime_error>([&] { tcapi::load<SaveTensor>(ctx, in); });
    check_contains(message, {"read nothing from the stream"});
  }

  SUBCASE("a source stream that fails partway") {
    FailingInputBuffer failing(saved_sample().substr(0, 16));
    std::istream in(&failing);
    const std::string message
        = thrown_message<std::runtime_error>([&] { tcapi::load<SaveTensor>(ctx, in); });
    check_contains(message, {"failed while reading from the stream"});
  }

  SUBCASE("a stream that has failed before, whatever it still holds") {
    std::istringstream in(saved_sample());
    in.setstate(std::ios::failbit);
    const std::string message
        = thrown_message<std::runtime_error>([&] { tcapi::load<SaveTensor>(ctx, in); });
    check_contains(message, {"failed while reading from the stream"});
  }

  SUBCASE("a source stream that runs out of memory") {
    OutOfMemoryBuffer exhausted;
    std::istream in(&exhausted);
    CHECK_THROWS_AS(tcapi::load<SaveTensor>(ctx, in), std::bad_alloc);
  }

  SUBCASE("a stream that does not hold a tensor") {
    std::istringstream in("not a cytnx tensor");
    const std::string message
        = thrown_message<std::runtime_error>([&] { tcapi::load<SaveTensor>(ctx, in); });
    check_contains(message, {"failed to read", "the stream"});
  }

  SUBCASE("a temporary file that fills partway") {
    std::istringstream in(saved_sample());
    const std::string message = message_at_size_limit([&] { tcapi::load<SaveTensor>(ctx, in); });
    check_contains(message, {"failed while writing to temporary file"});
  }

  CHECK(std::filesystem::is_empty(private_temporary.path()));
}

TEST_CASE_FIXTURE(SaveFixture,
                  "tcapi::save failure leaves an existing file intact and no temporary behind") {
  const ScratchDir dir("tcapi_test_save_keeps_existing");
  const auto target = dir.path() / "keep.ten";
  write_file(target, "original contents");

  const std::string message = message_at_size_limit([&] { tcapi::save(ctx, sample, target); });

  check_contains(message, {"failed while writing", target.string()});
  CHECK(file_bytes(target) == "original contents");
  check_only_entry(dir.path(), "keep.ten");
}

TEST_CASE_FIXTURE(SaveFixture, "tcapi::save through a symbolic link replaces its target") {
  const ScratchDir dir("tcapi_test_save_symlink");
  const auto real_file = dir.path() / "real.ten";
  const auto link = dir.path() / "link.ten";

  SUBCASE("a link to itself") {
    std::filesystem::create_symlink("link.ten", link);
    const std::string message
        = thrown_message<std::runtime_error>([&] { tcapi::save(ctx, sample, link); });
    check_contains(message, {"could not open file for writing", link.string()});
    check_only_entry(dir.path(), "link.ten");
    return;
  }

  // Each link's text is read from the directory that holds the link.
  SUBCASE("a chain of relative and absolute links through another directory") {
    const auto links = dir.path() / "links";
    std::filesystem::create_directory(links);
    std::filesystem::create_symlink("links/first", link);
    std::filesystem::create_symlink("../second", links / "first");
    std::filesystem::create_symlink(std::filesystem::absolute(real_file), dir.path() / "second");
    write_file(real_file, "old");

    tcapi::save(ctx, sample, link);

    CHECK(std::filesystem::is_symlink(link));
    CHECK(std::filesystem::is_symlink(links / "first"));
    CHECK(std::filesystem::is_symlink(dir.path() / "second"));
    CHECK_FALSE(std::filesystem::is_symlink(real_file));
    check_real_sample(ctx, tcapi::load<SaveTensor>(ctx, real_file));
    return;
  }

  SUBCASE("a target that exists") { write_file(real_file, "old"); }
  SUBCASE("a target that does not exist") {}

  std::filesystem::create_symlink("real.ten", link);

  tcapi::save(ctx, sample, link);

  CHECK(std::filesystem::is_symlink(link));
  CHECK(std::filesystem::read_symlink(link) == "real.ten");
  check_real_sample(ctx, tcapi::load<SaveTensor>(ctx, real_file));
  CHECK(std::distance(std::filesystem::directory_iterator(dir.path()), {}) == 2);
}

// Linux follows at most 40 links in a path and macOS 32. resolve_save_target
// looks at one link at a time, so its own limit is tested on both.
TEST_CASE("resolve_save_target follows 40 links and no more") {
  const ScratchDir dir("tcapi_test_resolve_links");
  const auto link = [&](int i) { return dir.path() / std::to_string(i); };
  for (int i = 1; i <= 41; ++i) {
    std::filesystem::create_symlink(std::to_string(i - 1), link(i));
  }

  CHECK(tcapi::detail::resolve_save_target(link(40)) == link(0));
  const std::string message
      = thrown_message<std::runtime_error>([&] { tcapi::detail::resolve_save_target(link(41)); });
  check_contains(message, {"too many levels of symbolic links", link(41).string()});
}

// Renaming a file into place needs no permission on the file it replaces, so without a check a
// write-protected file would be overwritten.
TEST_CASE_FIXTURE(SaveFixture, "tcapi::save leaves a write-protected file alone") {
  const ScratchDir dir("tcapi_test_save_protected");
  const auto target = dir.path() / "protected.ten";
  write_file(target, "original contents");
  std::filesystem::permissions(target, std::filesystem::perms::owner_read);
  if (std::ofstream(target, std::ios::app).is_open()) {
    MESSAGE("Skipping: this user can write to a write-protected file");
    return;
  }

  const std::string message
      = thrown_message<std::runtime_error>([&] { tcapi::save(ctx, sample, target); });
  check_contains(message, {"could not open file for writing", target.string()});
  CHECK(file_bytes(target) == "original contents");
  check_only_entry(dir.path(), "protected.ten");
}

// The temporary file of a path save goes into the target's directory.
TEST_CASE_FIXTURE(SaveFixture, "tcapi::save needs write permission on the directory") {
  const ScratchDir dir("tcapi_test_save_protected_directory");
  const auto parent = dir.path() / "sub";
  const auto target = parent / "x.ten";
  std::filesystem::create_directory(parent);
  write_file(target, "original contents");
  std::filesystem::permissions(
      parent, std::filesystem::perms::owner_read | std::filesystem::perms::owner_exec);
  if (std::ofstream(parent / "probe").is_open()) {
    MESSAGE("Skipping: this user can write to a write-protected directory");
    return;
  }

  const std::string message
      = thrown_message<std::runtime_error>([&] { tcapi::save(ctx, sample, target); });
  // Restored before any check, so that ScratchDir can remove the directory.
  std::filesystem::permissions(parent, std::filesystem::perms::owner_all);
  check_contains(message, {"could not open file for writing", target.string()});
  CHECK(file_bytes(target) == "original contents");
  check_only_entry(parent, "x.ten");
}

// Renaming a file over a device or a pipe would fail, or remove it.
TEST_CASE_FIXTURE(SaveFixture, "tcapi::save writes to a device or a pipe in place") {
  SUBCASE("a device") {
    CHECK_NOTHROW(tcapi::save(ctx, sample, "/dev/null"));
    CHECK(std::filesystem::is_character_file("/dev/null"));
  }

  // On Linux /dev/fd/<n> is a symbolic link whose text names no file.
  SUBCASE("a pipe named by its descriptor") {
    const std::string expected = saved_sample();
    std::array<int, 2> ends{};
    REQUIRE(::pipe(ends.data()) == 0);
    // The sample fits in the pipe's buffer, so the save does not wait for a reader.
    const std::string message = [&]() -> std::string {
      try {
        tcapi::save(ctx, sample, "/dev/fd/" + std::to_string(ends[1]));
        return {};
      } catch (const std::exception& e) {
        return e.what();
      }
    }();
    ::close(ends[1]);
    std::string received(4096, '\0');
    const auto count = ::read(ends[0], received.data(), received.size());
    ::close(ends[0]);
    CHECK(message.empty());
    REQUIRE(count >= 0);
    received.resize(static_cast<std::size_t>(count));
    CHECK(received == expected);
  }
}

TEST_CASE_FIXTURE(SaveFixture,
                  "tcapi::save preserves permissions on replace and uses umask for new files") {
  const ScratchDir dir("tcapi_test_save_permissions");

  SUBCASE("a new file gets the permissions of a normally created file") {
    const auto reference = dir.path() / "ref";
    const auto target = dir.path() / "fresh.ten";
    write_file(reference, "");

    tcapi::save(ctx, sample, target);

    const auto mask = std::filesystem::perms::all;
    CHECK((std::filesystem::status(target).permissions() & mask)
          == (std::filesystem::status(reference).permissions() & mask));
  }

  SUBCASE("a replaced file keeps its permissions") {
    const auto target = dir.path() / "kept.ten";
    write_file(target, "old");
    const auto custom = std::filesystem::perms::owner_all | std::filesystem::perms::group_read
                        | std::filesystem::perms::group_exec;
    std::filesystem::permissions(target, custom, std::filesystem::perm_options::replace);

    tcapi::save(ctx, sample, target);

    CHECK((std::filesystem::status(target).permissions() & std::filesystem::perms::all) == custom);
    check_real_sample(ctx, tcapi::load<SaveTensor>(ctx, target));
  }
}

#endif
