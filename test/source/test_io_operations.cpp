#include <doctest/doctest.h>
#include <fcntl.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <tcapi/tcapi.h>
#include <tcapict/fixture.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <cytnx.hpp>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <ios>
#include <iterator>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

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

  // A stream buffer over `data` that hands out at most `chunk` bytes at a time, reports the end of
  // the data once at `first_end` and goes on after it, and throws or sets badbit on its stream
  // when it reaches `fault_at`.
  class ScriptedSource : public std::streambuf {
  public:
    enum class Fault { none, throws, sets_badbit };

    explicit ScriptedSource(std::string data, std::size_t chunk = 7)
        : data_(std::move(data)), chunk_(chunk) {}
    void end_first_at(std::size_t position) { first_end_ = position; }
    void fail_at(std::size_t position, Fault fault, std::ios* stream = nullptr) {
      fault_at_ = position;
      fault_ = fault;
      stream_ = stream;
    }
    std::size_t taken() const { return position_ - static_cast<std::size_t>(egptr() - gptr()); }

  protected:
    int_type underflow() override {
      if (fault_ != Fault::none && position_ == fault_at_) {
        if (fault_ == Fault::throws) throw std::ios_base::failure("scripted");
        stream_->setstate(std::ios::badbit);
        return traits_type::eof();
      }
      if (position_ == first_end_ || position_ == data_.size()) {
        first_end_ = data_.size();
        return traits_type::eof();
      }
      std::size_t end = std::min(position_ + chunk_, data_.size());
      if (position_ < first_end_) end = std::min(end, first_end_);
      if (fault_ != Fault::none && position_ < fault_at_) end = std::min(end, fault_at_);
      setg(&data_[position_], &data_[position_], &data_[0] + end);
      position_ = end;
      return traits_type::to_int_type(*gptr());
    }

    // Returns at most what one refill gives, so it can return fewer bytes than asked for before the
    // end of the data.
    std::streamsize xsgetn(char* to, std::streamsize count) override {
      if (gptr() == egptr() && underflow() == traits_type::eof()) return 0;
      const auto given = std::min<std::streamsize>(count, egptr() - gptr());
      std::copy_n(gptr(), given, to);
      gbump(static_cast<int>(given));
      return given;
    }

  private:
    std::string data_;
    std::size_t chunk_;
    std::size_t position_ = 0;
    std::size_t first_end_ = std::string::npos;
    std::size_t fault_at_ = 0;
    Fault fault_ = Fault::none;
    std::ios* stream_ = nullptr;
  };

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

  // Leaves the process `left` file descriptors to open while in scope.
  class DescriptorLimit {
  public:
    explicit DescriptorLimit(rlim_t left) {
      const int next = ::open("/dev/null", O_RDONLY);
      REQUIRE(next != -1);
      ::close(next);
      REQUIRE(::getrlimit(RLIMIT_NOFILE, &previous_) == 0);
      rlimit lowered = previous_;
      lowered.rlim_cur = static_cast<rlim_t>(next) + left;
      REQUIRE(::setrlimit(RLIMIT_NOFILE, &lowered) == 0);
    }
    DescriptorLimit(const DescriptorLimit&) = delete;
    DescriptorLimit& operator=(const DescriptorLimit&) = delete;
    ~DescriptorLimit() { ::setrlimit(RLIMIT_NOFILE, &previous_); }

  private:
    rlimit previous_{};
  };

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

  // Points the system temporary directory at an empty directory of its own while in scope, so a
  // test can tell what a save or a load leaves there.
  class PrivateTemporary {
  public:
    explicit PrivateTemporary(const std::string& stem) : dir_(stem), redirect_(dir_.path()) {}
    bool is_empty() const { return std::filesystem::is_empty(dir_.path()); }

  private:
    ScratchDir dir_;
    TemporaryDirectoryOverride redirect_;
  };

  // A context and make_sample's tensor, for the tests below.
  struct SaveFixture : tcapict::tcapi_test_fixture<SaveTensor> {
    const SaveTensor sample = make_sample<SaveTensor>(ctx);

    // What tcapi::save writes for `t`.
    std::string saved(const SaveTensor& t) {
      std::ostringstream out;
      tcapi::save(ctx, t, out);
      return out.str();
    }
    // The message of the std::runtime_error that loading from `in` throws.
    std::string load_error(std::istream& in) {
      return thrown_message<std::runtime_error>([&] { tcapi::load<SaveTensor>(ctx, in); });
    }
    std::string load_error(const std::filesystem::path& path) {
      return thrown_message<std::runtime_error>([&] { tcapi::load<SaveTensor>(ctx, path); });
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
  const PrivateTemporary temporary("tcapi_test_round_trip");
  std::ostringstream out;
  std::string printed;
  {
    const CerrCapture capture;
    tcapi::save(ctx, sample, out);
    printed = capture.str();
  }
  CHECK(printed.empty());

  std::istringstream in(out.str());
  check_real_sample(ctx, tcapi::load<SaveTensor>(ctx, in));
  CHECK(temporary.is_empty());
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

// A stream that reports a failure as the tensor is copied to it makes the save
// throw, and no temporary file stays behind.
TEST_CASE_FIXTURE(SaveFixture, "tcapi::save reports a stream that fails") {
  const PrivateTemporary temporary("tcapi_test_save_stream_fails");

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

  CHECK(temporary.is_empty());
}

// Reading the temporary file back can end early without an error, since libc++ reports a read error
// as the end of the file, so the save compares sizes. Moving the write position past the end gives
// a file shorter than the size taken from it.
TEST_CASE("copy_file_to_stream rejects a file shorter than what was written") {
  auto file = tcapi::detail::open_temporary("test");
  file << "abc";
  file.seekp(100);
  std::ostringstream out;

  const std::string message
      = thrown_message<std::runtime_error>([&] { tcapi::detail::copy_file_to_stream(file, out); });
  check_contains(message, {"failed while reading the temporary file"});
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

TEST_CASE_FIXTURE(SaveFixture, "Stream save and load report a missing temporary directory") {
  const std::string bytes = saved(sample);
  const ScratchDir dir("tcapi_test_missing_temporary");
  const TemporaryDirectoryOverride redirect(dir.path() / "missing");
  std::ostringstream out;
  std::istringstream in(bytes);

  check_contains(thrown_message<std::runtime_error>([&] { tcapi::save(ctx, sample, out); }),
                 {"tcapi::save", "temporary file"});
  CHECK(out.str().empty());
  check_contains(load_error(in), {"tcapi::load", "temporary file"});
}

// The file must not stay behind when it was created but cannot be opened as a stream.
TEST_CASE("open_temporary reports a file it cannot create or open") {
  const PrivateTemporary temporary("tcapi_test_no_descriptor");
  std::string expected;
  rlim_t left = 0;
  SUBCASE("no file descriptor to create it") {
    expected = "test could not create a temporary file";
  }
  SUBCASE("no second file descriptor to open it") {
    left = 1;
    expected = "test could not open and unlink its temporary file";
  }

  std::string message;
  {
    const DescriptorLimit limit(left);
    message = thrown_message<std::runtime_error>([] { tcapi::detail::open_temporary("test"); });
  }

  check_contains(message, {expected});
  CHECK(temporary.is_empty());
}

TEST_CASE("Temporary files open at once keep their own contents") {
  const PrivateTemporary temporary("tcapi_test_two_temporaries");
  auto first = tcapi::detail::open_temporary("test");
  auto second = tcapi::detail::open_temporary("test");
  CHECK(temporary.is_empty());
  first << "first";
  second << "second";
  std::ostringstream first_out;
  std::ostringstream second_out;

  tcapi::detail::copy_file_to_stream(first, first_out);
  tcapi::detail::copy_file_to_stream(second, second_out);

  CHECK(first_out.str() == "first");
  CHECK(second_out.str() == "second");
}

// A save whose write fails partway reports it, naming the file, and a stream
// save leaves no temporary file and passes nothing on.
TEST_CASE_FIXTURE(SaveFixture, "tcapi::save names a path it could not fully write") {
  const ScratchDir dir("tcapi_test_save_write_failure");
  const auto target = dir.path() / "x.ten";
  const PrivateTemporary temporary("tcapi_test_save_write_failure_temporary");
  std::ostringstream out;

  bool limited = false;
  std::string to_path;
  std::string to_stream;
  {
    // Smaller than any saved tensor, whose header alone is longer.
    const FileSizeLimit limit(16);
    limited = limit.active();
    to_path = thrown_message<std::runtime_error>([&] { tcapi::save(ctx, sample, target); });
    to_stream = thrown_message<std::runtime_error>([&] { tcapi::save(ctx, sample, out); });
  }

  REQUIRE(limited);
  check_contains(to_path, {"failed while writing", target.string()});
  check_contains(to_stream, {"failed while writing"});
  CHECK(out.str().empty());
  CHECK(temporary.is_empty());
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

// Each of these failures is a std::runtime_error, and no temporary file stays behind.
TEST_CASE_FIXTURE(SaveFixture, "tcapi::load reports a stream it cannot load from") {
  using Fault = ScriptedSource::Fault;
  const std::string bytes = saved(sample);
  const PrivateTemporary temporary("tcapi_test_load_stream_fails");

  SUBCASE("an empty source") {
    std::istringstream in;
    check_contains(load_error(in), {"read nothing from the stream"});
  }

  SUBCASE("a source that throws partway") {
    ScriptedSource source(bytes);
    source.fail_at(20, Fault::throws);
    std::istream in(&source);
    check_contains(load_error(in), {"failed while reading from the stream"});
  }

  // The buffer reports the end of its data, so badbit is the only sign of the failure.
  SUBCASE("a source that sets badbit partway") {
    ScriptedSource source(bytes);
    std::istream in(&source);
    source.fail_at(20, Fault::sets_badbit, &in);
    check_contains(load_error(in), {"failed while reading from the stream"});
  }

  SUBCASE("data that is no tensor") {
    std::istringstream in("this is not a tensor, only some text");
    check_contains(load_error(in), {"failed to read the stream"});
  }

  SUBCASE("a truncated tensor") {
    std::istringstream in(bytes.substr(0, bytes.size() - 1));
    check_contains(load_error(in), {"the stream ends before its tensor does"});
  }

  CHECK(temporary.is_empty());
}

// The temporary file can stop growing at any write, the flush of the last ones included.
TEST_CASE_FIXTURE(SaveFixture, "tcapi::load reports a temporary file it cannot fully write") {
  const std::string bytes = saved(tcapi::zeros<SaveTensor>(ctx, {20000}));
  const PrivateTemporary temporary("tcapi_test_load_write_failure");
  std::size_t size = 0;
  std::size_t accepted = 0;

  SUBCASE("partway") {
    size = bytes.size();
    accepted = 50000;
  }
  SUBCASE("at the last flush") {
    size = 100;
    accepted = 16;
  }

  std::istringstream in(bytes.substr(0, size));
  std::string message;
  {
    const FileSizeLimit limit(accepted);
    message = load_error(in);
  }

  check_contains(message, {"failed while writing the temporary file"});
  CHECK(temporary.is_empty());
  if (size == bytes.size()) {
    // The load stops taking bytes from the source once a write has failed.
    CHECK(static_cast<std::size_t>(in.tellg()) < size);
  }
}

// The load reads a stream's buffer up to the first end it reports, whatever the size of the
// pieces and the state of the stream, and leaves that state alone.
TEST_CASE_FIXTURE(SaveFixture, "tcapi::load reads a stream up to its first end") {
  const std::string bytes = saved(sample);

  SUBCASE("a buffer that returns fewer bytes than asked for") {
    ScriptedSource source(bytes);
    std::istream in(&source);
    check_real_sample(ctx, tcapi::load<SaveTensor>(ctx, in));
    CHECK(in.rdstate() == std::ios::goodbit);
  }

  SUBCASE("a stream that has already failed") {
    for (const std::ios::iostate state : {std::ios::failbit, std::ios::badbit}) {
      CAPTURE(state);
      std::istringstream in(bytes);
      in.setstate(state);
      check_real_sample(ctx, tcapi::load<SaveTensor>(ctx, in));
      CHECK(in.rdstate() == state);
    }
  }

  SUBCASE("a buffer with more data after its first end") {
    ScriptedSource source(bytes + bytes);
    source.end_first_at(bytes.size());
    std::istream in(&source);
    check_real_sample(ctx, tcapi::load<SaveTensor>(ctx, in));
    CHECK(source.taken() == bytes.size());
    check_real_sample(ctx, tcapi::load<SaveTensor>(ctx, in));
  }
}

TEST_CASE_FIXTURE(SaveFixture, "tcapi::load names a path it cannot load from") {
  const ScratchDir dir("tcapi_test_load_path_fails");
  const auto path = dir.path() / "x.ten";

  SUBCASE("a directory") {
    std::filesystem::create_directory(path);
    check_contains(load_error(path), {"cannot read a directory", path.string()});
  }

  SUBCASE("a file that is no tensor") {
    write_file(path, "this is not a tensor, only some text");
    check_contains(load_error(path), {"failed to read", path.string()});
  }

  SUBCASE("a file it cannot open") {
    write_file(path, saved(sample));
    std::string message;
    {
      const DescriptorLimit limit(0);
      message = load_error(path);
    }
    check_contains(message, {"could not open file", path.string()});
  }
}

// Cytnx reads each field without checking that it got it, so every length of the header is a case
// of its own; the element data is one read.
// The shapes give a header with and without a shape, and element data of no size and of one larger
// than a file buffer.
TEST_CASE_FIXTURE(SaveFixture, "tcapi::load tells a truncated tensor from a whole one") {
  const ScratchDir dir("tcapi_test_load_truncated");
  const auto path = dir.path() / "x.ten";

  for (const tcapi::shape_t<SaveTensor>& shape :
       {tcapi::shape_t<SaveTensor>{2, 3}, {}, {0, 3}, {20000}}) {
    CAPTURE(shape.size());
    const std::string bytes = saved(tcapi::fill<SaveTensor>(ctx, shape, 1.5));
    const std::size_t header
        = bytes.size() - tcapi::size(ctx, tcapi::zeros<SaveTensor>(ctx, shape)) * sizeof(double);
    std::vector<std::size_t> lengths(header + 1);
    std::iota(lengths.begin(), lengths.end(), std::size_t{0});
    lengths.push_back(header + (bytes.size() - header) / 2);
    lengths.push_back(bytes.size() - 1);
    for (const std::size_t length : lengths) {
      if (length == bytes.size()) continue;  // a tensor of size zero ends with its header
      CAPTURE(length);
      write_file(path, bytes.substr(0, length));
      check_contains(load_error(path), {"ends before its tensor does", path.string()});
    }

    for (const std::string& after : {std::string(), std::string("more bytes")}) {
      write_file(path, bytes + after);
      const SaveTensor loaded = tcapi::load<SaveTensor>(ctx, path);
      CHECK(saved(loaded) == bytes);
    }
  }
}

TEST_CASE_FIXTURE(SaveFixture, "tcapi::load reads a FIFO") {
  const std::string bytes = saved(sample);
  const ScratchDir dir("tcapi_test_load_fifo");
  const auto path = dir.path() / "fifo";
  REQUIRE(::mkfifo(path.c_str(), 0600) == 0);

  std::thread writer([&] { write_file(path, bytes); });
  SaveTensor loaded;
  const std::string message
      = thrown_message<std::exception>([&] { loaded = tcapi::load<SaveTensor>(ctx, path); });
  // Had the load not opened the FIFO, the writer would wait for a reader forever.
  const int reader = ::open(path.c_str(), O_RDONLY | O_NONBLOCK);
  writer.join();
  ::close(reader);

  CHECK(message.empty());
  check_real_sample(ctx, loaded);
}

// From the first read its source cannot fill, or throws in, every read of a field's length gives
// 0xFF bytes, a longer one gets only what the source still had, and the stream that reads stays
// good.
TEST_CASE("PaddingReadBuffer fills what its source does not deliver") {
  const std::string padding(4, '\xFF');
  ScriptedSource source("abcdefgh", 8);
  bool expected_early = true;

  SUBCASE("a source that ends") { source.end_first_at(6); }
  SUBCASE("a source that throws") { source.fail_at(4, ScriptedSource::Fault::throws); }
  SUBCASE("a source that delivers everything") { expected_early = false; }

  tcapi::detail::PaddingReadBuffer buffer(source);
  std::istream in(&buffer);
  std::string first(4, ' ');
  std::string second(4, ' ');
  in.read(first.data(), 4);
  in.read(second.data(), 4);

  CHECK(in.good());
  CHECK(first == "abcd");
  CHECK(second == (expected_early ? padding : "efgh"));
  CHECK(buffer.ended_early() == expected_early);
  if (expected_early) {
    in.read(first.data(), 4);
    CHECK(first == padding);
    std::string longer(100, ' ');
    in.read(longer.data(), 100);
    CHECK(in.good());
    CHECK(longer == std::string(100, ' '));
  }
}
