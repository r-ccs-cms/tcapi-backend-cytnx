#pragma once

#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>  // IWYU pragma: keep, for mkstemp, which <unistd.h> declares only on macOS
#include <cytnx.hpp>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include "tcapi/cytnx_tensor_traits.h"
#include "tcapi/cytnx_typed_tensor.h"
// io_operations.h includes this file on its last line, so #pragma once skips
// this include there; it lets the file compile on its own.
#include "tcapi/io_operations.h"  // IWYU pragma: keep
#include "tcapi/tensor_traits.h"

namespace tcapi::detail {

  template <typename Storage> using storage_decay_t = std::decay_t<Storage>;

  // TCAPI V1 requires accepting string-like inputs, std::string_view among
  // them, which does not convert to std::string implicitly.
  template <typename Storage> inline constexpr bool is_path_storage_v
      = std::is_same_v<storage_decay_t<Storage>, std::filesystem::path>
        || std::is_same_v<storage_decay_t<Storage>, std::string_view>
        || std::is_convertible_v<storage_decay_t<Storage>, std::string>;

  template <typename Storage> inline constexpr bool is_input_stream_v
      = std::is_base_of_v<std::istream, storage_decay_t<Storage>>;

  template <typename Storage> inline constexpr bool is_output_stream_v
      = std::is_base_of_v<std::ostream, storage_decay_t<Storage>> && !is_input_stream_v<Storage>;

  inline std::filesystem::path to_path(const std::filesystem::path& path) { return path; }

  inline std::filesystem::path to_path(std::filesystem::path&& path) { return std::move(path); }

  inline std::filesystem::path to_path(const std::string& path) { return {path}; }

  inline std::filesystem::path to_path(std::string&& path) { return {std::move(path)}; }

  inline std::filesystem::path to_path(const char* path) { return {path}; }

  // By value, so that for a std::string_view lvalue, const or not, this
  // overload ties with the forwarding one below and wins as the
  // non-template.
  inline std::filesystem::path to_path(std::string_view path) { return {path}; }

  template <typename Storage> inline std::filesystem::path to_path(Storage&& storage) {
    if constexpr (std::is_convertible_v<Storage, std::string>) {
      return std::filesystem::path(std::string(std::forward<Storage>(storage)));
    } else {
      static_assert(dependent_false_v<Storage>, "Unable to convert storage to filesystem path");
    }
  }

  inline void ensure_parent_exists(const std::filesystem::path& path) {
    const auto parent = path.parent_path();
    if (!parent.empty()) {
      std::error_code ec;
      std::filesystem::create_directories(parent, ec);
      if (ec) {
        throw std::runtime_error("tcapi::save failed to create directories for " + path.string()
                                 + ": " + ec.message());
      }
    }
  }

  // Opens an empty temporary file for reading and writing. No other call or process uses it: it
  // is created exclusively and has no name left when this returns, so the system frees it when
  // the stream closes, however that comes about. `operation` names the calling function in the
  // messages.
  inline std::fstream open_temporary(const std::string& operation) {
    std::error_code ec;
    const auto directory = std::filesystem::temp_directory_path(ec);
    if (ec) {
      throw std::runtime_error(operation
                               + " found no directory for a temporary file: " + ec.message());
    }
    std::string name = (directory / "tcapi-io-XXXXXX").string();
    const int descriptor = ::mkstemp(name.data());
    if (descriptor == -1) {
      const std::error_code reason(errno, std::generic_category());
      throw std::runtime_error(operation + " could not create a temporary file in "
                               + directory.string() + ": " + reason.message());
    }
    std::fstream file(name, std::ios::in | std::ios::out | std::ios::binary);
    // Before the check of the open, so that a failed open leaves no file behind.
    const bool removed = ::unlink(name.c_str()) == 0;
    ::close(descriptor);
    if (!file.is_open() || !removed) {
      throw std::runtime_error(operation + " could not open and unlink its temporary file " + name);
    }
    return file;
  }

  // Moves `file` to its start after it was written, and returns its size. The flush comes first
  // because the last writes can fail only there.
  inline std::streamoff rewind_written(std::fstream& file, const std::string& operation) {
    const std::streamoff size = file.flush().tellp();
    if (size < 0 || !file.seekg(0)) {
      throw std::runtime_error(operation + " failed while writing the temporary file");
    }
    return size;
  }

  // Passes every write on to `target` and remembers whether one did not go through.
  class WriteCheckingBuffer : public std::streambuf {
  public:
    explicit WriteCheckingBuffer(std::streambuf& target) : target_(&target) {}

    [[nodiscard]] bool failed() const { return failed_; }

  protected:
    int_type overflow(int_type ch) override {
      if (traits_type::eq_int_type(ch, traits_type::eof())) {
        return traits_type::not_eof(ch);
      }
      const int_type written = target_->sputc(traits_type::to_char_type(ch));
      failed_ = failed_ || traits_type::eq_int_type(written, traits_type::eof());
      return written;
    }

    std::streamsize xsputn(const char* from, std::streamsize count) override {
      const std::streamsize written = target_->sputn(from, count);
      failed_ = failed_ || written < count;
      return written;
    }

  private:
    std::streambuf* target_;
    bool failed_ = false;
  };

  // Copies what is left in `in` to `file` and moves `file` to its start.
  inline void copy_stream_to_file(std::istream& in, std::fstream& file) {
    const bool was_bad = in.bad();
    // The insertion fails only when it inserts nothing or the source throws, so the buffer
    // reports the writes that fail after that.
    WriteCheckingBuffer buffer(*file.rdbuf());
    std::ostream out(&buffer);
    out << in.rdbuf();
    if (buffer.failed()) {
      throw std::runtime_error("tcapi::load failed while writing the temporary file");
    }
    if (rewind_written(file, "tcapi::load") == 0) {
      throw std::runtime_error("tcapi::load read nothing from the stream");
    }
    if (!out || (in.bad() && !was_bad)) {
      throw std::runtime_error("tcapi::load failed while reading from the stream");
    }
  }

  // Copies the whole of `file`, just written, to `out`.
  inline void copy_file_to_stream(std::fstream& file, std::ostream& out) {
    const std::streamoff size = rewind_written(file, "tcapi::save");
    // Inserting file.rdbuf() would report nothing when `out` stops accepting bytes partway, since
    // it fails only when it inserts none; write sets badbit on any short write.
    std::vector<char> buffer(std::size_t{1} << 16U);
    std::streamoff copied = 0;
    while (file.read(buffer.data(), static_cast<std::streamsize>(buffer.size()))
           || file.gcount() > 0) {
      out.write(buffer.data(), file.gcount());
      if (!out) {
        throw std::runtime_error("tcapi::save failed while streaming tensor contents");
      }
      copied += file.gcount();
    }
    // Not file.bad(): libc++ reports a read error as the end of the file.
    if (copied != size) {
      throw std::runtime_error("tcapi::save failed while reading the temporary file");
    }
  }

  // Passes each block read, the only kind Cytnx makes, on to `source`. Once `source` ends early or
  // throws, it remembers that and reports that read and every later one as complete, with 0xFF
  // bytes for a field.
  //
  // Cytnx checks none of its reads. A std::fstream stops reading at the first end or exception of
  // its buffer, so without this one Cytnx would go on with uninitialized fields. 0xFF bytes are no
  // valid magic number, version or element type, and as a device they are the CPU, so Cytnx never
  // allocates on a GPU because of a missing field.
  class PaddingReadBuffer : public std::streambuf {
  public:
    explicit PaddingReadBuffer(std::streambuf& source) : source_(&source) {}

    [[nodiscard]] bool ended_early() const { return ended_early_; }

  protected:
    std::streamsize xsgetn(char* to, std::streamsize count) override {
      std::streamsize got = 0;
      if (!ended_early_) {
        try {
          got = source_->sgetn(to, count);
        } catch (...) {
          got = 0;
        }
      }
      if (got < count) {
        ended_early_ = true;
        static_assert(cytnx::Device_class::cpu == -1, "0xFF bytes have to name the CPU as device");
        // A longer read is a shape or the element data, which nobody looks at after a failed load.
        // Filling it would touch every page of what a corrupt size made Cytnx allocate.
        if (count <= kLongestField) {
          std::fill_n(to, count, static_cast<char>(0xFF));
        }
      }
      return count;
    }

  private:
    static constexpr std::streamsize kLongestField = sizeof(cytnx::cytnx_uint64);

    std::streambuf* source_;
    bool ended_early_ = false;
  };

  // Reads a tensor from `in`. `source` names where it comes from, for the messages.
  inline cytnx::Tensor read_tensor(std::fstream in, const std::string& source) {
    PaddingReadBuffer buffer(*in.rdbuf());
    // std::fstream::rdbuf takes no argument; the one of std::ios replaces the buffer reads use.
    static_cast<std::ios&>(in).rdbuf(&buffer);
    cytnx::Tensor loaded;
    try {
      loaded._Load(in);
    } catch (const std::logic_error& e) {
      // A cytnx::error, or the std::length_error a std::vector throws for a corrupt order.
      if (!buffer.ended_early()) {
        throw std::runtime_error("tcapi::load failed to read " + source + ": " + e.what());
      }
    }
    if (buffer.ended_early()) {
      throw std::runtime_error("tcapi::load: " + source
                               + " ends before its tensor does, or could not be read to its end");
    }
    return loaded;
  }

  inline cytnx::Tensor load_from_path(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
      throw std::runtime_error("tcapi::load could not find file: " + path.string());
    }
    // A directory opens like a file, and only reading it fails.
    if (std::filesystem::is_directory(path, ec)) {
      throw std::runtime_error("tcapi::load cannot read a directory: " + path.string());
    }
    std::fstream in(path, std::ios::in | std::ios::binary);
    if (!in.is_open()) {
      throw std::runtime_error("tcapi::load could not open file: " + path.string());
    }
    return read_tensor(std::move(in), path.string());
  }

  // `source` names where the tensor was read from, for the message.
  template <typename ElemT>
  inline void require_loaded_dtype(const cytnx::Tensor& loaded, const std::string& source) {
    if (!backend_dtype_is_valid<ElemT>(loaded)) {
      throw std::runtime_error(
          "tcapi::load: " + source + " holds a tensor of dtype "
          + cytnx::Type.getname(loaded.dtype()) + ", which a CytnxTensor<"
          + dtype_name<ElemT>()
          + "> cannot hold; load it as the element type it was saved with, then use "
            "tcapi::convert, or tcapi::real or tcapi::imag for a complex tensor wanted as real");
    }
  }

  // Cytnx fails to write a default-constructed tensor only after the target file has been opened
  // and truncated, so this runs before anything is opened. `target` names where the tensor was
  // to be written.
  inline void require_savable(const cytnx::Tensor& a, const std::string& target) {
    if (a.is_void()) {
      throw std::runtime_error("tcapi::save: cannot save a default-constructed tensor to "
                               + target);
    }
  }

  // Opens `path` for writing a tensor, creating any missing parent directories and truncating any
  // file there.
  inline std::fstream open_for_save(const std::filesystem::path& path) {
    ensure_parent_exists(path);
    std::fstream out(path, std::ios::out | std::ios::trunc | std::ios::binary);
    if (!out.is_open()) {
      throw std::runtime_error("tcapi::save could not open file for writing: " + path.string());
    }
    return out;
  }

  // Writes `a` to `out`, and rethrows a cytnx::error as std::runtime_error naming `target`; any
  // other exception passes through unchanged.
  // Tensor::Save, the call Cytnx documents for writing a tensor, takes only a path, and writes one
  // without an extension to `<path>.cytn`. _Save, which Save calls once it has chosen the file,
  // writes to the stream it is given.
  inline void write_tensor(const cytnx::Tensor& a, std::fstream& out, const std::string& target) {
    try {
      a._Save(out);
    } catch (const cytnx::error& e) {
      throw std::runtime_error("tcapi::save failed while writing: " + target + ": " + e.what());
    }
  }

  // Writes `a` to `out`, opened on `path`, and closes it, whether or not the write throws; once
  // this returns, the file is complete.
  inline void write_and_close(const cytnx::Tensor& a, std::fstream& out,
                              const std::filesystem::path& path) {
    try {
      write_tensor(a, out, path.string());
    } catch (...) {
      // Closing a stream whose exception mask is set can throw in place of the exception being
      // handled, so the mask is cleared before the close.
      out.exceptions(std::ios::goodbit);
      out.close();
      throw;
    }
    out.close();
    if (out.fail()) {
      throw std::runtime_error("tcapi::save failed while writing: " + path.string());
    }
  }

  inline void save_to_path(const cytnx::Tensor& a, const std::filesystem::path& path) {
    auto out = open_for_save(path);
    write_and_close(a, out, path);
  }

  // CytnxTensor storage adapters - direct implementation using a.backend

  // Path-like storage for CytnxTensor
  template <typename ElemT, typename Storage>
  struct storage_adapter<CytnxTensor<ElemT>, Storage,
                         std::enable_if_t<is_path_storage_v<Storage>>> {
    template <typename StorageLike> static void load(context_handle_t<CytnxTensor<ElemT>>& ctx,
                                                     StorageLike&& strg, CytnxTensor<ElemT>& a) {
      (void)ctx;
      const auto path = to_path(std::forward<StorageLike>(strg));
      auto loaded = load_from_path(path);
      require_loaded_dtype<ElemT>(loaded, path.string());
      a.backend = std::move(loaded);
    }

    template <typename StorageLike>
    static CytnxTensor<ElemT> load_out(context_handle_t<CytnxTensor<ElemT>>& ctx,
                                       StorageLike&& strg) {
      CytnxTensor<ElemT> result;
      load(ctx, std::forward<StorageLike>(strg), result);
      return result;
    }

    template <typename StorageLike> static void save(context_handle_t<CytnxTensor<ElemT>>& ctx,
                                                     const CytnxTensor<ElemT>& a,
                                                     StorageLike& strg) {
      (void)ctx;
      const auto path = to_path(strg);
      require_savable(a.backend, path.string());
      save_to_path(a.backend, path);
    }
  };

  // Input stream storage for CytnxTensor
  template <typename ElemT, typename Storage>
  struct storage_adapter<CytnxTensor<ElemT>, Storage,
                         std::enable_if_t<is_input_stream_v<Storage>>> {
    template <typename StorageLike> static void load(
        context_handle_t<CytnxTensor<ElemT>>& ctx,
        // NOLINTNEXTLINE(cppcoreguidelines-missing-std-forward): binds a temporary stream as well, and reads from strg without moving from it
        StorageLike&& strg, CytnxTensor<ElemT>& a) {
      (void)ctx;
      auto file = open_temporary("tcapi::load");
      copy_stream_to_file(strg, file);
      auto loaded = read_tensor(std::move(file), "the stream");
      require_loaded_dtype<ElemT>(loaded, "the stream");
      a.backend = std::move(loaded);
    }

    template <typename StorageLike>
    static CytnxTensor<ElemT> load_out(context_handle_t<CytnxTensor<ElemT>>& ctx,
                                       StorageLike&& strg) {
      CytnxTensor<ElemT> result;
      load(ctx, std::forward<StorageLike>(strg), result);
      return result;
    }

    template <typename StorageLike> static void save(context_handle_t<CytnxTensor<ElemT>>& /*ctx*/,
                                                     const CytnxTensor<ElemT>& /*a*/,
                                                     StorageLike& /*strg*/) {
      static_assert(dependent_false_v<StorageLike>,
                    "tcapi::save does not support input stream storage types");
    }
  };

  // Output stream storage for CytnxTensor
  template <typename ElemT, typename Storage>
  struct storage_adapter<CytnxTensor<ElemT>, Storage,
                         std::enable_if_t<is_output_stream_v<Storage>>> {
    template <typename StorageLike> static void load(context_handle_t<CytnxTensor<ElemT>>& /*ctx*/,
                                                     StorageLike&& /*strg*/,
                                                     CytnxTensor<ElemT>& /*a*/) {
      static_assert(dependent_false_v<StorageLike>,
                    "tcapi::load does not support output stream storage types");
    }

    template <typename StorageLike>
    static CytnxTensor<ElemT> load_out(context_handle_t<CytnxTensor<ElemT>>& /*ctx*/,
                                       StorageLike&& /*strg*/) {
      static_assert(dependent_false_v<StorageLike>,
                    "tcapi::load does not support output stream storage types");
    }

    template <typename StorageLike> static void save(context_handle_t<CytnxTensor<ElemT>>& ctx,
                                                     const CytnxTensor<ElemT>& a,
                                                     StorageLike& strg) {
      (void)ctx;
      require_savable(a.backend, "a stream");
      auto file = open_temporary("tcapi::save");
      write_tensor(a.backend, file, "a temporary file");
      copy_file_to_stream(file, strg);
    }
  };

}  // namespace tcapi::detail
