#pragma once

#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cytnx.hpp>
#include <filesystem>
#include <fstream>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>
#ifndef __APPLE__
// Declares mkdtemp, which macOS declares in <unistd.h>.
#  include <stdlib.h>
#endif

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

  // The path of a temporary file, alone in a fresh private directory that mkdtemp
  // creates exclusively in the system's temporary directory, so no other call or
  // process uses it. The caller creates the file. The destructor removes the file
  // and the directory and ignores an error in doing so. It calls unlink and rmdir
  // because std::filesystem's functions can throw std::bad_alloc, there or in
  // making the path they take. `operation` names the calling function in the
  // messages.
  class TempFile {
  public:
    // Delegates so that the destructor also runs when this body throws.
    explicit TempFile(const std::string& operation) : TempFile() {
      std::error_code ec;
      const auto parent = std::filesystem::temp_directory_path(ec);
      if (ec) {
        throw std::runtime_error(operation
                                 + " failed to locate temporary directory: " + ec.message());
      }
      std::string name = (parent / "tcapi-io-XXXXXX").string();
      if (::mkdtemp(name.data()) == nullptr) {
        ec.assign(errno, std::generic_category());
        throw std::runtime_error(operation
                                 + " failed to create temporary directory: " + ec.message());
      }
      directory_ = std::move(name);
      path_ = std::filesystem::path(directory_) / "tensor.cytn";
    }

    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
    TempFile(TempFile&&) = delete;
    TempFile& operator=(TempFile&&) = delete;

    ~TempFile() {
      ::unlink(path_.c_str());
      ::rmdir(directory_.c_str());
    }

    [[nodiscard]] const std::filesystem::path& path() const { return path_; }

  private:
    TempFile() = default;

    std::string directory_;
    std::filesystem::path path_;
  };

  struct CopyMessages {
    const char* read_failed;
    const char* write_failed;
    const char* empty_source;
  };

  // Fills `block` from `in` and returns how many bytes it read, fewer than `block` holds only at
  // the end. It reads from the stream's buffer because std::istream::read sets failbit on a last
  // block that is not full, which would leave the caller's stream failed after a complete copy, or
  // throw if its exception mask holds failbit.
  inline std::streamsize read_block(std::istream& in, std::vector<char>& block,
                                    const CopyMessages& messages) {
    // A stream without a buffer has badbit set, so it fails here too.
    if (in.fail()) {
      throw std::runtime_error(messages.read_failed);
    }
    try {
      return in.rdbuf()->sgetn(block.data(), static_cast<std::streamsize>(block.size()));
    } catch (const std::bad_alloc&) {
      throw;
    } catch (...) {
      throw std::runtime_error(messages.read_failed);
    }
  }

  // Copies what is left in `in` to `out` block by block, so that a write that stops partway is
  // reported; inserting in.rdbuf() would report it only if no byte went through. A read error is
  // reported when the stream's buffer throws it; libc++'s std::filebuf instead reports one as the
  // end of the file. It stops at the first end of `in`: reading on could take what another writer
  // puts into a pipe next. Rejects an empty source because a saved tensor is never empty.
  inline void copy_stream(std::istream& in, std::ostream& out, const CopyMessages& messages) {
    std::vector<char> block(std::size_t{1} << 16U);
    const auto capacity = static_cast<std::streamsize>(block.size());
    std::streamsize count = read_block(in, block, messages);
    if (count == 0) {
      throw std::runtime_error(messages.empty_source);
    }
    while (count > 0) {
      out.write(block.data(), count);
      if (!out) {
        throw std::runtime_error(messages.write_failed);
      }
      count = count < capacity ? 0 : read_block(in, block, messages);
    }
  }

  inline void copy_stream_to_file(std::istream& in, const std::filesystem::path& path) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
      throw std::runtime_error("tcapi::load failed to open temporary file for writing");
    }
    copy_stream(in, out,
                {
                    .read_failed = "tcapi::load failed while reading from the stream",
                    .write_failed = "tcapi::load failed while writing to temporary file",
                    .empty_source = "tcapi::load read nothing from the stream",
                });
    out.close();
    if (out.fail()) {
      throw std::runtime_error("tcapi::load failed while writing to temporary file");
    }
  }

  inline void copy_file_to_stream(const std::filesystem::path& path, std::ostream& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
      throw std::runtime_error("tcapi::save failed to open temporary file for reading");
    }
    copy_stream(in, out,
                {
                    .read_failed = "tcapi::save failed while reading the temporary file",
                    .write_failed = "tcapi::save failed while streaming tensor contents",
                    .empty_source = "tcapi::save read nothing from the temporary file",
                });
  }

  // `source` names where the tensor is read from, for the messages: the path itself, or "the
  // stream" when `path` is the temporary copy of a stream.
  inline cytnx::Tensor load_from_path(const std::filesystem::path& path,
                                      const std::string& source) {
    std::error_code ec;
    const auto status = std::filesystem::status(path, ec);
    if (status.type() == std::filesystem::file_type::not_found) {
      throw std::runtime_error("tcapi::load could not find file: " + source);
    }
    if (ec) {
      throw std::runtime_error("tcapi::load could not inspect file: " + source + ": "
                               + ec.message());
    }
    if (!std::filesystem::is_regular_file(status)) {
      throw std::runtime_error("tcapi::load requires a regular file: " + source);
    }

    try {
      return cytnx::Tensor::Load(path.string());
    } catch (const std::logic_error& e) {
      // A cytnx::error, or the std::length_error a std::vector throws for a corrupt order.
      throw std::runtime_error("tcapi::load failed to read " + source + ": " + e.what());
    }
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

  // Writes `a` to `out`, opened on `path`, and closes it, whether or not the write throws; once
  // this returns, the file is complete. A cytnx::error thrown while writing is rethrown as
  // std::runtime_error naming the file; any other exception passes through unchanged.
  // Tensor::Save, the call Cytnx documents for writing a tensor in the format Tensor::Load
  // reads, would write a path without an extension to `<path>.cytn`. _Save, which Save calls
  // once it has chosen the file, writes to the stream it is given, so the file written is the
  // path tcapi::load reads.
  inline void write_and_close(const cytnx::Tensor& a, std::fstream& out,
                              const std::filesystem::path& path) {
    try {
      a._Save(out);
    } catch (...) {
      // Closing a stream whose exception mask is set can throw in place of the exception being
      // handled, so the mask is cleared before the close.
      out.exceptions(std::ios::goodbit);
      out.close();
      try {
        throw;
      } catch (const cytnx::error& e) {
        throw std::runtime_error("tcapi::save failed while writing: " + path.string() + ": "
                                 + e.what());
      }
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
      auto loaded = load_from_path(path, path.string());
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
      const TempFile tmp("tcapi::load");
      copy_stream_to_file(strg, tmp.path());
      auto loaded = load_from_path(tmp.path(), "the stream");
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
      const TempFile tmp("tcapi::save");
      auto tmp_out = open_for_save(tmp.path());
      write_and_close(a.backend, tmp_out, tmp.path());
      copy_file_to_stream(tmp.path(), strg);
    }
  };

}  // namespace tcapi::detail
