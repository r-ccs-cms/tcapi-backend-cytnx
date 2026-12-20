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

  inline std::filesystem::path system_temp_dir(const std::string& operation) {
    std::error_code ec;
    auto dir = std::filesystem::temp_directory_path(ec);
    if (ec) {
      throw std::runtime_error(operation
                               + " failed to locate temporary directory: " + ec.message());
    }
    return dir;
  }

  // A fresh private directory created exclusively with mkdtemp, so no other
  // call or process uses its files. The destructor removes it with its
  // contents and ignores an error in doing so.
  class TempDir {
  public:
    TempDir(const std::filesystem::path& parent, std::string_view prefix,
            const std::string& failure_prefix) {
      std::string tmpl = (parent / (std::string(prefix) + "XXXXXX")).string();
      if (::mkdtemp(tmpl.data()) == nullptr) {
        const std::error_code ec(errno, std::generic_category());
        throw std::runtime_error(failure_prefix + ": " + ec.message());
      }
      path_ = tmpl;
    }

    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    TempDir(TempDir&&) = delete;
    TempDir& operator=(TempDir&&) = delete;

    ~TempDir() {
      std::error_code ec;
      std::filesystem::remove_all(path_, ec);
    }

    [[nodiscard]] const std::filesystem::path& path() const { return path_; }

  private:
    std::filesystem::path path_;
  };

  struct CopyMessages {
    const char* read_failed;
    const char* write_failed;
    const char* empty_source;
  };

  // Fills `block` from `in` and returns how many bytes it read, 0 at the end. It reads from the
  // stream's buffer because std::istream::read sets failbit on a last block that is not full, which
  // would leave the caller's stream failed after a complete copy, or throw if its exception mask
  // holds failbit.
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
  // end of the file. Rejects an empty source because a saved tensor is never empty.
  inline void copy_stream(std::istream& in, std::ostream& out, const CopyMessages& messages) {
    std::vector<char> block(std::size_t{1} << 16U);
    std::streamsize copied = 0;
    while (const std::streamsize count = read_block(in, block, messages)) {
      out.write(block.data(), count);
      if (!out) {
        throw std::runtime_error(messages.write_failed);
      }
      copied += count;
    }
    if (copied == 0) {
      throw std::runtime_error(messages.empty_source);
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

  inline std::string cannot_open_message(const std::filesystem::path& path) {
    return "tcapi::save could not open file for writing: " + path.string();
  }

  // Opens `path` for writing a tensor, creating any missing parent directories and truncating any
  // file there.
  inline std::fstream open_for_save(const std::filesystem::path& path) {
    ensure_parent_exists(path);
    std::fstream out(path, std::ios::out | std::ios::trunc | std::ios::binary);
    if (!out.is_open()) {
      throw std::runtime_error(cannot_open_message(path));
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

  // Follows symbolic links at `path` so a save replaces the file a link points
  // to rather than replacing the link itself. Dangling links still resolve to
  // their target path so a new file can be created there.
  inline std::filesystem::path resolve_save_target(const std::filesystem::path& path) {
    constexpr int kMaxSymlinkHops = 40;
    std::filesystem::path resolved = path;
    for (int hop = 0; hop <= kMaxSymlinkHops; ++hop) {
      std::error_code ec;
      const auto st = std::filesystem::symlink_status(resolved, ec);
      if (st.type() != std::filesystem::file_type::symlink) {
        return resolved;
      }
      const auto target = std::filesystem::read_symlink(resolved, ec);
      if (ec) {
        throw std::runtime_error(cannot_open_message(path) + ": " + ec.message());
      }
      resolved = target.is_absolute() ? target : resolved.parent_path() / target;
    }
    throw std::runtime_error(cannot_open_message(path) + ": too many levels of symbolic links");
  }

  // Writes `a` to a temporary file beside the target and renames the finished file into place, so
  // a failed save leaves an existing file as it was. A symbolic link stays, and the file it points
  // to is replaced. A new file gets the permissions the umask gives it, and a replaced file keeps
  // its read, write and execute permissions. Its owner, group and ACL are those of a new file.
  inline void save_to_path(const cytnx::Tensor& a, const std::filesystem::path& path) {
    ensure_parent_exists(path);
    std::error_code ec;
    const auto existing = std::filesystem::status(path, ec);
    if (!std::filesystem::status_known(existing)) {
      throw std::runtime_error(cannot_open_message(path) + ": " + ec.message());
    }
    const bool replacing = std::filesystem::is_regular_file(existing);
    if (!replacing && std::filesystem::exists(existing)) {
      // A device or a pipe holds no contents to keep, and renaming a file over it would remove it.
      // This comes before the link is followed by its text, because a link in Linux's /proc/self/fd
      // to a pipe holds no path. Opening a directory fails, which open_for_save reports.
      auto out = open_for_save(path);
      write_and_close(a, out, path);
      return;
    }
    const auto target = resolve_save_target(path);
    // Renaming needs no write permission on the file it replaces, so a write-protected file has to
    // be looked for.
    if (replacing && ::access(target.c_str(), W_OK) != 0) {
      throw std::runtime_error(cannot_open_message(path));
    }

    const TempDir tmp_dir(target.parent_path(), ".tcapi-save-", cannot_open_message(path));
    const auto tmp_file = tmp_dir.path() / "tensor";
    std::fstream out(tmp_file, std::ios::out | std::ios::trunc | std::ios::binary);
    if (!out.is_open()) {
      throw std::runtime_error(cannot_open_message(path));
    }
    write_and_close(a, out, path);

    const auto wanted = existing.permissions() & std::filesystem::perms::all;
    // Skipped when nothing changes, because some file systems, such as a FAT volume mounted for
    // another user, refuse every change of permissions.
    if (replacing
        && (std::filesystem::status(tmp_file, ec).permissions() & std::filesystem::perms::all)
               != wanted) {
      std::filesystem::permissions(tmp_file, wanted, ec);
      if (ec) {
        throw std::runtime_error("tcapi::save failed to set permissions on " + path.string() + ": "
                                 + ec.message());
      }
    }
    std::filesystem::rename(tmp_file, target, ec);
    if (ec) {
      throw std::runtime_error("tcapi::save failed to replace file " + path.string() + ": "
                               + ec.message());
    }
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
      const TempDir tmp_dir(system_temp_dir("tcapi::load"), "tcapi-io-",
                            "tcapi::load failed to create temporary directory");
      const auto tmp_path = tmp_dir.path() / "tensor.cytn";
      copy_stream_to_file(strg, tmp_path);
      auto loaded = load_from_path(tmp_path, "the stream");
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
      const TempDir tmp_dir(system_temp_dir("tcapi::save"), "tcapi-io-",
                            "tcapi::save failed to create temporary directory");
      const auto tmp_path = tmp_dir.path() / "tensor.cytn";
      auto tmp_out = open_for_save(tmp_path);
      write_and_close(a.backend, tmp_out, tmp_path);
      copy_file_to_stream(tmp_path, strg);
    }
  };

}  // namespace tcapi::detail
