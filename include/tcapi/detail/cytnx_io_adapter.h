#pragma once

#include <cstddef>
#include <cytnx.hpp>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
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

  namespace {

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

    inline void remove_file_silent(const std::filesystem::path& path) {
      std::error_code ec;
      std::filesystem::remove(path, ec);
    }

    inline void rename_or_copy(const std::filesystem::path& from, const std::filesystem::path& to) {
      std::error_code ec;
      std::filesystem::remove(to, ec);
      ec.clear();
      std::filesystem::rename(from, to, ec);
      if (ec) {
        ec.clear();
        std::filesystem::copy_file(from, to, std::filesystem::copy_options::overwrite_existing, ec);
        if (ec) {
          throw std::runtime_error("tcapi::save failed to finalize file move: " + ec.message());
        }
        remove_file_silent(from);
      }
    }

    inline std::filesystem::path make_temp_cytn_file() {
      auto base = std::filesystem::temp_directory_path()
                  / ("tcapi-io-"
                     + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())));
      base.replace_extension(".cytn");
      return base;
    }

    inline void copy_stream_to_file(std::istream& in, const std::filesystem::path& path) {
      std::ofstream out(path, std::ios::binary | std::ios::trunc);
      if (!out.is_open()) {
        throw std::runtime_error("tcapi::load failed to open temporary file for writing");
      }
      out << in.rdbuf();
      if (!out) {
        throw std::runtime_error("tcapi::load failed while writing to temporary file");
      }
      out.close();
    }

    inline void copy_file_to_stream(const std::filesystem::path& path, std::ostream& out) {
      std::ifstream in(path, std::ios::binary);
      if (!in.is_open()) {
        throw std::runtime_error("tcapi::save failed to open temporary file for reading");
      }
      // Inserting in.rdbuf() would report nothing when `out` stops accepting bytes partway, since
      // it fails only when it inserts none; write sets badbit on any short write.
      std::vector<char> buffer(std::size_t{1} << 16U);
      std::streamsize copied = 0;
      while (in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()))
             || in.gcount() > 0) {
        out.write(buffer.data(), in.gcount());
        if (!out) {
          throw std::runtime_error("tcapi::save failed while streaming tensor contents");
        }
        copied += in.gcount();
      }
      if (in.bad()) {
        throw std::runtime_error("tcapi::save failed while reading the temporary file");
      }
      // A saved tensor is never empty, so an empty temporary file means something else truncated
      // it after it was written.
      if (copied == 0) {
        throw std::runtime_error("tcapi::save read nothing from the temporary file");
      }
    }

    inline void load_from_path(const std::filesystem::path& path, cytnx::Tensor& a) {
      std::error_code ec;
      if (!std::filesystem::exists(path, ec)) {
        throw std::runtime_error("tcapi::load could not find file: " + path.string());
      }

      a = cytnx::Tensor::Load(path.string());
    }

    inline cytnx::Tensor load_from_path(const std::filesystem::path& path) {
      cytnx::Tensor result;
      load_from_path(path, result);
      return result;
    }

    // `source` names where the tensor was read from, for the message.
    template <typename ElemT>
    void require_loaded_dtype(const cytnx::Tensor& loaded, const std::string& source) {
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

  }  // namespace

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
      auto tmp_path = make_temp_cytn_file();
      copy_stream_to_file(strg, tmp_path);
      cytnx::Tensor loaded;
      try {
        load_from_path(tmp_path, loaded);
      } catch (...) {
        remove_file_silent(tmp_path);
        throw;
      }
      remove_file_silent(tmp_path);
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
      auto tmp_path = make_temp_cytn_file();
      // A failed open created nothing at tmp_path, so only what follows removes it on failure.
      auto tmp_out = open_for_save(tmp_path);
      try {
        write_and_close(a.backend, tmp_out, tmp_path);
        copy_file_to_stream(tmp_path, strg);
      } catch (...) {
        remove_file_silent(tmp_path);
        throw;
      }
      remove_file_silent(tmp_path);
    }
  };

}  // namespace tcapi::detail
