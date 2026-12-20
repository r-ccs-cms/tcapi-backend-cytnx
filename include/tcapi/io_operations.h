#pragma once

#include <type_traits>
#include <utility>

#include "tcapi/tensor_traits.h"

namespace tcapi {

  namespace detail {

    template <typename...> struct dependent_false_helper : std::false_type {};

    template <typename... Args> inline constexpr bool dependent_false_v
        = dependent_false_helper<Args...>::value;

    template <typename TenT, typename Storage, typename Enable = void> struct storage_adapter {
      template <typename StorageLike>
      static void load(context_handle_t<TenT>& /*ctx*/, StorageLike&& /*strg*/, TenT& /*a*/) {
        static_assert(dependent_false_v<TenT, StorageLike>,
                      "Unsupported storage type for tcapi::load");
      }

      template <typename StorageLike>
      static TenT load_out(context_handle_t<TenT>& ctx, StorageLike&& strg) {
        TenT result{};
        load(ctx, std::forward<StorageLike>(strg), result);
        return result;
      }

      template <typename StorageLike>
      static void save(context_handle_t<TenT>& /*ctx*/, const TenT& /*a*/, StorageLike& /*strg*/) {
        static_assert(dependent_false_v<TenT, StorageLike>,
                      "Unsupported storage type for tcapi::save");
      }
    };

  }  // namespace detail

  /**
   * @brief Load tensor from storage
   *
   * @tparam TenT Tensor type
   * @tparam Storage Storage type (e.g., file path, memory buffer)
   * @param ctx Context handle for the tensor library
   * @param strg Storage object to load from
   * @return TenT Loaded tensor
   * @throws std::runtime_error when a path does not exist, does not name a regular file (such as
   * a directory or FIFO) or cannot be opened, when a source stream has failed before, reports a
   * read error or is empty, when the temporary copy of a stream cannot be made, or when Cytnx
   * rejects the stored data. For a path, the message names it. A std::bad_alloc passes through
   * unchanged. Cytnx does not notice that a file ends early, so loading a truncated or empty file
   * may not throw. What it does then is undefined; it can return wrong elements, for one.
   * @throws std::runtime_error when the stored tensor's dtype is not the one the element type of
   * TenT maps to
   */
  template <typename TenT, typename Storage>
  inline TenT load(context_handle_t<TenT>& ctx, Storage&& strg) {
    return detail::storage_adapter<TenT, std::decay_t<Storage>>::load_out(
        ctx, std::forward<Storage>(strg));
  }

  /**
   * @brief Save tensor to storage
   *
   * @tparam TenT Tensor type
   * @tparam Storage Storage type (e.g., file path, memory buffer)
   * @param ctx Context handle for the tensor library
   * @param a Tensor to save
   * @param strg Storage object to save to; a temporary binds too, as the
   * forwarding reference TCAPI V1 declares
   * @throws std::runtime_error when `a` is default-constructed, before anything is written
   * @throws std::runtime_error when the save cannot otherwise be completed; for a path, the message
   * names the file and an existing regular file is left unchanged. An exception the
   * destination stream itself throws, or a std::bad_alloc, passes through unchanged.
   */
  template <typename TenT, typename Storage>
  // NOLINTNEXTLINE(cppcoreguidelines-missing-std-forward): tcapi::save takes Storage&& by specification so that a temporary binds, and writes to strg without moving from it
  inline void save(context_handle_t<TenT>& ctx, const TenT& a, Storage&& strg) {
    detail::storage_adapter<TenT, std::decay_t<Storage>>::save(ctx, a, strg);
  }

}  // namespace tcapi

#include "tcapi/detail/cytnx_io_adapter.h"  // IWYU pragma: keep
