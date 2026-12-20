#include "tcapi/miscellaneous.h"

#include <cytnx.hpp>
#include <stdexcept>
#include <string>

#include "tcapi/context_handle.h"

namespace tcapi {

  CytnxContextHandle CytnxContextHandle::default_device() {
    CytnxContextHandle ctx;
    if (cytnx::Device.Ngpus > 0) {
      ctx.value_ = cytnx::Device.cuda;
    } else {
      ctx.value_ = cytnx::Device.cpu;
    }
    return ctx;
  }

  CytnxContextHandle CytnxContextHandle::gpu(int gpu_id) {
    if (cytnx::Device.Ngpus == 0) {
      throw std::runtime_error("No CUDA devices available");
    }
    if (gpu_id < 0) {
      throw std::out_of_range("GPU ID must be non-negative");
    }
    if (gpu_id >= cytnx::Device.Ngpus) {
      throw std::out_of_range("GPU ID exceeds available devices (available: "
                              + std::to_string(cytnx::Device.Ngpus) + ")");
    }
    CytnxContextHandle ctx;
    ctx.value_ = cytnx::Device.cuda + gpu_id;
    return ctx;
  }

  // Context management for CytnxContextHandle
  template <> void create_context(CytnxContextHandle& ctx) {
    ctx = CytnxContextHandle::default_device();
  }

  void create_context(CytnxContextHandle& ctx, int gpu_id) {
    ctx = CytnxContextHandle::gpu(gpu_id);
  }

  template <> void destroy_context(CytnxContextHandle& ctx) {
    // No specific cleanup needed
  }

  // All cytnx::Tensor specializations removed
  // CytnxTensor<ElemT> implementations are in cytnx_typed_tensor_impl.h

}  // namespace tcapi
