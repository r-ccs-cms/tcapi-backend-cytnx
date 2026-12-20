# TCAPI (Tensor Computing Application Programming Interface) - Cytnx Backend

[TCAPI (Tensor Computing Application Programming Interface)](https://doi.org/10.1103/dmx5-95ny) ([arXiv:2512.23917](https://arxiv.org/abs/2512.23917)) is a universal C++ interface for tensor computing libraries. This repository provides the Cytnx backend implementation, allowing TCAPI APIs to work with the [Cytnx](https://github.com/Cytnx-dev/Cytnx) tensor library.

## C++ Standard Requirements

- **Public API**: the function signatures the TCAPI specification declares, all of which C++17 can express
- **TCAPI build and code using it**: C++20. Cytnx's headers require it, and this backend's headers, which include them, use C++20 features as well

## Dependencies

### Required

- **CMake 3.25+**: Required for Cytnx
- **C++20 compiler with a GNU-style command line**: GCC, Clang (AppleClang included), or Intel oneAPI icpx, whose standard library provides `std::format`, which Cytnx requires: libstdc++ from GCC 13 or later, or libc++ from LLVM 17 or later; configure checks for `std::format` and stops with an error when it is missing. With libstdc++, Clang must also be 16 or later, which configure does not check. AppleClang uses the libc++ that comes with Xcode or its Command Line Tools, which carries no LLVM release number
- **Not supported**: compilers that CMake drives with MSVC's `cl` command-line syntax (MSVC, clang-cl, and the Intel oneAPI compilers on Windows); configuring with one stops with an error. Intel's classic `icpc` is not supported either: it cannot compile libstdc++'s `<format>`, which Cytnx requires
- **BLAS/LAPACK**: OpenBLAS recommended
- **Cytnx**: Included as git submodule
- **OpenMP**: For parallel computations

### Optional

- **CUDA**: For GPU acceleration (via Cytnx)

## Quick Start

### 1. Clone with Submodules

```bash
git clone --recursive https://github.com/r-ccs-cms/tcapi-backend-cytnx.git
cd tcapi-backend-cytnx
```

### 2. Install Dependencies

#### macOS with Homebrew

```bash
brew install openblas llvm libomp cmake boost arpack ninja
```

The `brew*` presets build with AppleClang, the system `c++`, unless another compiler is selected; `llvm` is optional.

#### Linux with Intel oneAPI (HPC environments)

```bash
module load intel/oneapi  # Provides icx, icpx, ifort, and MKL
module load boost         # Required by Cytnx
```

ARPACK-NG will be automatically built from source if not found. To use a pre-built ARPACK, set `ARPACK_ROOT` or pass `-DARPACK_ROOT=/path/to/arpack`.

### 3. Configure, Build, and Test

#### Using CMake Presets (Recommended)

**macOS with Homebrew:**

```bash
cmake --preset brew-debug
cmake --build --preset brew-debug
ctest --preset brew-debug
```

**Linux with Intel oneAPI:**

```bash
module load intel/oneapi boost

cmake --preset intel-debug
cmake --build --preset intel-debug
ctest --preset intel-debug
```

Replace `debug` with `release` for optimized builds.

#### Manual Configuration

```bash
cmake -S . -B build \
  -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/macos-homebrew.cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_STANDARD=20 \
  -DBUILD_PYTHON=OFF \
  -DTCAPI_BUILD_TESTS=ON

cmake --build build --parallel 8
```

### Running Tests Directly

```bash
# All tests
./build-debug/test/TCAPITests

# Specific test cases
./build-debug/test/TCAPITests --test-case="*template*"
```

## Usage Example

### Basic Usage with CytnxTensor

```cpp
#include "tcapi/tcapi.h"

int main() {
    using Tensor = tcapi::CytnxTensor<cytnx::cytnx_complex128>;

    tcapi::context_handle_t<Tensor> ctx;
    tcapi::create_context(ctx);

    Tensor a = tcapi::zeros<Tensor>(ctx, {3, 4});
    Tensor b = tcapi::eye<Tensor>(ctx, 3);

    Tensor c = tcapi::copy(ctx, a);
    auto norm_val = tcapi::norm(ctx, b);

    tcapi::show(ctx, b);

    tcapi::destroy_context(ctx);
    return 0;
}
```

### Element-wise Arithmetic

```cpp
#include "tcapi/tcapi.h"

int main() {
    using Tensor = tcapi::CytnxTensor<cytnx::cytnx_complex128>;
    using Elem = tcapi::elem_t<Tensor>;  // std::complex<double>

    tcapi::context_handle_t<Tensor> ctx;
    tcapi::create_context(ctx);

    Tensor tensor = tcapi::allocate<Tensor>(ctx, {100, 100});

    tcapi::for_each(ctx, tensor, [](Elem& elem) {
        elem = std::sqrt(elem) * 2.0;
        elem = elem / std::abs(elem);
    });

    tcapi::destroy_context(ctx);
    return 0;
}
```

- `CytnxTensor<ElemT>` fixes the element type at compile time, so `tcapi::elem_t<Tensor>` resolves to `ElemT` and supports direct arithmetic.
- The wrapper exposes the underlying Cytnx tensor via `Tensor::backend` when lower-level Cytnx APIs are required. `backend` holds the dtype `ElemT` maps to, or is default-constructed, and TCAPI functions assume this. Constructing a `CytnxTensor<ElemT>` from a `cytnx::Tensor` of another dtype throws `std::invalid_argument`. Cytnx operations on `backend` can change its dtype without error, for example in-place `+=` with a complex tensor operand or assigning the result of `.real()`, so code that writes to it must keep the dtype.

### Compiling User Code (C++20)

```bash
g++ -std=c++20 -I<tcapi-install>/include your_code.cpp -lTCAPI -lcytnx
```

## Backend Behavior

The functions follow the TCAPI specification linked above. This section covers behavior specific to this backend.

### Contexts

`tcapi::create_context(ctx)` binds `ctx` to GPU 0 when Cytnx reports a GPU, and to the CPU otherwise. `tcapi::create_context(ctx, gpu_id)` binds it to another GPU, and throws when Cytnx reports no GPU or `gpu_id` is out of range.

### Copying and Moving

`CytnxTensor` cannot be copied: `Tensor b = a;` and `b = a;` do not compile, because TCAPI V1 does not require tensors to be copyable. Duplicate a tensor with `tcapi::copy`, which makes a deep copy, and transfer one with `tcapi::move`, which leaves the source as `Tensor{}`:

```cpp
Tensor b = tcapi::copy<Tensor>(ctx, a);  // b has its own storage
Tensor c = tcapi::move<Tensor>(ctx, b);  // c takes b's storage; b is now Tensor{}
```

A plain `std::move` also compiles, but the moved-from tensor keeps sharing storage with the tensor it was moved into, so a later write through one is visible through the other. Use `tcapi::move` when the source will be used again.

### Saving and Loading

`tcapi::load` reads a file as the element type it was saved with, and throws `std::runtime_error` for any other element type. To get another element type, load the saved one and change it: `tcapi::convert` casts real to complex and between precisions, and `tcapi::real` or `tcapi::imag` take a complex tensor to a real one.

`tcapi::load` from a path accepts only a regular file, not a directory or a FIFO. It reports a missing file, a file that cannot be opened and a file that holds no tensor as `std::runtime_error` naming the path, or "the stream" when loading from a stream. Cytnx does not notice that a file ends early, so loading a truncated or empty file may not throw. What it does then is undefined; it can return wrong elements, for one.

`tcapi::save` writes exactly the file its path names, with or without an extension; unlike `cytnx::Tensor::Save`, it appends no `.cytn` to a path without one. `tcapi::load` therefore reads a tensor back from the same path it was saved to.

`tcapi::save` to a path writes a temporary file beside the target and renames it into place once it is complete, so a failed save leaves an existing file as it was. This needs write permission on the directory as well as on an existing file, and fails for a file that cannot be replaced, such as one that is itself a mount point. A replaced file keeps its read, write and execute permissions, but it is a new file: its owner, group and access control list are those of a newly created one, so another group than before may be able to read it, and other hard links keep the old contents. A symbolic link stays and has its target replaced. A path that names a device or a pipe is written to directly. Do not save to a regular file through the path of a descriptor, such as `/dev/stdout` with the output redirected to a file: the save fails, or replaces the file that the descriptor has open. Saving a default-constructed tensor throws `std::runtime_error` before anything is written.

### Verbose Output

`TCAPI_VERBOSE` controls backend diagnostic output as an integer level clamped to `0`–`2`: `0` (default when unset, empty, negative, or without a leading base-10 integer) disables verbose output, `1` enables function-level output (including `tcapi::trace` pairs on `std::cerr` and function-entry lines on `std::cout`), and `2` also enables scope timing lines on `std::cout`. The environment variable is read once on the first call that reaches `tcapi::debug::get_verbose_level()` and cached for the lifetime of the process.

## Documentation

```bash
# Requires Doxygen and uv
cmake -S documentation -B build/doc
cmake --build build/doc --target GenerateDocs
open build/doc/doxygen/html/index.html
```

## Citation

If you use this backend in your work, please cite the TCAPI paper ([doi:10.1103/dmx5-95ny](https://doi.org/10.1103/dmx5-95ny); preprint [arXiv:2512.23917](https://arxiv.org/abs/2512.23917)).

```bibtex
@article{dmx5-95ny,
  title = {Tensor computing application programming interface: An application-oriented, lightweight API for portable high-performance tensor network computations},
  author = {Sun, Rong-Yang and Shirakawa, Tomonori and Kohshiro, Hidehiko and Sheng, D. N. and Yunoki, Seiji},
  journal = {APS Open Sci.},
  volume = {1},
  pages = {000214},
  numpages = {81},
  year = {2026},
  month = {Nov},
  publisher = {American Physical Society},
  doi = {10.1103/dmx5-95ny},
  url = {https://link.aps.org/doi/10.1103/dmx5-95ny},
  eprint = {2512.23917},
  archivePrefix = {arXiv}
}
```
