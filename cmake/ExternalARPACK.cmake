# ExternalARPACK.cmake
# Automatically downloads and builds ARPACK-NG when not found on the system
#
# This module is used when find_package(ARPACK) fails
# It builds ARPACK-NG from source using the detected BLAS/LAPACK
#
# NOTE: Downloads source during configure phase using FetchContent_Populate,
# but builds during build phase using ExternalProject_Add with SOURCE_DIR

include(FetchContent)
include(ExternalProject)

message(STATUS "ARPACK not found. Will build ARPACK-NG from source.")

# Detect BLAS/LAPACK for ARPACK backend
# This should be MKL when using Intel toolchain
find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)

# Check if Fortran compiler is available (required for ARPACK-NG)
# For Intel compilers, prefer Intel Fortran (ifort/ifx) over GNU Fortran
include(CheckLanguage)

# If using Intel C/C++ compilers, try to find Intel Fortran
if(CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM")
  # Try Intel Fortran compilers in order of preference
  find_program(INTEL_FORTRAN_COMPILER
    NAMES ifx ifort
    HINTS
      ENV{ONEAPI_ROOT}/compiler/latest/linux/bin
      /opt/intel/oneapi/compiler/latest/linux/bin
      ${CMAKE_CXX_COMPILER_DIR}
  )

  if(INTEL_FORTRAN_COMPILER)
    set(CMAKE_Fortran_COMPILER ${INTEL_FORTRAN_COMPILER} CACHE FILEPATH "Fortran compiler" FORCE)
  else()
    message(WARNING "Intel C++ compiler is used, but Intel Fortran compiler not found.\n"
                    "Using system Fortran compiler may cause linking issues.")
  endif()
endif()

# arpack-ng needs a C compiler as well, and this project does not enable C
enable_language(C)

check_language(Fortran)

if(CMAKE_Fortran_COMPILER)
  enable_language(Fortran)
else()
  message(FATAL_ERROR "Fortran compiler not found. ARPACK-NG requires Fortran.\n"
                      "Please install a Fortran compiler (e.g., gfortran or ifort).\n"
                      "For Intel oneAPI: module load intel/oneapi (includes ifort/ifx)")
endif()

# Download ARPACK-NG source during configure phase (network required)
# This uses FetchContent_Populate which only downloads, doesn't configure
FetchContent_Declare(
  arpack-ng
  GIT_REPOSITORY https://github.com/opencollab/arpack-ng.git
  GIT_TAG 3.9.1
  GIT_SHALLOW TRUE
)

FetchContent_Populate(arpack-ng)

# Set up directories for ExternalProject
set(ARPACK_SOURCE_DIR "${arpack-ng_SOURCE_DIR}")
set(ARPACK_BINARY_DIR "${CMAKE_BINARY_DIR}/external/arpack-ng/build")
set(ARPACK_INSTALL_DIR "${CMAKE_BINARY_DIR}/external/arpack-ng/install")

# Convert CMake lists to space-separated strings for ExternalProject
string(REPLACE ";" " " BLAS_LIBRARIES_STR "${BLAS_LIBRARIES}")
string(REPLACE ";" " " LAPACK_LIBRARIES_STR "${LAPACK_LIBRARIES}")

# ExternalProject_Add configures arpack-ng in a separate CMake process, which
# receives only the settings passed to it. Without the ones below it builds for
# whatever the compilers target by default. CMakeLists.txt has already made
# CMAKE_TOOLCHAIN_FILE absolute. The system name, the processor and the find
# roots are left to the toolchain file when there is one.
set(arpack_forwarded_vars
  CMAKE_TOOLCHAIN_FILE
  CMAKE_SYSROOT
  CMAKE_OSX_ARCHITECTURES
  CMAKE_OSX_DEPLOYMENT_TARGET
  CMAKE_OSX_SYSROOT
)
foreach(lang IN ITEMS C CXX Fortran)
  list(APPEND arpack_forwarded_vars CMAKE_${lang}_FLAGS CMAKE_${lang}_COMPILER_TARGET)
endforeach()
if(CMAKE_CROSSCOMPILING AND NOT CMAKE_TOOLCHAIN_FILE)
  list(APPEND arpack_forwarded_vars CMAKE_SYSTEM_NAME CMAKE_SYSTEM_PROCESSOR CMAKE_FIND_ROOT_PATH)
  foreach(kind IN ITEMS PROGRAM LIBRARY INCLUDE PACKAGE)
    list(APPEND arpack_forwarded_vars CMAKE_FIND_ROOT_PATH_MODE_${kind})
  endforeach()
endif()

# The settings go through an initial cache file because ExternalProject_Add, as
# called below, breaks an argument that contains a double quote or a semicolon.
set(arpack_forwarded_settings)
foreach(var IN LISTS arpack_forwarded_vars)
  if(NOT "${${var}}" STREQUAL "")
    string(APPEND arpack_forwarded_settings "set(${var} [==[${${var}}]==] CACHE STRING \"\" FORCE)\n")
  endif()
endforeach()
set(ARPACK_SETTINGS_FILE "${CMAKE_BINARY_DIR}/external/arpack-ng/forwarded-settings.cmake")
file(CONFIGURE OUTPUT "${ARPACK_SETTINGS_FILE}" CONTENT "@arpack_forwarded_settings@" @ONLY)

# Build ARPACK-NG using ExternalProject during build phase (network NOT required)
# arpack-ng would install to lib or lib64 depending on the platform and on
# whether it is cross-compiled; CMAKE_INSTALL_LIBDIR fixes the directory that
# BUILD_BYPRODUCTS and ARPACK_LIBRARY name.
ExternalProject_Add(arpack-ng-build
  SOURCE_DIR ${ARPACK_SOURCE_DIR}
  BINARY_DIR ${ARPACK_BINARY_DIR}
  INSTALL_DIR ${ARPACK_INSTALL_DIR}
  CMAKE_ARGS
    --fresh # drops the settings of an earlier configure that are no longer set
    -C${ARPACK_SETTINGS_FILE}
    -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
    -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
    -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
    -DCMAKE_Fortran_COMPILER=${CMAKE_Fortran_COMPILER}
    -DCMAKE_INSTALL_PREFIX=${ARPACK_INSTALL_DIR}
    -DCMAKE_INSTALL_LIBDIR=lib
    -DBUILD_SHARED_LIBS=OFF
    -DICB=ON
    -DEXAMPLES=OFF
    -DTESTS=OFF
    -DBLAS_LIBRARIES=${BLAS_LIBRARIES_STR}
    -DLAPACK_LIBRARIES=${LAPACK_LIBRARIES_STR}
  BUILD_BYPRODUCTS
    ${ARPACK_INSTALL_DIR}/lib/libarpack.a
  DOWNLOAD_COMMAND ""
  UPDATE_COMMAND ""
  LOG_CONFIGURE ON
  LOG_BUILD ON
)
# Configure arpack-ng again when a forwarded setting or the toolchain file changes
ExternalProject_Add_StepDependencies(arpack-ng-build configure
  "${ARPACK_SETTINGS_FILE}" ${CMAKE_TOOLCHAIN_FILE}
)

# Set variables for use by parent project. They are not cached: the next
# configure would take a cached ARPACK_LIBRARY for an installed ARPACK and skip
# this file.
set(ARPACK_LIBRARY "${ARPACK_INSTALL_DIR}/lib/libarpack.a")
set(ARPACK_LIBRARIES ${ARPACK_LIBRARY})
set(ARPACK_FOUND TRUE)

# Create imported target for ARPACK
add_library(ARPACK::ARPACK STATIC IMPORTED GLOBAL)
set_target_properties(ARPACK::ARPACK PROPERTIES
  IMPORTED_LOCATION "${ARPACK_LIBRARY}"
)

# ARPACK is built with Fortran, so we need to link Fortran runtime libraries
# Find Fortran implicit link libraries
if(CMAKE_Fortran_COMPILER)
  # Get Fortran compiler's implicit link libraries
  execute_process(
    COMMAND ${CMAKE_Fortran_COMPILER} -v
    OUTPUT_VARIABLE FORTRAN_VERSION_OUTPUT
    ERROR_VARIABLE FORTRAN_VERSION_OUTPUT
  )

  # For Intel Fortran, we need ifcore (Fortran runtime)
  if(CMAKE_Fortran_COMPILER_ID MATCHES "IntelLLVM")
    find_library(FORTRAN_IFCORE_LIB NAMES ifcore
      HINTS
        ${CMAKE_Fortran_IMPLICIT_LINK_DIRECTORIES}
        ENV{LIBRARY_PATH}
      PATH_SUFFIXES lib
    )

    if(FORTRAN_IFCORE_LIB)
      set_property(TARGET ARPACK::ARPACK APPEND PROPERTY
        INTERFACE_LINK_LIBRARIES ${FORTRAN_IFCORE_LIB}
      )
    else()
      message(WARNING "Could not find Intel Fortran runtime library (ifcore). Linking may fail.")
    endif()
  endif()
endif()

# Ensure ARPACK is built before targets that depend on it
add_dependencies(ARPACK::ARPACK arpack-ng-build)
