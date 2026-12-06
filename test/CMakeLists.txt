cmake_minimum_required(VERSION 3.25)

project(TCAPITests LANGUAGES CXX)

# ---- Dependencies ----

# Add doctest via CPM.cmake (header-only mode)
include(../cmake/CPM.cmake)
CPMAddPackage(
  NAME doctest
  GITHUB_REPOSITORY doctest/doctest
  VERSION 2.4.12
  DOWNLOAD_ONLY YES
)

if (doctest_ADDED)
  add_library(doctest INTERFACE)
  target_include_directories(doctest INTERFACE ${doctest_SOURCE_DIR})
  add_library(doctest::doctest ALIAS doctest)
endif()

# Configured on its own, this test project is the top-level build of this
# repository, so the warnings default to ON as they do for a configure from the
# root, although TCAPI added below is not the top-level project.
if(PROJECT_IS_TOP_LEVEL)
  option(TCAPI_ENABLE_WARNINGS "Compile TCAPI, its examples and its tests with this repository's warning flags" ON)
endif()

if(NOT TARGET TCAPI::TCAPI)
  CPMAddPackage(NAME TCAPI SOURCE_DIR ${CMAKE_CURRENT_LIST_DIR}/..)
endif()

# ---- Create binary ----

set(sources
    source/conformance_runner.cpp
    source/contract_axis_mapping_test.cpp
    source/main.cpp
    source/tcapi_basic_gpu.cpp
    source/tcapi_itebd_integration.cpp
    source/tcapi_template_test.cpp
    source/tcapi_utilities_tests.cpp
    source/test_adl_user_overloads.cpp
    source/test_cytnx_typed_tensor.cpp
    source/test_diag_nonsquare.cpp
    source/test_extract_sub_noncontig.cpp
    source/test_io_operations.cpp
    source/test_linear_algebra.cpp
    source/test_tensor_operations.cpp
)
add_executable(${PROJECT_NAME} ${sources})
target_link_libraries(${PROJECT_NAME} doctest::doctest TCAPI::TCAPI)
target_include_directories(${PROJECT_NAME} PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../external/tcapict/include)
set_target_properties(${PROJECT_NAME} PROPERTIES CXX_STANDARD 17)
message(STATUS "Created test executable: ${PROJECT_NAME}")

tcapi_enable_warnings(${PROJECT_NAME})

# ---- Add TCAPITests ----

# A configure from the root has already enabled testing before adding this
# directory. This call is for a configure of test/ on its own; after the root's
# call it changes nothing.
enable_testing()
add_test(NAME ${PROJECT_NAME} COMMAND ${PROJECT_NAME})

# Run the examples that read decomposition outputs, so a change to an output's
# shape fails ctest instead of only the example binary. They exist when the
# parent project is configured with BUILD_EXAMPLES (on by default).
foreach(example svd_example simple_tensor_operations)
  if(TARGET ${example})
    add_test(NAME example_${example} COMMAND ${example})
  else()
    message(STATUS "${example} is not built; its ctest entry is not registered")
  endif()
endforeach()

# ---- AddressSanitizer ODR Detection Tests ----

# Apply ASAN ODR configuration to test targets
if(COMMAND configure_asan_odr_detection)
    configure_asan_odr_detection(${PROJECT_NAME})
endif()

# ODR-related test targets removed as they are no longer needed
