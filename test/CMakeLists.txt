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

# TCAPI's own compile options, its warning flags and AddressSanitizer options,
# are PRIVATE, so no target may inherit them by linking TCAPI. The property read
# here does not hold the options of the libraries TCAPI links.
get_target_property(tcapi_interface_compile_options TCAPI::TCAPI INTERFACE_COMPILE_OPTIONS)
if(tcapi_interface_compile_options)
  message(FATAL_ERROR "TCAPI passes its own compile options to the targets that link it: ${tcapi_interface_compile_options}")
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
    source/test_for_each_order.cpp
    source/test_io_operations.cpp
    source/test_linear_algebra.cpp
    source/test_tensor_operations.cpp
)
add_executable(${PROJECT_NAME} ${sources})
target_link_libraries(${PROJECT_NAME} doctest::doctest TCAPI::TCAPI)
target_include_directories(${PROJECT_NAME} PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../external/tcapict/include)
message(STATUS "Created test executable: ${PROJECT_NAME}")

tcapi_enable_warnings(${PROJECT_NAME})

# ---- Add TCAPITests ----

# A configure from the root has already enabled testing before adding this
# directory. This call is for a configure of test/ on its own; after the root's
# call it changes nothing.
enable_testing()
add_test(NAME ${PROJECT_NAME} COMMAND ${PROJECT_NAME})

# Process-isolated tests for tcapi::trace verbose logging across TCAPI_VERBOSE values.
add_executable(test_trace_verbose source/test_trace_verbose.cpp)
target_link_libraries(test_trace_verbose PRIVATE TCAPI::TCAPI)
target_include_directories(test_trace_verbose PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../external/tcapict/include)
tcapi_enable_warnings(test_trace_verbose)

set(trace_verbose_tests)
foreach(entry IN ITEMS "unset|unset:" "zero|set:0" "text|set:abc" "one|set:1" "two|set:2")
  string(REPLACE "|" ";" entry_parts "${entry}")
  list(GET entry_parts 0 mode)
  list(GET entry_parts 1 env_mod)
  set(test_name "trace_verbose_${mode}")
  add_test(NAME ${test_name} COMMAND test_trace_verbose ${mode})
  set_tests_properties(${test_name} PROPERTIES
    ENVIRONMENT_MODIFICATION "TCAPI_VERBOSE=${env_mod}"
  )
  list(APPEND trace_verbose_tests ${test_name})
endforeach()

# Process-isolated tests of what the timing macros print at each TCAPI_VERBOSE level.
add_executable(test_timing_macros source/test_timing_macros.cpp)
target_link_libraries(test_timing_macros PRIVATE TCAPI::TCAPI)
tcapi_enable_warnings(test_timing_macros)

set(timing_macros_tests)
foreach(level IN ITEMS 0 1 2)
  set(test_name timing_macros_${level})
  add_test(NAME ${test_name} COMMAND test_timing_macros ${level})
  set_tests_properties(${test_name} PROPERTIES
    ENVIRONMENT_MODIFICATION "TCAPI_VERBOSE=set:${level}"
  )
  list(APPEND timing_macros_tests ${test_name})
endforeach()

# source/compile_fail/unbraced_body.cpp puts a timing macro as the unbraced
# body of an if, else, for or while, with no other invocation on its line, which
# must not compile: the macro names its Timer variable in a statement after the
# body, where the variable is out of scope. Each test builds that file for one
# macro and one statement, outside the default build, and passes only when the
# compiler reports that variable as undeclared, as Clang ("use of undeclared
# identifier") and GCC ("was not declared in this scope") word it in the C
# locale, which the tests set. Matching the whole diagnostic from its "error: "
# label, not the variable's name alone, keeps a failure for another reason from
# passing, unless a path or command line in the output itself holds that whole
# diagnostic. The pattern allows color codes and either quote style around the
# name. A target takes TCAPI's include directories without linking TCAPI, so
# its build compiles that one file and nothing whose output could match. The
# tests share one build directory, so they never build at once.
set(compile_fail_diagnostics
  "error: [^ ]*use of undeclared identifier [^ ]*tcapi_timer_[0-9]+"
  "error: [^ ]*tcapi_timer_[0-9]+[^ ]* was not declared in this scope"
)
# The values unbraced_body.cpp selects a macro and a statement by.
set(compile_fail_macros time_function time_function_with_info)
set(compile_fail_with_info 0 1)
set(compile_fail_statements if else for while)
set(compile_fail_body_of 1 2 3 4)
foreach(macro with_info IN ZIP_LISTS compile_fail_macros compile_fail_with_info)
  foreach(statement body_of IN ZIP_LISTS compile_fail_statements compile_fail_body_of)
    set(target compile_fail_${macro}_unbraced_${statement})
    add_library(${target} OBJECT EXCLUDE_FROM_ALL source/compile_fail/unbraced_body.cpp)
    target_compile_definitions(${target} PRIVATE
      COMPILE_FAIL_WITH_INFO=${with_info}
      COMPILE_FAIL_BODY_OF=${body_of}
    )
    target_include_directories(${target} PRIVATE
      $<TARGET_PROPERTY:TCAPI::TCAPI,INTERFACE_INCLUDE_DIRECTORIES>
    )
    target_compile_features(${target} PRIVATE cxx_std_20)
    add_test(NAME ${target}
      COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target ${target} --config $<CONFIG>
    )
    set_tests_properties(${target} PROPERTIES
      PASS_REGULAR_EXPRESSION "${compile_fail_diagnostics}"
      ENVIRONMENT "LC_ALL=C"
      RESOURCE_LOCK tcapi_compile_fail_build
    )
  endforeach()
endforeach()

# Run the examples that read decomposition outputs, so a change to an output's
# shape fails ctest instead of only the example binary. They exist when the
# parent project is configured with BUILD_EXAMPLES (on by default).
foreach(example svd_example simple_tensor_operations)
  if(TARGET ${example})
    add_test(NAME example_${example} COMMAND ${example})
    # configure_asan_odr_detection explains why detect_container_overflow=0 is
    # needed. Options the caller sets in ASAN_OPTIONS are kept and come later,
    # so they take precedence.
    if(TCAPI_ENABLE_ASAN_ODR OR TCAPI_ENABLE_ASAN_ODR_STRICT)
      set_tests_properties(example_${example} PROPERTIES
        ENVIRONMENT_MODIFICATION "ASAN_OPTIONS=path_list_prepend:detect_container_overflow=0"
      )
    endif()
  else()
    message(STATUS "${example} is not built; its ctest entry is not registered")
  endif()
endforeach()

# ---- AddressSanitizer ODR Detection Tests ----

# Apply ASAN ODR configuration to test targets
if(COMMAND configure_asan_odr_detection)
    configure_asan_odr_detection(${PROJECT_NAME})
    configure_asan_odr_detection(test_trace_verbose)
    configure_asan_odr_detection(test_timing_macros)
endif()

get_test_property(${PROJECT_NAME} ENVIRONMENT tcapi_tests_env)
if(tcapi_tests_env)
  set_tests_properties(${trace_verbose_tests} ${timing_macros_tests} PROPERTIES
    ENVIRONMENT "${tcapi_tests_env}"
  )
endif()

# ODR-related test targets removed as they are no longer needed
