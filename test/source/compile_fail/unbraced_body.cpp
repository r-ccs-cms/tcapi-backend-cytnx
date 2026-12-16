// Must not compile: a timing macro as the unbraced body of a statement. test/CMakeLists.txt builds
// this file once for each macro and each statement, which it selects with
// COMPILE_FAIL_WITH_INFO (0 or 1) and COMPILE_FAIL_BODY_OF (1 if, 2 else, 3 for, 4 while), and
// expects the compiler to report the macro's Timer variable as undeclared.

#include <tcapi/debugging.h>

#if COMPILE_FAIL_WITH_INFO
#  define COMPILE_FAIL_INVOCATION TCAPI_TIME_FUNCTION_WITH_INFO("unbraced", "info")
#else
#  define COMPILE_FAIL_INVOCATION TCAPI_TIME_FUNCTION("unbraced")
#endif

void unbraced_body(bool condition, int count) {
#if COMPILE_FAIL_BODY_OF == 1
  if (condition) COMPILE_FAIL_INVOCATION;
#elif COMPILE_FAIL_BODY_OF == 2
  if (condition) {
  } else
    COMPILE_FAIL_INVOCATION;
#elif COMPILE_FAIL_BODY_OF == 3
  for (int i = 0; i < count; ++i) COMPILE_FAIL_INVOCATION;
#elif COMPILE_FAIL_BODY_OF == 4
  while (condition) COMPILE_FAIL_INVOCATION;
#else
#  error "COMPILE_FAIL_BODY_OF must be 1, 2, 3 or 4"
#endif
}
