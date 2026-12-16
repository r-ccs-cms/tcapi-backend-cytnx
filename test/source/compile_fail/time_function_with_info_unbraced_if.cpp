// Must not compile: TCAPI_TIME_FUNCTION_WITH_INFO as the unbraced body of an if.
// test/CMakeLists.txt builds this file and expects the compiler to report its Timer variable as
// undeclared.

#include <tcapi/debugging.h>

void time_function_with_info_unbraced_if(bool condition) {
  if (condition) TCAPI_TIME_FUNCTION_WITH_INFO("unbraced", "info");
}
