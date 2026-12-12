#pragma once

#include <iostream>
#include <sstream>
#include <streambuf>
#include <string>

// Collects what is written to std::cerr while it is in scope.
class CerrCapture {
public:
  CerrCapture() : previous_(std::cerr.rdbuf(captured_.rdbuf())) {}
  CerrCapture(const CerrCapture&) = delete;
  CerrCapture& operator=(const CerrCapture&) = delete;
  CerrCapture(CerrCapture&&) = delete;
  CerrCapture& operator=(CerrCapture&&) = delete;
  ~CerrCapture() { std::cerr.rdbuf(previous_); }
  std::string str() const { return captured_.str(); }

private:
  std::ostringstream captured_;
  std::streambuf* previous_;
};
