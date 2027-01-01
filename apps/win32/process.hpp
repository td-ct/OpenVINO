#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <string>
#include <vector>

namespace ovwb::win {

std::wstring quote(const std::wstring& value);

std::vector<unsigned> parseVersion(const std::string& value);
bool versionAtLeast(const std::string& installed, const std::string& required);

struct ProcessResult {
    DWORD exitCode = 1;
    std::string output;
    bool timedOut = false;  // true when the process was terminated after timeoutMs
};

ProcessResult runProcess(const std::wstring& application, const std::wstring& arguments, bool captureOutput);

// Like runProcess, but terminates the process when timeoutMs elapses
// (INFINITE disables the timeout). Captured output produced before the
// termination is still returned.
ProcessResult runProcessWithTimeout(const std::wstring& application, const std::wstring& arguments,
                                    bool captureOutput, DWORD timeoutMs);

}
