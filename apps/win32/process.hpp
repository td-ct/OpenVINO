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
};

ProcessResult runProcess(const std::wstring& application, const std::wstring& arguments, bool captureOutput);

}
