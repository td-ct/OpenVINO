#pragma once

#include <string>

namespace ovwb::win {

std::wstring utf8ToWide(const std::string& value);
std::string wideToUtf8(const std::wstring& value);
std::string lowercase(std::string value);

}
