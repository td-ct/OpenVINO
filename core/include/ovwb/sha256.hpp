#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace ovwb {

std::string sha256(const void* data, std::size_t size);
std::string sha256File(const std::filesystem::path& path);
bool isSha256(std::string_view value);

}
