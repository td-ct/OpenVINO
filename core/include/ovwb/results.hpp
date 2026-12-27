#pragma once

#include <filesystem>
#include <vector>

#include <ovwb/benchmark.hpp>

namespace ovwb {

void writeResultsJson(const std::filesystem::path& path, const std::vector<BenchmarkResult>& results,
                      const std::string& openVinoVersion, const std::string& imagePath);
void writeResultsCsv(const std::filesystem::path& path, const std::vector<BenchmarkResult>& results);

}
