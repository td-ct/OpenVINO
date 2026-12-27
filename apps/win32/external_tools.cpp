#include "platform.hpp"

#include <windows.h>

#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ovwb::win {
namespace {

bool regularFile(const std::filesystem::path& path) {
    std::error_code error;
    return std::filesystem::is_regular_file(path, error) && !error;
}

std::wstring environmentValue(const wchar_t* name) {
    wchar_t* value = nullptr;
    std::size_t length = 0;
    if (_wdupenv_s(&value, &length, name) != 0 || value == nullptr) {
        return {};
    }
    const std::wstring result(value);
    std::free(value);
    return result;
}

std::optional<std::filesystem::path> findExecutable(const std::wstring& executable) {
    const std::wstring path = environmentValue(L"PATH");
    std::size_t start = 0;
    while (start <= path.size()) {
        const auto separator = path.find(L';', start);
        auto directory = path.substr(start, separator == std::wstring::npos
            ? std::wstring::npos
            : separator - start);
        if (directory.size() >= 2 && directory.front() == L'"' && directory.back() == L'"') {
            directory = directory.substr(1, directory.size() - 2);
        }
        if (!directory.empty()) {
            const std::filesystem::path candidate = std::filesystem::path(directory) / executable;
            if (regularFile(candidate)) {
                return candidate;
            }
        }
        if (separator == std::wstring::npos) {
            break;
        }
        start = separator + 1;
    }

    // PresentMon and vendor telemetry tools are commonly installed outside
    // PATH. These are read-only checks; nothing is downloaded or installed.
    for (const wchar_t* variable : {L"ProgramFiles", L"ProgramFiles(x86)", L"LOCALAPPDATA"}) {
        const std::wstring rootValue = environmentValue(variable);
        if (rootValue.empty()) {
            continue;
        }
        const std::filesystem::path root(rootValue);
        for (const auto& candidate : {
                 root / executable,
                 root / executable.substr(0, executable.find_last_of(L'.')) / executable,
                 root / L"PresentMon" / executable,
                 root / L"Intel" / L"Telemetry" / executable}) {
            if (regularFile(candidate)) {
                return candidate;
            }
        }
    }
    return std::nullopt;
}

}  // namespace

std::vector<ExternalToolStatus> detectExternalTools() {
    struct Definition {
        const wchar_t* executable;
        const char* name;
        const char* description;
    };
    const std::vector<Definition> definitions{
        {L"benchdnn.exe", "benchdnn", "optional oneDNN CPU INT8/BF16 cross-check; --benchdnn runs it when present"},
        {L"benchmark_app.exe", "benchmark_app", "optional external OpenVINO cross-check; not invoked automatically"},
        {L"PresentMon.exe", "PresentMon", "optional Windows GPU telemetry/CSV capture; not invoked automatically"},
        {L"utmon.exe", "Intel Unified Telemetry", "optional vendor GPU telemetry; not invoked automatically"},
        {L"intel_gpu_top.exe", "intel_gpu_top", "Linux-oriented tool; not used as a Windows telemetry backend"},
    };
    std::vector<ExternalToolStatus> result;
    for (const auto& definition : definitions) {
        ExternalToolStatus status;
        status.name = definition.name;
        status.description = definition.description;
        const auto path = findExecutable(definition.executable);
        if (path) {
            status.available = true;
            status.path = *path;
        }
        result.push_back(std::move(status));
    }
    return result;
}

}  // namespace ovwb::win
