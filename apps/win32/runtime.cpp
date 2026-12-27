#include "platform.hpp"
#include "text.hpp"

#include <windows.h>

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <vector>

namespace ovwb::win {
namespace {

std::vector<DLL_DIRECTORY_COOKIE> directoryCookies;
HMODULE runtimeModule = nullptr;
std::filesystem::path loadedRoot;

std::string runtimeDllName() {
#ifdef _DEBUG
    return "openvinod.dll";
#else
    return "openvino.dll";
#endif
}

std::string otherRuntimeConfigName() {
#ifdef _DEBUG
    return "Release";
#else
    return "Debug";
#endif
}

bool equalsInsensitive(const std::string& left, const std::string& right) {
    return left.size() == right.size() &&
           std::equal(left.begin(), left.end(), right.begin(), [](char a, char b) {
               return std::tolower(static_cast<unsigned char>(a)) ==
                      std::tolower(static_cast<unsigned char>(b));
           });
}

}

void configureOpenVinoRuntime(const std::filesystem::path& runtimeRoot) {
    if (runtimeModule) {
        if (loadedRoot != runtimeRoot) {
            throw std::runtime_error("A different OpenVINO runtime is already loaded");
        }
        return;
    }
    if (!std::filesystem::is_directory(runtimeRoot)) {
        throw std::runtime_error("OpenVINO runtime directory does not exist: " + runtimeRoot.string());
    }
    if (!SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_USER_DIRS)) {
        throw std::runtime_error("SetDefaultDllDirectories failed");
    }
    const std::string dllName = runtimeDllName();
    std::filesystem::path openVinoDll;
    const auto addDirectory = [](const std::filesystem::path& directory) {
        const DLL_DIRECTORY_COOKIE cookie = AddDllDirectory(directory.wstring().c_str());
        if (cookie == 0) {
            throw std::runtime_error("AddDllDirectory failed for " + directory.string());
        }
        directoryCookies.push_back(cookie);
    };
    addDirectory(runtimeRoot);
    const std::string otherConfig = otherRuntimeConfigName();
    for (auto it = std::filesystem::recursive_directory_iterator(runtimeRoot);
         it != std::filesystem::recursive_directory_iterator(); ++it) {
        const auto& entry = *it;
        if (entry.is_directory()) {
            if (equalsInsensitive(entry.path().filename().string(), otherConfig)) {
                // Skip the opposite build config entirely so same-named DLLs
                // (e.g. the NPU compiler) cannot resolve to the wrong binary.
                it.disable_recursion_pending();
                continue;
            }
            addDirectory(entry.path());
        } else if (entry.path().filename() == dllName) {
            openVinoDll = entry.path();
        }
    }
    if (openVinoDll.empty()) {
        throw std::runtime_error(dllName + " was not found below " + runtimeRoot.string());
    }
    runtimeModule = LoadLibraryExW(openVinoDll.wstring().c_str(), nullptr,
                                   LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                   LOAD_LIBRARY_SEARCH_USER_DIRS);
    if (!runtimeModule) {
        throw std::runtime_error("LoadLibraryEx(" + dllName + ") failed with error " + std::to_string(GetLastError()));
    }
    loadedRoot = runtimeRoot;
}

bool openVinoRuntimeAvailable() {
    if (runtimeModule) {
        return true;
    }
    // Probe with the same search semantics the delay-load helper uses, so a
    // missing runtime produces a clean error instead of an unhandled
    // delay-load SEH exception that no catch block can intercept.
    const HMODULE probe = LoadLibraryW(utf8ToWide(runtimeDllName()).c_str());
    if (!probe) {
        return false;
    }
    FreeLibrary(probe);
    return true;
}

}
