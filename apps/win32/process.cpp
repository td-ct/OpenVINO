#include "platform.hpp"

#include "process.hpp"
#include "text.hpp"

#include <shellapi.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <stdexcept>
#include <string>
#include <vector>

namespace ovwb::win {
namespace {

bool registryDependencyDetected(const Dependency& dependency) {
    std::wstring path = dependency.detectionPath.wstring();
    const std::wstring root = L"HKLM\\";
    if (!path.starts_with(root)) {
        return false;
    }
    path = path.substr(root.size());
    std::array<wchar_t, 256> version{};
    DWORD size = static_cast<DWORD>(version.size() * sizeof(wchar_t));
    const LONG status = RegGetValueW(HKEY_LOCAL_MACHINE, path.c_str(), L"Version", RRF_RT_REG_SZ,
                                     nullptr, version.data(), &size);
    if (status != ERROR_SUCCESS) {
        return false;
    }
    const std::wstring installedWide(version.data());
    const std::string installed = wideToUtf8(installedWide);
    return versionAtLeast(installed, dependency.version);
}

}

std::wstring quote(const std::wstring& value) {
    std::wstring output = L"\"";
    std::size_t backslashes = 0;
    for (const wchar_t c : value) {
        if (c == L'\\') {
            ++backslashes;
        } else if (c == L'\"') {
            output.append(backslashes * 2 + 1, L'\\');
            output.push_back(L'\"');
            backslashes = 0;
        } else {
            output.append(backslashes, L'\\');
            backslashes = 0;
            output.push_back(c);
        }
    }
    output.append(backslashes * 2, L'\\');
    output.push_back(L'\"');
    return output;
}

ProcessResult runProcessWithTimeout(const std::wstring& application, const std::wstring& arguments,
                                    bool captureOutput, DWORD timeoutMs) {
    std::wstring commandLine = quote(application);
    if (!arguments.empty()) {
        commandLine += L" " + arguments;
    }
    std::vector<wchar_t> mutableCommand(commandLine.begin(), commandLine.end());
    mutableCommand.push_back(L'\0');
    HANDLE readPipe = nullptr;
    HANDLE writePipe = nullptr;
    if (captureOutput) {
        SECURITY_ATTRIBUTES security{sizeof(security), nullptr, TRUE};
        if (!CreatePipe(&readPipe, &writePipe, &security, 0) ||
            !SetHandleInformation(readPipe, HANDLE_FLAG_INHERIT, 0)) {
            throw std::runtime_error("Cannot create process output pipe");
        }
    }
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    if (captureOutput) {
        startup.dwFlags = STARTF_USESTDHANDLES;
        startup.hStdOutput = writePipe;
        startup.hStdError = writePipe;
    }
    const BOOL created = CreateProcessW(application.c_str(), mutableCommand.data(), nullptr, nullptr,
                                        captureOutput ? TRUE : FALSE,
                                        captureOutput ? CREATE_NO_WINDOW : 0, nullptr, nullptr,
                                        &startup, &process);
    if (captureOutput) {
        if (writePipe) CloseHandle(writePipe);
    }
    if (!created) {
        if (captureOutput) {
            CloseHandle(readPipe);
        }
        throw std::runtime_error("CreateProcess failed with error " + std::to_string(GetLastError()) +
                                 " for " + wideToUtf8(application));
    }
    ProcessResult result;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    if (captureOutput) {
        std::array<char, 4096> buffer{};
        bool exited = false;
        while (!exited) {
            // Drain whatever is available without blocking.
            for (;;) {
                DWORD available = 0;
                if (!PeekNamedPipe(readPipe, nullptr, 0, nullptr, &available, nullptr) || available == 0) {
                    break;
                }
                DWORD read = 0;
                const DWORD chunk = (std::min)(available, static_cast<DWORD>(buffer.size()));
                if (!ReadFile(readPipe, buffer.data(), chunk, &read, nullptr) || read == 0) {
                    break;
                }
                result.output.append(buffer.data(), read);
            }
            const DWORD waitResult = WaitForSingleObject(process.hProcess, 15);
            if (waitResult == WAIT_OBJECT_0) {
                exited = true;
            } else if (waitResult != WAIT_TIMEOUT) {
                CloseHandle(readPipe);
                CloseHandle(process.hThread);
                CloseHandle(process.hProcess);
                throw std::runtime_error("WaitForSingleObject failed with error " +
                                         std::to_string(GetLastError()));
            } else if (timeoutMs != INFINITE && std::chrono::steady_clock::now() >= deadline) {
                result.timedOut = true;
                TerminateProcess(process.hProcess, 1);
                WaitForSingleObject(process.hProcess, INFINITE);
                exited = true;
            }
        }
        // Final drain: the process is gone, so ReadFile returns the remaining
        // bytes and then fails with ERROR_BROKEN_PIPE instead of blocking.
        for (;;) {
            DWORD read = 0;
            if (!ReadFile(readPipe, buffer.data(), static_cast<DWORD>(buffer.size()), &read, nullptr) ||
                read == 0) {
                break;
            }
            result.output.append(buffer.data(), read);
        }
        CloseHandle(readPipe);
    } else {
        const DWORD waitResult = WaitForSingleObject(process.hProcess, timeoutMs);
        if (waitResult == WAIT_TIMEOUT) {
            result.timedOut = true;
            TerminateProcess(process.hProcess, 1);
        }
        WaitForSingleObject(process.hProcess, INFINITE);
    }
    GetExitCodeProcess(process.hProcess, &result.exitCode);
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    return result;
}

ProcessResult runProcess(const std::wstring& application, const std::wstring& arguments, bool captureOutput) {
    return runProcessWithTimeout(application, arguments, captureOutput, INFINITE);
}

std::vector<unsigned> parseVersion(const std::string& value) {
    std::vector<unsigned> parts;
    std::size_t start = 0;
    while (start < value.size()) {
        const auto end = value.find('.', start);
        const auto part = value.substr(start, end == std::string::npos ? std::string::npos : end - start);
        if (part.empty() || !std::all_of(part.begin(), part.end(), [](unsigned char c) { return std::isdigit(c); })) {
            return {};
        }
        parts.push_back(static_cast<unsigned>(std::stoul(part)));
        if (end == std::string::npos) {
            break;
        }
        start = end + 1;
    }
    return parts;
}

bool versionAtLeast(const std::string& installed, const std::string& required) {
    const auto left = parseVersion(installed);
    const auto right = parseVersion(required);
    if (left.empty() || right.empty()) {
        return !installed.empty();
    }
    const auto count = std::max(left.size(), right.size());
    for (std::size_t i = 0; i < count; ++i) {
        const unsigned a = i < left.size() ? left[i] : 0;
        const unsigned b = i < right.size() ? right[i] : 0;
        if (a != b) {
            return a > b;
        }
    }
    return true;
}

void extractArchive(const std::filesystem::path& archive, const std::filesystem::path& targetDirectory) {
    if (std::filesystem::exists(targetDirectory)) {
        throw std::runtime_error("Target directory already exists: " + targetDirectory.string());
    }
    std::filesystem::create_directories(targetDirectory.parent_path());
    const auto temporary = targetDirectory.parent_path() /
        (".ovwb-extract-" + std::to_string(GetCurrentProcessId()));
    std::error_code ignored;
    std::filesystem::remove_all(temporary, ignored);
    std::filesystem::create_directories(temporary);
    try {
        std::array<wchar_t, MAX_PATH> systemDirectory{};
        const UINT length = GetSystemDirectoryW(systemDirectory.data(), static_cast<UINT>(systemDirectory.size()));
        if (length == 0 || length >= systemDirectory.size()) {
            throw std::runtime_error("Cannot locate Windows system directory");
        }
        const std::wstring tar = std::wstring(systemDirectory.data(), length) + L"\\tar.exe";
        const auto result = runProcess(tar, L"-xf " + quote(archive.wstring()) + L" -C " + quote(temporary.wstring()), true);
        if (result.exitCode != 0) {
            throw std::runtime_error("Archive extraction failed: " + result.output);
        }
        std::vector<std::filesystem::path> entries;
        for (const auto& entry : std::filesystem::directory_iterator(temporary)) {
            entries.push_back(entry.path());
        }
        if (entries.size() == 1 && std::filesystem::is_directory(entries.front())) {
            std::filesystem::rename(entries.front(), targetDirectory);
            std::filesystem::remove_all(temporary);
        } else {
            std::filesystem::rename(temporary, targetDirectory);
        }
    } catch (...) {
        std::filesystem::remove_all(temporary, ignored);
        throw;
    }
}

void runInstaller(const std::filesystem::path& installer) {
    const std::wstring installerPath = installer.wstring();
    SHELLEXECUTEINFOW execute{};
    execute.cbSize = sizeof(execute);
    execute.fMask = SEE_MASK_NOCLOSEPROCESS;
    execute.lpVerb = L"runas";
    execute.lpFile = installerPath.c_str();
    execute.nShow = SW_SHOWNORMAL;
    if (!ShellExecuteExW(&execute)) {
        throw std::runtime_error("Installer could not be started");
    }
    if (execute.hProcess) {
        WaitForSingleObject(execute.hProcess, INFINITE);
        DWORD exitCode = 1;
        GetExitCodeProcess(execute.hProcess, &exitCode);
        CloseHandle(execute.hProcess);
        if (exitCode != 0 && exitCode != 3010 && exitCode != 1641) {
            throw std::runtime_error("Installer exit code: " + std::to_string(exitCode));
        }
    }
}

void runWingetInstall(const std::string& packageId) {
    if (packageId.empty() || !std::all_of(packageId.begin(), packageId.end(), [](unsigned char c) {
        return std::isalnum(c) || c == '.' || c == '-';
    })) {
        throw std::runtime_error("Invalid WinGet package id");
    }
    const std::wstring id(packageId.begin(), packageId.end());
    const auto result = runProcess(L"winget.exe",
        L"install --id " + id + L" --exact --source winget --accept-package-agreements --accept-source-agreements",
        true);
    if (result.exitCode != 0) {
        throw std::runtime_error("WinGet installation failed: " + result.output);
    }
}

std::optional<std::filesystem::path> findWingetRuntime(const Dependency& dependency) {
    const std::string prefix = "Intel.OpenVINOToolkit.";
    const std::string id = dependency.detectionPath.string();
    if (!id.starts_with(prefix)) {
        return std::nullopt;
    }
    const std::string packageName = "IntelCorporation.OpenVINOToolkit." + id.substr(prefix.size());
    if (!std::all_of(packageName.begin(), packageName.end(), [](unsigned char c) {
        return std::isalnum(c) || c == '.' || c == '-';
    })) {
        return std::nullopt;
    }
    try {
        const std::string command = "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; "
            "$pkg=Get-AppxPackage -Name '" + packageName + "'; if ($pkg) { $pkg.InstallLocation }";
        const auto result = runProcess(L"powershell.exe",
            utf8ToWide("-NoProfile -NonInteractive -Command \"" + command + "\""), true);
        if (result.exitCode != 0) {
            return std::nullopt;
        }
        auto output = result.output;
        while (!output.empty() && std::isspace(static_cast<unsigned char>(output.back()))) {
            output.pop_back();
        }
        const auto first = output.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) {
            return std::nullopt;
        }
        output = output.substr(first);
        const std::filesystem::path runtimePath(utf8ToWide(output));
        return std::filesystem::is_directory(runtimePath)
            ? std::optional<std::filesystem::path>(runtimePath)
            : std::nullopt;
    } catch (...) {
        return std::nullopt;
    }
}

void openInBrowser(const std::string& url) {
    if (!isAllowedOfficialUrl(url)) {
        throw std::runtime_error("URL is not in the official source allowlist");
    }
    const std::wstring wideUrl = utf8ToWide(url);
    const auto result = reinterpret_cast<INT_PTR>(ShellExecuteW(nullptr, L"open", wideUrl.c_str(),
                                                                nullptr, nullptr, SW_SHOWNORMAL));
    if (result <= 32) {
        throw std::runtime_error("Cannot open official download page");
    }
}

void openWindowsUpdate() {
    ShellExecuteW(nullptr, L"open", L"ms-settings:windowsupdate", nullptr, nullptr, SW_SHOWNORMAL);
}

bool dependencyDetected(const Dependency& dependency, const std::vector<std::string>& availableDevices) {
    if (dependency.detectionType == "file") {
        return std::filesystem::exists(dependency.detectionPath);
    }
    if (dependency.detectionType == "device") {
        return std::find(availableDevices.begin(), availableDevices.end(), dependency.detectionPath.string()) !=
               availableDevices.end();
    }
    if (dependency.detectionType == "registry") {
        return registryDependencyDetected(dependency);
    }
    if (dependency.detectionType == "package") {
        try {
            const std::wstring id = dependency.detectionPath.wstring();
            const auto result = runProcess(L"winget.exe", L"list --id " + id + L" --exact --source winget", true);
            return result.exitCode == 0 &&
                   lowercase(result.output).find(lowercase(dependency.detectionPath.string())) != std::string::npos;
        } catch (...) {
            return false;
        }
    }
    return dependency.detectionType == "none";
}

void setBackgroundExecution(bool enabled) {
    SetPriorityClass(GetCurrentProcess(), enabled ? BELOW_NORMAL_PRIORITY_CLASS : NORMAL_PRIORITY_CLASS);
    SetThreadPriority(GetCurrentThread(), enabled ? THREAD_PRIORITY_BELOW_NORMAL : THREAD_PRIORITY_NORMAL);
}

}
