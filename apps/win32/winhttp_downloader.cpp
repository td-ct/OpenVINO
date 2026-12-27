#include "platform.hpp"

#include <windows.h>
#include <winhttp.h>

#include <algorithm>
#include <array>
#include <fstream>
#include <stdexcept>
#include <string>

#include <ovwb/sha256.hpp>

namespace ovwb::win {
namespace {

struct InternetHandle {
    HINTERNET value = nullptr;
    ~InternetHandle() {
        if (value) {
            WinHttpCloseHandle(value);
        }
    }
    InternetHandle() = default;
    InternetHandle(const InternetHandle&) = delete;
    InternetHandle& operator=(const InternetHandle&) = delete;
};

std::wstring utf8ToWide(const std::string& value) {
    if (value.empty()) {
        return {};
    }
    const int size = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(),
                                         static_cast<int>(value.size()), nullptr, 0);
    if (size <= 0) {
        throw std::runtime_error("Invalid UTF-8 URL");
    }
    std::wstring output(static_cast<std::size_t>(size), L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(), static_cast<int>(value.size()),
                        output.data(), size);
    return output;
}

}

void WinHttpDownloader::download(const DownloadRequest& request) {
    validateDownloadRequest(request);
    URL_COMPONENTS parts{};
    parts.dwStructSize = sizeof(parts);
    std::wstring url = utf8ToWide(request.url);
    std::array<wchar_t, 256> host{};
    std::array<wchar_t, 2048> path{};
    std::array<wchar_t, 2048> extraInfo{};
    parts.lpszHostName = host.data();
    parts.dwHostNameLength = static_cast<DWORD>(host.size());
    parts.lpszUrlPath = path.data();
    parts.dwUrlPathLength = static_cast<DWORD>(path.size());
    parts.lpszExtraInfo = extraInfo.data();
    parts.dwExtraInfoLength = static_cast<DWORD>(extraInfo.size());
    if (!WinHttpCrackUrl(url.c_str(), static_cast<DWORD>(url.size()), 0, &parts) ||
        parts.nScheme != INTERNET_SCHEME_HTTPS) {
        throw std::runtime_error("Only valid HTTPS download URLs are supported");
    }
    InternetHandle session;
    session.value = WinHttpOpen(L"OpenVINOWorkbench/1.0", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                                WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!session.value) {
        throw std::runtime_error("WinHttpOpen failed");
    }
    DWORD timeout = 60000;
    WinHttpSetOption(session.value, WINHTTP_OPTION_CONNECT_TIMEOUT, &timeout, sizeof(timeout));
    WinHttpSetOption(session.value, WINHTTP_OPTION_SEND_TIMEOUT, &timeout, sizeof(timeout));
    WinHttpSetOption(session.value, WINHTTP_OPTION_RECEIVE_TIMEOUT, &timeout, sizeof(timeout));
    InternetHandle connection;
    connection.value = WinHttpConnect(session.value, parts.lpszHostName, parts.nPort, 0);
    if (!connection.value) {
        throw std::runtime_error("WinHttpConnect failed");
    }
    std::wstring resource(parts.lpszUrlPath, parts.dwUrlPathLength);
    if (parts.lpszExtraInfo && parts.dwExtraInfoLength > 0) {
        resource.append(parts.lpszExtraInfo, parts.dwExtraInfoLength);
    }
    InternetHandle httpRequest;
    httpRequest.value = WinHttpOpenRequest(connection.value, L"GET", resource.c_str(), nullptr,
                                           WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, WINHTTP_FLAG_SECURE);
    if (!httpRequest.value) {
        throw std::runtime_error("WinHttpOpenRequest failed");
    }
    DWORD secureProtocols = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2 | WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_3;
    WinHttpSetOption(httpRequest.value, WINHTTP_OPTION_SECURE_PROTOCOLS, &secureProtocols, sizeof(secureProtocols));
    if (!WinHttpSendRequest(httpRequest.value, WINHTTP_NO_ADDITIONAL_HEADERS, 0,
                            WINHTTP_NO_REQUEST_DATA, 0, 0, 0) ||
        !WinHttpReceiveResponse(httpRequest.value, nullptr)) {
        throw std::runtime_error("WinHTTP request failed with error " + std::to_string(GetLastError()));
    }
    DWORD status = 0;
    DWORD statusSize = sizeof(status);
    if (!WinHttpQueryHeaders(httpRequest.value, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                             WINHTTP_HEADER_NAME_BY_INDEX, &status, &statusSize, WINHTTP_NO_HEADER_INDEX) ||
        status != 200) {
        throw std::runtime_error("Download HTTP status: " + std::to_string(status));
    }
    if (request.destination.has_parent_path()) {
        std::filesystem::create_directories(request.destination.parent_path());
    }
    const auto temporary = request.destination.string() + ".part";
    std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error("Cannot create download file");
    }
    std::array<char, 65536> buffer{};
    while (true) {
        DWORD available = 0;
        if (!WinHttpQueryDataAvailable(httpRequest.value, &available)) {
            throw std::runtime_error("WinHttpQueryDataAvailable failed");
        }
        if (available == 0) {
            break;
        }
        DWORD read = 0;
        const DWORD requested = std::min<DWORD>(available, static_cast<DWORD>(buffer.size()));
        if (!WinHttpReadData(httpRequest.value, buffer.data(), requested, &read)) {
            throw std::runtime_error("WinHttpReadData failed");
        }
        if (read == 0) {
            break;
        }
        output.write(buffer.data(), read);
        if (!output) {
            throw std::runtime_error("Cannot write download file");
        }
    }
    output.close();
    try {
        if (request.expectedSize != 0 && std::filesystem::file_size(temporary) != request.expectedSize) {
            throw std::runtime_error("Downloaded file size does not match the manifest");
        }
        if (!request.expectedSha256.empty() && sha256File(temporary) != request.expectedSha256) {
            throw std::runtime_error("Downloaded file SHA-256 does not match the manifest");
        }
        if (!MoveFileExW(utf8ToWide(temporary).c_str(), request.destination.wstring().c_str(),
                         MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            throw std::runtime_error("Cannot move verified download into place");
        }
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        throw;
    }
}

}
