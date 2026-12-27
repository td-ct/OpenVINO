#include <ovwb/download.hpp>

#include <stdexcept>

#include <ovwb/sha256.hpp>

namespace ovwb {

void validateDownloadRequest(const DownloadRequest& request) {
    if (!isAllowedOfficialUrl(request.url)) {
        throw std::runtime_error("Download URL is not in the official source allowlist");
    }
    if (request.destination.empty()) {
        throw std::runtime_error("Download destination must not be empty");
    }
    if (!request.expectedSha256.empty() && !isSha256(request.expectedSha256)) {
        throw std::runtime_error("Invalid expected SHA-256");
    }
}

}
