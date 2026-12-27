#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

#include <ovwb/dependency_catalog.hpp>

namespace ovwb {

struct DownloadRequest {
    std::string url;
    std::filesystem::path destination;
    std::string expectedSha256;
    std::uint64_t expectedSize = 0;
};

class IDownloader {
public:
    virtual ~IDownloader() = default;
    virtual void download(const DownloadRequest& request) = 0;
};

void validateDownloadRequest(const DownloadRequest& request);

}
