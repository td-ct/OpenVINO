#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <ovwb/benchmark.hpp>
#include <ovwb/dependency_catalog.hpp>
#include <ovwb/download.hpp>
#include <ovwb/image.hpp>

namespace ovwb::win {

Image decodeImageFile(const std::filesystem::path& path);
std::optional<std::filesystem::path> chooseImageFile();

struct CacheInfo {
    unsigned level = 0;
    std::string type;  // unified | instruction | data | trace
    std::uint64_t sizeBytes = 0;
    unsigned instances = 0;
};

struct GpuInfo {
    std::string name;
    unsigned vendorId = 0;
    unsigned deviceId = 0;
    std::uint64_t dedicatedVideoMemory = 0;
    std::uint64_t sharedSystemMemory = 0;
};

struct HardwareInfo {
    std::string cpuName;
    std::string cpuVendor;
    unsigned physicalCores = 0;
    unsigned logicalProcessors = 0;
    std::map<unsigned, unsigned> efficiencyClasses;  // efficiency class -> core count
    unsigned approxMHz = 0;
    std::vector<CacheInfo> caches;
    std::vector<GpuInfo> gpus;
    std::vector<std::string> npuNames;
    std::vector<std::string> npuHardwareIds;
};

HardwareInfo queryHardwareInfo();
std::vector<std::string> openVinoDeviceDetails(const std::string& device);

class WinHttpDownloader final : public IDownloader {
public:
    void download(const DownloadRequest& request) override;
};

bool verifyAuthenticode(const std::filesystem::path& path, const std::string& expectedPublisher,
                        std::string& actualSubject);
void extractArchive(const std::filesystem::path& archive, const std::filesystem::path& targetDirectory);
void runInstaller(const std::filesystem::path& installer);
void runWingetInstall(const std::string& packageId);
std::optional<std::filesystem::path> findWingetRuntime(const Dependency& dependency);
void openInBrowser(const std::string& url);
void openWindowsUpdate();
void configureOpenVinoRuntime(const std::filesystem::path& runtimeRoot);
bool openVinoRuntimeAvailable();
std::unique_ptr<IInferenceEngine> createOpenVinoEngine();
std::string openVinoRuntimeVersion();
bool dependencyDetected(const Dependency& dependency, const std::vector<std::string>& availableDevices);
void setBackgroundExecution(bool enabled);

}
