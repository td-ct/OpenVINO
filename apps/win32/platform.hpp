#pragma once

#include <filesystem>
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
std::unique_ptr<IInferenceEngine> createOpenVinoEngine();
std::string openVinoRuntimeVersion();
bool dependencyDetected(const Dependency& dependency, const std::vector<std::string>& availableDevices);
void setBackgroundExecution(bool enabled);

}
