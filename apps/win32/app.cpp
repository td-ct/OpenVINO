#include "app.hpp"

#include "platform.hpp"
#include "text.hpp"

#include <windows.h>
#include <shlobj.h>
#include <knownfolders.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <ovwb/image.hpp>
#include <ovwb/postprocessing.hpp>
#include <ovwb/preprocessing.hpp>
#include <ovwb/results.hpp>
#include <ovwb/sha256.hpp>

namespace ovwb {
namespace {

std::filesystem::path pathFromUtf8(const std::string& value) {
    return std::filesystem::path(win::utf8ToWide(value));
}

std::filesystem::path moduleDirectory() {
    std::array<wchar_t, 32768> buffer{};
    const DWORD size = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (size == 0 || size >= buffer.size()) {
        throw std::runtime_error("Cannot determine application directory");
    }
    return std::filesystem::path(std::wstring(buffer.data(), size)).parent_path();
}

std::filesystem::path defaultDataRoot() {
    PWSTR knownPath = nullptr;
    const HRESULT result = SHGetKnownFolderPath(FOLDERID_LocalAppData, 0, nullptr, &knownPath);
    if (FAILED(result)) {
        throw std::runtime_error("Cannot determine local application data directory");
    }
    std::filesystem::path root(knownPath);
    CoTaskMemFree(knownPath);
    return root / L"OpenVINOWorkbench";
}

std::size_t parseSize(const std::string& value, bool allowZero = false) {
    std::size_t consumed = 0;
    const auto parsed = std::stoull(value, &consumed);
    if (consumed != value.size() || (!allowZero && parsed == 0)) {
        throw std::invalid_argument("Invalid numeric argument: " + value);
    }
    return static_cast<std::size_t>(parsed);
}

double parsePositiveDouble(const std::string& value) {
    std::size_t consumed = 0;
    const double parsed = std::stod(value, &consumed);
    if (consumed != value.size() || parsed <= 0.0) {
        throw std::invalid_argument("Invalid numeric argument: " + value);
    }
    return parsed;
}

std::string fileNameFromUrl(const std::string& url) {
    const auto query = url.find('?');
    const auto end = query == std::string::npos ? url.size() : query;
    const auto slash = url.rfind('/', end);
    const auto name = url.substr(slash == std::string::npos ? 0 : slash + 1,
                                 end - (slash == std::string::npos ? 0 : slash + 1));
    if (name.empty()) {
        throw std::runtime_error("URL does not contain a file name");
    }
    return name;
}

std::string formatBytes(std::uint64_t bytes) {
    std::ostringstream out;
    if (bytes >= 1024ull * 1024 * 1024) {
        out << std::fixed << std::setprecision(1) << static_cast<double>(bytes) / (1024.0 * 1024 * 1024) << " GB";
    } else if (bytes >= 1024 * 1024) {
        out << std::fixed << std::setprecision(1) << static_cast<double>(bytes) / (1024.0 * 1024) << " MB";
    } else if (bytes >= 1024) {
        out << bytes / 1024 << " KB";
    } else {
        out << bytes << " B";
    }
    return out.str();
}

struct Settings {
    std::string command = "interactive";
    std::string modelSelection = "all";
    std::string matrix = "recommended";
    std::string dependencyId;
    std::filesystem::path resourceRoot;
    std::filesystem::path dataRoot;
    std::filesystem::path runtimeRoot;
    std::filesystem::path imagePath;
    std::filesystem::path outputPrefix;
    std::size_t iterations = 20;
    std::size_t warmupIterations = 3;
    double flopsGflops = 0.0;
    std::uint64_t syntheticSize = 4096;
    std::string syntheticDevice = "all";
    bool syntheticSweep = true;
    bool syntheticTurbo = true;
    std::string powerScheme;
    bool boostPower = false;
    bool background = false;
    bool imageSelected = false;
    std::chrono::milliseconds backgroundDelay{0};
};

// Temporary system-wide power boost for a measurement run. Restores the
// previous scheme on destruction (normal exit, exception) and via the
// Ctrl+C/close handler installed by beginPowerBoost.
class PowerBoostGuard {
public:
    explicit PowerBoostGuard(bool enabled) {
        if (!enabled) {
            return;
        }
        active_ = win::beginPowerBoost(state_);
        if (active_) {
            std::cout << "Power boost: '" << state_.previousName
                      << "' -> High performance (system-wide, restored after this run; active: "
                      << win::activePowerScheme() << ")\n";
        } else {
            std::cout << "Power boost unavailable, continuing without\n";
        }
    }
    ~PowerBoostGuard() {
        if (!active_) {
            return;
        }
        win::endPowerBoost(state_);
        std::cout << "Power scheme restored: " << win::activePowerScheme() << '\n';
    }
    PowerBoostGuard(const PowerBoostGuard&) = delete;
    PowerBoostGuard& operator=(const PowerBoostGuard&) = delete;

private:
    win::PowerBoostState state_;
    bool active_ = false;
};

class Application {
public:
    int run(const std::vector<std::string>& arguments) {
        parseArguments(arguments);
        if (settings_.command == "help") {
            printHelp();
            return 0;
        }
        if (settings_.command == "open-update") {
            win::openWindowsUpdate();
            return 0;
        }
        initialize();
        if (settings_.command == "interactive") {
            return interactive();
        }
        if (settings_.command == "check") {
            systemCheck();
        } else if (settings_.command == "download-runtime") {
            installDependency("openvino-runtime-archive");
        } else if (settings_.command == "download-models") {
            downloadModels(settings_.modelSelection);
        } else if (settings_.command == "install") {
            installDependency(settings_.dependencyId);
        } else if (settings_.command == "benchmark") {
            runBenchmark();
        } else if (settings_.command == "synthetic") {
            runSynthetic();
        } else if (settings_.command == "power-scheme") {
            changePowerScheme();
        } else {
            throw std::invalid_argument("Unknown command: " + settings_.command);
        }
        return 0;
    }

private:
    Settings settings_;
    std::vector<ModelDescriptor> models_;
    std::vector<Dependency> dependencies_;
    std::filesystem::path standardImage_;
    std::vector<BenchmarkResult> lastResults_;
    mutable std::string runtimeKey_;

    void setCommand(const std::string& command) {
        if (settings_.command != "interactive") {
            throw std::invalid_argument("Only one command may be specified");
        }
        settings_.command = command;
    }

    static std::string requireValue(const std::vector<std::string>& arguments, std::size_t& index) {
        if (index + 1 >= arguments.size()) {
            throw std::invalid_argument("Missing value after " + arguments[index]);
        }
        return arguments[++index];
    }

    void parseArguments(const std::vector<std::string>& arguments) {
        for (std::size_t i = 0; i < arguments.size(); ++i) {
            const auto& argument = arguments[i];
            if (argument == "--help" || argument == "-h") setCommand("help");
            else if (argument == "--check") setCommand("check");
            else if (argument == "--download-runtime") setCommand("download-runtime");
            else if (argument == "--download-models") setCommand("download-models");
            else if (argument == "--benchmark") setCommand("benchmark");
            else if (argument == "--synthetic") setCommand("synthetic");
            else if (argument == "--power-scheme") {
                setCommand("power-scheme");
                settings_.powerScheme = requireValue(arguments, i);
            }
            else if (argument == "--open-update") setCommand("open-update");
            else if (argument == "--install") {
                setCommand("install");
                settings_.dependencyId = requireValue(arguments, i);
            } else if (argument == "--resource-root") settings_.resourceRoot = pathFromUtf8(requireValue(arguments, i));
            else if (argument == "--data-root") settings_.dataRoot = pathFromUtf8(requireValue(arguments, i));
            else if (argument == "--runtime-root") settings_.runtimeRoot = pathFromUtf8(requireValue(arguments, i));
            else if (argument == "--image") {
                settings_.imagePath = pathFromUtf8(requireValue(arguments, i));
                settings_.imageSelected = true;
            } else if (argument == "--model") settings_.modelSelection = requireValue(arguments, i);
            else if (argument == "--matrix") settings_.matrix = requireValue(arguments, i);
            else if (argument == "--iterations") settings_.iterations = parseSize(requireValue(arguments, i));
            else if (argument == "--warmup") settings_.warmupIterations = parseSize(requireValue(arguments, i), true);
            else if (argument == "--flops") settings_.flopsGflops = parsePositiveDouble(requireValue(arguments, i));
            else if (argument == "--size") {
                settings_.syntheticSize = parseSize(requireValue(arguments, i));
                settings_.syntheticSweep = false;
            }
            else if (argument == "--sweep") settings_.syntheticSweep = true;
            else if (argument == "--boost-power") settings_.boostPower = true;
            else if (argument == "--turbo") {
                const std::string value = requireValue(arguments, i);
                if (value == "on" || value == "true" || value == "1") settings_.syntheticTurbo = true;
                else if (value == "off" || value == "false" || value == "0") settings_.syntheticTurbo = false;
                else throw std::invalid_argument("Invalid turbo value (expected on|off): " + value);
            }
            else if (argument == "--device") settings_.syntheticDevice = requireValue(arguments, i);
            else if (argument == "--background") settings_.background = true;
            else if (argument == "--background-delay-ms") {
                settings_.backgroundDelay = std::chrono::milliseconds(parseSize(requireValue(arguments, i), true));
                settings_.background = true;
            } else if (argument == "--output") settings_.outputPrefix = pathFromUtf8(requireValue(arguments, i));
            else throw std::invalid_argument("Unknown argument: " + argument);
        }
    }

    static std::filesystem::path absoluteNormalized(const std::filesystem::path& path) {
        return std::filesystem::absolute(path).lexically_normal();
    }

    static std::filesystem::path rebase(const std::filesystem::path& path,
                                        const std::filesystem::path& oldRoot,
                                        const std::filesystem::path& newRoot) {
        const auto relative = path.lexically_relative(oldRoot);
        if (relative.empty() || *relative.begin() == "..") {
            throw std::runtime_error("Manifest path escapes the resource root: " + path.string());
        }
        return (newRoot / relative).lexically_normal();
    }

    void initialize() {
        settings_.resourceRoot = absoluteNormalized(
            settings_.resourceRoot.empty() ? moduleDirectory() : settings_.resourceRoot);
        settings_.dataRoot = absoluteNormalized(
            settings_.dataRoot.empty() ? defaultDataRoot() : settings_.dataRoot);
        std::filesystem::create_directories(settings_.dataRoot);
        models_ = loadModelCatalog(settings_.resourceRoot / "config" / "models.json");
        dependencies_ = loadDependencyCatalog(settings_.resourceRoot / "config" / "dependencies.json");
        for (auto& model : models_) {
            model.localPath = rebase(model.localPath, settings_.resourceRoot, settings_.dataRoot);
            model.labelsPath = settings_.resourceRoot / "assets" / model.labelsPath.filename();
        }
        for (auto& dependency : dependencies_) {
            if (dependency.detectionType == "file") {
                dependency.detectionPath = rebase(dependency.detectionPath, settings_.resourceRoot, settings_.dataRoot);
            }
            if (dependency.action == InstallAction::Extract) {
                dependency.targetPath = rebase(dependency.targetPath, settings_.resourceRoot, settings_.dataRoot);
            }
        }
        standardImage_ = settings_.resourceRoot / "assets" / "standard-image.jpg";
        if (!settings_.imageSelected) {
            settings_.imagePath = standardImage_;
        }
    }

    const Dependency& findDependency(const std::string& id) const {
        for (const auto& dependency : dependencies_) {
            if (dependency.id == id) {
                return dependency;
            }
        }
        throw std::out_of_range("Unknown dependency: " + id);
    }

    bool confirm(const std::string& message) const {
        std::cout << message << " [y/N] " << std::flush;
        std::string answer;
        if (!std::getline(std::cin, answer)) {
            return false;
        }
        std::transform(answer.begin(), answer.end(), answer.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        return answer == "y" || answer == "yes" || answer == "j" || answer == "ja";
    }

    std::unique_ptr<IInferenceEngine> ensureEngine() const {
        std::string expectedVersion;
        std::string key = "system";
        if (!settings_.runtimeRoot.empty()) {
            win::configureOpenVinoRuntime(settings_.runtimeRoot);
            key = "root:" + settings_.runtimeRoot.string();
        } else {
            const auto& archive = findDependency("openvino-runtime-archive");
            if (std::filesystem::exists(archive.detectionPath)) {
                win::configureOpenVinoRuntime(archive.targetPath);
                expectedVersion = archive.version;
                key = "archive:" + archive.targetPath.string();
            } else {
                const auto& winget = findDependency("openvino-runtime-winget");
                const auto location = win::findWingetRuntime(winget);
                if (location) {
                    win::configureOpenVinoRuntime(*location);
                    expectedVersion = winget.version;
                    key = "winget:" + location->string();
                }
            }
        }
        if (!runtimeKey_.empty() && runtimeKey_ != key) {
            throw std::runtime_error("Runtime change requires an application restart");
        }
        if (key == "system" && !win::openVinoRuntimeAvailable()) {
            throw std::runtime_error("No OpenVINO runtime found. Download it with menu option 2 "
                                     "or install the WinGet package Intel.OpenVINOToolkit.");
        }
        auto engine = win::createOpenVinoEngine();
        if (!expectedVersion.empty()) {
            const auto actualVersion = win::openVinoRuntimeVersion();
            if (actualVersion.find(expectedVersion) == std::string::npos) {
                throw std::runtime_error("OpenVINO version mismatch: expected " + expectedVersion +
                                         ", loaded " + actualVersion);
            }
        }
        runtimeKey_ = key;
        return engine;
    }

    void changePowerScheme() {
        std::cout << "Active power scheme: " << win::activePowerScheme() << '\n';
        if (!confirm("Switch the system-wide power scheme to '" + settings_.powerScheme + "'?")) {
            std::cout << "Cancelled\n";
            return;
        }
        if (!win::setActivePowerScheme(settings_.powerScheme)) {
            throw std::runtime_error("Unknown or rejected power scheme: " + settings_.powerScheme +
                                     " (allowed: high-performance, balanced, power-saver)");
        }
        std::cout << "Active power scheme: " << win::activePowerScheme() << '\n';
    }

    void systemCheck() const {
        std::cout << "Resource root: " << settings_.resourceRoot << '\n';
        std::cout << "Data root: " << settings_.dataRoot << '\n';
        if (!settings_.runtimeRoot.empty()) {
            std::cout << "Runtime root: " << settings_.runtimeRoot << '\n';
        }
        const std::string powerScheme = win::activePowerScheme();
        std::cout << "Power scheme: " << powerScheme;
        if (powerScheme != "High performance") {
            std::cout << "  (for max-performance measurements switch to High performance:"
                         " --power-scheme high-performance)";
        }
        std::cout << '\n';
        std::vector<std::string> devices;
        try {
            auto engine = ensureEngine();
            devices = engine->availableDevices();
            std::cout << "OpenVINO version: " << win::openVinoRuntimeVersion() << '\n';
            std::cout << "Available devices: ";
            for (const auto& device : devices) std::cout << device << ' ';
            std::cout << '\n';
        } catch (const std::exception& error) {
            std::cout << "OpenVINO is not ready: " << error.what() << '\n';
        }
        const win::HardwareInfo hardware = win::queryHardwareInfo();
        std::cout << "Hardware:\n";
        std::cout << "  CPU: " << (hardware.cpuName.empty() ? "unknown" : hardware.cpuName);
        if (!hardware.cpuVendor.empty()) {
            std::cout << " [" << hardware.cpuVendor << "]";
        }
        std::cout << '\n';
        std::cout << "    cores: " << hardware.physicalCores << " physical / " << hardware.logicalProcessors << " logical";
        if (hardware.efficiencyClasses.size() > 1) {
            std::cout << " (efficiency classes:";
            for (const auto& [role, count] : hardware.efficiencyClasses) {
                std::cout << " " << role << "=" << count;
            }
            std::cout << ")";
        }
        std::cout << '\n';
        if (hardware.approxMHz > 0) {
            std::cout << "    clock: approx. " << hardware.approxMHz << " MHz (max)\n";
        }
        for (const auto& cache : hardware.caches) {
            std::cout << "    cache L" << cache.level << " " << cache.type << ": " << formatBytes(cache.sizeBytes);
            if (cache.instances > 1) {
                std::cout << " x" << cache.instances;
            }
            std::cout << '\n';
        }
        if (hardware.gpus.empty()) {
            std::cout << "  GPU: none detected\n";
        }
        for (const auto& gpu : hardware.gpus) {
            std::cout << "  GPU: " << gpu.name << " [vendor 0x" << std::hex << gpu.vendorId << ", device 0x"
                      << gpu.deviceId << std::dec << "]\n";
            std::cout << "    memory: " << formatBytes(gpu.dedicatedVideoMemory) << " dedicated, "
                      << formatBytes(gpu.sharedSystemMemory) << " shared\n";
        }
        std::cout << "  NPU: ";
        if (!hardware.npuNames.empty()) {
            for (std::size_t i = 0; i < hardware.npuNames.size(); ++i) {
                if (i > 0) std::cout << ", ";
                std::cout << hardware.npuNames[i];
            }
            if (!hardware.npuHardwareIds.empty()) {
                std::cout << " [" << hardware.npuHardwareIds.front() << "]";
            }
        } else if (std::find(devices.begin(), devices.end(), "NPU") != devices.end()) {
            std::cout << "detected by OpenVINO (driver active)";
        } else {
            std::cout << "not found";
        }
        std::cout << '\n';
        for (const auto& device : devices) {
            std::vector<std::string> details;
            try {
                details = win::openVinoDeviceDetails(device);
            } catch (const std::exception& error) {
                std::cout << "  " << device << " (OpenVINO) details unavailable: " << error.what() << '\n';
                continue;
            }
            if (details.empty()) {
                continue;
            }
            std::cout << "  " << device << " (OpenVINO):\n";
            for (const auto& line : details) {
                std::cout << "    " << line << '\n';
            }
        }
        for (const auto& dependency : dependencies_) {
            bool detected = false;
            try {
                detected = win::dependencyDetected(dependency, devices);
            } catch (const std::exception& error) {
                std::cout << dependency.id << ": detection error: " << error.what() << '\n';
                continue;
            }
            std::cout << dependency.id << " [" << toString(dependency.scope) << "/"
                      << toString(dependency.action) << "]: "
                      << (detected ? "found" : "missing or not verified") << '\n';
        }
        for (const auto& model : models_) {
            std::cout << model.id << ": "
                      << (std::filesystem::exists(model.localPath) ? "downloaded" : "not downloaded")
                      << " (" << model.localPath << ")\n";
        }
    }

    void downloadArtifact(const Artifact& artifact, const std::filesystem::path& destination) const {
        std::cout << "Download: " << artifact.url << "\nDestination: " << destination << '\n';
        win::WinHttpDownloader downloader;
        downloader.download({artifact.url, destination, artifact.sha256, artifact.sizeBytes});
    }

    void installDependency(const std::string& id) const {
        const auto& dependency = findDependency(id);
        if (dependency.action == InstallAction::OpenPage) {
            std::cout << "Opening official page for " << dependency.displayName << '\n';
            win::openInBrowser(dependency.landingPage);
            return;
        }
        if (!confirm("Install/download " + dependency.displayName + " (" + toString(dependency.scope) + ")?")) {
            std::cout << "Cancelled\n";
            return;
        }
        if (dependency.action == InstallAction::Winget) {
            win::runWingetInstall(dependency.wingetId);
            return;
        }
        if (dependency.artifact.url.empty()) {
            throw std::runtime_error("Dependency has no downloadable artifact: " + id);
        }
        const auto destination = settings_.dataRoot / "downloads" / fileNameFromUrl(dependency.artifact.url);
        downloadArtifact(dependency.artifact, destination);
        if (dependency.action == InstallAction::Installer) {
            std::string subject;
            if (!win::verifyAuthenticode(destination, dependency.expectedPublisher, subject)) {
                throw std::runtime_error("Authenticode publisher verification failed. Subject: " + subject);
            }
            std::cout << "Verified publisher: " << subject << '\n';
            win::runInstaller(destination);
        } else if (dependency.action == InstallAction::Extract) {
            win::extractArchive(destination, dependency.targetPath);
        }
        std::cout << "Completed: " << dependency.displayName << '\n';
    }

    std::vector<ModelDescriptor> selectModels(const std::string& selection) const {
        if (selection == "all") {
            return models_;
        }
        if (selection == "simple" || selection == "medium" || selection == "heavy") {
            std::vector<ModelDescriptor> selected;
            for (const auto& model : models_) {
                if (toString(model.tier) == selection) {
                    selected.push_back(model);
                }
            }
            return selected;
        }
        return {findModel(models_, selection)};
    }

    void downloadModels(const std::string& selection) const {
        const auto selected = selectModels(selection);
        if (selected.empty()) {
            throw std::runtime_error("No models selected");
        }
        std::uint64_t totalBytes = 0;
        for (const auto& model : selected) totalBytes += model.artifact.sizeBytes;
        if (!confirm("Download " + std::to_string(selected.size()) + " model(s), approximately " +
                     std::to_string(totalBytes / (1024 * 1024)) + " MiB?")) {
            std::cout << "Cancelled\n";
            return;
        }
        for (const auto& model : selected) {
            bool valid = false;
            if (std::filesystem::is_regular_file(model.localPath) &&
                std::filesystem::file_size(model.localPath) == model.artifact.sizeBytes) {
                valid = sha256File(model.localPath) == model.artifact.sha256;
            }
            if (valid) {
                std::cout << "Already verified: " << model.id << '\n';
                continue;
            }
            downloadArtifact(model.artifact, model.localPath);
            std::cout << "Verified: " << model.id << '\n';
        }
    }

    std::vector<DeviceCombination> makeCombinations(const std::vector<std::string>& devices) const {
        std::vector<DeviceCombination> combinations;
        if (settings_.matrix == "recommended") combinations = recommendedCombinations(devices);
        else if (settings_.matrix == "single") combinations = singleDeviceCombinations(devices);
        else if (settings_.matrix == "hetero") combinations = heteroPermutations(devices);
        else if (settings_.matrix == "parallel") combinations = parallelCombinations(devices);
        else if (settings_.matrix == "all") {
            combinations = singleDeviceCombinations(devices);
            auto hetero = heteroPermutations(devices);
            combinations.insert(combinations.end(), hetero.begin(), hetero.end());
            auto parallel = parallelCombinations(devices);
            combinations.insert(combinations.end(), parallel.begin(), parallel.end());
        } else {
            throw std::invalid_argument("Unknown matrix: " + settings_.matrix);
        }
        if (settings_.background) {
            combinations.erase(std::remove_if(combinations.begin(), combinations.end(), [](const auto& combination) {
                return combination.mode != ExecutionMode::Single || combination.devices.front() != "NPU";
            }), combinations.end());
        }
        return combinations;
    }

    static void printResult(const BenchmarkResult& result) {
        std::cout << std::fixed << std::setprecision(2);
        std::cout << (result.success ? "OK   " : "FAIL ") << result.modelId << " | "
                  << toString(result.combination.mode) << " | " << result.combination.displayName() << '\n';
        if (!result.success) {
            std::cout << "     " << result.error << '\n';
            return;
        }
        std::cout << "     compile " << result.compileMs << " ms | mean " << result.latency.meanMs
                  << " ms | median " << result.latency.medianMs << " ms | p95 " << result.latency.p95Ms
                  << " ms | " << result.throughputFps << " FPS";
        if (result.achievedTops > 0.0) {
            std::cout << " | " << result.achievedTops << " TOPS";
        }
        std::cout << '\n';
        if (!result.predictions.empty()) {
            std::cout << "     Top-1: " << result.predictions.front().label << " ("
                      << result.predictions.front().probability * 100.0 << "%)\n";
        }
    }

    void runBenchmark() {
        const auto selectedModels = selectModels(settings_.modelSelection);
        if (selectedModels.empty()) {
            throw std::runtime_error("No models selected");
        }
        for (const auto& model : selectedModels) {
            if (!std::filesystem::is_regular_file(model.localPath)) {
                throw std::runtime_error("Model is missing: " + model.localPath.string() +
                                         ". Run --download-models first.");
            }
        }
        if (!std::filesystem::is_regular_file(settings_.imagePath)) {
            throw std::runtime_error("Image does not exist: " + settings_.imagePath.string());
        }
        PowerBoostGuard powerBoost(settings_.boostPower);
        const Image image = win::decodeImageFile(settings_.imagePath);
        auto engine = ensureEngine();
        const auto devices = engine->availableDevices();
        const auto combinations = makeCombinations(devices);
        if (combinations.empty()) {
            throw std::runtime_error("No matching device combinations. Check the system check output.");
        }
        std::cout << "Image: " << settings_.imagePath << "\nModels: " << selectedModels.size()
                  << " | configurations per model: " << combinations.size()
                  << " | iterations: " << settings_.iterations
                  << " | warmup: " << settings_.warmupIterations << '\n';
        struct BackgroundGuard {
            ~BackgroundGuard() { win::setBackgroundExecution(false); }
        } guard;
        win::setBackgroundExecution(settings_.background);
        lastResults_.clear();
        for (const auto& model : selectedModels) {
            const auto labels = loadLabels(model.labelsPath);
            const auto input = makeNormalizedNchw(image, model.preprocessing);
            BenchmarkRunner runner(*engine, labels);
            for (const auto& combination : combinations) {
                BenchmarkOptions options;
                options.iterations = settings_.iterations;
                options.warmupIterations = settings_.warmupIterations;
                options.background = settings_.background;
                options.backgroundDelay = settings_.backgroundDelay;
                const double gflops = settings_.flopsGflops > 0.0 ? settings_.flopsGflops : model.gflops;
                options.flopsPerInference = gflops * 1e9;
                auto result = runner.run(model, input, combination, options);
                printResult(result);
                lastResults_.push_back(std::move(result));
            }
        }
        const auto prefix = settings_.outputPrefix.empty()
            ? settings_.dataRoot / "results" / "last-benchmark"
            : settings_.outputPrefix;
        writeResultsJson(std::filesystem::path(prefix.string() + ".json"), lastResults_,
                         win::openVinoRuntimeVersion(), settings_.imagePath.string());
        writeResultsCsv(std::filesystem::path(prefix.string() + ".csv"), lastResults_);
        std::cout << "Results: " << prefix.string() << ".json and .csv\n";
    }

    void runSynthetic() {
        auto engine = ensureEngine();
        const auto available = engine->availableDevices();
        std::vector<std::string> devices;
        if (settings_.syntheticDevice == "all") {
            devices = available;
        } else {
            if (std::find(available.begin(), available.end(), settings_.syntheticDevice) == available.end()) {
                throw std::runtime_error("Device is not available: " + settings_.syntheticDevice);
            }
            devices = {settings_.syntheticDevice};
        }
        if (devices.empty()) {
            throw std::runtime_error("No OpenVINO devices available");
        }
        PowerBoostGuard powerBoost(settings_.boostPower);
        // Size ladder with a non-aligned reference (1000) to expose edge losses
        // against the aligned neighbour 1024.
        const std::vector<std::uint64_t> sweepSizes{512, 1000, 1024, 2048, 4096};
        const std::vector<std::uint64_t> sizes = settings_.syntheticSweep
            ? sweepSizes
            : std::vector<std::uint64_t>{settings_.syntheticSize};
        std::cout << std::fixed << std::setprecision(2);
        if (settings_.syntheticSweep) {
            std::cout << "Synthetic dense INT8 matmul sweep | sizes: ";
            for (std::size_t i = 0; i < sizes.size(); ++i) {
                std::cout << (i == 0 ? "" : ", ") << sizes[i];
            }
            std::cout << " (1000 = non-aligned reference)";
        } else {
            const double size = static_cast<double>(settings_.syntheticSize);
            std::cout << "Synthetic dense INT8 matmul: M=N=K=" << settings_.syntheticSize << " ("
                      << 2.0 * size * size * size / 1e9 << " GFLOP per inference)";
        }
        std::cout << " | iterations: " << settings_.iterations
                  << " | warmup: " << settings_.warmupIterations
                  << " | NPU turbo: " << (settings_.syntheticTurbo ? "on" : "off") << '\n';
        const auto results = win::runSyntheticInt8PeakTest(devices, sizes,
                                                           settings_.iterations, settings_.warmupIterations,
                                                           settings_.syntheticTurbo);
        std::string currentDevice;
        const win::SyntheticPeakResult* best = nullptr;
        const auto flushBest = [&]() {
            if (best != nullptr) {
                std::cout << "     BEST size " << best->size << ": " << best->achievedTops << " TOPS";
                if (best->peakInt8Tops > 0.0) {
                    std::cout << " (" << best->achievedTops / best->peakInt8Tops * 100.0
                              << "% of peak INT8 " << best->peakInt8Tops << " TOPS)";
                }
                std::cout << " | " << best->executionNote << '\n';
                best = nullptr;
            }
        };
        for (const auto& result : results) {
            if (result.device != currentDevice) {
                flushBest();
                currentDevice = result.device;
                std::cout << currentDevice << '\n';
            }
            if (!result.success) {
                std::cout << "     FAIL size " << result.size << ": " << result.error << '\n';
                continue;
            }
            std::cout << "     size " << result.size << " | compile " << result.compileMs << " ms | mean "
                      << result.meanMs << " ms | " << result.throughputFps << " FPS | "
                      << result.achievedTops << " TOPS";
            if (result.peakInt8Tops > 0.0) {
                std::cout << " | peak INT8 " << result.peakInt8Tops << " TOPS ("
                          << result.achievedTops / result.peakInt8Tops * 100.0 << "%)";
            }
            if (result.checksum != 0.0) {
                std::cout << " | checksum " << result.checksum;
            }
            if (!result.executionNote.empty()) {
                std::cout << " | " << result.executionNote;
            }
            std::cout << '\n';
            if (settings_.syntheticSweep && (best == nullptr || result.achievedTops > best->achievedTops)) {
                best = &result;
            }
        }
        if (settings_.syntheticSweep) {
            flushBest();
        }
    }

    int interactive() {
        std::cout << "OpenVINO Workbench - native C++ benchmark and enabler\n";
        while (true) {
            std::cout << "\n[1] System check\n"
                         "[2] Download runtime and selected models\n"
                         "[3] Select standard or own image\n"
                         "[4] Select model (all/simple/medium/heavy/id)\n"
                         "[5] Select matrix (recommended/all/single/hetero/parallel)\n"
                         "[6] Set iterations and warmup\n"
                         "[7] Install dependency or open driver page\n"
                         "[8] Toggle NPU background mode and delay\n"
                         "[9] Synthetic INT8 peak test (Sweep oder Einzelgröße)\n"
                         "[P] Show/switch power scheme\n"
                         "[T] Toggle power boost for runs (currently "
                         << (settings_.boostPower ? "on" : "off") << ")\n"
                         "[B] Start benchmark\n"
                         "[U] Open Windows Update\n"
                         "[Q] Quit\n"
                         "> " << std::flush;
            std::string command;
            if (!std::getline(std::cin, command)) {
                return 0;
            }
            try {
                if (command == "1") systemCheck();
                else if (command == "2") {
                    installDependency("openvino-runtime-archive");
                    downloadModels(settings_.modelSelection);
                } else if (command == "3") {
                    std::cout << "[S] Standard image, [O] Own image: " << std::flush;
                    std::string choice;
                    std::getline(std::cin, choice);
                    if (choice == "s" || choice == "S") settings_.imagePath = standardImage_;
                    else if (choice == "o" || choice == "O") {
                        const auto selected = win::chooseImageFile();
                        if (selected) settings_.imagePath = *selected;
                    }
                    std::cout << "Image: " << settings_.imagePath << '\n';
                } else if (command == "4") {
                    std::cout << "Model selection: " << std::flush;
                    std::getline(std::cin, settings_.modelSelection);
                    selectModels(settings_.modelSelection);
                } else if (command == "5") {
                    std::cout << "Matrix: " << std::flush;
                    std::getline(std::cin, settings_.matrix);
                } else if (command == "6") {
                    std::string value;
                    std::cout << "Iterations: " << std::flush;
                    std::getline(std::cin, value);
                    settings_.iterations = parseSize(value);
                    std::cout << "Warmup: " << std::flush;
                    std::getline(std::cin, value);
                    settings_.warmupIterations = parseSize(value, true);
                } else if (command == "7") {
                    std::cout << "Dependency id: " << std::flush;
                    std::string id;
                    std::getline(std::cin, id);
                    installDependency(id);
                } else if (command == "8") {
                    settings_.background = !settings_.background;
                    if (settings_.background) {
                        std::cout << "Delay between inferences in ms: " << std::flush;
                        std::string value;
                        std::getline(std::cin, value);
                        settings_.backgroundDelay = std::chrono::milliseconds(parseSize(value, true));
                    }
                    std::cout << "NPU background mode: " << (settings_.background ? "on" : "off") << '\n';
                } else if (command == "9") {
                    std::cout << "[S] Sweep (Größenleiter, Standard) oder [E] Einzelgröße [S]: " << std::flush;
                    std::string choice;
                    std::getline(std::cin, choice);
                    if (choice == "e" || choice == "E") {
                        settings_.syntheticSweep = false;
                        std::cout << "Matrix size M=N=K [" << settings_.syntheticSize << "]: " << std::flush;
                        std::string value;
                        std::getline(std::cin, value);
                        if (!value.empty()) {
                            settings_.syntheticSize = parseSize(value);
                        }
                    } else {
                        settings_.syntheticSweep = true;
                    }
                    std::cout << "NPU turbo [" << (settings_.syntheticTurbo ? "on" : "off")
                              << "], new value (on/off, Enter = keep): " << std::flush;
                    std::string turboValue;
                    std::getline(std::cin, turboValue);
                    if (turboValue == "on") settings_.syntheticTurbo = true;
                    else if (turboValue == "off") settings_.syntheticTurbo = false;
                    runSynthetic();
                } else if (command == "p" || command == "P") {
                    std::cout << "Active power scheme: " << win::activePowerScheme() << '\n';
                    std::cout << "Target: [H] High performance, [B] Balanced, [S] Power saver,"
                                 " Enter = cancel: " << std::flush;
                    std::string choice;
                    std::getline(std::cin, choice);
                    if (choice == "h" || choice == "H") settings_.powerScheme = "high-performance";
                    else if (choice == "b" || choice == "B") settings_.powerScheme = "balanced";
                    else if (choice == "s" || choice == "S") settings_.powerScheme = "power-saver";
                    else {
                        std::cout << "Cancelled\n";
                        continue;
                    }
                    changePowerScheme();
                } else if (command == "t" || command == "T") {
                    settings_.boostPower = !settings_.boostPower;
                    std::cout << "Power boost for benchmark runs: "
                              << (settings_.boostPower ? "on" : "off") << '\n';
                } else if (command == "b" || command == "B") runBenchmark();
                else if (command == "u" || command == "U") win::openWindowsUpdate();
                else if (command == "q" || command == "Q") return 0;
                else std::cout << "Unknown menu command\n";
            } catch (const std::exception& error) {
                std::cout << "Error: " << error.what() << '\n';
            }
        }
    }

    static void printHelp() {
        std::cout << "OpenVINO Workbench\n\n"
                     "  --check\n"
                     "  --download-runtime\n"
                     "  --download-models [--model all|simple|medium|heavy|id]\n"
                     "  --install <dependency-id>\n"
                     "  --benchmark [--model all] [--matrix recommended|all|single|hetero|parallel]\n"
                     "              [--image path] [--iterations 20] [--warmup 3]\n"
                     "              [--flops <gflops>] [--background] [--background-delay-ms 10]\n"
                     "              [--output prefix] [--boost-power]\n"
                     "  --synthetic [--sweep] [--size 4096] [--device all|CPU|GPU|NPU]\n"
                     "              [--iterations 20] [--warmup 3] [--turbo on|off] [--boost-power]\n"
                     "  --power-scheme <high-performance|balanced|power-saver>\n"
                     "  --open-update\n\n"
                     "General options: --resource-root <dir> --data-root <dir>\n"
                     "                 --runtime-root <dir> (OpenVINO toolkit root; only the\n"
                     "                 matching Debug/Release directories are registered)\n"
                     "--flops overrides the per-model GFLOPs from config/models.json and adds\n"
                     "achieved TOPS (GFLOPs x FPS / 1000) to each benchmark result.\n"
                     "--synthetic runs a dense INT8 matmul per device and compares\n"
                     "the achieved TOPS with the INT8 peak the device reports (DEVICE_GOPS).\n"
                     "Default is a size sweep (512, 1000, 1024, 2048, 4096; 1000 is a\n"
                     "non-aligned reference) with a BEST line per device; --size N runs\n"
                     "a single matrix size, --sweep forces the ladder explicitly.\n"
                     "--turbo on|off sets the NPU turbo property for synthetic compiles\n"
                     "(default on; only applied to NPU, with automatic retry without it).\n"
                     "--power-scheme switches the Windows power scheme system-wide\n"
                     "(asks for confirmation); CPU/GPU clocks are not toggleable via\n"
                     "OpenVINO, the power scheme is their lever.\n"
                     "--boost-power (menu T) temporarily switches to High performance for\n"
                     "a benchmark/synthetic run and restores the previous scheme afterwards\n"
                     "(GUID-exact, also on error and via Ctrl+C handler). System-wide\n"
                     "during the run: all other apps get the high-performance scheme too.\n"
                     "Without a command the interactive menu starts. B starts the benchmark.\n";
    }
};

}

int runApplication(const std::vector<std::string>& arguments) {
    return Application().run(arguments);
}

}
