#include "app.hpp"

#include "platform.hpp"
#include "process.hpp"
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
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <ovwb/image.hpp>
#include <ovwb/npu_strategy.hpp>
#include <ovwb/postprocessing.hpp>
#include <ovwb/preprocessing.hpp>
#include <ovwb/results.hpp>
#include <ovwb/sha256.hpp>
#include <ovwb/tuner.hpp>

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

std::array<std::uint64_t, 3> parseIrShape(const std::string& value) {
    const auto first = value.find_first_of("xX");
    const auto second = first == std::string::npos ? std::string::npos : value.find_first_of("xX", first + 1);
    if (first == std::string::npos || second == std::string::npos ||
        value.find_first_of("xX", second + 1) != std::string::npos) {
        throw std::invalid_argument("Invalid IR shape (expected MxKxN): " + value);
    }
    try {
        return {parseSize(value.substr(0, first)),
                parseSize(value.substr(first + 1, second - first - 1)),
                parseSize(value.substr(second + 1))};
    } catch (const std::exception&) {
        throw std::invalid_argument("Invalid IR shape (expected positive MxKxN): " + value);
    }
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

struct TopsSummaryEntry {
    std::string unit;
    std::string mode;
    double achievedTops = 0.0;
    std::string detail;
};

void updateTopsSummary(std::vector<TopsSummaryEntry>& entries, const std::string& unit,
                       const std::string& mode, double achievedTops, const std::string& detail) {
    if (achievedTops <= 0.0) {
        return;
    }
    const auto existing = std::find_if(entries.begin(), entries.end(), [&](const auto& entry) {
        return entry.unit == unit && entry.mode == mode;
    });
    if (existing == entries.end()) {
        entries.push_back({unit, mode, achievedTops, detail});
    } else if (achievedTops > existing->achievedTops) {
        existing->achievedTops = achievedTops;
        existing->detail = detail;
    }
}

void printTopsSummary(const std::vector<TopsSummaryEntry>& entries, const std::string& heading) {
    std::cout << heading << '\n';
    if (entries.empty()) {
        std::cout << "  no successful TOPS results\n";
        return;
    }
    std::cout << std::fixed << std::setprecision(2);
    for (const auto& entry : entries) {
        std::cout << "  " << entry.unit;
        if (!entry.mode.empty()) {
            std::cout << " | " << entry.mode;
        }
        std::cout << " | " << entry.achievedTops << " TOPS";
        if (!entry.detail.empty()) {
            std::cout << " | " << entry.detail;
        }
        std::cout << '\n';
    }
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
    bool syntheticSizeExplicit = false;
    std::filesystem::path syntheticIrPath;
    bool syntheticCheckPrecision = true;
    bool syntheticCpuEvidence = false;
    std::array<std::uint64_t, 3> syntheticIrShape{0, 0, 0};  // M, K, N
    std::string syntheticDevice = "all";
    std::string syntheticProfile = "manual";
    std::uint64_t syntheticMemoryLimitMb = 4096;  // 0 = unlimited
    bool syntheticSweep = true;
    bool syntheticSweepSelected = false;  // explicit --sweep/--full-sweep or menu choice
    bool syntheticFullSweep = false;
    bool syntheticTurbo = true;
    std::size_t syntheticLayers = 1;
    std::size_t syntheticRequests = 1;  // 0 = automatic optimal request count
    std::string syntheticPerformanceHint = "throughput";
    std::int64_t syntheticTiles = -1;  // -1 = NPU plugin default
    std::int64_t syntheticStrategyC = -1;  // -1 = disabled; otherwise experimental C override
    bool syntheticStrategyLadder = false;  // adds the experimental C stage to auto tuning
    std::string powerScheme;
    bool boostPower = false;
    bool background = false;
    bool imageSelected = false;
    std::chrono::milliseconds backgroundDelay{0};
};

struct SyntheticProfileOverrides {
    bool size = false;
    bool sweep = false;
    bool layers = false;
    bool requests = false;
    bool hint = false;
    bool iterations = false;
    bool warmup = false;
};

std::string parseSyntheticProfile(const std::string& value) {
    if (value == "manual" || value == "peak" || value == "decode" || value == "auto") {
        return value;
    }
    throw std::invalid_argument("Invalid synthetic profile (expected manual|peak|decode|auto): " + value);
}

std::int64_t parseNpuStrategyC(const std::string& value) {
    if (value == "off") {
        return -1;
    }
    try {
        std::size_t consumed = 0;
        const auto parsed = std::stoll(value, &consumed);
        if (consumed == value.size() && parsed > 0 && isValidNpuStrategyC(parsed)) {
            return parsed;
        }
    } catch (const std::exception&) {
        // Convert all conversion failures to the same command-line error.
    }
    throw std::invalid_argument(
        "Invalid NPU strategy C (expected off or a positive power of two up to 1024): " + value);
}

void applySyntheticProfile(Settings& settings, const SyntheticProfileOverrides& overrides) {
    if (settings.syntheticProfile == "manual" || settings.syntheticProfile == "auto") {
        return;
    }
    const bool generatedGraph = settings.syntheticIrPath.empty();
    if (settings.syntheticProfile == "peak") {
        if (!overrides.hint) settings.syntheticPerformanceHint = "throughput";
        if (!overrides.requests) settings.syntheticRequests = 0;
        if (!overrides.iterations) settings.iterations = 50;
        if (!overrides.warmup) settings.warmupIterations = 10;
        if (generatedGraph && !overrides.layers) settings.syntheticLayers = 4;
        return;
    }
    if (generatedGraph && !overrides.size) settings.syntheticSize = 1;
    if (generatedGraph && !overrides.layers) settings.syntheticLayers = 1;
    if (generatedGraph && !overrides.sweep) {
        settings.syntheticSweep = false;
        settings.syntheticSweepSelected = false;
        settings.syntheticFullSweep = false;
    }
    if (!overrides.requests) settings.syntheticRequests = 1;
    if (!overrides.hint) settings.syntheticPerformanceHint = "latency";
    if (!overrides.iterations) settings.iterations = 100;
    if (!overrides.warmup) settings.warmupIterations = 10;
}

std::string formatByteEstimate(long double bytes) {
    std::ostringstream out;
    if (bytes >= 1024.0L * 1024.0L * 1024.0L) {
        out << std::fixed << std::setprecision(1) << bytes / (1024.0L * 1024.0L * 1024.0L) << " GiB";
    } else if (bytes >= 1024.0L * 1024.0L) {
        out << std::fixed << std::setprecision(1) << bytes / (1024.0L * 1024.0L) << " MiB";
    } else if (bytes >= 1024.0L) {
        out << std::fixed << std::setprecision(1) << bytes / 1024.0L << " KiB";
    } else {
        out << static_cast<std::uint64_t>(bytes) << " B";
    }
    return out.str();
}

long double estimateSyntheticGraphBytes(const Settings& settings, std::uint64_t size) {
    if (!settings.syntheticIrPath.empty()) {
        long double total = 0.0L;
        std::error_code error;
        const auto xmlBytes = std::filesystem::file_size(settings.syntheticIrPath, error);
        if (!error) {
            total += static_cast<long double>(xmlBytes);
        }
        auto binPath = settings.syntheticIrPath;
        binPath.replace_extension(".bin");
        error.clear();
        const auto binBytes = std::filesystem::file_size(binPath, error);
        if (!error) {
            total += static_cast<long double>(binBytes);
        }
        return total;
    }
    // Four bytes per weight is conservative for the plain-i8 CPU/GPU graph and
    // matches the FP32 constants in the generated NPU FQ fallback graph.
    return 4.0L * static_cast<long double>(size) * static_cast<long double>(size) *
           static_cast<long double>(settings.syntheticLayers);
}

void preflightSynthetic(const Settings& settings, const std::vector<std::string>& devices,
                        const std::vector<std::uint64_t>& sizes) {
    const std::string source = win::powerSource();
    std::cout << "Synthetic preflight | power source: " << source
              << " | scheme: " << win::activePowerScheme()
              << " | power boost: " << (settings.boostPower ? "on" : "off") << '\n';
    if (source == "battery") {
        std::cout << "  WARNING: running on battery; connect AC power for reproducible peak measurements\n";
    }
    if (settings.syntheticMemoryLimitMb == 0) {
        std::cout << "  Graph storage limit: unlimited (plugin/runtime memory is additional)\n";
        return;
    }
    const long double limitBytes = static_cast<long double>(settings.syntheticMemoryLimitMb) *
                                   1024.0L * 1024.0L;
    for (const auto& device : devices) {
        for (const auto size : sizes) {
            const long double estimated = estimateSyntheticGraphBytes(settings, size);
            std::cout << "  " << device << " | size " << size << " | estimated graph storage "
                      << formatByteEstimate(estimated) << " | limit "
                      << formatByteEstimate(limitBytes) << '\n';
            if (estimated > limitBytes) {
                throw std::runtime_error(
                    "Synthetic preflight rejected size " + std::to_string(size) + " on " + device +
                    ": estimated graph storage " + formatByteEstimate(estimated) + " exceeds the " +
                    formatByteEstimate(limitBytes) +
                    " limit. Reduce --size/--layers or set --memory-limit-mb (0 = unlimited). "
                    "Plugin and runtime memory are additional to this estimate.");
            }
        }
    }
}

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
        } else if (settings_.command == "image-benchmark") {
            runBenchmark();
        } else if (settings_.command == "synthetic-benchmark") {
            runSynthetic();
        } else if (settings_.command == "auto-tune") {
            runAutoTune();
        } else if (settings_.command == "external-tools") {
            externalTools();
        } else if (settings_.command == "benchdnn") {
            runBenchdnn();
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
    std::map<std::string, SyntheticTuningParameters> tunedSynthetic_;
    bool runningTunedDevice_ = false;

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
        SyntheticProfileOverrides profileOverrides;
        for (std::size_t i = 0; i < arguments.size(); ++i) {
            const auto& argument = arguments[i];
            if (argument == "--help" || argument == "-h") setCommand("help");
            else if (argument == "--check") setCommand("check");
            else if (argument == "--download-runtime") setCommand("download-runtime");
            else if (argument == "--download-models") setCommand("download-models");
            else if (argument == "--benchmark" || argument == "--image-benchmark") setCommand("image-benchmark");
            else if (argument == "--synthetic" || argument == "--synthetic-benchmark") setCommand("synthetic-benchmark");
            else if (argument == "--auto-tune") setCommand("auto-tune");
            else if (argument == "--external-tools") setCommand("external-tools");
            else if (argument == "--benchdnn") setCommand("benchdnn");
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
            else if (argument == "--iterations") {
                settings_.iterations = parseSize(requireValue(arguments, i));
                profileOverrides.iterations = true;
            }
            else if (argument == "--warmup") {
                settings_.warmupIterations = parseSize(requireValue(arguments, i), true);
                profileOverrides.warmup = true;
            }
            else if (argument == "--flops") settings_.flopsGflops = parsePositiveDouble(requireValue(arguments, i));
            else if (argument == "--profile") settings_.syntheticProfile = parseSyntheticProfile(requireValue(arguments, i));
            else if (argument == "--memory-limit-mb") {
                settings_.syntheticMemoryLimitMb = parseSize(requireValue(arguments, i), true);
            }
            else if (argument == "--size") {
                settings_.syntheticSize = parseSize(requireValue(arguments, i));
                settings_.syntheticSizeExplicit = true;
                settings_.syntheticSweep = false;
                settings_.syntheticSweepSelected = false;
                settings_.syntheticFullSweep = false;
                profileOverrides.size = true;
                profileOverrides.sweep = true;
            }
            else if (argument == "--sweep") {
                settings_.syntheticSweep = true;
                settings_.syntheticSweepSelected = true;
                settings_.syntheticFullSweep = false;
                profileOverrides.sweep = true;
            }
            else if (argument == "--full-sweep") {
                settings_.syntheticSweep = true;
                settings_.syntheticSweepSelected = true;
                settings_.syntheticFullSweep = true;
                profileOverrides.sweep = true;
            }
            else if (argument == "--synthetic-ir") settings_.syntheticIrPath = pathFromUtf8(requireValue(arguments, i));
            else if (argument == "--check-precision") settings_.syntheticCheckPrecision = true;
            else if (argument == "--no-precision-check") settings_.syntheticCheckPrecision = false;
            else if (argument == "--cpu-evidence") settings_.syntheticCpuEvidence = true;
            else if (argument == "--no-cpu-evidence") settings_.syntheticCpuEvidence = false;
            else if (argument == "--ir-shape") settings_.syntheticIrShape = parseIrShape(requireValue(arguments, i));
            else if (argument == "--layers") {
                settings_.syntheticLayers = parseSize(requireValue(arguments, i));
                profileOverrides.layers = true;
            }
            else if (argument == "--requests") {
                const std::string value = requireValue(arguments, i);
                if (value == "auto") settings_.syntheticRequests = 0;
                else settings_.syntheticRequests = parseSize(value);
                profileOverrides.requests = true;
            }
            else if (argument == "--hint") {
                const std::string value = requireValue(arguments, i);
                if (value != "throughput" && value != "latency") {
                    throw std::invalid_argument("Invalid performance hint (expected throughput|latency): " + value);
                }
                settings_.syntheticPerformanceHint = value;
                profileOverrides.hint = true;
            }
            else if (argument == "--tiles") {
                const std::string value = requireValue(arguments, i);
                std::size_t consumed = 0;
                const auto parsed = std::stoll(value, &consumed);
                if (consumed != value.size() || parsed <= 0) {
                    throw std::invalid_argument("Invalid NPU tile count: " + value);
                }
                settings_.syntheticTiles = parsed;
            }
            else if (argument == "--npu-strategy-c") {
                settings_.syntheticStrategyC = parseNpuStrategyC(requireValue(arguments, i));
                settings_.syntheticStrategyLadder = false;
            }
            else if (argument == "--npu-strategy-ladder") {
                settings_.syntheticStrategyC = -1;
                settings_.syntheticStrategyLadder = true;
            }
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
        applySyntheticProfile(settings_, profileOverrides);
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
        externalTools();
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
        // HETERO and parallel TOPS are aggregate values; keep them on their
        // configuration instead of attributing them to an individual device.
        std::vector<TopsSummaryEntry> topsSummary;
        for (const auto& result : lastResults_) {
            if (!result.success || result.achievedTops <= 0.0 || result.combination.devices.empty()) {
                continue;
            }
            const bool single = result.combination.mode == ExecutionMode::Single &&
                                result.combination.devices.size() == 1;
            const std::string unit = single ? result.combination.devices.front()
                                            : result.combination.displayName();
            const std::string mode = single ? "" : toString(result.combination.mode);
            updateTopsSummary(topsSummary, unit, mode, result.achievedTops, result.modelId);
        }
        const auto prefix = settings_.outputPrefix.empty()
            ? settings_.dataRoot / "results" / "last-benchmark"
            : settings_.outputPrefix;
        writeResultsJson(std::filesystem::path(prefix.string() + ".json"), lastResults_,
                         win::openVinoRuntimeVersion(), settings_.imagePath.string());
        writeResultsCsv(std::filesystem::path(prefix.string() + ".csv"), lastResults_);
        std::cout << "Results: " << prefix.string() << ".json and .csv\n";
        printTopsSummary(topsSummary, "Image benchmark TOPS summary (best achieved per unit/configuration):");
    }

    void externalTools() const {
        std::cout << "External tools (read-only detection; nothing is installed):\n";
        for (const auto& tool : win::detectExternalTools()) {
            std::cout << "  " << tool.name << ": ";
            if (tool.available) std::cout << tool.path.string();
            else std::cout << "not found";
            std::cout << " | " << tool.description << '\n';
        }
        std::cout << "OpenVINO GPU properties do not provide live EU utilization, clocks, power or temperature; "
                     "use PresentMon/Intel telemetry separately when available.\n";
    }

    void runBenchdnn() const {
        const auto tools = win::detectExternalTools();
        const auto tool = std::find_if(tools.begin(), tools.end(), [](const auto& candidate) {
            return candidate.name == "benchdnn" && candidate.available;
        });
        if (tool == tools.end()) {
            throw std::runtime_error("benchdnn was not found in PATH or common install locations. "
                                     "Install/build it separately, then rerun --benchdnn; nothing was installed.");
        }
        const std::uint64_t size = settings_.syntheticSizeExplicit ? settings_.syntheticSize : 1024;
        if (size < 1 || size > 8192) {
            throw std::invalid_argument("--benchdnn uses --size in the range 1..8192");
        }
        PowerBoostGuard powerBoost(settings_.boostPower);
        const std::string dimensions = std::to_string(size);
        const std::string arguments = "--mode=P --matmul --dt=u8:s8:f32 " + dimensions + "x" + dimensions +
                                      ":" + dimensions + "x" + dimensions;
        std::cout << "External benchdnn cross-check (not included in native TOPS summaries): "
                  << tool->path << " | " << arguments << '\n';
        const auto result = win::runProcess(tool->path.wstring(), win::utf8ToWide(arguments), true);
        std::cout << result.output;
        if (result.exitCode != 0) {
            throw std::runtime_error("benchdnn exited with code " + std::to_string(result.exitCode));
        }
    }

    std::vector<std::string> resolveSyntheticDevices(IInferenceEngine& engine) const {
        const auto available = engine.availableDevices();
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
        return devices;
    }

    SyntheticTuningParameters currentTuningParameters() const {
        SyntheticTuningParameters parameters;
        parameters.size = settings_.syntheticIrPath.empty()
            ? settings_.syntheticSize
            : settings_.syntheticIrShape[0];
        parameters.layers = settings_.syntheticLayers;
        parameters.requests = settings_.syntheticRequests;
        parameters.performanceHint = settings_.syntheticPerformanceHint;
        parameters.npuTiles = settings_.syntheticTiles;
        parameters.npuStrategyC = settings_.syntheticStrategyC;
        parameters.npuTurbo = settings_.syntheticTurbo;
        parameters.iterations = settings_.iterations;
        parameters.warmupIterations = settings_.warmupIterations;
        return clampSyntheticTuningParameters(std::move(parameters));
    }

    static void applyTuningParameters(Settings& settings, const SyntheticTuningParameters& parameters) {
        settings.syntheticSize = parameters.size;
        settings.syntheticLayers = parameters.layers;
        settings.syntheticRequests = parameters.requests;
        settings.syntheticPerformanceHint = parameters.performanceHint;
        settings.syntheticTiles = parameters.npuTiles;
        settings.syntheticStrategyC = parameters.npuStrategyC;
        settings.syntheticStrategyLadder = false;
        settings.syntheticTurbo = parameters.npuTurbo;
        settings.iterations = parameters.iterations;
        settings.warmupIterations = parameters.warmupIterations;
        settings.syntheticSweep = false;
        settings.syntheticSweepSelected = false;
        settings.syntheticFullSweep = false;
    }

    win::SyntheticPeakOptions makeSyntheticOptions(const Settings& settings) const {
        win::SyntheticPeakOptions options;
        options.iterations = settings.iterations;
        options.warmupIterations = settings.warmupIterations;
        options.layers = settings.syntheticLayers;
        options.requests = settings.syntheticRequests;
        options.npuTurbo = settings.syntheticTurbo;
        options.performanceHint = settings.syntheticPerformanceHint;
        options.npuTiles = settings.syntheticTiles;
        options.npuStrategyC = settings.syntheticStrategyC;
        options.irPath = settings.syntheticIrPath;
        options.checkPrecision = settings.syntheticCheckPrecision;
        options.checkCpuExecution = settings.syntheticCpuEvidence;
        options.m = settings.syntheticIrShape[0];
        options.k = settings.syntheticIrShape[1];
        options.n = settings.syntheticIrShape[2];
        return options;
    }

    std::filesystem::path tunedProfilePath(const std::string& device) const {
        std::string safeDevice;
        for (const unsigned char c : device) {
            safeDevice.push_back(std::isalnum(c) ? static_cast<char>(c) : '_');
        }
        return settings_.dataRoot / "config" / ("synthetic-tuned-" + safeDevice + ".json");
    }

    SyntheticTuningParameters tunedParametersForDevice(const std::string& device) {
        const auto existing = tunedSynthetic_.find(device);
        if (existing != tunedSynthetic_.end()) {
            return existing->second;
        }
        const auto path = tunedProfilePath(device);
        if (!std::filesystem::is_regular_file(path)) {
            throw std::runtime_error("No tuned synthetic profile for " + device +
                                     ". Run menu A or --auto-tune first.");
        }
        std::ifstream input(path, std::ios::binary);
        std::ostringstream content;
        content << input.rdbuf();
        try {
            auto parameters = syntheticTuningFromJson(content.str());
            tunedSynthetic_[device] = parameters;
            return parameters;
        } catch (const std::exception& error) {
            throw std::runtime_error("Cannot load tuned synthetic profile " + path.string() +
                                     ": " + error.what() + ". Run menu A to replace it.");
        }
    }

    void saveTunedParameters(const std::string& device, const SyntheticTuningParameters& parameters) const {
        const auto path = tunedProfilePath(device);
        std::filesystem::create_directories(path.parent_path());
        auto temporary = path;
        temporary += ".tmp";
        {
            std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
            output << syntheticTuningToJson(parameters) << '\n';
            if (!output) {
                throw std::runtime_error("Cannot write tuned synthetic profile: " + temporary.string());
            }
        }
        if (!MoveFileExW(temporary.wstring().c_str(), path.wstring().c_str(),
                         MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            const auto error = GetLastError();
            std::filesystem::remove(temporary);
            throw std::runtime_error("Cannot replace tuned synthetic profile " + path.string() +
                                     " (Windows error " + std::to_string(error) + ")");
        }
        std::cout << "Saved tuned profile: " << path << '\n';
    }

    static void printTuningParameters(const SyntheticTuningParameters& parameters) {
        std::cout << "size " << parameters.size << " | layers " << parameters.layers
                  << " | requests " << (parameters.requests == 0 ? "auto" : std::to_string(parameters.requests))
                  << " | hint " << parameters.performanceHint
                  << " | tiles " << (parameters.npuTiles < 0 ? "auto" : std::to_string(parameters.npuTiles))
                  << " | strategy C " << (parameters.npuStrategyC < 0 ? "off" : std::to_string(parameters.npuStrategyC))
                  << " | turbo " << (parameters.npuTurbo ? "on" : "off");
    }

    SyntheticTuningParameters tuneSyntheticDevice(const std::string& device) {
        const bool importedIr = !settings_.syntheticIrPath.empty();
        const std::size_t finalIterations = settings_.iterations;
        const std::size_t finalWarmup = settings_.warmupIterations;
        SyntheticTuningParameters best = currentTuningParameters();
        std::vector<SyntheticTuningStage> stages{
            SyntheticTuningStage::Geometry,
            SyntheticTuningStage::Execution,
            SyntheticTuningStage::Npu,
        };
        if (settings_.syntheticStrategyLadder && device == "NPU") {
            stages.push_back(SyntheticTuningStage::NpuStrategy);
        }
        for (const auto stage : stages) {
            if (stage == SyntheticTuningStage::Geometry && importedIr) {
                continue;
            }
            if ((stage == SyntheticTuningStage::Npu || stage == SyntheticTuningStage::NpuStrategy) &&
                device != "NPU") {
                continue;
            }
            const auto candidates = makeSyntheticTuningCandidates(best, device, importedIr, stage);
            std::vector<double> scores;
            scores.reserve(candidates.size());
            std::cout << "  Tuning stage " << static_cast<int>(stage) << " (" << candidates.size()
                      << " candidates, 3 repetitions)\n";
            for (const auto& candidate : candidates) {
                auto search = candidate;
                search.iterations = std::max<std::size_t>(3, std::min<std::size_t>(finalIterations, 8));
                search.warmupIterations = std::min<std::size_t>(finalWarmup, 2);
                const long double importedBytes = importedIr
                    ? estimateSyntheticGraphBytes(settings_, search.size)
                    : 0.0L;
                const long double estimated = estimateSyntheticTuningGraphBytes(search, importedIr, importedBytes);
                const long double limit = static_cast<long double>(settings_.syntheticMemoryLimitMb) *
                                          1024.0L * 1024.0L;
                if (settings_.syntheticMemoryLimitMb > 0 && estimated > limit) {
                    std::cout << "    SKIP ";
                    printTuningParameters(search);
                    std::cout << " | estimated " << formatByteEstimate(estimated) << " exceeds limit\n";
                    scores.push_back(0.0);
                    continue;
                }
                std::vector<double> samples;
                std::string lastError;
                for (int repetition = 0; repetition < 3; ++repetition) {
                    Settings candidateSettings = settings_;
                    applyTuningParameters(candidateSettings, search);
                    auto options = makeSyntheticOptions(candidateSettings);
                    options.checkPrecision = false;
                    options.checkCpuExecution = false;
                    try {
                        const auto results = win::runSyntheticInt8PeakTest({device}, {search.size}, options);
                        if (!results.empty() && results.front().success && results.front().achievedTops > 0.0) {
                            samples.push_back(results.front().achievedTops);
                        } else if (!results.empty()) {
                            lastError = results.front().error;
                        }
                    } catch (const std::exception& error) {
                        lastError = error.what();
                    }
                }
                const double score = samples.empty() ? 0.0 : medianOf(std::move(samples));
                scores.push_back(score);
                std::cout << "    ";
                printTuningParameters(search);
                std::cout << " | median " << score << " TOPS";
                if (score == 0.0 && !lastError.empty()) {
                    std::cout << " | " << lastError;
                }
                std::cout << '\n';
            }
            std::size_t bestIndex = 0;
            try {
                bestIndex = bestSyntheticTuningCandidate(scores);
            } catch (const std::exception&) {
                throw std::runtime_error("Auto tuning failed for " + device + " in stage " +
                                         std::to_string(static_cast<int>(stage)) +
                                         "; no candidate produced a successful measurement");
            }
            best = candidates[bestIndex];
            best.iterations = finalIterations;
            best.warmupIterations = finalWarmup;
            std::cout << "  Stage winner: ";
            printTuningParameters(best);
            std::cout << " | " << scores[bestIndex] << " TOPS\n";
        }

        std::vector<double> finalSamples;
        std::string finalError;
        for (int repetition = 0; repetition < 3; ++repetition) {
            Settings finalSettings = settings_;
            applyTuningParameters(finalSettings, best);
            auto options = makeSyntheticOptions(finalSettings);
            // Final scores use the same profiling-off conditions as the search.
            // Evidence profiling remains available in the subsequent S run.
            options.checkPrecision = false;
            options.checkCpuExecution = false;
            try {
                const auto results = win::runSyntheticInt8PeakTest({device}, {best.size}, options);
                if (!results.empty() && results.front().success && results.front().achievedTops > 0.0) {
                    finalSamples.push_back(results.front().achievedTops);
                } else if (!results.empty()) {
                    finalError = results.front().error;
                }
            } catch (const std::exception& error) {
                finalError = error.what();
            }
        }
        if (finalSamples.empty()) {
            throw std::runtime_error("Final validation failed for " + device +
                                     (finalError.empty() ? "" : ": " + finalError));
        }
        const double finalScore = medianOf(std::move(finalSamples));
        std::cout << "  FINAL " << device << " | ";
        printTuningParameters(best);
        std::cout << " | iterations " << best.iterations << " | warmup " << best.warmupIterations
                  << " | median " << finalScore << " TOPS\n";
        return best;
    }

    void runAutoTune() {
        auto engine = ensureEngine();
        const auto devices = resolveSyntheticDevices(*engine);
        if (settings_.syntheticStrategyC > 0 &&
            (devices.size() != 1 || devices.front() != "NPU")) {
            throw std::invalid_argument("NPU strategy C requires --device NPU");
        }
        if (settings_.syntheticStrategyLadder &&
            std::find(devices.begin(), devices.end(), "NPU") == devices.end()) {
            throw std::invalid_argument("--npu-strategy-ladder requires the NPU device");
        }
        const bool importedIr = !settings_.syntheticIrPath.empty();
        if (importedIr && settings_.syntheticSweepSelected) {
            throw std::invalid_argument("IR import requires a single static model; disable Sweep before auto tuning");
        }
        if (importedIr && (settings_.syntheticIrShape[0] == 0 || settings_.syntheticIrShape[1] == 0 ||
                           settings_.syntheticIrShape[2] == 0)) {
            throw std::invalid_argument("--synthetic-ir requires --ir-shape MxKxN before auto tuning");
        }
        PowerBoostGuard powerBoost(settings_.boostPower);
        std::cout << "Auto tuning synthetic parameters | devices: " << devices.size()
                  << " | search repetitions: 3 | final repetitions: 3 | scoring profiling: off\n";
        for (const auto& device : devices) {
            std::cout << "Auto tuning " << device << '\n';
            const auto best = tuneSyntheticDevice(device);
            tunedSynthetic_[device] = best;
            saveTunedParameters(device, best);
            if (devices.size() == 1) {
                applyTuningParameters(settings_, best);
            }
        }
        settings_.syntheticProfile = "auto";
        settings_.syntheticStrategyLadder = false;
        std::cout << "Auto tuning complete. Use menu S or --profile auto for the tuned synthetic benchmark; "
                     "menu L can select manual/peak/decode to leave auto mode. "
                     "Precision/CPU evidence is excluded from tuning scores and applied by S when enabled.\n";
    }

    void runTunedSynthetic(const std::vector<std::string>& devices) {
        std::map<std::string, SyntheticTuningParameters> selected;
        for (const auto& device : devices) {
            selected.emplace(device, tunedParametersForDevice(device));
        }
        PowerBoostGuard powerBoost(settings_.boostPower);
        std::cout << "Auto-tuned synthetic run | one saved parameter set per device\n";
        for (const auto& device : devices) {
            const Settings saved = settings_;
            try {
                applyTuningParameters(settings_, selected.at(device));
                settings_.syntheticProfile = "auto";
                settings_.syntheticDevice = device;
                settings_.boostPower = false;  // the outer guard owns the system-wide change
                runningTunedDevice_ = true;
                runSynthetic();
            } catch (...) {
                settings_ = saved;
                runningTunedDevice_ = false;
                throw;
            }
            settings_ = saved;
            runningTunedDevice_ = false;
        }
    }

    void runSynthetic() {
        auto engine = ensureEngine();
        const auto devices = resolveSyntheticDevices(*engine);
        if (settings_.syntheticStrategyLadder) {
            throw std::invalid_argument(
                "The NPU strategy C ladder is an auto-tuning option. Run menu A/--auto-tune first, "
                "or select one run with --npu-strategy-c off|N.");
        }
        if (settings_.syntheticProfile == "auto" && !runningTunedDevice_) {
            runTunedSynthetic(devices);
            return;
        }
        if (settings_.syntheticStrategyC > 0 &&
            (devices.size() != 1 || devices.front() != "NPU")) {
            throw std::invalid_argument("NPU strategy C requires --device NPU");
        }
        PowerBoostGuard powerBoost(settings_.boostPower);
        const bool irImport = !settings_.syntheticIrPath.empty();
        if (irImport && settings_.syntheticSweepSelected) {
            throw std::invalid_argument("IR import requires a single static model; disable Sweep (menu 9 E) and run one IR per command");
        }
        if (irImport && (settings_.syntheticIrShape[0] == 0 || settings_.syntheticIrShape[1] == 0 ||
                         settings_.syntheticIrShape[2] == 0)) {
            throw std::invalid_argument("--synthetic-ir requires --ir-shape MxKxN (or menu L)");
        }
        const bool sweepRun = !irImport && settings_.syntheticSweep;
        // The standard ladder retains the original behavior. The full ladder
        // adds small decode-sized NPU runs and the wider CPU/GPU size range;
        // 1000 remains a non-aligned reference next to 1024.
        const std::vector<std::uint64_t> standardSweep{512, 1000, 1024, 2048, 4096};
        const std::vector<std::uint64_t> fullSweep{
            1, 16, 64, 128, 256, 512, 768, 1000, 1024, 1536, 2048, 3072, 4096};
        const auto& sweepSizes = settings_.syntheticFullSweep ? fullSweep : standardSweep;
        const std::vector<std::uint64_t> sizes = irImport
            ? std::vector<std::uint64_t>{settings_.syntheticIrShape[0]}
            : (settings_.syntheticSweep ? sweepSizes : std::vector<std::uint64_t>{settings_.syntheticSize});
        preflightSynthetic(settings_, devices, sizes);
        const auto options = makeSyntheticOptions(settings_);
        const auto printEffectiveParameters = [&]() {
            std::cout << "Effective synthetic parameters | profile: " << settings_.syntheticProfile
                      << " | device: " << settings_.syntheticDevice
                      << " | graph: " << (irImport ? "imported IR" : "generated tower")
                      << " | run: ";
            if (irImport) {
                std::cout << "shape " << settings_.syntheticIrShape[0] << "x"
                          << settings_.syntheticIrShape[1] << "x" << settings_.syntheticIrShape[2];
            } else if (sweepRun) {
                std::cout << (settings_.syntheticFullSweep ? "full" : "standard") << " sweep";
            } else {
                std::cout << "size " << settings_.syntheticSize;
            }
            std::cout << " | iterations: " << settings_.iterations
                      << " | warmup: " << settings_.warmupIterations
                      << " | layers: " << settings_.syntheticLayers
                      << " | requests: ";
            if (settings_.syntheticRequests == 0) std::cout << "auto";
            else std::cout << settings_.syntheticRequests;
            std::cout << " | hint: " << settings_.syntheticPerformanceHint
                      << " | NPU tiles: ";
            if (settings_.syntheticTiles < 0) std::cout << "auto";
            else std::cout << settings_.syntheticTiles;
            std::cout << " | NPU strategy C: ";
            if (settings_.syntheticStrategyC < 0) std::cout << "off";
            else std::cout << settings_.syntheticStrategyC << " (experimental)";
            std::cout << " | strategy ladder: " << (settings_.syntheticStrategyLadder ? "on (A only)" : "off")
                      << " | NPU turbo: " << (settings_.syntheticTurbo ? "on" : "off")
                      << " | precision check: " << (settings_.syntheticCheckPrecision ? "on" : "off")
                      << " | CPU evidence: " << (settings_.syntheticCpuEvidence ? "on" : "off")
                      << " | memory limit: ";
            if (settings_.syntheticMemoryLimitMb == 0) std::cout << "unlimited";
            else std::cout << settings_.syntheticMemoryLimitMb << " MiB";
            std::cout << " | power boost: " << (settings_.boostPower ? "on" : "off") << '\n';
        };
        std::cout << std::fixed << std::setprecision(2);
        if (irImport) {
            std::cout << "Synthetic imported quantized IR: " << settings_.syntheticIrPath.string()
                      << " | shape MxKxN=" << settings_.syntheticIrShape[0] << "x"
                      << settings_.syntheticIrShape[1] << "x" << settings_.syntheticIrShape[2]
                      << " (" << computeSyntheticFlops(settings_.syntheticIrShape[0],
                                                       settings_.syntheticIrShape[2],
                                                       settings_.syntheticIrShape[1],
                                                       settings_.syntheticLayers) / 1e9
                      << " GFLOP per inference)";
        } else if (sweepRun) {
            std::cout << "Synthetic dense INT8 MatMul tower sweep | ladder: "
                      << (settings_.syntheticFullSweep ? "full" : "standard") << " | sizes: ";
            for (std::size_t i = 0; i < sizes.size(); ++i) {
                std::cout << (i == 0 ? "" : ", ") << sizes[i];
            }
            std::cout << " (1000 = non-aligned reference)";
        } else {
            std::cout << "Synthetic dense INT8 MatMul tower: M=N=K=" << settings_.syntheticSize
                      << " (" << computeSyntheticFlops(settings_.syntheticSize, settings_.syntheticLayers) / 1e9
                      << " GFLOP per inference)";
        }
        std::cout << '\n';
        printEffectiveParameters();
        if (devices.size() > 1) {
            std::cout << "Devices run sequentially in this process; use separate --device runs for isolated measurements.\n";
        }
        const auto results = win::runSyntheticInt8PeakTest(devices, sizes, options);
        std::string currentDevice;
        const win::SyntheticPeakResult* best = nullptr;
        const auto printShape = [](const win::SyntheticPeakResult& result) {
            if (result.shape.empty()) std::cout << "size " << result.size;
            else std::cout << "shape " << result.shape;
        };
        const auto printPrecision = [](const win::SyntheticPeakResult& result) {
            if (!result.precisionEvidence.empty()) {
                std::cout << " | precision " << result.precisionEvidence;
            }
            if (result.int8ExecutionVerified) {
                std::cout << " | INT8 DPU inputs verified";
            }
            if (!result.npuClusterEvidence.empty()) {
                std::cout << " | " << result.npuClusterEvidence;
            }
            if (result.strategyOutputVerified) {
                std::cout << " | strategy output bit-identical to baseline";
            }
            if (!result.cpuExecutionEvidence.empty()) {
                std::cout << " | " << result.cpuExecutionEvidence;
            }
            if (result.cpuAmxExecutionVerified) {
                std::cout << " | AMX INT8 exec_type verified";
            } else if (result.cpuInt8ExecutionVerified) {
                std::cout << " | CPU INT8 exec_type verified (AMX not claimed)";
            }
            if (!result.telemetry.empty()) {
                std::cout << " | " << result.telemetry;
            }
        };
        const auto flushBest = [&]() {
            if (best != nullptr) {
                std::cout << "     BEST ";
                printShape(*best);
                std::cout << " | layers " << best->layers
                          << " | requests " << best->requests << ": " << best->achievedTops << " TOPS";
                if (best->peakInt8Tops > 0.0 && (best->plainInt8Graph || best->int8ExecutionVerified || best->cpuInt8ExecutionVerified)) {
                    std::cout << " (" << best->achievedTops / best->peakInt8Tops * 100.0
                              << "% of peak INT8 " << best->peakInt8Tops << " TOPS)";
                } else if (best->peakInt8Tops > 0.0) {
                    std::cout << " | peak INT8 " << best->peakInt8Tops
                              << " TOPS (reference only; INT8 execution not proven)";
                }
                printPrecision(*best);
                std::cout << " | " << best->executionNote << '\n';
                best = nullptr;
            }
        };
        for (const auto& result : results) {
            if (result.device != currentDevice) {
                flushBest();
                currentDevice = result.device;
                std::cout << currentDevice;
                if (!result.deviceName.empty()) {
                    std::cout << " | " << result.deviceName;
                }
                if (result.optimalRequests > 0) {
                    std::cout << " | optimal requests: " << result.optimalRequests;
                }
                std::cout << '\n';
            }
            if (!result.success) {
                std::cout << "     FAIL ";
                printShape(result);
                std::cout << " | layers " << result.layers << ": " << result.error << '\n';
                continue;
            }
            std::cout << "     ";
            printShape(result);
            std::cout << " | layers " << result.layers
                      << " | requests " << result.requests;
            if (result.optimalRequests > 0) {
                std::cout << " (optimal " << result.optimalRequests << ")";
            }
            std::cout << " | compile " << result.compileMs << " ms | mean " << result.meanMs
                      << " ms | round-median " << result.medianMs << " ms | round-p95 " << result.p95Ms << " ms | "
                      << result.throughputFps << " FPS | " << result.achievedTops << " TOPS";
            if (result.peakInt8Tops > 0.0 && (result.plainInt8Graph || result.int8ExecutionVerified || result.cpuInt8ExecutionVerified)) {
                std::cout << " | peak INT8 " << result.peakInt8Tops << " TOPS ("
                          << result.achievedTops / result.peakInt8Tops * 100.0 << "%)";
            } else if (result.peakInt8Tops > 0.0) {
                std::cout << " | peak INT8 " << result.peakInt8Tops
                          << " TOPS (reference only; INT8 execution not proven)";
            }
            printPrecision(result);
            if (result.checksum != 0.0) {
                std::cout << " | checksum " << result.checksum;
            }
            if (!result.executionNote.empty()) {
                std::cout << " | " << result.executionNote;
            }
            std::cout << '\n';
            if (sweepRun && (best == nullptr || result.achievedTops > best->achievedTops)) {
                best = &result;
            }
        }
        if (sweepRun) {
            flushBest();
        }
        std::vector<TopsSummaryEntry> topsSummary;
        for (const auto& result : results) {
            if (!result.success || result.achievedTops <= 0.0 || result.device.empty()) {
                continue;
            }
            const std::string detail = result.shape.empty()
                ? "size " + std::to_string(result.size)
                : "shape " + result.shape;
            updateTopsSummary(topsSummary, result.device, "", result.achievedTops, detail);
        }
        printTopsSummary(topsSummary, "Synthetic benchmark TOPS summary (best achieved per device):");
        printEffectiveParameters();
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
                         "[N] NPU background/delay and turbo (turbo currently "
                         << (settings_.syntheticTurbo ? "on" : "off") << ")\n"
                         "[9] Synthetic sweep/size options\n"
                         "[L] Synthetic profile/tower/request/IR/strategy options\n"
                         "[P] Show/switch power scheme\n"
                         "[T] Toggle power boost for runs (currently "
                         << (settings_.boostPower ? "on" : "off") << ")\n"
                         "[A] Auto-tune synthetic parameters (then use S)\n"
                         "[B] Start image benchmark\n"
                         "[S] Start synthetic benchmark (profile: " << settings_.syntheticProfile << ")\n"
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
                } else if (command == "n" || command == "N") {
                    std::cout << "NPU background mode: " << (settings_.background ? "on" : "off")
                              << " | NPU turbo: " << (settings_.syntheticTurbo ? "on" : "off") << '\n';
                    settings_.background = !settings_.background;
                    if (settings_.background) {
                        std::cout << "Delay between inferences in ms: " << std::flush;
                        std::string value;
                        std::getline(std::cin, value);
                        settings_.backgroundDelay = std::chrono::milliseconds(parseSize(value, true));
                    }
                    std::cout << "NPU turbo [" << (settings_.syntheticTurbo ? "on" : "off")
                              << "], new value (on/off, Enter = keep): " << std::flush;
                    std::string turboValue;
                    std::getline(std::cin, turboValue);
                    if (turboValue == "on") settings_.syntheticTurbo = true;
                    else if (turboValue == "off") settings_.syntheticTurbo = false;
                    else if (!turboValue.empty()) {
                        throw std::invalid_argument("Invalid turbo value (expected on|off): " + turboValue);
                    }
                    std::cout << "NPU background mode: " << (settings_.background ? "on" : "off")
                              << " | NPU turbo: " << (settings_.syntheticTurbo ? "on" : "off") << '\n';
                } else if (command == "9") {
                    std::cout << "[S] Standard-Sweep, [F] Full-Sweep (Protokoll) oder [E] Einzelgröße [S]: "
                              << std::flush;
                    std::string choice;
                    std::getline(std::cin, choice);
                    if (choice == "e" || choice == "E") {
                        settings_.syntheticSweep = false;
                        settings_.syntheticSweepSelected = false;
                        settings_.syntheticFullSweep = false;
                        std::cout << "Matrix size M=N=K [" << settings_.syntheticSize << "]: " << std::flush;
                        std::string value;
                        std::getline(std::cin, value);
                        if (!value.empty()) {
                            settings_.syntheticSize = parseSize(value);
                            settings_.syntheticSizeExplicit = true;
                        }
                    } else if (choice == "f" || choice == "F") {
                        settings_.syntheticSweep = true;
                        settings_.syntheticSweepSelected = true;
                        settings_.syntheticFullSweep = true;
                    } else {
                        settings_.syntheticSweep = true;
                        settings_.syntheticSweepSelected = true;
                        settings_.syntheticFullSweep = false;
                    }
                    std::cout << "Synthetic sweep options updated; press S to run\n";
                } else if (command == "l" || command == "L") {
                    std::string value;
                    std::cout << "Profile (manual/peak/decode/auto) [" << settings_.syntheticProfile
                              << "], Enter = keep: " << std::flush;
                    std::getline(std::cin, value);
                    if (!value.empty()) {
                        settings_.syntheticProfile = parseSyntheticProfile(value);
                        applySyntheticProfile(settings_, SyntheticProfileOverrides{});
                    }
                    std::cout << "MatMul layers [" << settings_.syntheticLayers << "]: " << std::flush;
                    std::getline(std::cin, value);
                    if (!value.empty()) settings_.syntheticLayers = parseSize(value);
                    std::cout << "Requests (number or auto) [";
                    if (settings_.syntheticRequests == 0) std::cout << "auto";
                    else std::cout << settings_.syntheticRequests;
                    std::cout << "]: " << std::flush;
                    std::getline(std::cin, value);
                    if (!value.empty()) {
                        if (value == "auto") settings_.syntheticRequests = 0;
                        else settings_.syntheticRequests = parseSize(value);
                    }
                    std::cout << "Performance hint (throughput/latency) ["
                              << settings_.syntheticPerformanceHint << "]: " << std::flush;
                    std::getline(std::cin, value);
                    if (!value.empty()) {
                        if (value != "throughput" && value != "latency") {
                            throw std::invalid_argument("Invalid performance hint (expected throughput|latency): " + value);
                        }
                        settings_.syntheticPerformanceHint = value;
                    }
                    std::cout << "NPU tiles (positive number or auto) [";
                    if (settings_.syntheticTiles < 0) std::cout << "auto";
                    else std::cout << settings_.syntheticTiles;
                    std::cout << "]: " << std::flush;
                    std::getline(std::cin, value);
                    if (!value.empty()) {
                        if (value == "auto") {
                            settings_.syntheticTiles = -1;
                        } else {
                            std::size_t consumed = 0;
                            const auto parsed = std::stoll(value, &consumed);
                            if (consumed != value.size() || parsed <= 0) {
                                throw std::invalid_argument("Invalid NPU tile count: " + value);
                            }
                            settings_.syntheticTiles = parsed;
                        }
                    }
                    std::cout << "Experimental NPU strategy C (off or power of two) [";
                    if (settings_.syntheticStrategyC < 0) std::cout << "off";
                    else std::cout << settings_.syntheticStrategyC;
                    std::cout << "]: " << std::flush;
                    std::getline(std::cin, value);
                    if (!value.empty()) {
                        settings_.syntheticStrategyC = parseNpuStrategyC(value);
                        settings_.syntheticStrategyLadder = false;
                    }
                    std::cout << "NPU strategy C ladder for auto tuning (on/off) ["
                              << (settings_.syntheticStrategyLadder ? "on" : "off") << "]: " << std::flush;
                    std::getline(std::cin, value);
                    if (value == "on") {
                        settings_.syntheticStrategyLadder = true;
                        settings_.syntheticStrategyC = -1;
                    } else if (value == "off") {
                        settings_.syntheticStrategyLadder = false;
                    } else if (!value.empty()) {
                        throw std::invalid_argument("Invalid strategy ladder value (expected on|off): " + value);
                    }
                    std::cout << "NNCF IR XML (path or none) [";
                    if (settings_.syntheticIrPath.empty()) std::cout << "none";
                    else std::cout << settings_.syntheticIrPath.string();
                    std::cout << "]: " << std::flush;
                    std::getline(std::cin, value);
                    if (value == "none") settings_.syntheticIrPath.clear();
                    else if (!value.empty()) settings_.syntheticIrPath = pathFromUtf8(value);
                    std::cout << "IR shape MxKxN [";
                    if (settings_.syntheticIrShape[0] == 0) std::cout << "not set";
                    else std::cout << settings_.syntheticIrShape[0] << "x"
                                   << settings_.syntheticIrShape[1] << "x" << settings_.syntheticIrShape[2];
                    std::cout << "]: " << std::flush;
                    std::getline(std::cin, value);
                    if (!value.empty()) settings_.syntheticIrShape = parseIrShape(value);
                    std::cout << "Precision profiling for IR (on/off) ["
                              << (settings_.syntheticCheckPrecision ? "on" : "off") << "]: " << std::flush;
                    std::getline(std::cin, value);
                    if (value == "on") settings_.syntheticCheckPrecision = true;
                    else if (value == "off") settings_.syntheticCheckPrecision = false;
                    else if (!value.empty()) throw std::invalid_argument("Invalid precision check value (expected on|off): " + value);
                    std::cout << "CPU exec_type evidence (on/off) ["
                              << (settings_.syntheticCpuEvidence ? "on" : "off") << "]: " << std::flush;
                    std::getline(std::cin, value);
                    if (value == "on") settings_.syntheticCpuEvidence = true;
                    else if (value == "off") settings_.syntheticCpuEvidence = false;
                    else if (!value.empty()) throw std::invalid_argument("Invalid CPU evidence value (expected on|off): " + value);
                    std::cout << "Synthetic options updated\n";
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
                } else if (command == "a" || command == "A") runAutoTune();
                else if (command == "b" || command == "B") runBenchmark();
                else if (command == "s" || command == "S") runSynthetic();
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
                     "Image benchmark (menu B):\n"
                     "  --image-benchmark (alias: --benchmark)\n"
                     "              [--model all] [--matrix recommended|all|single|hetero|parallel]\n"
                     "              [--image path] [--iterations 20] [--warmup 3]\n"
                     "              [--flops <gflops>] [--background] [--background-delay-ms 10]\n"
                     "              [--output prefix] [--boost-power]\n"
                     "Synthetic benchmark (menu S):\n"
                     "  --synthetic-benchmark (alias: --synthetic)\n"
                     "              [--sweep|--full-sweep] [--size 4096] [--device all|CPU|GPU|NPU]\n"
                     "              [--profile manual|peak|decode|auto] [--memory-limit-mb 4096]\n"
                     "              [--iterations 20] [--warmup 3] [--turbo on|off] [--boost-power]\n"
                     "              [--layers 1] [--requests 1|auto] [--hint throughput|latency]\n"
                     "              [--tiles N] [--npu-strategy-c off|N]\n"
                     "              [--synthetic-ir model.xml --ir-shape MxKxN]\n"
                     "              [--check-precision|--no-precision-check]\n"
                     "              [--cpu-evidence|--no-cpu-evidence]\n"
                     "Auto tuning (menu A, then S):\n"
                     "  --auto-tune [--device all|CPU|GPU|NPU] [--synthetic-ir model.xml]\n"
                     "              [--memory-limit-mb 4096] [--iterations 20] [--warmup 3]\n"
                     "              [--npu-strategy-ladder]\n"
                     "External tools (optional, nothing installed automatically):\n"
                     "  --external-tools\n"
                     "  --benchdnn [--size 1024] [--boost-power]\n"
                     "  --power-scheme <high-performance|balanced|power-saver>\n"
                     "  --open-update\n\n"
                     "General options: --resource-root <dir> --data-root <dir>\n"
                     "                 --runtime-root <dir> (OpenVINO toolkit root; only the\n"
                     "                 matching Debug/Release directories are registered)\n"
                     "--flops overrides the per-model GFLOPs from config/models.json and adds\n"
                     "achieved TOPS (GFLOPs x FPS / 1000) to each benchmark result.\n"
                     "--synthetic-benchmark runs a dense INT8 MatMul tower per device and reports\n"
                     "achieved TOPS next to the device peak (DEVICE_GOPS). FQ graph\n"
                     "peaks are reference only unless task profiling proves INT8 DPU inputs.\n"
                     "FLOPs per inference = 2*M*N*K*layers; native towers use M=N=K.\n"
                     "The default sweep is 512, 1000, 1024, 2048, 4096\n"
                     "(1000 = non-aligned reference);\n"
                     "--full-sweep adds 1, 16, 64, 128, 256, 768, 1536 and 3072.\n"
                     "--size N runs one size, --sweep selects the standard ladder.\n"
                     "--profile peak selects throughput, automatic requests, 50 iterations,\n"
                     "10 warmup runs and four layers for generated towers; decode selects\n"
                     "size 1, one layer/request, latency hint and 100 iterations. Explicit\n"
                     "CLI options win over profile defaults; imported IR shape/layers stay fixed.\n"
                     "--memory-limit-mb rejects estimated graph storage above the limit before\n"
                     "compilation (default 4096 MiB, 0 = unlimited); plugin memory is additional.\n"
                     "The preflight reports AC/battery and the effective power scheme.\n"
                     "--auto-tune (menu A) searches size/layers, requests/hint and NPU\n"
                     "tiles/turbo sequentially with three-repeat medians, validates the\n"
                     "winner at full length, and saves one JSON profile per device under\n"
                     "dataRoot/config. Search and final scores exclude precision/CPU profiling\n"
                     "so their conditions match; S applies the enabled evidence options separately.\n"
                     "--profile auto (or A followed by S) uses those\n"
                     "saved per-device settings; manual/peak/decode leave auto mode.\n"
                     "--npu-strategy-c off|N enables an experimental, model/shape-specific\n"
                     "NPU compiler strategy override for one run (default off). N must be a\n"
                     "power of two up to 1024. The app writes a baseline strategy JSON, scales\n"
                     "MatMul temporal C values, recompiles, and requires bit-identical output\n"
                     "before measuring. It does not hardcode C=8 or promise linear tile scaling.\n"
                     "--npu-strategy-ladder adds off/4/8/16 to menu A/--auto-tune only; it is\n"
                     "rejected for a direct S run. After tuning, S uses the saved winner.\n"
                     "Strategy JSON and NPU_COMPILATION_MODE_PARAMS are experimental; manual\n"
                     "strategies can fail CMX allocation or compilation. Active DPU clusters\n"
                     "are reported from task profiling when precision checking is enabled.\n"
                     "--layers N chains N static MatMuls (1..64, default 1).\n"
                     "--synthetic-ir imports one static quantized OpenVINO IR (XML and\n"
                     "matching BIN). --ir-shape MxKxN and --layers must match the model:\n"
                     "input [M,K], output [M,N]. One IR per run; explicit --sweep or\n"
                     "--full-sweep with IR is rejected. Use one run per static IR for a ladder.\n"
                     "--check-precision enables profiling for imported NPU IR and strategy-C\n"
                     "runs, reporting DPU input tensor types and active DPU cluster PIDs from\n"
                     "a temporary task profile; --no-precision-check avoids this overhead and\n"
                     "also omits cluster evidence. Profiling can change DMA/CMX behavior.\n"
                     "--cpu-evidence enables opt-in CPU PERF_COUNT profiling and reports\n"
                     "AMX INT8, VNNI INT8, other INT8, mixed/ambiguous and floating\n"
                     "exec_type counts; mixed markers never unlock the INT8 peak gate;\n"
                     "exec_type is evidence, not proof of the physical ISA (cross-check\n"
                     "ONEDNN_VERBOSE=1 or an ISA A/B run). Default is off.\n"
                     "GPU results include GPU_MEMORY_STATISTICS when provided; OpenVINO\n"
                     "does not expose live GPU EU utilization, clocks, power or temperature.\n"
                     "--external-tools only detects optional tools; --benchdnn runs an\n"
                     "external oneDNN cross-check if already installed (default size 1024;\n"
                     "no timeout, Ctrl+C cancels).\n"
                     "INT8 peak percentages require plain-i8, verified CPU INT8 exec_type,\n"
                     "or INT8 DPU inputs for every profiled MatMul task; FQ annotation alone\n"
                     "is not proof of INT8 execution.\n"
                     "--requests N|auto runs N asynchronous requests; auto queries\n"
                     "OPTIMAL_NUMBER_OF_INFER_REQUESTS (default 1). --hint selects\n"
                     "throughput or latency; --tiles N sets NPU_TILES only on NPU.\n"
                     "Mean is wall time per completed inference; round-median/round-p95\n"
                     "are per-round times normalized by request count. Use at least 20\n"
                     "iterations and warmup to distinguish a plateau from a burst.\n"
                     "--turbo on|off sets the NPU turbo property for synthetic compiles\n"
                     "(default on; only applied to NPU, with retry without it only when\n"
                     "the compiler reports a turbo-property error).\n"
                     "--power-scheme switches the Windows power scheme system-wide\n"
                     "(asks for confirmation); CPU/GPU clocks are not toggleable via\n"
                     "OpenVINO, the power scheme is their lever.\n"
                     "--boost-power (menu T) temporarily switches to High performance for\n"
                     "a benchmark/synthetic run and restores the previous scheme afterwards\n"
                     "(GUID-exact, also on error and via Ctrl+C handler). System-wide\n"
                     "during the run: all other apps get the high-performance scheme too.\n"
                     "Without a command the interactive menu starts. B starts the image benchmark;\n"
                     "S starts the synthetic benchmark. A tunes synthetic parameters first;\n"
                     "menu 9 and L only change synthetic options. N shows/changes NPU\n"
                     "background mode, delay and turbo on/off state.\n";
    }
};

}

int runApplication(const std::vector<std::string>& arguments) {
    return Application().run(arguments);
}

}
