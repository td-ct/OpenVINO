#pragma once

#include <cstddef>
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

struct ExternalToolStatus {
    std::string name;
    std::filesystem::path path;
    bool available = false;
    std::string description;
};

std::vector<ExternalToolStatus> detectExternalTools();
std::vector<std::string> openVinoDeviceDetails(const std::string& device);

// Windows power scheme (system-wide setting, changed only on explicit request).
std::string activePowerScheme();
std::string powerSource();  // "AC" | "battery" | "unknown"
bool setActivePowerScheme(const std::string& scheme);  // "high-performance" | "balanced" | "power-saver"
std::string activePowerSchemeGuid();
bool setActivePowerSchemeGuid(const std::string& guidText);

// Temporary power boost: save the active scheme (GUID-exact), switch to High
// performance, restore on endPowerBoost or via the Ctrl+C/close handler.
struct PowerBoostState {
    std::string previousGuid;
    std::string previousName;
};
bool beginPowerBoost(PowerBoostState& state);
void endPowerBoost(const PowerBoostState& state);

struct SyntheticPeakOptions {
    std::size_t iterations = 20;
    std::size_t warmupIterations = 3;
    std::size_t layers = 1;       // number of chained MatMul operations
    std::size_t requests = 1;     // 0 = use OPTIMAL_NUMBER_OF_INFER_REQUESTS
    bool npuTurbo = true;
    std::string performanceHint = "throughput";  // throughput | latency
    std::int64_t npuTiles = -1;   // -1 = plugin default; otherwise NPU_TILES
    std::int64_t npuStrategyC = -1;  // -1 = disabled; otherwise experimental temporal C override
    std::filesystem::path irPath;  // optional static quantized OpenVINO IR; empty = generated graph
    bool checkPrecision = true;   // imported NPU IR: collect profiling evidence (may add overhead)
    bool checkCpuExecution = false;  // CPU: collect exec_type evidence (opt-in, may add overhead)
    std::uint64_t m = 0;          // imported IR dimensions; MxK input, KxN weights
    std::uint64_t n = 0;
    std::uint64_t k = 0;
};

struct SyntheticPeakResult {
    std::string device;
    std::string deviceName;
    std::uint64_t size = 0;      // matrix dimension M=N=K of this run; M for imported IR
    std::string shape;           // imported IR shape MxKxN; empty for generated square graphs
    std::size_t layers = 1;
    std::size_t requests = 1;     // requests actually used for the measurement
    std::size_t optimalRequests = 0;  // 0 when the plugin does not report a value
    bool plainInt8Graph = false;       // plain i8 operands, not proof of plugin execution precision
    bool int8ExecutionVerified = false;  // task-profile INT8 evidence for every profiled MatMul DPU task
    std::string precisionEvidence;     // profiling summary; empty when unavailable
    std::int64_t npuStrategyC = -1;   // strategy C used for this result; -1 = disabled
    std::size_t npuActiveClusters = 0;  // distinct DPU cluster PIDs in MatMul task profile
    std::string npuClusterEvidence;   // active cluster names/PIDs; empty when unavailable
    bool strategyOutputVerified = false;  // custom strategy output is byte-identical to baseline
    std::string cpuExecutionEvidence;  // CPU MatMul exec_type classification; empty when not requested
    bool cpuInt8ExecutionVerified = false;  // all profiled CPU MatMuls report INT8 exec_type
    bool cpuAmxExecutionVerified = false;   // all profiled CPU MatMuls report AMX INT8 exec_type
    std::string telemetry;            // device telemetry explicitly available from the plugin
    bool success = false;
    std::string error;
    std::string executionNote;  // which graph variant was executed
    double compileMs = 0.0;
    double wallMs = 0.0;
    double meanMs = 0.0;         // wall time / completed inferences
    double medianMs = 0.0;       // per-round time normalized by request count
    double p95Ms = 0.0;
    double throughputFps = 0.0;  // aggregate across all requests
    double achievedTops = 0.0;
    double peakInt8Tops = 0.0;   // 0 when the device does not report DEVICE_GOPS
    double checksum = 0.0;       // sum of output values, 0 when not computed
};

// Runs a generated dense MatMul tower (M=N=K=size) for every device/size pair,
// or one validated static imported IR per device when options.irPath is set.
// Reports achieved TOPS next to the INT8 peak the device reports via DEVICE_GOPS.
// Results are ordered device-major, then size.
std::vector<SyntheticPeakResult> runSyntheticInt8PeakTest(const std::vector<std::string>& devices,
                                                          const std::vector<std::uint64_t>& sizes,
                                                          const SyntheticPeakOptions& options);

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
