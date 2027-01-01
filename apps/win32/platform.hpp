#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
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
    unsigned performanceCores = 0;  // EfficiencyClass 0 (P-cores)
    unsigned efficiencyCores = 0;   // EfficiencyClass > 0 (E/LP-E cores; the API does not separate E from LP-E)
    std::uint64_t performanceCoreMask = 0;  // logical processors of class-0 cores, processor group 0
    std::map<unsigned, unsigned> efficiencyClasses;  // efficiency class -> core count
    unsigned approxMHz = 0;
    std::vector<CacheInfo> caches;
    std::vector<GpuInfo> gpus;
    std::vector<std::string> npuNames;
    std::vector<std::string> npuHardwareIds;
    // CPUID ISA features (hardware capability, not OS enablement).
    bool cpuHybrid = false;     // leaf 7.0 EDX bit 15
    bool avx2 = false;          // leaf 7.0 EBX bit 5
    bool avxVnni = false;       // leaf 7.1 EAX bit 4 (256-bit VNNI)
    bool avxVnniInt8 = false;   // leaf 7.1 EDX bit 4
    bool avx512f = false;       // leaf 7.0 EBX bit 16
    bool avx512Vnni = false;    // leaf 7.0 ECX bit 11
    bool avx512Bf16 = false;    // leaf 7.1 EAX bit 5
    bool amxBf16 = false;       // leaf 7.0 EDX bit 22
    bool amxTile = false;       // leaf 7.0 EDX bit 24
    bool amxInt8 = false;       // leaf 7.0 EDX bit 25
    // XCR0 OS enablement, read via XGETBV (guarded by CPUID.1:ECX.OSXSAVE);
    // oneDNN checks the same bits at runtime before using AVX/AVX-512/AMX.
    bool osAvx = false;         // XCR0[2:1] == 0b11
    bool osAvx512 = false;      // XCR0[7:5] == 0b111
    bool osAmx = false;         // XCR0[18:17] == 0b11
};

HardwareInfo queryHardwareInfo();

// Restricts the process affinity mask to performance-class (P) cores.
// Returns the previous mask on success, 0 when nothing was changed
// (no hybrid topology, no class-0 cores, or API failure). Child processes
// inherit the restricted mask.
std::uint64_t limitProcessAffinityToPerformanceCores();
bool restoreProcessAffinity(std::uint64_t previousMask);

// Sets (or clears, when value is empty) a process environment variable.
// Must happen before the OpenVINO/oneDNN DLLs load to affect ISA dispatch.
void setProcessEnvironment(const std::string& name, const std::string& value);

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
    // Generated-graph variant: auto (device default), plain (dense i8), fq
    // (FakeQuantize-annotated), qdq (fq plus NPU QDQ/dynamic-quantization
    // compiler properties). QuantizeLinear/DequantizeLinear ops are not part
    // of the public OpenVINO 2026.3 API, so "qdq" reuses the FQ graph, which
    // the NPU compiler fuses into INT8 DPU tasks (verified via task profiling).
    std::string graphMode = "auto";  // auto | plain | fq | qdq
    // Raw NPU_COMPILATION_MODE_PARAMS string (experimental, e.g.
    // "optimization-level=2"); merged with strategy-C flags when both are set.
    std::string npuCompilationParams;
    bool checkPrecision = true;   // imported NPU IR / strategy C: collect profiling evidence (may add overhead)
    bool checkPrecisionGenerated = false;  // generated NPU graphs: task profiling evidence (opt-in; profiling changes DMA/CMX behavior)
    bool checkCpuExecution = false;  // CPU: collect exec_type evidence (opt-in, may add overhead)
    // Effective MatMul dimensions MxKxN. For imported IR these must match the
    // model; for generated graphs m>0 selects a rectangular tower (chaining
    // layers>1 requires k==n), otherwise square towers of the given size run.
    std::uint64_t m = 0;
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
    std::string engineUtilization;   // streams/threads (CPU), EU count (GPU), tiles (NPU)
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

// Runs a generated dense MatMul tower (M=N=K=size, or rectangular MxKxN when
// options.m/k/n are set) for every device/size pair, or one validated static
// imported IR per device when options.irPath is set.
// Reports achieved TOPS next to the INT8 peak the device reports via DEVICE_GOPS.
// Results are ordered device-major, then size.
std::vector<SyntheticPeakResult> runSyntheticInt8PeakTest(const std::vector<std::string>& devices,
                                                          const std::vector<std::uint64_t>& sizes,
                                                          const SyntheticPeakOptions& options);

// RANGE_FOR_ASYNC_INFER_REQUESTS as (min, max, step); {0,0,0} when the device
// does not report it. String-based property access keeps this translation unit
// free of inline Any::as<T> throw paths (DELAYLOAD linking).
std::tuple<unsigned, unsigned, unsigned> queryAsyncRequestRange(const std::string& device);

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
