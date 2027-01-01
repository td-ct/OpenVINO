#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ovwb {

struct SyntheticTuningParameters {
    std::uint64_t size = 4096;
    std::size_t layers = 1;
    std::size_t requests = 1;  // 0 = automatic optimal request count
    std::string performanceHint = "throughput";
    std::int64_t npuTiles = -1;  // -1 = plugin default
    std::int64_t npuStrategyC = -1;  // -1 = disabled; otherwise temporal C override
    bool npuTurbo = true;
    std::size_t iterations = 20;
    std::size_t warmupIterations = 3;
};

enum class SyntheticTuningStage {
    Geometry,
    Execution,
    Npu,
    NpuStrategy,
};

SyntheticTuningParameters clampSyntheticTuningParameters(SyntheticTuningParameters parameters);

// Candidates change one coordinate stage at a time. Geometry varies size and
// layers together; Execution varies requests and hint; Npu varies tiles/turbo;
// NpuStrategy optionally varies the experimental temporal C override.
std::vector<SyntheticTuningParameters> makeSyntheticTuningCandidates(
    const SyntheticTuningParameters& base, const std::string& device,
    bool importedIr, SyntheticTuningStage stage);

// Extreme "Intel-optimal" ladder for the two-part synthetic benchmark.
// Varies size/layers/requests aggressively per device (geometry is fixed
// for imported IR); NPU combines tiles with sizes and layer counts (measured
// on Core Ultra 7 355: tiles pay off only at large sizes, layer towers add
// pipeline depth) and, when opted in, the experimental temporal C override.
// maxRequests comes from RANGE_FOR_ASYNC_INFER_REQUESTS (0 = not reported).
// Every legitimate lever is tried; the caller measures each candidate and
// keeps the best.
std::vector<SyntheticTuningParameters> makeSyntheticOptimalCandidates(
    const SyntheticTuningParameters& base, const std::string& device,
    bool importedIr, bool npuStrategyLadder, std::size_t maxRequests);

double medianOf(std::vector<double> samples);

// Returns the index of the highest finite positive score. Failed candidates
// are represented by zero, NaN, or infinity and are never selected.
std::size_t bestSyntheticTuningCandidate(const std::vector<double>& scores);

long double estimateSyntheticTuningGraphBytes(const SyntheticTuningParameters& parameters,
                                               bool importedIr,
                                               long double importedBytes = 0.0L);

std::string syntheticTuningToJson(const SyntheticTuningParameters& parameters);
SyntheticTuningParameters syntheticTuningFromJson(const std::string& text);

}  // namespace ovwb
