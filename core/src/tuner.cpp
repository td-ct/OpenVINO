#include <ovwb/tuner.hpp>

#include <ovwb/json.hpp>
#include <ovwb/npu_strategy.hpp>

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <utility>

namespace ovwb {
namespace {

std::string candidateKey(const SyntheticTuningParameters& parameters) {
    return std::to_string(parameters.size) + ":" + std::to_string(parameters.layers) + ":" +
           std::to_string(parameters.requests) + ":" + parameters.performanceHint + ":" +
           std::to_string(parameters.npuTiles) + ":" +
           std::to_string(parameters.npuStrategyC) + ":" + (parameters.npuTurbo ? "1" : "0") + ":" +
           std::to_string(parameters.iterations) + ":" +
           std::to_string(parameters.warmupIterations);
}

double jsonNumber(const Json& object, const std::string& key, double fallback) {
    return object.contains(key) ? object.at(key).numberValue() : fallback;
}

std::int64_t jsonInteger(const Json& object, const std::string& key, std::int64_t fallback) {
    const double number = jsonNumber(object, key, static_cast<double>(fallback));
    constexpr double int64UpperBound = 9223372036854775808.0;
    if (!std::isfinite(number) || number < -int64UpperBound || number >= int64UpperBound ||
        std::trunc(number) != number) {
        throw std::invalid_argument("Synthetic tuning parameter must be an integer: " + key);
    }
    return static_cast<std::int64_t>(number);
}

}  // namespace

SyntheticTuningParameters clampSyntheticTuningParameters(SyntheticTuningParameters parameters) {
    parameters.size = std::clamp<std::uint64_t>(parameters.size, 1, 8192);
    parameters.layers = std::clamp<std::size_t>(parameters.layers, 1, 64);
    parameters.requests = std::min<std::size_t>(parameters.requests, 64);
    if (parameters.performanceHint != "throughput" && parameters.performanceHint != "latency") {
        parameters.performanceHint = "throughput";
    }
    if (parameters.npuTiles == 0 || parameters.npuTiles < -1) {
        parameters.npuTiles = -1;
    }
    parameters.npuTiles = std::min<std::int64_t>(parameters.npuTiles, 64);
    if (parameters.npuStrategyC == 0 || parameters.npuStrategyC < -1) {
        parameters.npuStrategyC = -1;
    }
    parameters.npuStrategyC = std::min<std::int64_t>(parameters.npuStrategyC, 1024);
    if (!isValidNpuStrategyC(parameters.npuStrategyC)) {
        parameters.npuStrategyC = -1;
    }
    parameters.iterations = std::clamp<std::size_t>(parameters.iterations, 1, 100000);
    parameters.warmupIterations = std::min<std::size_t>(parameters.warmupIterations, 100000);
    return parameters;
}

std::vector<SyntheticTuningParameters> makeSyntheticTuningCandidates(
    const SyntheticTuningParameters& base, const std::string& device,
    bool importedIr, SyntheticTuningStage stage) {
    const SyntheticTuningParameters clampedBase = clampSyntheticTuningParameters(base);
    std::vector<SyntheticTuningParameters> candidates;
    std::set<std::string> seen;
    const auto add = [&](SyntheticTuningParameters parameters) {
        parameters = clampSyntheticTuningParameters(std::move(parameters));
        if (seen.insert(candidateKey(parameters)).second) {
            candidates.push_back(std::move(parameters));
        }
    };
    add(clampedBase);

    if (stage == SyntheticTuningStage::Geometry && !importedIr) {
        const std::vector<std::uint64_t> sizes = device == "NPU"
            ? std::vector<std::uint64_t>{1, 16, 256, 1024, 4096, clampedBase.size}
            : std::vector<std::uint64_t>{256, 1024, 4096, clampedBase.size};
        const std::vector<std::size_t> layers{1, 4, clampedBase.layers};
        for (const auto size : sizes) {
            for (const auto layerCount : layers) {
                auto candidate = clampedBase;
                candidate.size = size;
                candidate.layers = layerCount;
                add(std::move(candidate));
            }
        }
    } else if (stage == SyntheticTuningStage::Execution) {
        for (const std::size_t requests : {std::size_t{1}, std::size_t{0}, std::size_t{4}}) {
            auto candidate = clampedBase;
            candidate.requests = requests;
            add(std::move(candidate));
        }
        for (const std::string& hint : {std::string("throughput"), std::string("latency")}) {
            auto candidate = clampedBase;
            candidate.performanceHint = hint;
            add(std::move(candidate));
        }
    } else if (stage == SyntheticTuningStage::Npu && device == "NPU") {
        for (const std::int64_t tiles : {std::int64_t{-1}, std::int64_t{1}, std::int64_t{2}, std::int64_t{3}}) {
            auto candidate = clampedBase;
            candidate.npuTiles = tiles;
            add(std::move(candidate));
        }
        for (const bool turbo : {true, false}) {
            auto candidate = clampedBase;
            candidate.npuTurbo = turbo;
            add(std::move(candidate));
        }
    } else if (stage == SyntheticTuningStage::NpuStrategy && device == "NPU") {
        for (const std::int64_t strategyC : {std::int64_t{-1}, std::int64_t{4}, std::int64_t{8}, std::int64_t{16}}) {
            auto candidate = clampedBase;
            candidate.npuStrategyC = strategyC;
            add(std::move(candidate));
        }
    }
    return candidates;
}

std::vector<SyntheticTuningParameters> makeSyntheticOptimalCandidates(
    const SyntheticTuningParameters& base, const std::string& device,
    bool importedIr, bool npuStrategyLadder, std::size_t maxRequests) {
    const SyntheticTuningParameters clampedBase = clampSyntheticTuningParameters(base);
    std::vector<SyntheticTuningParameters> candidates;
    std::set<std::string> seen;
    const auto add = [&](SyntheticTuningParameters parameters) {
        parameters = clampSyntheticTuningParameters(std::move(parameters));
        if (seen.insert(candidateKey(parameters)).second) {
            candidates.push_back(std::move(parameters));
        }
    };
    // The base (current or tuned) configuration is always a candidate.
    add(clampedBase);

    std::vector<std::size_t> requestsList{1, 4, 8, 0};
    if (maxRequests > 8 && maxRequests <= 64) {
        requestsList.push_back(maxRequests);
    }

    if (importedIr) {
        // The IR fixes the geometry; only execution parameters may vary.
        for (const std::size_t requests : requestsList) {
            auto candidate = clampedBase;
            candidate.requests = requests;
            add(std::move(candidate));
        }
        for (const std::string& hint : {std::string("throughput"), std::string("latency")}) {
            auto candidate = clampedBase;
            candidate.performanceHint = hint;
            add(std::move(candidate));
        }
    } else if (device == "NPU") {
        // Empirical map on Core Ultra 7 355 (FQ graph, turbo on): tiles only
        // pay off at large sizes (4096: ~6.7 -> ~13 TOPS), layer towers add
        // pipeline depth (4096 / 4 layers / tiles 3: ~17.8 TOPS), and requests
        // alone barely move the NPU. The ladder therefore combines tiles with
        // sizes and layer counts instead of varying one coordinate at a time.
        const std::vector<std::pair<std::uint64_t, std::vector<std::size_t>>> geometry{
            {1024, {1, 2, 4, 8}},
            {2048, {1, 2, 4, 8}},
            {4096, {1, 2, 4}},
        };
        for (const auto& [size, layersList] : geometry) {
            for (const std::size_t layers : layersList) {
                for (const std::size_t requests : {std::size_t{1}, std::size_t{4}}) {
                    auto candidate = clampedBase;
                    candidate.size = size;
                    candidate.layers = layers;
                    candidate.requests = requests;
                    candidate.performanceHint = "throughput";
                    candidate.npuTurbo = true;
                    add(std::move(candidate));
                }
            }
        }
        // Tiles combined with the larger geometries (measured: 3 > 2 > auto at 4096).
        for (const std::uint64_t size : {std::uint64_t{2048}, std::uint64_t{4096}}) {
            for (const std::size_t layers : {std::size_t{1}, std::size_t{4}}) {
                for (const std::int64_t tiles : {std::int64_t{1}, std::int64_t{2}, std::int64_t{3}}) {
                    for (const std::size_t requests : {std::size_t{1}, std::size_t{4}}) {
                        auto candidate = clampedBase;
                        candidate.size = size;
                        candidate.layers = layers;
                        candidate.requests = requests;
                        candidate.npuTiles = tiles;
                        candidate.performanceHint = "throughput";
                        candidate.npuTurbo = true;
                        add(std::move(candidate));
                    }
                }
            }
        }
        // Request range on the best-known geometry (4096, 4 layers, tiles 3).
        for (const std::size_t requests : requestsList) {
            auto candidate = clampedBase;
            candidate.size = 4096;
            candidate.layers = 4;
            candidate.requests = requests;
            candidate.npuTiles = 3;
            candidate.performanceHint = "throughput";
            candidate.npuTurbo = true;
            add(std::move(candidate));
        }
        if (npuStrategyLadder) {
            for (const std::int64_t strategyC : {std::int64_t{4}, std::int64_t{8}, std::int64_t{16}}) {
                auto candidate = clampedBase;
                candidate.size = 4096;
                candidate.layers = 4;
                candidate.requests = 4;
                candidate.npuTiles = 3;
                candidate.npuStrategyC = strategyC;
                candidate.performanceHint = "throughput";
                candidate.npuTurbo = true;
                add(std::move(candidate));
            }
        }
    } else {
        const bool gpu = device == "GPU";
        const std::vector<std::uint64_t> sizes = gpu
            ? std::vector<std::uint64_t>{clampedBase.size, 1024, 2048, 4096}
            : std::vector<std::uint64_t>{clampedBase.size, 1024, 2048, 4096, 8192};
        for (const auto size : sizes) {
            for (const std::size_t layers : {std::size_t{1}, std::size_t{4}, std::size_t{8}}) {
                for (const std::size_t requests : requestsList) {
                    auto candidate = clampedBase;
                    candidate.size = size;
                    candidate.layers = layers;
                    candidate.requests = requests;
                    candidate.performanceHint = "throughput";
                    add(std::move(candidate));
                }
            }
        }
    }
    return candidates;
}

double medianOf(std::vector<double> samples) {
    if (samples.empty()) {
        throw std::invalid_argument("Median requires at least one sample");
    }
    std::sort(samples.begin(), samples.end());
    const std::size_t middle = samples.size() / 2;
    if (samples.size() % 2 != 0) {
        return samples[middle];
    }
    return (samples[middle - 1] + samples[middle]) / 2.0;
}

std::size_t bestSyntheticTuningCandidate(const std::vector<double>& scores) {
    std::size_t best = scores.size();
    double bestScore = 0.0;
    for (std::size_t i = 0; i < scores.size(); ++i) {
        if (!std::isfinite(scores[i]) || scores[i] <= 0.0) {
            continue;
        }
        if (best == scores.size() || scores[i] > bestScore) {
            best = i;
            bestScore = scores[i];
        }
    }
    if (best == scores.size()) {
        throw std::runtime_error("No successful synthetic tuning candidate");
    }
    return best;
}

long double estimateSyntheticTuningGraphBytes(const SyntheticTuningParameters& parameters,
                                               bool importedIr,
                                               long double importedBytes) {
    if (importedIr) {
        return importedBytes;
    }
    return 4.0L * static_cast<long double>(parameters.size) *
           static_cast<long double>(parameters.size) *
           static_cast<long double>(parameters.layers);
}

std::string syntheticTuningToJson(const SyntheticTuningParameters& parameters) {
    const auto p = clampSyntheticTuningParameters(parameters);
    Json::Object object;
    object.emplace("size", Json(static_cast<double>(p.size)));
    object.emplace("layers", Json(static_cast<double>(p.layers)));
    object.emplace("requests", Json(static_cast<double>(p.requests)));
    object.emplace("performanceHint", Json(p.performanceHint));
    object.emplace("npuTiles", Json(static_cast<double>(p.npuTiles)));
    object.emplace("npuStrategyC", Json(static_cast<double>(p.npuStrategyC)));
    object.emplace("npuTurbo", Json(p.npuTurbo));
    object.emplace("iterations", Json(static_cast<double>(p.iterations)));
    object.emplace("warmupIterations", Json(static_cast<double>(p.warmupIterations)));
    return Json(std::move(object)).dump();
}

SyntheticTuningParameters syntheticTuningFromJson(const std::string& text) {
    const auto root = Json::parse(text);
    if (!root.isObject()) {
        throw std::invalid_argument("Synthetic tuning profile must be a JSON object");
    }
    SyntheticTuningParameters parameters;
    parameters.size = static_cast<std::uint64_t>(jsonNumber(root, "size", 4096.0));
    parameters.layers = static_cast<std::size_t>(jsonNumber(root, "layers", 1.0));
    parameters.requests = static_cast<std::size_t>(jsonNumber(root, "requests", 1.0));
    if (root.contains("performanceHint")) {
        parameters.performanceHint = root.at("performanceHint").stringValue();
    }
    parameters.npuTiles = jsonInteger(root, "npuTiles", -1);
    parameters.npuStrategyC = jsonInteger(root, "npuStrategyC", -1);
    if (root.contains("npuTurbo")) {
        parameters.npuTurbo = root.at("npuTurbo").boolValue();
    }
    parameters.iterations = static_cast<std::size_t>(jsonNumber(root, "iterations", 20.0));
    parameters.warmupIterations = static_cast<std::size_t>(jsonNumber(root, "warmupIterations", 3.0));
    return clampSyntheticTuningParameters(std::move(parameters));
}

}  // namespace ovwb
