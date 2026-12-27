#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <ovwb/device_matrix.hpp>
#include <ovwb/model_catalog.hpp>
#include <ovwb/postprocessing.hpp>

namespace ovwb {

struct BenchmarkOptions {
    std::size_t warmupIterations = 10;
    std::size_t iterations = 100;
    bool background = false;
    std::chrono::milliseconds backgroundDelay{0};
    // Compute cost of one inference in FLOPs; 0 disables the achieved-TOPS report.
    double flopsPerInference = 0.0;
};

struct LatencyStats {
    double meanMs = 0.0;
    double medianMs = 0.0;
    double p95Ms = 0.0;
    double p99Ms = 0.0;
    double minMs = 0.0;
    double maxMs = 0.0;
};

struct BenchmarkResult {
    std::string modelId;
    DeviceCombination combination;
    bool success = false;
    std::string error;
    double compileMs = 0.0;
    double wallMs = 0.0;
    double throughputFps = 0.0;
    // flopsPerInference * throughputFps / 1e12; 0 when no FLOPs were supplied.
    double achievedTops = 0.0;
    std::size_t completedIterations = 0;
    LatencyStats latency;
    std::vector<Prediction> predictions;
};

class IInferenceSession {
public:
    virtual ~IInferenceSession() = default;
    virtual std::vector<float> infer(const std::vector<float>& input) = 0;
};

class IInferenceEngine {
public:
    virtual ~IInferenceEngine() = default;
    virtual std::vector<std::string> availableDevices() const = 0;
    virtual std::unique_ptr<IInferenceSession> compile(const ModelDescriptor& model,
                                                       const DeviceCombination& combination,
                                                       bool background) = 0;
};

class BenchmarkRunner {
public:
    explicit BenchmarkRunner(IInferenceEngine& engine, std::vector<std::string> labels = {});

    BenchmarkResult run(const ModelDescriptor& model, const std::vector<float>& input,
                        const DeviceCombination& combination, const BenchmarkOptions& options);

private:
    BenchmarkResult runSequential(const ModelDescriptor& model, const std::vector<float>& input,
                                  const DeviceCombination& combination, const BenchmarkOptions& options);
    BenchmarkResult runParallel(const ModelDescriptor& model, const std::vector<float>& input,
                                const DeviceCombination& combination, const BenchmarkOptions& options);

    IInferenceEngine& engine_;
    std::vector<std::string> labels_;
};

LatencyStats calculateLatencyStats(std::vector<double> samples);

double computeAchievedTops(double flopsPerInference, double throughputFps);

// FLOPs for a square M=N=K MatMul tower with the given number of layers.
double computeSyntheticFlops(std::uint64_t size, std::size_t layers);

// FLOPs for an MxK times KxN MatMul tower with the given number of layers.
double computeSyntheticFlops(std::uint64_t m, std::uint64_t n, std::uint64_t k,
                             std::size_t layers);

}
