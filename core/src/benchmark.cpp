#include <ovwb/benchmark.hpp>

#include <algorithm>
#include <barrier>
#include <cmath>
#include <exception>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace ovwb {
namespace {

double elapsedMs(std::chrono::steady_clock::time_point start, std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

double quantile(const std::vector<double>& sorted, double q) {
    if (sorted.size() == 1) {
        return sorted.front();
    }
    const double position = (static_cast<double>(sorted.size()) - 1.0) * q;
    const auto lower = static_cast<std::size_t>(std::floor(position));
    const auto upper = static_cast<std::size_t>(std::ceil(position));
    const double fraction = position - lower;
    return sorted[lower] + (sorted[upper] - sorted[lower]) * fraction;
}

void validateOptions(const BenchmarkOptions& options) {
    if (options.iterations == 0) {
        throw std::invalid_argument("Benchmark iterations must be greater than zero");
    }
    if (options.backgroundDelay.count() < 0) {
        throw std::invalid_argument("Background delay must not be negative");
    }
    if (options.flopsPerInference < 0) {
        throw std::invalid_argument("FLOPs per inference must not be negative");
    }
}

}

BenchmarkRunner::BenchmarkRunner(IInferenceEngine& engine, std::vector<std::string> labels)
    : engine_(engine), labels_(std::move(labels)) {}

BenchmarkResult BenchmarkRunner::run(const ModelDescriptor& model, const std::vector<float>& input,
                                     const DeviceCombination& combination, const BenchmarkOptions& options) {
    BenchmarkResult result;
    result.modelId = model.id;
    result.combination = combination;
    try {
        validateOptions(options);
        if (input.empty()) {
            throw std::invalid_argument("Inference input must not be empty");
        }
        if (combination.devices.empty()) {
            throw std::invalid_argument("Device combination must not be empty");
        }
        if (options.background &&
            (combination.mode != ExecutionMode::Single || combination.devices.front() != "NPU")) {
            throw std::invalid_argument("Background mode is only available for NPU-only benchmarks");
        }
        if (combination.mode == ExecutionMode::Parallel) {
            result = runParallel(model, input, combination, options);
        } else {
            result = runSequential(model, input, combination, options);
        }
    } catch (const std::exception& error) {
        result.success = false;
        result.error = error.what();
    } catch (...) {
        result.success = false;
        result.error = "Unknown benchmark error";
    }
    result.modelId = model.id;
    result.combination = combination;
    return result;
}

BenchmarkResult BenchmarkRunner::runSequential(const ModelDescriptor& model, const std::vector<float>& input,
                                               const DeviceCombination& combination,
                                               const BenchmarkOptions& options) {
    BenchmarkResult result;
    const auto compileStart = std::chrono::steady_clock::now();
    std::unique_ptr<IInferenceSession> session;
    try {
        session = engine_.compile(model, combination, options.background);
    } catch (const std::exception& error) {
        throw std::runtime_error("Compilation failed for " + combination.openVinoDevice() + ": " + error.what());
    }
    result.compileMs = elapsedMs(compileStart, std::chrono::steady_clock::now());
    for (std::size_t i = 0; i < options.warmupIterations; ++i) {
        session->infer(input);
    }
    std::vector<double> samples;
    samples.reserve(options.iterations);
    std::vector<float> lastOutput;
    const auto wallStart = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < options.iterations; ++i) {
        const auto iterationStart = std::chrono::steady_clock::now();
        lastOutput = session->infer(input);
        const auto iterationEnd = std::chrono::steady_clock::now();
        samples.push_back(elapsedMs(iterationStart, iterationEnd));
        if (options.background && options.backgroundDelay.count() > 0 && i + 1 < options.iterations) {
            std::this_thread::sleep_for(options.backgroundDelay);
        }
    }
    result.wallMs = elapsedMs(wallStart, std::chrono::steady_clock::now());
    result.completedIterations = options.iterations;
    result.latency = calculateLatencyStats(samples);
    result.throughputFps = result.wallMs > 0 ? options.iterations * 1000.0 / result.wallMs : 0.0;
    result.achievedTops = computeAchievedTops(options.flopsPerInference, result.throughputFps);
    result.predictions = topK(lastOutput, labels_, 5);
    result.success = true;
    return result;
}

BenchmarkResult BenchmarkRunner::runParallel(const ModelDescriptor& model, const std::vector<float>& input,
                                             const DeviceCombination& combination,
                                             const BenchmarkOptions& options) {
    if (combination.devices.size() < 2) {
        throw std::invalid_argument("Parallel mode requires at least two devices");
    }
    if (options.iterations < combination.devices.size()) {
        throw std::invalid_argument("Parallel benchmarks require at least one iteration per device");
    }
    BenchmarkResult result;
    std::vector<std::unique_ptr<IInferenceSession>> sessions;
    sessions.reserve(combination.devices.size());
    const auto compileStart = std::chrono::steady_clock::now();
    for (const auto& device : combination.devices) {
        try {
            sessions.push_back(engine_.compile(model, { {device}, ExecutionMode::Single }, false));
        } catch (const std::exception& error) {
            throw std::runtime_error("Compilation failed for " + device + ": " + error.what());
        }
    }
    result.compileMs = elapsedMs(compileStart, std::chrono::steady_clock::now());
    for (auto& session : sessions) {
        for (std::size_t i = 0; i < options.warmupIterations; ++i) {
            session->infer(input);
        }
    }
    const std::size_t workerCount = sessions.size();
    std::vector<std::vector<double>> workerSamples(workerCount);
    std::vector<std::vector<float>> workerOutputs(workerCount);
    std::vector<std::exception_ptr> workerErrors(workerCount);
    std::vector<std::size_t> workerIterations(workerCount, 0);
    std::barrier startBarrier(static_cast<std::ptrdiff_t>(workerCount + 1));
    std::vector<std::thread> workers;
    workers.reserve(workerCount);
    for (std::size_t worker = 0; worker < workerCount; ++worker) {
        const std::size_t count = options.iterations / workerCount +
            (worker < options.iterations % workerCount ? 1 : 0);
        workerIterations[worker] = count;
        workerSamples[worker].reserve(count);
        workers.emplace_back([&, worker, count]() {
            try {
                startBarrier.arrive_and_wait();
                for (std::size_t i = 0; i < count; ++i) {
                    const auto iterationStart = std::chrono::steady_clock::now();
                    workerOutputs[worker] = sessions[worker]->infer(input);
                    const auto iterationEnd = std::chrono::steady_clock::now();
                    workerSamples[worker].push_back(elapsedMs(iterationStart, iterationEnd));
                }
            } catch (...) {
                workerErrors[worker] = std::current_exception();
            }
        });
    }
    const auto wallStart = std::chrono::steady_clock::now();
    startBarrier.arrive_and_wait();
    for (auto& worker : workers) {
        worker.join();
    }
    result.wallMs = elapsedMs(wallStart, std::chrono::steady_clock::now());
    for (std::size_t worker = 0; worker < workerCount; ++worker) {
        if (workerErrors[worker]) {
            try {
                std::rethrow_exception(workerErrors[worker]);
            } catch (const std::exception& error) {
                throw std::runtime_error("Inference failed for " + combination.devices[worker] + ": " + error.what());
            }
        }
    }
    std::vector<double> samples;
    samples.reserve(options.iterations);
    for (std::size_t worker = 0; worker < workerCount; ++worker) {
        samples.insert(samples.end(), workerSamples[worker].begin(), workerSamples[worker].end());
        result.completedIterations += workerIterations[worker];
    }
    result.latency = calculateLatencyStats(samples);
    result.throughputFps = result.wallMs > 0 ? result.completedIterations * 1000.0 / result.wallMs : 0.0;
    result.achievedTops = computeAchievedTops(options.flopsPerInference, result.throughputFps);
    result.predictions = topK(workerOutputs.front(), labels_, 5);
    result.success = true;
    return result;
}

double computeAchievedTops(double flopsPerInference, double throughputFps) {
    if (flopsPerInference <= 0.0 || throughputFps <= 0.0) {
        return 0.0;
    }
    return flopsPerInference * throughputFps / 1e12;
}

double computeSyntheticFlops(std::uint64_t size, std::size_t layers) {
    return computeSyntheticFlops(size, size, size, layers);
}

double computeSyntheticFlops(std::uint64_t m, std::uint64_t n, std::uint64_t k,
                             std::size_t layers) {
    if (m == 0 || n == 0 || k == 0) {
        throw std::invalid_argument("Synthetic matrix dimensions must be greater than zero");
    }
    if (layers == 0) {
        throw std::invalid_argument("Synthetic MatMul layer count must be greater than zero");
    }
    return 2.0 * static_cast<double>(m) * static_cast<double>(n) *
           static_cast<double>(k) * static_cast<double>(layers);
}

LatencyStats calculateLatencyStats(std::vector<double> samples) {
    if (samples.empty()) {
        return {};
    }
    std::sort(samples.begin(), samples.end());
    LatencyStats stats;
    stats.minMs = samples.front();
    stats.maxMs = samples.back();
    stats.meanMs = std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
    stats.medianMs = quantile(samples, 0.50);
    stats.p95Ms = quantile(samples, 0.95);
    stats.p99Ms = quantile(samples, 0.99);
    return stats;
}

}
