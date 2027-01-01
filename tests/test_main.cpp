#include <ovwb/benchmark.hpp>
#include <ovwb/dependency_catalog.hpp>
#include <ovwb/device_matrix.hpp>
#include <ovwb/download.hpp>
#include <ovwb/image.hpp>
#include <ovwb/json.hpp>
#include <ovwb/model_catalog.hpp>
#include <ovwb/npu_strategy.hpp>
#include <ovwb/postprocessing.hpp>
#include <ovwb/preprocessing.hpp>
#include <ovwb/results.hpp>
#include <ovwb/sha256.hpp>
#include <ovwb/tuner.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include "platform.hpp"
#include "process.hpp"
#include "text.hpp"

#include <array>
#include <cstdint>
#include <shellapi.h>
#endif

namespace {

void check(bool condition, const char* expression, int line) {
    if (!condition) {
        throw std::runtime_error("Check failed at line " + std::to_string(line) + ": " + expression);
    }
}

#define CHECK(expression) check((expression), #expression, __LINE__)

void checkNear(double actual, double expected, double tolerance = 1e-9) {
    if (std::abs(actual - expected) > tolerance) {
        throw std::runtime_error("Expected " + std::to_string(expected) + ", got " + std::to_string(actual));
    }
}

template <typename Function>
void checkThrows(Function&& function) {
    bool thrown = false;
    try {
        function();
    } catch (const std::exception&) {
        thrown = true;
    }
    CHECK(thrown);
}

std::string readText(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

std::filesystem::path temporaryDirectory() {
    const auto suffix = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    const auto path = std::filesystem::temp_directory_path() / ("ovwb-tests-" + std::to_string(suffix));
    std::filesystem::create_directories(path);
    return path;
}

class FakeEngine;

class FakeSession final : public ovwb::IInferenceSession {
public:
    FakeSession(FakeEngine& owner, std::string device) : owner_(owner), device_(std::move(device)) {}

    std::vector<float> infer(const std::vector<float>& input) override;

private:
    FakeEngine& owner_;
    std::string device_;
};

class FakeEngine final : public ovwb::IInferenceEngine {
public:
    FakeEngine() : calls{{"NPU", 0}, {"GPU", 0}, {"CPU", 0}} {}

    std::vector<std::string> availableDevices() const override {
        return {"NPU", "GPU", "CPU"};
    }

    std::unique_ptr<ovwb::IInferenceSession> compile(const ovwb::ModelDescriptor&,
                                                     const ovwb::DeviceCombination& combination,
                                                     bool background) override {
        const auto device = combination.openVinoDevice();
        if (device == "CPU") {
            throw std::runtime_error("unsupported test device");
        }
        lastBackground = background;
        return std::make_unique<FakeSession>(*this, device);
    }

    void record(const std::string& device) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        ++calls.at(device);
    }

    std::map<std::string, int> calls;
    bool lastBackground = false;
};

std::vector<float> FakeSession::infer(const std::vector<float>& input) {
    CHECK(input.size() == 3);
    owner_.record(device_);
    return {0.0F, 1.0F, 3.0F};
}

ovwb::ModelDescriptor fakeModel() {
    ovwb::ModelDescriptor model;
    model.id = "fake";
    return model;
}

void testJson() {
    const auto value = ovwb::Json::parse(R"({"text":"A\uD83D\uDE00","array":[1,true,null],"number":-1.25e2})");
    CHECK(value.at("text").stringValue().size() == 5);
    CHECK(value.at("array").arrayItems().size() == 3);
    checkNear(value.at("number").numberValue(), -125.0);
    const auto roundtrip = ovwb::Json::parse(value.dump());
    CHECK(roundtrip.at("text").stringValue() == value.at("text").stringValue());
    checkThrows([] { (void)ovwb::Json::parse("{invalid}"); });
    checkThrows([] { (void)ovwb::Json::parse(R"({"a":1,"a":2})"); });
}

void testSyntheticTuner() {
    ovwb::SyntheticTuningParameters base;
    base.size = 128;
    base.layers = 2;
    base.requests = 3;
    const auto geometry = ovwb::makeSyntheticTuningCandidates(
        base, "CPU", false, ovwb::SyntheticTuningStage::Geometry);
    CHECK(geometry.size() > 1);
    const auto imported = ovwb::makeSyntheticTuningCandidates(
        base, "NPU", true, ovwb::SyntheticTuningStage::Geometry);
    CHECK(imported.size() == 1);
    const auto execution = ovwb::makeSyntheticTuningCandidates(
        base, "CPU", false, ovwb::SyntheticTuningStage::Execution);
    CHECK(execution.size() >= 4);
    const auto npu = ovwb::makeSyntheticTuningCandidates(
        base, "NPU", false, ovwb::SyntheticTuningStage::Npu);
    CHECK(npu.size() >= 5);
    checkNear(ovwb::medianOf({9.0, 1.0, 5.0}), 5.0);
    checkNear(ovwb::medianOf({1.0, 3.0, 2.0, 4.0}), 2.5);
    CHECK(ovwb::bestSyntheticTuningCandidate({0.0, 2.0, 5.0, 1.0}) == 2);
    checkThrows([] { (void)ovwb::bestSyntheticTuningCandidate({0.0, NAN}); });
    checkNear(static_cast<double>(ovwb::estimateSyntheticTuningGraphBytes(base, false)),
              4.0 * 128.0 * 128.0 * 2.0);
    const auto encoded = ovwb::syntheticTuningToJson(base);
    const auto decoded = ovwb::syntheticTuningFromJson(encoded);
    CHECK(decoded.size == base.size && decoded.layers == base.layers);
    CHECK(decoded.requests == base.requests && decoded.performanceHint == base.performanceHint);
    base.npuStrategyC = 8;
    const auto strategyEncoded = ovwb::syntheticTuningToJson(base);
    const auto strategyDecoded = ovwb::syntheticTuningFromJson(strategyEncoded);
    CHECK(strategyDecoded.npuStrategyC == 8);
    base.npuStrategyC = -1;
    const auto strategy = ovwb::makeSyntheticTuningCandidates(
        base, "NPU", true, ovwb::SyntheticTuningStage::NpuStrategy);
    CHECK(strategy.size() == 4);
    CHECK(strategy[0].npuStrategyC == -1 && strategy[1].npuStrategyC == 4 &&
          strategy[2].npuStrategyC == 8 && strategy[3].npuStrategyC == 16);
    const auto strategyCpu = ovwb::makeSyntheticTuningCandidates(
        base, "CPU", true, ovwb::SyntheticTuningStage::NpuStrategy);
    CHECK(strategyCpu.size() == 1);
    checkThrows([] { (void)ovwb::syntheticTuningFromJson("{broken}"); });
    checkThrows([] { (void)ovwb::syntheticTuningFromJson(R"({"npuStrategyC":8.5})"); });
    checkThrows([] { (void)ovwb::syntheticTuningFromJson(R"({"npuTiles":2.5})"); });
    auto clamped = base;
    clamped.size = 0;
    clamped.layers = 1000;
    clamped.requests = 1000;
    clamped.npuTiles = 0;
    clamped.npuStrategyC = 3;
    clamped = ovwb::clampSyntheticTuningParameters(clamped);
    CHECK(clamped.size == 1 && clamped.layers == 64 && clamped.requests == 64);
    CHECK(clamped.npuTiles == -1);
    CHECK(clamped.npuStrategyC == -1);
    clamped.npuStrategyC = 2048;
    CHECK(ovwb::clampSyntheticTuningParameters(clamped).npuStrategyC == 1024);

    // Intel-optimal ladder: base first, deduplicated, device-specific sizes.
    const auto optimalCpu = ovwb::makeSyntheticOptimalCandidates(base, "CPU", false, false, 16);
    CHECK(optimalCpu.size() > 10);
    CHECK(optimalCpu.front().size == base.size && optimalCpu.front().layers == base.layers &&
          optimalCpu.front().requests == base.requests);
    bool has8192 = false;
    bool hasAutoRequests = false;
    bool hasMaxRequests = false;
    bool hasEightLayers = false;
    for (const auto& candidate : optimalCpu) {
        if (candidate.size == 8192) has8192 = true;
        if (candidate.requests == 0) hasAutoRequests = true;
        if (candidate.requests == 16) hasMaxRequests = true;
        if (candidate.layers == 8) hasEightLayers = true;
    }
    CHECK(has8192 && hasAutoRequests && hasMaxRequests && hasEightLayers);
    const auto optimalCpuNoRange = ovwb::makeSyntheticOptimalCandidates(base, "CPU", false, false, 0);
    for (const auto& candidate : optimalCpuNoRange) {
        CHECK(candidate.requests != 16);
    }
    const auto optimalGpu = ovwb::makeSyntheticOptimalCandidates(base, "GPU", false, false, 0);
    bool gpuHas8192 = false;
    for (const auto& candidate : optimalGpu) {
        if (candidate.size == 8192) gpuHas8192 = true;
    }
    CHECK(!gpuHas8192);
    const auto optimalNpu = ovwb::makeSyntheticOptimalCandidates(base, "NPU", false, false, 0);
    bool npuHasTiles = false;
    bool npuHasStrategy = false;
    bool npuTurboOn = true;
    bool npuTilesWithLayers = false;
    bool npuHasLargeTower = false;
    for (const auto& candidate : optimalNpu) {
        if (candidate.npuTiles > 0) {
            npuHasTiles = true;
            if (candidate.layers == 4) npuTilesWithLayers = true;
        }
        if (candidate.npuStrategyC > 0) npuHasStrategy = true;
        if (!candidate.npuTurbo) npuTurboOn = false;
        if (candidate.size == 4096 && candidate.layers == 4) npuHasLargeTower = true;
    }
    CHECK(npuHasTiles && npuTilesWithLayers && !npuHasStrategy && npuTurboOn && npuHasLargeTower);
    const auto optimalNpuLadder = ovwb::makeSyntheticOptimalCandidates(base, "NPU", false, true, 0);
    bool ladderHasStrategy = false;
    for (const auto& candidate : optimalNpuLadder) {
        if (candidate.npuStrategyC > 0) ladderHasStrategy = true;
    }
    CHECK(ladderHasStrategy);
    // Imported IR keeps its geometry fixed; only execution parameters vary.
    const auto optimalImported = ovwb::makeSyntheticOptimalCandidates(base, "NPU", true, false, 0);
    for (const auto& candidate : optimalImported) {
        CHECK(candidate.size == base.size && candidate.layers == base.layers);
    }
    // No duplicate candidates.
    const auto optimalDuplicates = ovwb::makeSyntheticOptimalCandidates(base, "CPU", false, false, 0);
    std::set<std::string> keys;
    for (const auto& candidate : optimalDuplicates) {
        const std::string key = std::to_string(candidate.size) + ":" + std::to_string(candidate.layers) +
            ":" + std::to_string(candidate.requests) + ":" + candidate.performanceHint + ":" +
            std::to_string(candidate.npuTiles) + ":" + std::to_string(candidate.npuStrategyC) + ":" +
            (candidate.npuTurbo ? "1" : "0");
        CHECK(keys.insert(key).second);
    }
}

void testNpuStrategy() {
    CHECK(ovwb::isValidNpuStrategyC(-1));
    CHECK(ovwb::isValidNpuStrategyC(1));
    CHECK(ovwb::isValidNpuStrategyC(1024));
    CHECK(!ovwb::isValidNpuStrategyC(0));
    CHECK(!ovwb::isValidNpuStrategyC(3));
    CHECK(!ovwb::isValidNpuStrategyC(-2));
    CHECK(!ovwb::isValidNpuStrategyC(2048));

    const std::string source = R"({
        "matmul_0": {
            "layerType": "VPU.NCE.Convolution",
            "multiClusterStrategy": "SplitOverHeight",
            "tilingStrategy": {"C": 8, "H": 1, "N": 1, "W": 1},
            "updatedVFTiling": "False"
        },
        "matmul_1": {
            "layerType": "VPU.NCE.Convolution",
            "multiClusterStrategy": "SplitOverHeight",
            "tilingStrategy": {"C": 16, "H": 1, "N": 1, "W": 1}
        },
        "convert_0": {
            "layerType": "VPU.Convert",
            "multiClusterStrategy": "SplitOverHeight",
            "tilingStrategy": {"C": 3}
        }
    })";
    const auto update = ovwb::updateNpuStrategyC(source, 4);
    CHECK(update.baselineC == 8);
    CHECK(update.modifiedOperations == 2);
    const auto updated = ovwb::Json::parse(update.json);
    CHECK(updated.at("matmul_0").at("tilingStrategy").at("C").numberValue() == 4.0);
    CHECK(updated.at("matmul_1").at("tilingStrategy").at("C").numberValue() == 8.0);
    CHECK(updated.at("matmul_0").at("multiClusterStrategy").stringValue() == "SplitOverHeight");
    CHECK(updated.at("matmul_1").at("multiClusterStrategy").stringValue() == "SplitOverHeight");
    CHECK(updated.at("matmul_0").at("tilingStrategy").at("H").numberValue() == 1.0);
    CHECK(updated.at("convert_0").at("tilingStrategy").at("C").numberValue() == 3.0);

    const auto larger = ovwb::Json::parse(ovwb::updateNpuStrategyC(source, 16).json);
    CHECK(larger.at("matmul_0").at("tilingStrategy").at("C").numberValue() == 16.0);
    CHECK(larger.at("matmul_1").at("tilingStrategy").at("C").numberValue() == 32.0);

    checkThrows([&] { (void)ovwb::updateNpuStrategyC(source, -1); });
    checkThrows([&] { (void)ovwb::updateNpuStrategyC(source, 3); });
    checkThrows([] { (void)ovwb::updateNpuStrategyC("{broken}", 8); });
    checkThrows([] { (void)ovwb::updateNpuStrategyC(R"({"convert":{"layerType":"VPU.Convert"}})", 8); });
    checkThrows([] {
        (void)ovwb::updateNpuStrategyC(
            R"({"matmul":{"layerType":"VPU.NCE.Convolution","tilingStrategy":{"C":8.5}}})", 4);
    });
    checkThrows([] {
        (void)ovwb::updateNpuStrategyC(
            R"({"matmul":{"layerType":"VPU.NCE.Convolution","tilingStrategy":{}}})", 4);
    });
    checkThrows([] {
        (void)ovwb::updateNpuStrategyC(
            R"({"matmul_0":{"layerType":"VPU.NCE.Convolution","tilingStrategy":{"C":1}},"matmul_1":{"layerType":"VPU.NCE.Convolution","tilingStrategy":{"C":3}}})", 2);
    });

    // std::map sorts matmul_10 before matmul_2. The numeric model index,
    // not that lexical order, selects the baseline operation.
    const std::string numericOrder = R"({
        "matmul_2?t_MatMul": {"layerType":"VPU.NCE.Convolution","tilingStrategy":{"C":16}},
        "matmul_10?t_MatMul": {"layerType":"VPU.NCE.Convolution","tilingStrategy":{"C":32}}
    })";
    const auto numericUpdate = ovwb::updateNpuStrategyC(numericOrder, 8);
    CHECK(numericUpdate.baselineC == 16);
    const auto numericJson = ovwb::Json::parse(numericUpdate.json);
    CHECK(numericJson.at("matmul_2?t_MatMul").at("tilingStrategy").at("C").numberValue() == 8.0);
    CHECK(numericJson.at("matmul_10?t_MatMul").at("tilingStrategy").at("C").numberValue() == 16.0);

    const std::string lexicalFallback = R"({
        "z_matmul": {"layerType":"VPU.NCE.Convolution","tilingStrategy":{"C":16}},
        "a_matmul": {"layerType":"VPU.NCE.Convolution","tilingStrategy":{"C":32}}
    })";
    const auto lexicalUpdate = ovwb::updateNpuStrategyC(lexicalFallback, 16);
    CHECK(lexicalUpdate.baselineC == 32);
    const auto lexicalJson = ovwb::Json::parse(lexicalUpdate.json);
    CHECK(lexicalJson.at("a_matmul").at("tilingStrategy").at("C").numberValue() == 16.0);
    CHECK(lexicalJson.at("z_matmul").at("tilingStrategy").at("C").numberValue() == 8.0);

    checkThrows([] {
        (void)ovwb::updateNpuStrategyC(
            R"({"matmul_0":{"layerType":"VPU.NCE.Convolution","tilingStrategy":{"C":32}},"matmul_1":{"layerType":"VPU.NCE.Convolution","tilingStrategy":{"C":4}}})", 4);
    });
    checkThrows([] {
        (void)ovwb::updateNpuStrategyC(
            R"({"matmul_0":{"layerType":"VPU.NCE.Convolution","tilingStrategy":{"C":9223372036854775808.0}}})", 8);
    });
    checkThrows([] {
        (void)ovwb::updateNpuStrategyC(
            R"({"matmul_0":{"layerType":"VPU.NCE.Convolution","tilingStrategy":{"C":0}}})", 8);
    });
}

void testSha256() {
    CHECK(ovwb::sha256("", 0) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    const std::string abc = "abc";
    CHECK(ovwb::sha256(abc.data(), abc.size()) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    const auto directory = temporaryDirectory();
    const auto file = directory / "abc.txt";
    std::ofstream(file) << abc;
    CHECK(ovwb::sha256File(file) == ovwb::sha256(abc.data(), abc.size()));
    CHECK(ovwb::isSha256(ovwb::sha256(abc.data(), abc.size())));
    CHECK(!ovwb::isSha256("abc"));
    std::filesystem::remove_all(directory);
}

void testOfficialUrls() {
    CHECK(ovwb::isAllowedOfficialUrl(
        "https://storage.openvinotoolkit.org/repositories/openvino/packages/2026.3.1/windows/runtime.zip"));
    CHECK(ovwb::isAllowedOfficialUrl(
        "https://media.githubusercontent.com/media/onnx/models/main/model.onnx"));
    CHECK(ovwb::isAllowedOfficialUrl("https://aka.ms/vs/17/release/vc_redist.x64.exe"));
    CHECK(!ovwb::isAllowedOfficialUrl("http://storage.openvinotoolkit.org/runtime.zip"));
    CHECK(!ovwb::isAllowedOfficialUrl("https://example.com/runtime.zip"));
    CHECK(!ovwb::isAllowedOfficialUrl("https://storage.openvinotoolkit.org/../runtime.zip"));
    CHECK(!ovwb::isAllowedOfficialUrl("https://storage.openvinotoolkit.org@evil.example/runtime.zip"));
}

void testManifests() {
    const std::filesystem::path root = OVWB_SOURCE_DIR;
    const auto models = ovwb::loadModelCatalog(root / "config" / "models.json");
    CHECK(models.size() == 3);
    CHECK(ovwb::toString(models[0].tier) == "simple");
    CHECK(ovwb::toString(models[1].tier) == "medium");
    CHECK(ovwb::toString(models[2].tier) == "heavy");
    checkNear(models[0].gflops, 0.72);
    checkNear(models[1].gflops, 0.6);
    checkNear(models[2].gflops, 7.8);
    CHECK(ovwb::findModel(models, "resnet101").artifact.sizeBytes == 178914043);
    CHECK(std::filesystem::exists(models[0].labelsPath));
    const auto dependencies = ovwb::loadDependencyCatalog(root / "config" / "dependencies.json");
    CHECK(dependencies.size() == 5);
    CHECK(dependencies[0].version == "2026.3.1");
    CHECK(dependencies[0].artifact.sizeBytes == 207590029);
    CHECK(dependencies[0].detectionPath.generic_string().find("runtime/bin/intel64/Release/openvino.dll") != std::string::npos);
    CHECK(dependencies[1].wingetId == "Intel.OpenVINOToolkit.2026.3.0");
    CHECK(dependencies[2].detectionType == "registry");
}

void testDeviceMatrix() {
    const std::vector<std::string> devices{"NPU", "GPU", "CPU"};
    CHECK(ovwb::singleDeviceCombinations(devices).size() == 3);
    CHECK(ovwb::heteroPermutations(devices).size() == 12);
    CHECK(ovwb::parallelCombinations(devices).size() == 4);
    CHECK(ovwb::recommendedCombinations(devices).size() == 5);
    const ovwb::DeviceCombination hetero{{"NPU", "GPU", "CPU"}, ovwb::ExecutionMode::Hetero};
    CHECK(hetero.openVinoDevice() == "HETERO:NPU,GPU,CPU");
    CHECK(hetero.displayName() == "NPU + GPU + CPU");
    const ovwb::DeviceCombination parallel{{"NPU", "GPU"}, ovwb::ExecutionMode::Parallel};
    checkThrows([&] { (void)parallel.openVinoDevice(); });
    const std::vector<std::string> duplicates{"NPU", "NPU", "GPU.0", "CPU"};
    CHECK(ovwb::singleDeviceCombinations(duplicates).size() == 2);
}

void testImageAndPreprocessing() {
    ovwb::Image image;
    image.width = 2;
    image.height = 2;
    image.rgb.assign(12, 127);
    const auto resized = ovwb::resizeShortestSideAndCenterCrop(image, 2, 2, 2);
    CHECK(resized.width == 2 && resized.height == 2);
    CHECK(std::all_of(resized.rgb.begin(), resized.rgb.end(), [](std::uint8_t value) { return value == 127; }));
    ovwb::Image pixel;
    pixel.width = 1;
    pixel.height = 1;
    pixel.rgb = {255, 128, 0};
    ovwb::Preprocessing preprocessing;
    preprocessing.resizeShortestSide = 1;
    preprocessing.cropWidth = 1;
    preprocessing.cropHeight = 1;
    preprocessing.mean = {0.0, 0.0, 0.0};
    preprocessing.stddev = {1.0, 1.0, 1.0};
    const auto tensor = ovwb::makeNormalizedNchw(pixel, preprocessing);
    CHECK(tensor.size() == 3);
    checkNear(tensor[0], 1.0, 1e-6);
    checkNear(tensor[1], 128.0 / 255.0, 1e-6);
    checkNear(tensor[2], 0.0, 1e-6);
    auto invalid = pixel;
    invalid.rgb.pop_back();
    checkThrows([&] { invalid.validate(); });
}

void testPostprocessing() {
    const auto probabilities = ovwb::softmax({1.0F, 2.0F, 3.0F});
    checkNear(std::accumulate(probabilities.begin(), probabilities.end(), 0.0), 1.0);
    const auto predictions = ovwb::topK({1.0F, 3.0F, 2.0F}, {"a", "b", "c"}, 2);
    CHECK(predictions.size() == 2);
    CHECK(predictions[0].label == "b" && predictions[0].classIndex == 1);
    CHECK(predictions[1].label == "c" && predictions[1].classIndex == 2);
    checkThrows([] { (void)ovwb::topK({1.0F}, {"a", "b"}); });
    const auto labels = ovwb::loadLabels(std::filesystem::path(OVWB_SOURCE_DIR) / "assets" / "imagenet-synset.txt");
    CHECK(labels.size() == 1000);
    CHECK(labels.front() == "tench");
}

void testLatencyStats() {
    const auto stats = ovwb::calculateLatencyStats({4.0, 1.0, 3.0, 2.0});
    checkNear(stats.meanMs, 2.5);
    checkNear(stats.medianMs, 2.5);
    checkNear(stats.p95Ms, 3.85);
    checkNear(stats.minMs, 1.0);
    checkNear(stats.maxMs, 4.0);
}

void testSequentialBenchmark() {
    FakeEngine engine;
    ovwb::BenchmarkRunner runner(engine, {"zero", "one", "three"});
    ovwb::BenchmarkOptions options;
    options.warmupIterations = 2;
    options.iterations = 5;
    const auto result = runner.run(fakeModel(), {1.0F, 2.0F, 3.0F},
                                   {{"NPU"}, ovwb::ExecutionMode::Single}, options);
    CHECK(result.success);
    CHECK(result.completedIterations == 5);
    CHECK(engine.calls.at("NPU") == 7);
    CHECK(result.throughputFps > 0.0);
    CHECK(result.predictions.front().label == "three");
}

void testAchievedTops() {
    checkNear(ovwb::computeAchievedTops(7.8e9, 100.0), 0.78);
    checkNear(ovwb::computeAchievedTops(0.0, 100.0), 0.0);
    checkNear(ovwb::computeAchievedTops(7.8e9, 0.0), 0.0);
    checkNear(ovwb::computeSyntheticFlops(256, 16), 2.0 * 256.0 * 256.0 * 256.0 * 16.0);
    checkNear(ovwb::computeSyntheticFlops(256, 2048, 2048, 16),
              2.0 * 256.0 * 2048.0 * 2048.0 * 16.0);
    checkThrows([] { (void)ovwb::computeSyntheticFlops(0, 1); });
    checkThrows([] { (void)ovwb::computeSyntheticFlops(256, 0, 2048, 1); });
    checkThrows([] { (void)ovwb::computeSyntheticFlops(256, 0); });
    FakeEngine engine;
    ovwb::BenchmarkRunner runner(engine, {"zero", "one", "three"});
    ovwb::BenchmarkOptions options;
    options.warmupIterations = 0;
    options.iterations = 2;
    options.flopsPerInference = 2e9;
    const auto result = runner.run(fakeModel(), {1.0F, 2.0F, 3.0F},
                                   {{"NPU"}, ovwb::ExecutionMode::Single}, options);
    CHECK(result.success);
    CHECK(result.achievedTops > 0.0);
    checkNear(result.achievedTops, ovwb::computeAchievedTops(2e9, result.throughputFps));
    options.flopsPerInference = -1.0;
    const auto invalid = runner.run(fakeModel(), {1.0F, 2.0F, 3.0F},
                                    {{"NPU"}, ovwb::ExecutionMode::Single}, options);
    CHECK(!invalid.success);
}

void testParallelBenchmark() {
    FakeEngine engine;
    ovwb::BenchmarkRunner runner(engine, {"zero", "one", "three"});
    ovwb::BenchmarkOptions options;
    options.warmupIterations = 1;
    options.iterations = 6;
    const auto result = runner.run(fakeModel(), {1.0F, 2.0F, 3.0F},
                                   {{"NPU", "GPU"}, ovwb::ExecutionMode::Parallel}, options);
    CHECK(result.success);
    CHECK(result.completedIterations == 6);
    CHECK(engine.calls.at("NPU") == 4);
    CHECK(engine.calls.at("GPU") == 4);
    CHECK(result.throughputFps > 0.0);
}

void testBenchmarkErrorsAndBackground() {
    FakeEngine engine;
    ovwb::BenchmarkRunner runner(engine, {"zero", "one", "three"});
    ovwb::BenchmarkOptions options;
    options.warmupIterations = 0;
    options.iterations = 2;
    const auto failed = runner.run(fakeModel(), {1.0F, 2.0F, 3.0F},
                                   {{"CPU"}, ovwb::ExecutionMode::Single}, options);
    CHECK(!failed.success);
    CHECK(failed.error.find("Compilation failed") != std::string::npos);
    options.background = true;
    const auto invalidBackground = runner.run(fakeModel(), {1.0F, 2.0F, 3.0F},
                                              {{"NPU", "GPU"}, ovwb::ExecutionMode::Hetero}, options);
    CHECK(!invalidBackground.success);
    const auto background = runner.run(fakeModel(), {1.0F, 2.0F, 3.0F},
                                       {{"NPU"}, ovwb::ExecutionMode::Single}, options);
    CHECK(background.success);
    CHECK(engine.lastBackground);
}

void testResultFiles() {
    const auto directory = temporaryDirectory();
    ovwb::BenchmarkResult result;
    result.modelId = "fake";
    result.combination = {{"NPU"}, ovwb::ExecutionMode::Single};
    result.success = true;
    result.completedIterations = 2;
    result.throughputFps = 10.0;
    result.achievedTops = 0.5;
    result.latency.meanMs = 100.0;
    result.predictions = {{0, "tench", 0.75}};
    const std::vector<ovwb::BenchmarkResult> results{result};
    const auto jsonPath = directory / "result.json";
    const auto csvPath = directory / "result.csv";
    ovwb::writeResultsJson(jsonPath, results, "test-version", "image.jpg");
    ovwb::writeResultsCsv(csvPath, results);
    const auto json = ovwb::Json::parse(readText(jsonPath));
    CHECK(json.at("results").arrayItems().size() == 1);
    CHECK(json.at("results").arrayItems()[0].at("modelId").stringValue() == "fake");
    checkNear(json.at("results").arrayItems()[0].at("achievedTops").numberValue(), 0.5);
    CHECK(readText(csvPath).find("throughputFps") != std::string::npos);
    CHECK(readText(csvPath).find("achievedTops") != std::string::npos);
    std::filesystem::remove_all(directory);
}

void testDownloadValidation() {
    ovwb::DownloadRequest request;
    request.url = "https://media.githubusercontent.com/media/onnx/models/main/model.onnx";
    request.destination = std::filesystem::temp_directory_path() / "model.onnx";
    ovwb::validateDownloadRequest(request);
    request.url = "https://example.com/model.onnx";
    checkThrows([&] { ovwb::validateDownloadRequest(request); });
}

#ifdef _WIN32
std::wstring systemDirectoryPath() {
    std::array<wchar_t, MAX_PATH> buffer{};
    const UINT length = GetSystemDirectoryW(buffer.data(), static_cast<UINT>(buffer.size()));
    CHECK(length > 0 && length < buffer.size());
    return std::wstring(buffer.data(), length);
}

void testWin32TextConversion() {
    CHECK(ovwb::win::wideToUtf8(ovwb::win::utf8ToWide("hello")) == "hello");
    CHECK(ovwb::win::utf8ToWide("").empty());
    CHECK(ovwb::win::wideToUtf8(L"").empty());
    // Umlauts must roundtrip as proper UTF-8; narrowing truncation produced invalid bytes here
    const std::string umlauts = "M\xC3\xBCllerstra\xC3\x9F" "e";
    const std::wstring wide = ovwb::win::utf8ToWide(umlauts);
    CHECK(wide == L"M\u00FCllerstra\u00DFe");
    CHECK(ovwb::win::wideToUtf8(wide) == umlauts);
    // Emoji outside the BMP (surrogate pair)
    const std::string emoji = "\xF0\x9F\x98\x80";
    const std::wstring wideEmoji = ovwb::win::utf8ToWide(emoji);
    CHECK(wideEmoji.size() == 2);
    CHECK(ovwb::win::wideToUtf8(wideEmoji) == emoji);
    checkThrows([] { (void)ovwb::win::utf8ToWide("\xFF\xFE"); });
    checkThrows([] { (void)ovwb::win::utf8ToWide("abc\xC3"); });
}

void testWin32Lowercase() {
    CHECK(ovwb::win::lowercase("AbC-X.Y") == "abc-x.y");
    CHECK(ovwb::win::lowercase("already").empty() == false);
    CHECK(ovwb::win::lowercase("").empty());
}

void testWin32Quoting() {
    using ovwb::win::quote;
    CHECK(quote(L"") == L"\"\"");
    CHECK(quote(L"abc") == L"\"abc\"");
    CHECK(quote(L"a b") == L"\"a b\"");
    CHECK(quote(L"a\"b") == L"\"a\\\"b\"");
    CHECK(quote(L"C:\\") == L"\"C:\\\\\"");
    // Roundtrip through the real Windows command-line parser
    const std::vector<std::wstring> arguments{
        L"plain", L"with space", L"quote\"inside", L"trailing\\", L"C:\\path\\to\\file.txt",
        L"", L"umlaut-\u00FC", L"back\\slash\"quote"
    };
    std::wstring commandLine = quote(L"app.exe");
    for (const auto& argument : arguments) {
        commandLine += L' ';
        commandLine += quote(argument);
    }
    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(commandLine.c_str(), &argc);
    CHECK(argv != nullptr);
    CHECK(argc == static_cast<int>(arguments.size()) + 1);
    CHECK(std::wstring(argv[0]) == L"app.exe");
    for (int i = 0; i < static_cast<int>(arguments.size()); ++i) {
        CHECK(arguments[static_cast<std::size_t>(i)] == argv[i + 1]);
    }
    LocalFree(argv);
}

void testWin32VersionComparison() {
    CHECK((ovwb::win::parseVersion("2026.3.1") == std::vector<unsigned>{2026, 3, 1}));
    CHECK((ovwb::win::parseVersion("1") == std::vector<unsigned>{1}));
    CHECK(ovwb::win::parseVersion("").empty());
    CHECK(ovwb::win::parseVersion("1..2").empty());
    CHECK(ovwb::win::parseVersion("1.2.x").empty());
    CHECK(ovwb::win::parseVersion("v2").empty());
    CHECK(ovwb::win::versionAtLeast("2026.3.1", "2026.3.1"));
    CHECK(ovwb::win::versionAtLeast("2026.3.1", "2026.3.0"));
    CHECK(!ovwb::win::versionAtLeast("2026.2.9", "2026.3.0"));
    CHECK(ovwb::win::versionAtLeast("1.2", "1.2.0"));
    CHECK(ovwb::win::versionAtLeast("1.2.1", "1.2"));
    CHECK(!ovwb::win::versionAtLeast("1.2", "1.2.1"));
    CHECK(ovwb::win::versionAtLeast("abc", "1.0"));
    CHECK(!ovwb::win::versionAtLeast("", "1.0"));
}

void testWin32RunProcess() {
    const std::wstring cmd = systemDirectoryPath() + L"\\cmd.exe";
    const auto echo = ovwb::win::runProcess(cmd, L"/c echo hello", true);
    CHECK(echo.exitCode == 0);
    CHECK(echo.output.find("hello") != std::string::npos);
    const auto quoted = ovwb::win::runProcess(cmd, L"/c echo " + ovwb::win::quote(L"a b"), true);
    CHECK(quoted.exitCode == 0);
    CHECK(quoted.output.find("a b") != std::string::npos);
    const auto failing = ovwb::win::runProcess(cmd, L"/c exit 7", true);
    CHECK(failing.exitCode == 7);
    const auto silent = ovwb::win::runProcess(cmd, L"/c exit 3", false);
    CHECK(silent.exitCode == 3);
    CHECK(silent.output.empty());
    checkThrows([&] { (void)ovwb::win::runProcess(systemDirectoryPath() + L"\\ovwb-missing.exe", L"", true); });

    // Timeout variant: a fast command finishes normally, a slow one is killed.
    const auto fast = ovwb::win::runProcessWithTimeout(cmd, L"/c echo hello", true, 60000);
    CHECK(!fast.timedOut && fast.exitCode == 0);
    CHECK(fast.output.find("hello") != std::string::npos);
    const auto slow = ovwb::win::runProcessWithTimeout(cmd, L"/c ping -n 6 127.0.0.1 >nul", true, 1000);
    CHECK(slow.timedOut);
    const auto slowSilent = ovwb::win::runProcessWithTimeout(cmd, L"/c ping -n 6 127.0.0.1 >nul", false, 1000);
    CHECK(slowSilent.timedOut);
    const auto infinite = ovwb::win::runProcessWithTimeout(cmd, L"/c echo hello", true, INFINITE);
    CHECK(!infinite.timedOut && infinite.exitCode == 0);
}

void testWin32DependencyDetection() {
    ovwb::Dependency fileDependency;
    fileDependency.detectionType = "file";
    fileDependency.detectionPath = std::filesystem::path(OVWB_SOURCE_DIR) / "config" / "models.json";
    CHECK(ovwb::win::dependencyDetected(fileDependency, {}));
    fileDependency.detectionPath = std::filesystem::path(OVWB_SOURCE_DIR) / "config" / "missing.json";
    CHECK(!ovwb::win::dependencyDetected(fileDependency, {}));

    ovwb::Dependency deviceDependency;
    deviceDependency.detectionType = "device";
    deviceDependency.detectionPath = "NPU";
    CHECK(ovwb::win::dependencyDetected(deviceDependency, {"GPU", "NPU"}));
    CHECK(!ovwb::win::dependencyDetected(deviceDependency, {"GPU"}));

    ovwb::Dependency noneDependency;
    noneDependency.detectionType = "none";
    CHECK(ovwb::win::dependencyDetected(noneDependency, {}));

    ovwb::Dependency unknownDependency;
    unknownDependency.detectionType = "bogus";
    CHECK(!ovwb::win::dependencyDetected(unknownDependency, {}));
}

struct ComApartment {
    HRESULT result = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    ~ComApartment() {
        if (SUCCEEDED(result)) {
            CoUninitialize();
        }
    }
};

void writeLittleEndian(std::ostream& output, std::uint32_t value, int byteCount) {
    for (int i = 0; i < byteCount; ++i) {
        output.put(static_cast<char>((value >> (8 * i)) & 0xFF));
    }
}

void writeTestBitmap(const std::filesystem::path& path) {
    // 2x2 24-bit BMP, bottom-up rows padded to 4 bytes:
    // top-left red, top-right green, bottom-left blue, bottom-right white
    const std::uint32_t rowSize = 8;
    const std::uint32_t pixelBytes = rowSize * 2;
    std::ofstream output(path, std::ios::binary);
    output.put('B');
    output.put('M');
    writeLittleEndian(output, 54 + pixelBytes, 4);
    writeLittleEndian(output, 0, 4);
    writeLittleEndian(output, 54, 4);
    writeLittleEndian(output, 40, 4);
    writeLittleEndian(output, 2, 4);
    writeLittleEndian(output, 2, 4);
    writeLittleEndian(output, 1, 2);
    writeLittleEndian(output, 24, 2);
    writeLittleEndian(output, 0, 4);
    writeLittleEndian(output, pixelBytes, 4);
    writeLittleEndian(output, 2835, 4);
    writeLittleEndian(output, 2835, 4);
    writeLittleEndian(output, 0, 4);
    writeLittleEndian(output, 0, 4);
    const unsigned char bottomRow[8] = {255, 0, 0, 255, 255, 255, 0, 0};
    const unsigned char topRow[8] = {0, 0, 255, 0, 255, 0, 0, 0};
    output.write(reinterpret_cast<const char*>(bottomRow), 8);
    output.write(reinterpret_cast<const char*>(topRow), 8);
}

void testWin32ImageDecoding() {
    ComApartment com;
    CHECK(SUCCEEDED(com.result));
    const auto directory = temporaryDirectory();
    const auto bmpPath = directory / "test.bmp";
    writeTestBitmap(bmpPath);
    const ovwb::Image image = ovwb::win::decodeImageFile(bmpPath);
    CHECK(image.width == 2 && image.height == 2);
    const std::vector<std::uint8_t> expected{255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255};
    CHECK(image.rgb == expected);
    checkThrows([&] { (void)ovwb::win::decodeImageFile(directory / "missing.bmp"); });
    std::filesystem::remove_all(directory);
}

void testWin32HardwareInfo() {
    ComApartment com;
    CHECK(SUCCEEDED(com.result));
    const ovwb::win::HardwareInfo info = ovwb::win::queryHardwareInfo();
    CHECK(!info.cpuName.empty());
    CHECK(info.logicalProcessors > 0);
    CHECK(info.physicalCores > 0);
    CHECK(info.physicalCores <= info.logicalProcessors);
    CHECK(!info.caches.empty());
}
#endif

}

int main() {
    const std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"json", testJson},
        {"synthetic tuner", testSyntheticTuner},
        {"NPU strategy", testNpuStrategy},
        {"sha256", testSha256},
        {"official urls", testOfficialUrls},
        {"manifests", testManifests},
        {"device matrix", testDeviceMatrix},
        {"image and preprocessing", testImageAndPreprocessing},
        {"postprocessing", testPostprocessing},
        {"latency stats", testLatencyStats},
        {"achieved tops", testAchievedTops},
        {"sequential benchmark", testSequentialBenchmark},
        {"parallel benchmark", testParallelBenchmark},
        {"benchmark errors and background", testBenchmarkErrorsAndBackground},
        {"result files", testResultFiles},
        {"download validation", testDownloadValidation},
#ifdef _WIN32
        {"win32 text conversion", testWin32TextConversion},
        {"win32 lowercase", testWin32Lowercase},
        {"win32 quoting", testWin32Quoting},
        {"win32 version comparison", testWin32VersionComparison},
        {"win32 run process", testWin32RunProcess},
        {"win32 dependency detection", testWin32DependencyDetection},
        {"win32 image decoding", testWin32ImageDecoding},
        {"win32 hardware info", testWin32HardwareInfo},
#endif
    };
    int failures = 0;
    for (const auto& [name, test] : tests) {
        try {
            test();
            std::cout << "PASS " << name << '\n';
        } catch (const std::exception& error) {
            ++failures;
            std::cerr << "FAIL " << name << ": " << error.what() << '\n';
        }
    }
    std::cout << tests.size() - failures << "/" << tests.size() << " tests passed\n";
    return failures == 0 ? 0 : 1;
}
