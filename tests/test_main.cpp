#include <ovwb/benchmark.hpp>
#include <ovwb/dependency_catalog.hpp>
#include <ovwb/device_matrix.hpp>
#include <ovwb/download.hpp>
#include <ovwb/image.hpp>
#include <ovwb/json.hpp>
#include <ovwb/model_catalog.hpp>
#include <ovwb/postprocessing.hpp>
#include <ovwb/preprocessing.hpp>
#include <ovwb/results.hpp>
#include <ovwb/sha256.hpp>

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
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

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
    CHECK(ovwb::findModel(models, "resnet101").artifact.sizeBytes == 178914043);
    CHECK(std::filesystem::exists(models[0].labelsPath));
    const auto dependencies = ovwb::loadDependencyCatalog(root / "config" / "dependencies.json");
    CHECK(dependencies.size() == 5);
    CHECK(dependencies[0].version == "2026.3.1");
    CHECK(dependencies[0].artifact.sizeBytes == 207590029);
    CHECK(dependencies[0].detectionPath.string().find("runtime/bin/intel64/Release/openvino.dll") != std::string::npos);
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
    CHECK(readText(csvPath).find("throughputFps") != std::string::npos);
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

}

int main() {
    const std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"json", testJson},
        {"sha256", testSha256},
        {"official urls", testOfficialUrls},
        {"manifests", testManifests},
        {"device matrix", testDeviceMatrix},
        {"image and preprocessing", testImageAndPreprocessing},
        {"postprocessing", testPostprocessing},
        {"latency stats", testLatencyStats},
        {"sequential benchmark", testSequentialBenchmark},
        {"parallel benchmark", testParallelBenchmark},
        {"benchmark errors and background", testBenchmarkErrorsAndBackground},
        {"result files", testResultFiles},
        {"download validation", testDownloadValidation}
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
