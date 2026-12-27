#include "platform.hpp"

#include <openvino/openvino.hpp>
#include <openvino/core/model.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/fake_quantize.hpp>
#include <openvino/op/matmul.hpp>
#include <openvino/op/parameter.hpp>
#include <openvino/op/result.hpp>
#include <openvino/runtime/intel_npu/properties.hpp>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace ovwb::win {
namespace {

class OpenVinoSession final : public IInferenceSession {
public:
    explicit OpenVinoSession(ov::CompiledModel compiled)
        : compiled_(std::move(compiled)), request_(compiled_.create_infer_request()) {
        const auto input = compiled_.input();
        if (input.get_partial_shape().is_dynamic()) {
            throw std::runtime_error("Dynamic model input shapes are not supported by this benchmark");
        }
        if (input.get_element_type() != ov::element::f32) {
            throw std::runtime_error("The benchmark requires an FP32 model input");
        }
        inputSize_ = ov::shape_size(input.get_shape());
        outputSize_ = ov::shape_size(compiled_.output().get_shape());
    }

    std::vector<float> infer(const std::vector<float>& input) override {
        if (input.size() != inputSize_) {
            throw std::invalid_argument("Input tensor size does not match the model");
        }
        auto inputTensor = request_.get_input_tensor();
        std::memcpy(inputTensor.data(), input.data(), input.size() * sizeof(float));
        request_.infer();
        const auto outputTensor = request_.get_output_tensor();
        if (outputTensor.get_element_type() != ov::element::f32) {
            throw std::runtime_error("The benchmark requires an FP32 model output");
        }
        const auto* begin = outputTensor.data<float>();
        return std::vector<float>(begin, begin + outputSize_);
    }

private:
    ov::CompiledModel compiled_;
    ov::InferRequest request_;
    std::size_t inputSize_ = 0;
    std::size_t outputSize_ = 0;
};

class OpenVinoEngine final : public IInferenceEngine {
public:
    std::vector<std::string> availableDevices() const override {
        return core_.get_available_devices();
    }

    std::unique_ptr<IInferenceSession> compile(const ModelDescriptor& model,
                                               const DeviceCombination& combination,
                                               bool background) override {
        if (combination.mode == ExecutionMode::Parallel) {
            throw std::invalid_argument("Parallel combinations must be compiled as single devices");
        }
        if (!std::filesystem::is_regular_file(model.localPath)) {
            throw std::runtime_error("Model file does not exist: " + model.localPath.string());
        }
        auto network = core_.read_model(model.localPath.string());
        if (network->inputs().size() != 1) {
            throw std::runtime_error("The benchmark requires exactly one model input");
        }
        network->reshape(ov::PartialShape{1, 3, model.preprocessing.cropHeight, model.preprocessing.cropWidth});
        ov::AnyMap configuration;
        if (background && combination.devices.front() == "NPU") {
            configuration.emplace(ov::hint::performance_mode.name(), ov::hint::PerformanceMode::LATENCY);
            configuration.emplace(ov::intel_npu::turbo.name(), false);
        }
        auto compiled = core_.compile_model(network, combination.openVinoDevice(), configuration);
        return std::make_unique<OpenVinoSession>(std::move(compiled));
    }

private:
    ov::Core core_;
};

std::string precisionLabel(const std::string& key) {
    if (key == "f16") return "FP16";
    if (key == "f32") return "FP32";
    if (key == "bf16") return "BF16";
    if (key == "i8") return "INT8";
    if (key == "u8") return "UINT8";
    return key;
}

// DEVICE_GOPS reaches us via Any::print as "{f16:24576,i8:49152,...}".
// Typed access (Any::as<T>) is deliberately not used: its inline
// OPENVINO_THROW paths import the ov::Exception::default_msg data symbol,
// which breaks /DELAYLOAD linking (LNK1194). Parsing the printed map
// keeps this translation unit free of such imports.
// Returns raw precision keys ("f16", "i8", ...) mapped to GOPS.
std::map<std::string, double> parsePeakGops(const std::string& printed) {
    std::map<std::string, double> gops;
    if (printed.size() < 2 || printed.front() != '{' || printed.back() != '}') {
        return gops;
    }
    const std::string body = printed.substr(1, printed.size() - 2);
    for (std::size_t start = 0; start <= body.size();) {
        const auto comma = body.find(',', start);
        const auto entry = body.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        const auto colon = entry.find(':');
        if (colon != std::string::npos) {
            double value = 0.0;
            try {
                value = std::stod(entry.substr(colon + 1));
            } catch (const std::exception&) {
                value = 0.0;
            }
            if (value > 0.0) {
                gops[entry.substr(0, colon)] = value;
            }
        }
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    return gops;
}

std::string formatPeakTops(const std::string& printed) {
    std::ostringstream out;
    bool first = true;
    for (const auto& [key, gops] : parsePeakGops(printed)) {
        if (!first) {
            out << ", ";
        }
        first = false;
        out << precisionLabel(key) << " " << std::fixed << std::setprecision(1)
            << gops / 1000.0 << " TOPS";
    }
    return out.str();
}

}

std::unique_ptr<IInferenceEngine> createOpenVinoEngine() {
    return std::make_unique<OpenVinoEngine>();
}

std::string openVinoRuntimeVersion() {
    std::ostringstream output;
    output << ov::get_openvino_version();
    return output.str();
}

std::vector<std::string> openVinoDeviceDetails(const std::string& device) {
    // String-based property access plus Any::print: both are exported DLL
    // functions, so no inline header code with OPENVINO_THROW is instantiated
    // here (its data-symbol imports would break /DELAYLOAD linking).
    std::vector<std::string> lines;
    ov::Core core;
    const auto add = [&lines, &core, &device](const std::string& label, const char* propertyName) {
        try {
            std::ostringstream out;
            core.get_property(device, propertyName).print(out);
            if (!out.str().empty()) {
                lines.push_back(label + ": " + out.str());
            }
        } catch (const std::exception&) {
            // Property not supported by this device or plugin.
        }
    };
    add("full name", "FULL_DEVICE_NAME");
    add("type", "DEVICE_TYPE");
    add("capabilities", "OPTIMIZATION_CAPABILITIES");
    try {
        std::ostringstream out;
        core.get_property(device, "DEVICE_GOPS").print(out);
        const std::string tops = formatPeakTops(out.str());
        if (!tops.empty()) {
            lines.push_back("peak compute: " + tops);
        }
    } catch (const std::exception&) {
        // Property not supported by this device or plugin.
    }
    add("PCI", "DEVICE_PCI_INFO");
    add("thermal (C)", "DEVICE_THERMAL");
    if (device == "GPU") {
        add("execution units", "GPU_EXECUTION_UNITS_COUNT");
        add("uarch", "GPU_UARCH_VERSION");
        add("total memory (bytes)", "GPU_DEVICE_TOTAL_MEM_SIZE");
        add("cacheline size (bytes)", "GPU_CACHELINE_SIZE");
    }
    if (device == "NPU") {
        add("platform", "NPU_PLATFORM");
        add("driver version", "NPU_DRIVER_VERSION");
        add("compiler version", "NPU_COMPILER_VERSION");
        add("max tiles", "NPU_MAX_TILES");
        add("total memory (bytes)", "NPU_DEVICE_TOTAL_MEM_SIZE");
    }
    return lines;
}

namespace {

double elapsedMs(std::chrono::steady_clock::time_point start, std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

// Storage for model constants. It must outlive compilation and inference:
// the exported Constant(type, shape, void*) constructor may reference the
// memory instead of copying it.
struct SyntheticModelStorage {
    std::vector<std::int8_t> int8Weights;
    std::vector<float> floatWeights;
};

// Dense INT8 matmul with plain i8 operands. Plugins that execute integer
// math natively (CPU, GPU) run this as true INT8; the NPU/VPUX compiler
// rejects plain i8 MatMul operands, hence the fallback below.
std::shared_ptr<ov::Model> buildPlainInt8MatmulModel(std::uint64_t size, SyntheticModelStorage& storage) {
    const std::size_t n = static_cast<std::size_t>(size);
    const ov::Shape shape{n, n};
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::i8, shape);
    storage.int8Weights.resize(n * n);
    for (std::size_t i = 0; i < storage.int8Weights.size(); ++i) {
        const auto mixed = static_cast<std::uint32_t>(i * 2654435761u);
        storage.int8Weights[i] = static_cast<std::int8_t>(mixed >> 24);
    }
    // Only the exported Constant(type, shape, void*) constructor is used:
    // the inline template constructors (Constant::create, vector<T> overload)
    // instantiate OPENVINO_THROW and import the ov::Exception::default_msg
    // data symbol, which breaks /DELAYLOAD linking (LNK1194).
    const auto constant = std::make_shared<ov::op::v0::Constant>(ov::element::i8, shape,
                                                                 storage.int8Weights.data());
    auto matmul = std::make_shared<ov::op::v0::MatMul>(input, constant, false, false);
    auto result = std::make_shared<ov::op::v0::Result>(matmul);
    return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input});
}

// Fallback graph for plugins that reject plain i8 operands: FP32 matmul with
// symmetric FakeQuantize annotation (real domain [-1, 1], 255 levels =
// scale 1/127 with integer zero point).
std::shared_ptr<ov::Model> buildQuantizedMatmulModel(std::uint64_t size, SyntheticModelStorage& storage) {
    const std::size_t n = static_cast<std::size_t>(size);
    const ov::Shape shape{n, n};
    static const float limitLow = -1.0F;
    static const float limitHigh = 1.0F;
    const auto scalar = [](const float* value) {
        return std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{}, value);
    };
    const auto quantize = [&scalar](const ov::Output<ov::Node>& data) {
        return std::make_shared<ov::op::v0::FakeQuantize>(data, scalar(&limitLow), scalar(&limitHigh),
                                                          scalar(&limitLow), scalar(&limitHigh), 255);
    };
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    storage.floatWeights.resize(n * n);
    for (std::size_t i = 0; i < storage.floatWeights.size(); ++i) {
        const auto mixed = static_cast<std::uint32_t>(i * 2654435761u);
        storage.floatWeights[i] = (static_cast<float>(mixed >> 24) - 128.0F) / 128.0F;
    }
    const auto constant = std::make_shared<ov::op::v0::Constant>(ov::element::f32, shape,
                                                                 storage.floatWeights.data());
    auto matmul = std::make_shared<ov::op::v0::MatMul>(quantize(input), quantize(constant), false, false);
    auto result = std::make_shared<ov::op::v0::Result>(matmul);
    return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input});
}

double devicePeakInt8Tops(ov::Core& core, const std::string& device) {
    try {
        std::ostringstream out;
        core.get_property(device, "DEVICE_GOPS").print(out);
        const auto gops = parsePeakGops(out.str());
        const auto it = gops.find("i8");
        if (it != gops.end()) {
            return it->second / 1000.0;
        }
    } catch (const std::exception&) {
        // Property not supported by this device or plugin.
    }
    return 0.0;
}

SyntheticPeakResult runSyntheticOnDevice(ov::Core& core, const std::shared_ptr<ov::Model>& model,
                                         const std::string& device, const std::string& graphNote,
                                         std::uint64_t size,
                                         std::size_t iterations, std::size_t warmupIterations,
                                         bool npuTurbo) {
    SyntheticPeakResult result;
    result.device = device;
    result.size = size;
    result.executionNote = graphNote;
    try {
        ov::AnyMap configuration;
        configuration.emplace(ov::hint::performance_mode.name(), ov::hint::PerformanceMode::THROUGHPUT);
        if (device == "NPU") {
            // NPU-only property: other plugins reject unknown config keys at
            // compile time, so CPU/GPU never see it.
            configuration.emplace(ov::intel_npu::turbo.name(), npuTurbo);
        }
        // Compile with a retry that drops the turbo key: some drivers reject
        // it, and the size ladder must keep working on every device in both
        // turbo states.
        const auto compileStart = std::chrono::steady_clock::now();
        auto compiled = [&]() -> ov::CompiledModel {
            try {
                return core.compile_model(model, device, configuration);
            } catch (const std::exception&) {
                if (device != "NPU") {
                    throw;
                }
                ov::AnyMap fallbackConfiguration;
                fallbackConfiguration.emplace(ov::hint::performance_mode.name(),
                                              ov::hint::PerformanceMode::THROUGHPUT);
                result.executionNote += " | turbo key rejected, ran without";
                return core.compile_model(model, device, fallbackConfiguration);
            }
        }();
        result.compileMs = elapsedMs(compileStart, std::chrono::steady_clock::now());
        auto request = compiled.create_infer_request();
        auto inputTensor = request.get_input_tensor();
        const std::size_t inputCount = inputTensor.get_size();
        if (inputTensor.get_element_type() == ov::element::i8) {
            auto* inputData = inputTensor.data<std::int8_t>();
            for (std::size_t i = 0; i < inputCount; ++i) {
                const auto mixed = static_cast<std::uint32_t>(i * 2246822519u);
                inputData[i] = static_cast<std::int8_t>(mixed >> 24);
            }
        } else if (inputTensor.get_element_type() == ov::element::f32) {
            auto* inputData = inputTensor.data<float>();
            for (std::size_t i = 0; i < inputCount; ++i) {
                const auto mixed = static_cast<std::uint32_t>(i * 2246822519u);
                inputData[i] = (static_cast<float>(mixed >> 24) - 128.0F) / 128.0F;
            }
        } else {
            throw std::runtime_error("Unexpected synthetic model input type");
        }
        for (std::size_t i = 0; i < warmupIterations; ++i) {
            request.infer();
        }
        const auto wallStart = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < iterations; ++i) {
            request.infer();
        }
        const double wallMs = elapsedMs(wallStart, std::chrono::steady_clock::now());
        result.meanMs = wallMs / static_cast<double>(iterations);
        result.throughputFps = wallMs > 0.0 ? iterations * 1000.0 / wallMs : 0.0;
        const double flopsPerInference = 2.0 * static_cast<double>(size) * static_cast<double>(size) *
                                         static_cast<double>(size);
        result.achievedTops = computeAchievedTops(flopsPerInference, result.throughputFps);
        result.peakInt8Tops = devicePeakInt8Tops(core, device);
        const auto outputTensor = request.get_output_tensor();
        if (outputTensor.get_element_type() == ov::element::i8) {
            const auto* outputData = outputTensor.data<std::int8_t>();
            double sum = 0.0;
            for (std::size_t i = 0; i < outputTensor.get_size(); ++i) {
                sum += static_cast<std::int32_t>(outputData[i]);
            }
            result.checksum = sum;
        } else if (outputTensor.get_element_type() == ov::element::f32) {
            const auto* outputData = outputTensor.data<float>();
            double sum = 0.0;
            for (std::size_t i = 0; i < outputTensor.get_size(); ++i) {
                sum += outputData[i];
            }
            result.checksum = sum;
        }
        result.success = true;
    } catch (const std::exception& error) {
        result.success = false;
        result.error = error.what();
    }
    return result;
}

}

std::vector<SyntheticPeakResult> runSyntheticInt8PeakTest(const std::vector<std::string>& devices,
                                                          const std::vector<std::uint64_t>& sizes,
                                                          std::size_t iterations,
                                                          std::size_t warmupIterations,
                                                          bool npuTurbo) {
    if (sizes.empty()) {
        throw std::invalid_argument("Synthetic benchmark requires at least one matrix size");
    }
    for (const auto size : sizes) {
        if (size < 64 || size > 8192) {
            throw std::invalid_argument("Synthetic matrix size must be between 64 and 8192");
        }
    }
    if (iterations == 0) {
        throw std::invalid_argument("Synthetic benchmark iterations must be greater than zero");
    }
    if (devices.empty()) {
        throw std::invalid_argument("Synthetic benchmark requires at least one device");
    }
    ov::Core core;
    std::vector<SyntheticPeakResult> results;
    results.reserve(devices.size() * sizes.size());
    for (const auto& device : devices) {
        for (const auto size : sizes) {
            // Storage must outlive compilation and inference of this run.
            SyntheticModelStorage plainStorage;
            const auto plainModel = buildPlainInt8MatmulModel(size, plainStorage);
            auto result = runSyntheticOnDevice(core, plainModel, device, "graph: dense i8 matmul",
                                               size, iterations, warmupIterations, npuTurbo);
            if (!result.success) {
                // Fallback for plugins that reject plain i8 MatMul operands.
                SyntheticModelStorage quantizedStorage;
                const auto quantizedModel = buildQuantizedMatmulModel(size, quantizedStorage);
                auto fallback = runSyntheticOnDevice(core, quantizedModel, device,
                                                     "graph: FQ-annotated fallback (i8 operands rejected)",
                                                     size, iterations, warmupIterations, npuTurbo);
                if (fallback.success) {
                    results.push_back(std::move(fallback));
                    continue;
                }
                fallback.error = result.error + " | fallback also failed: " + fallback.error;
                results.push_back(std::move(fallback));
                continue;
            }
            results.push_back(std::move(result));
        }
    }
    return results;
}

}
