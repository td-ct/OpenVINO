#include "platform.hpp"

#include <ovwb/npu_strategy.hpp>

#include <openvino/openvino.hpp>
#include <openvino/core/model.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/fake_quantize.hpp>
#include <openvino/op/matmul.hpp>
#include <openvino/op/parameter.hpp>
#include <openvino/op/result.hpp>
#include <openvino/runtime/intel_npu/properties.hpp>

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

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
    add("optimal infer requests", "OPTIMAL_NUMBER_OF_INFER_REQUESTS");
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
        add("memory statistics", "GPU_MEMORY_STATISTICS");
        lines.push_back("telemetry scope: at most memory statistics; live EU utilization/clocks/power/temperature are not exposed by OpenVINO GPU");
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

std::size_t syntheticWeightCount(std::uint64_t k, std::uint64_t n, std::size_t layers) {
    if (k == 0 || n == 0 || layers == 0) {
        throw std::invalid_argument("Synthetic matrix dimensions and layer count must be greater than zero");
    }
    const std::size_t kk = static_cast<std::size_t>(k);
    const std::size_t nn = static_cast<std::size_t>(n);
    const auto maximum = std::numeric_limits<std::size_t>::max();
    if (kk > maximum / nn) {
        throw std::overflow_error("Synthetic matrix dimensions overflow the host size type");
    }
    const std::size_t perLayer = kk * nn;
    if (layers > maximum / perLayer) {
        throw std::overflow_error("Synthetic MatMul tower is too large for the host size type");
    }
    return perLayer * layers;
}

// Dense INT8 MatMul tower with plain i8 operands. Plugins that execute integer
// math natively (CPU, GPU) can run this as true INT8; the NPU/VPUX compiler
// rejects plain i8 MatMul operands, hence the fallback below. Every layer has
// its own constant weight matrix [K,N] and consumes the previous layer's
// output [M,N]; chaining layers>1 therefore requires K==N (validated by the
// caller). Input is [M,K], output [M,N].
std::shared_ptr<ov::Model> buildPlainInt8MatmulModel(std::uint64_t m, std::uint64_t k, std::uint64_t n,
                                                      std::size_t layers,
                                                      SyntheticModelStorage& storage) {
    const std::size_t weightCount = syntheticWeightCount(k, n, layers);
    const std::size_t layerWeightCount = weightCount / layers;
    const ov::Shape inputShape{static_cast<std::size_t>(m), static_cast<std::size_t>(k)};
    const ov::Shape weightShape{static_cast<std::size_t>(k), static_cast<std::size_t>(n)};
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::i8, inputShape);
    storage.int8Weights.resize(weightCount);
    for (std::size_t i = 0; i < storage.int8Weights.size(); ++i) {
        const auto mixed = static_cast<std::uint32_t>(i * 2654435761u);
        storage.int8Weights[i] = static_cast<std::int8_t>(mixed >> 24);
    }
    std::shared_ptr<ov::Node> current = input;
    for (std::size_t layer = 0; layer < layers; ++layer) {
        // Only the exported Constant(type, shape, void*) constructor is used:
        // the inline template constructors (Constant::create, vector<T> overload)
        // instantiate OPENVINO_THROW and import the ov::Exception::default_msg
        // data symbol, which breaks /DELAYLOAD linking (LNK1194).
        const auto constant = std::make_shared<ov::op::v0::Constant>(
            ov::element::i8, weightShape, storage.int8Weights.data() + layer * layerWeightCount);
        auto matmul = std::make_shared<ov::op::v0::MatMul>(current, constant, false, false);
        current = matmul;
    }
    auto result = std::make_shared<ov::op::v0::Result>(current);
    return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input});
}

// Fallback graph for plugins that reject plain i8 operands: FP32 MatMul chain
// with symmetric FakeQuantize annotation (real domain [-1, 1], 255 levels =
// scale 1/127 with integer zero point). The NPU compiler fuses this FQ pattern
// into INT8 DPU tasks (verified via task profiling: ui8 DPU inputs); other
// plugins may execute it in floating point, so the graph note and the
// device-specific verification below remain necessary when interpreting TOPS.
// Input is [M,K], weights [K,N], output [M,N]; chaining layers>1 requires K==N.
std::shared_ptr<ov::Model> buildQuantizedMatmulModel(std::uint64_t m, std::uint64_t k, std::uint64_t n,
                                                      std::size_t layers,
                                                      SyntheticModelStorage& storage) {
    const std::size_t weightCount = syntheticWeightCount(k, n, layers);
    const std::size_t layerWeightCount = weightCount / layers;
    const ov::Shape inputShape{static_cast<std::size_t>(m), static_cast<std::size_t>(k)};
    const ov::Shape weightShape{static_cast<std::size_t>(k), static_cast<std::size_t>(n)};
    static const float limitLow = -1.0F;
    static const float limitHigh = 1.0F;
    const auto scalar = [](const float* value) {
        return std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{}, value);
    };
    const auto quantize = [&scalar](const ov::Output<ov::Node>& data) {
        return std::make_shared<ov::op::v0::FakeQuantize>(data, scalar(&limitLow), scalar(&limitHigh),
                                                          scalar(&limitLow), scalar(&limitHigh), 255);
    };
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputShape);
    storage.floatWeights.resize(weightCount);
    for (std::size_t i = 0; i < storage.floatWeights.size(); ++i) {
        const auto mixed = static_cast<std::uint32_t>(i * 2654435761u);
        storage.floatWeights[i] = (static_cast<float>(mixed >> 24) - 128.0F) / 128.0F;
    }
    std::shared_ptr<ov::Node> current = input;
    for (std::size_t layer = 0; layer < layers; ++layer) {
        const auto constant = std::make_shared<ov::op::v0::Constant>(
            ov::element::f32, weightShape, storage.floatWeights.data() + layer * layerWeightCount);
        auto matmul = std::make_shared<ov::op::v0::MatMul>(quantize(current), quantize(constant), false, false);
        current = matmul;
    }
    auto result = std::make_shared<ov::op::v0::Result>(current);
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

std::string printedProperty(const ov::Any& value) {
    std::ostringstream out;
    value.print(out);
    return out.str();
}

std::string coreProperty(ov::Core& core, const std::string& device, const std::string& name) {
    try {
        return printedProperty(core.get_property(device, name));
    } catch (const std::exception&) {
        return {};
    }
}

std::string compiledProperty(const ov::CompiledModel& compiled, const std::string& name) {
    try {
        return printedProperty(compiled.get_property(name));
    } catch (const std::exception&) {
        return {};
    }
}

std::size_t parseRequestCount(const std::string& text) {
    std::istringstream input(text);
    unsigned long long value = 0;
    input >> value;
    if (!input) {
        return 0;
    }
    input >> std::ws;
    if (!input.eof() || value == 0 || value > 64) {
        return 0;
    }
    return static_cast<std::size_t>(value);
}

std::string asciiLower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

bool isTurboPropertyError(const std::string& message) {
    const std::string lower = asciiLower(message);
    return lower.find("npu_turbo") != std::string::npos || lower.find("turbo") != std::string::npos;
}

std::string effectiveShape(const SyntheticPeakOptions& options) {
    // Set for imported IR (validated nonzero) and for generated rectangular
    // towers (options.m > 0); empty for generated square towers.
    if (options.m == 0) {
        return {};
    }
    return std::to_string(options.m) + "x" + std::to_string(options.k) + "x" + std::to_string(options.n);
}

void validateImportedModel(const std::shared_ptr<ov::Model>& model, const SyntheticPeakOptions& options) {
    if (!model || model->inputs().size() != 1 || model->outputs().size() != 1) {
        throw std::runtime_error("Imported IR must have exactly one input and one output");
    }
    const auto input = model->input();
    const auto output = model->output();
    if (input.get_partial_shape().is_dynamic() || output.get_partial_shape().is_dynamic()) {
        throw std::runtime_error("Imported IR must have static input and output shapes for NPU measurement");
    }
    const auto inputShape = input.get_shape();
    const auto outputShape = output.get_shape();
    if (inputShape.size() != 2 || outputShape.size() != 2 ||
        inputShape[0] != options.m || inputShape[1] != options.k ||
        outputShape[0] != options.m || outputShape[1] != options.n) {
        throw std::runtime_error("Imported IR input/output shapes do not match --ir-shape MxKxN");
    }
    const auto inputType = input.get_element_type();
    if (inputType != ov::element::f32 && inputType != ov::element::i8 && inputType != ov::element::u8) {
        throw std::runtime_error("Imported IR input must be FP32, INT8 or UINT8");
    }
    std::size_t matmulCount = 0;
    for (const auto& node : model->get_ops()) {
        if (std::string(node->get_type_name()) == "MatMul") {
            ++matmulCount;
        }
    }
    if (matmulCount != options.layers) {
        throw std::runtime_error("Imported IR contains " + std::to_string(matmulCount) +
                                 " MatMul nodes; --layers must match this count (currently " +
                                 std::to_string(options.layers) + ")");
    }
}

void fillSyntheticInput(ov::InferRequest& request) {
    auto inputTensor = request.get_input_tensor();
    const std::size_t inputCount = inputTensor.get_size();
    if (inputTensor.get_element_type() == ov::element::i8) {
        auto* inputData = inputTensor.data<std::int8_t>();
        for (std::size_t i = 0; i < inputCount; ++i) {
            const auto mixed = static_cast<std::uint32_t>(i * 2246822519u);
            inputData[i] = static_cast<std::int8_t>(mixed >> 24);
        }
    } else if (inputTensor.get_element_type() == ov::element::u8) {
        auto* inputData = inputTensor.data<std::uint8_t>();
        for (std::size_t i = 0; i < inputCount; ++i) {
            const auto mixed = static_cast<std::uint32_t>(i * 2246822519u);
            inputData[i] = static_cast<std::uint8_t>(mixed >> 24);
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
}

ov::CompiledModel compileWithTurboRetry(ov::Core& core, const std::shared_ptr<ov::Model>& model,
                                        const std::string& device, ov::AnyMap configuration,
                                        std::string& executionNote) {
    try {
        return core.compile_model(model, device, configuration);
    } catch (const std::exception& error) {
        if (device != "NPU" || !isTurboPropertyError(error.what())) {
            throw;
        }
        configuration.erase(ov::intel_npu::turbo.name());
        const std::string note = " | turbo key rejected, ran without";
        if (executionNote.find(note) == std::string::npos) {
            executionNote += note;
        }
        return core.compile_model(model, device, configuration);
    }
}

std::string readStrategyFile(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Cannot read NPU strategy file: " + path.string());
    }
    std::ostringstream content;
    content << input.rdbuf();
    return content.str();
}

void writeStrategyFile(const std::filesystem::path& path, const std::string& text) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output << text;
    if (!output) {
        throw std::runtime_error("Cannot write NPU strategy file: " + path.string());
    }
}

// The release compiler uses fixed strategy file names in the process-wide
// current working directory. Strategy compiles are serialized below; callers
// must not do other current-path-dependent work concurrently. The scoped
// workspace restores the previous path even when compilation fails.
class ScopedStrategyWorkspace {
public:
    explicit ScopedStrategyWorkspace(const void* identity) : originalPath_(std::filesystem::current_path()) {
        const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
        path_ = std::filesystem::temp_directory_path() /
                ("ovwb-npu-strategy-" + std::to_string(suffix) + "-" +
                 std::to_string(reinterpret_cast<std::uintptr_t>(identity)));
        try {
            std::filesystem::create_directories(path_);
            std::filesystem::current_path(path_);
        } catch (...) {
            std::error_code error;
            std::filesystem::current_path(originalPath_, error);
            std::filesystem::remove_all(path_, error);
            throw;
        }
    }

    ~ScopedStrategyWorkspace() {
        std::error_code error;
        std::filesystem::current_path(originalPath_, error);
        std::filesystem::remove_all(path_, error);
    }

    ScopedStrategyWorkspace(const ScopedStrategyWorkspace&) = delete;
    ScopedStrategyWorkspace& operator=(const ScopedStrategyWorkspace&) = delete;

    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path originalPath_;
    std::filesystem::path path_;
};

struct StrategyReference {
    StrategyReference(ov::element::Type type, ov::Shape outputShape, std::vector<std::uint8_t> outputBytes)
        : elementType(type), shape(std::move(outputShape)), bytes(std::move(outputBytes)) {}

    ov::element::Type elementType;
    ov::Shape shape;
    std::vector<std::uint8_t> bytes;
};

struct StrategyCompilation {
    StrategyCompilation(ov::CompiledModel model, StrategyReference output,
                        std::int64_t baseline, double milliseconds)
        : compiled(std::move(model)), reference(std::move(output)),
          baselineC(baseline), compileMs(milliseconds) {}

    ov::CompiledModel compiled;
    StrategyReference reference;
    std::int64_t baselineC;
    double compileMs;
};

StrategyReference captureOutput(ov::InferRequest& request) {
    const auto tensor = request.get_output_tensor();
    const auto* begin = static_cast<const std::uint8_t*>(tensor.data());
    return StrategyReference(tensor.get_element_type(), tensor.get_shape(),
                             std::vector<std::uint8_t>(begin, begin + tensor.get_byte_size()));
}

void validateStrategyOutput(ov::InferRequest& request, const StrategyReference& reference) {
    const auto tensor = request.get_output_tensor();
    if (tensor.get_element_type() != reference.elementType || tensor.get_shape() != reference.shape ||
        tensor.get_byte_size() != reference.bytes.size()) {
        throw std::runtime_error("NPU strategy output validation failed: output type or shape changed");
    }
    const auto* data = static_cast<const std::uint8_t*>(tensor.data());
    std::size_t differences = 0;
    for (std::size_t i = 0; i < reference.bytes.size(); ++i) {
        if (data[i] != reference.bytes[i]) {
            ++differences;
        }
    }
    if (differences != 0) {
        throw std::runtime_error("NPU strategy output validation failed: " +
                                 std::to_string(differences) + " of " +
                                 std::to_string(reference.bytes.size()) + " output bytes differ");
    }
}

StrategyCompilation compileStrategyC(ov::Core& core, const std::shared_ptr<ov::Model>& model,
                                     const std::string& device, const ov::AnyMap& configuration,
                                     std::int64_t targetC, const std::string& additionalParams,
                                     std::string& executionNote) {
    static std::mutex workspaceMutex;
    std::lock_guard<std::mutex> workspaceLock(workspaceMutex);
    ScopedStrategyWorkspace workspace(model.get());
    double compileMs = 0.0;
    const auto mergeParams = [&additionalParams](const std::string& strategyFlags) {
        return additionalParams.empty() ? strategyFlags : additionalParams + " " + strategyFlags;
    };

    auto baselineConfiguration = configuration;
    baselineConfiguration.insert_or_assign("NPU_BYPASS_UMD_CACHING", ov::Any{true});
    baselineConfiguration.insert_or_assign(
        "NPU_COMPILATION_MODE_PARAMS", ov::Any{mergeParams("write-strategy-to-json=true")});
    auto compileStart = std::chrono::steady_clock::now();
    auto baseline = compileWithTurboRetry(core, model, device, baselineConfiguration, executionNote);
    compileMs += elapsedMs(compileStart, std::chrono::steady_clock::now());

    const auto cUpdate = updateNpuStrategyC(
        readStrategyFile(workspace.path() / "strategy_out.json"), targetC);
    writeStrategyFile(workspace.path() / "strategy_in.json", cUpdate.json);

    auto baselineRequest = baseline.create_infer_request();
    fillSyntheticInput(baselineRequest);
    baselineRequest.infer();
    auto reference = captureOutput(baselineRequest);

    auto strategyConfiguration = configuration;
    strategyConfiguration.insert_or_assign("NPU_BYPASS_UMD_CACHING", ov::Any{true});
    strategyConfiguration.insert_or_assign(
        "NPU_COMPILATION_MODE_PARAMS",
        ov::Any{mergeParams("read-strategy-from-json=true write-strategy-to-json=true")});
    compileStart = std::chrono::steady_clock::now();
    auto compiled = compileWithTurboRetry(core, model, device, strategyConfiguration, executionNote);
    compileMs += elapsedMs(compileStart, std::chrono::steady_clock::now());

    executionNote += " | strategy C " + std::to_string(targetC) +
                     " (baseline C " + std::to_string(cUpdate.baselineC) + ")";
    return StrategyCompilation(std::move(compiled), std::move(reference), cUpdate.baselineC, compileMs);
}

// Start every request before waiting for any of them. If starting or waiting
// fails, all requests that were started are still drained before the error is
// propagated, so no request is destroyed while its inference is active.
void runAsyncRound(std::vector<ov::InferRequest>& requests) {
    std::vector<bool> started(requests.size(), false);
    std::exception_ptr error;
    for (std::size_t i = 0; i < requests.size(); ++i) {
        try {
            requests[i].start_async();
            started[i] = true;
        } catch (...) {
            error = std::current_exception();
            break;
        }
    }
    for (std::size_t i = 0; i < requests.size(); ++i) {
        if (!started[i]) {
            continue;
        }
        try {
            requests[i].wait();
        } catch (...) {
            if (!error) {
                error = std::current_exception();
            }
        }
    }
    if (error) {
        std::rethrow_exception(error);
    }
}

class ScopedEnvironmentVariable {
public:
    ScopedEnvironmentVariable(std::string name, const std::string& value) : name_(std::move(name)) {
        char* previous = nullptr;
        std::size_t previousSize = 0;
        if (_dupenv_s(&previous, &previousSize, name_.c_str()) == 0 && previous != nullptr) {
            previousValue_ = previous;
            hadPreviousValue_ = true;
        }
        std::free(previous);
        if (_putenv_s(name_.c_str(), value.c_str()) != 0) {
            throw std::runtime_error("Cannot set environment variable " + name_);
        }
    }
    ~ScopedEnvironmentVariable() {
        if (hadPreviousValue_) {
            _putenv_s(name_.c_str(), previousValue_.c_str());
        } else {
            _putenv_s(name_.c_str(), "");
        }
    }
    ScopedEnvironmentVariable(const ScopedEnvironmentVariable&) = delete;
    ScopedEnvironmentVariable& operator=(const ScopedEnvironmentVariable&) = delete;

private:
    std::string name_;
    std::string previousValue_;
    bool hadPreviousValue_ = false;
};

class ScopedNpuTaskProfiling {
public:
    explicit ScopedNpuTaskProfiling(std::filesystem::path reportPath)
        : reportPath_(std::move(reportPath)) {
        std::error_code error;
        std::filesystem::remove(reportPath_, error);
        variables_.push_back(std::make_unique<ScopedEnvironmentVariable>("NPU_PRINT_PROFILING", "JSON"));
        variables_.push_back(std::make_unique<ScopedEnvironmentVariable>("NPU_PROFILING_VERBOSITY", "HIGH"));
        variables_.push_back(std::make_unique<ScopedEnvironmentVariable>(
            "NPU_PROFILING_OUTPUT_FILE", reportPath_.string()));
    }
    ~ScopedNpuTaskProfiling() {
        while (!variables_.empty()) {
            variables_.pop_back();
        }
        std::error_code error;
        std::filesystem::remove(reportPath_, error);
    }
    ScopedNpuTaskProfiling(const ScopedNpuTaskProfiling&) = delete;
    ScopedNpuTaskProfiling& operator=(const ScopedNpuTaskProfiling&) = delete;

private:
    std::filesystem::path reportPath_;
    std::vector<std::unique_ptr<ScopedEnvironmentVariable>> variables_;
};

std::filesystem::path precisionReportPath(const ov::InferRequest& request) {
    std::ostringstream name;
    name << "ovwb-npu-precision-"
         << std::chrono::steady_clock::now().time_since_epoch().count() << "-"
         << reinterpret_cast<std::uintptr_t>(&request) << ".json";
    return std::filesystem::temp_directory_path() / name.str();
}

std::string jsonValue(const std::string& line, const std::string& key) {
    const std::string quotedKey = "\"" + key + "\"";
    const auto keyPosition = line.find(quotedKey);
    if (keyPosition == std::string::npos) {
        return {};
    }
    const auto colon = line.find(':', keyPosition + quotedKey.size());
    if (colon == std::string::npos) {
        return {};
    }
    const auto begin = line.find('"', colon + 1);
    if (begin == std::string::npos) {
        return {};
    }
    std::string value;
    bool escaped = false;
    for (std::size_t i = begin + 1; i < line.size(); ++i) {
        const char c = line[i];
        if (c == '"' && !escaped) {
            break;
        }
        value += c;
        if (c == '\\' && !escaped) {
            escaped = true;
        } else {
            escaped = false;
        }
    }
    return value;
}

std::int64_t jsonIntegerValue(const std::string& line, const std::string& key) {
    const std::string quotedKey = "\"" + key + "\"";
    const auto keyPosition = line.find(quotedKey);
    if (keyPosition == std::string::npos) {
        return 0;
    }
    const auto colon = line.find(':', keyPosition + quotedKey.size());
    if (colon == std::string::npos) {
        return 0;
    }
    try {
        std::size_t consumed = 0;
        const auto value = std::stoll(line.substr(colon + 1), &consumed);
        return consumed == 0 ? 0 : static_cast<std::int64_t>(value);
    } catch (const std::exception&) {
        return 0;
    }
}

std::string jsonArgsValue(const std::string& line, const std::string& key) {
    const auto args = line.find("\"args\"");
    return args == std::string::npos ? std::string() : jsonValue(line.substr(args), key);
}

bool isMatmulDpuTask(const std::string& line) {
    std::string compact;
    compact.reserve(line.size());
    for (const unsigned char c : line) {
        if (!std::isspace(c)) {
            compact += static_cast<char>(c);
        }
    }
    return compact.find("\"cat\":\"DPU\"") != std::string::npos &&
           asciiLower(line).find("matmul") != std::string::npos &&
           line.find("\"Input tensors\"") != std::string::npos;
}

enum class DpuInputPrecision { int8, floating, other };

DpuInputPrecision classifyDpuInputs(const std::string& inputs) {
    const auto open = inputs.find('[');
    const auto close = inputs.rfind(']');
    if (open == std::string::npos || close == std::string::npos || close <= open) {
        return DpuInputPrecision::other;
    }
    const std::string tensors = inputs.substr(open + 1, close - open - 1);
    std::size_t start = 0;
    bool anyTensor = false;
    bool hasFloating = false;
    while (start <= tensors.size()) {
        const auto comma = tensors.find(',', start);
        const std::string token = tensors.substr(start, comma == std::string::npos
            ? std::string::npos
            : comma - start);
        const auto first = token.find_first_not_of(" \t\r\n");
        if (first != std::string::npos) {
            const auto last = token.find_last_not_of(" \t\r\n");
            const std::string tensor = token.substr(first, last - first + 1);
            const auto separator = tensor.rfind('x');
            if (separator == std::string::npos || separator + 1 >= tensor.size()) {
                return DpuInputPrecision::other;
            }
            const std::string type = asciiLower(tensor.substr(separator + 1));
            anyTensor = true;
            if (type != "i8" && type != "ui8" && type != "int8" && type != "uint8") {
                if (type.find('f') != std::string::npos || type.find("bf") != std::string::npos) {
                    hasFloating = true;
                } else {
                    return DpuInputPrecision::other;
                }
            }
        }
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    if (!anyTensor) {
        return DpuInputPrecision::other;
    }
    return hasFloating ? DpuInputPrecision::floating : DpuInputPrecision::int8;
}

bool collectTaskPrecisionEvidence(const std::filesystem::path& reportPath, SyntheticPeakResult& result) {
    std::ifstream input(reportPath);
    if (!input) {
        return false;
    }
    std::size_t matmulCount = 0;
    std::size_t int8Count = 0;
    std::size_t floatingCount = 0;
    std::size_t otherCount = 0;
    std::set<std::int64_t> clusterPids;
    std::map<std::int64_t, std::string> clusterNames;
    std::ostringstream examples;
    std::string line;
    while (std::getline(input, line)) {
        const auto pid = jsonIntegerValue(line, "pid");
        if (jsonValue(line, "name") == "process_name") {
            if (pid > 0) {
                clusterNames[pid] = jsonArgsValue(line, "name");
            }
            continue;
        }
        if (!isMatmulDpuTask(line)) {
            continue;
        }
        if (pid > 0) {
            clusterPids.insert(pid);
        }
        ++matmulCount;
        const std::string name = jsonValue(line, "name");
        const std::string inputs = jsonValue(line, "Input tensors");
        const std::string outputs = jsonValue(line, "Output tensors");
        switch (classifyDpuInputs(inputs)) {
        case DpuInputPrecision::int8:
            ++int8Count;
            break;
        case DpuInputPrecision::floating:
            ++floatingCount;
            break;
        case DpuInputPrecision::other:
            ++otherCount;
            break;
        }
        if (matmulCount <= 2) {
            if (matmulCount > 1) {
                examples << ", ";
            }
            std::string example = name + " inputs=" + inputs + " outputs=" + outputs;
            if (example.size() > 180) {
                example.resize(180);
            }
            examples << example;
        }
    }
    if (matmulCount == 0) {
        return false;
    }
    result.npuActiveClusters = clusterPids.size();
    if (!clusterPids.empty()) {
        std::ostringstream clusters;
        clusters << "active DPU clusters " << clusterPids.size() << " [";
        bool first = true;
        for (const auto pid : clusterPids) {
            if (!first) {
                clusters << ", ";
            }
            first = false;
            const auto name = clusterNames.find(pid);
            if (name != clusterNames.end() && !name->second.empty()) {
                clusters << name->second;
            } else {
                clusters << "pid " << pid;
            }
        }
        clusters << "]";
        result.npuClusterEvidence = clusters.str();
    }
    std::ostringstream summary;
    summary << "DPU MatMul tasks " << int8Count << " INT8-input, " << floatingCount
            << " floating-input, " << otherCount << " other (output may be dequantized)";
    if (!examples.str().empty()) {
        summary << " [" << examples.str() << "]";
    }
    result.precisionEvidence = summary.str();
    result.int8ExecutionVerified = int8Count == matmulCount;
    return true;
}

void collectPrecisionEvidence(ov::InferRequest& request, SyntheticPeakResult& result) {
    result.int8ExecutionVerified = false;
    result.npuActiveClusters = 0;
    result.npuClusterEvidence.clear();
    try {
        const auto reportPath = precisionReportPath(request);
        ScopedNpuTaskProfiling taskProfiling(reportPath);
        const auto profiling = request.get_profiling_info();
        if (collectTaskPrecisionEvidence(reportPath, result)) {
            return;
        }
        std::size_t matmulCount = 0;
        std::size_t int8Count = 0;
        std::size_t fp16Count = 0;
        std::size_t otherCount = 0;
        std::ostringstream examples;
        for (const auto& info : profiling) {
            const std::string nodeType = asciiLower(info.node_type);
            const std::string nodeName = asciiLower(info.node_name);
            if (nodeType.find("matmul") == std::string::npos && nodeName.find("matmul") == std::string::npos) {
                continue;
            }
            ++matmulCount;
            const std::string execType = asciiLower(info.exec_type);
            const bool isFp16 = execType.find("fp16") != std::string::npos ||
                                execType.find("f16") != std::string::npos;
            const bool isInt8 = !isFp16 && (execType.find("int8") != std::string::npos ||
                                            execType.find("i8") != std::string::npos ||
                                            execType.find("u8") != std::string::npos);
            if (isInt8) {
                ++int8Count;
            } else if (isFp16) {
                ++fp16Count;
            } else {
                ++otherCount;
            }
            if (matmulCount <= 3) {
                if (matmulCount > 1) {
                    examples << ", ";
                }
                examples << info.node_name << "=" << info.exec_type;
            }
        }
        std::ostringstream summary;
        summary << "MatMul layer profiling " << int8Count << " INT8, " << fp16Count << " FP16, "
                << otherCount << " other";
        if (matmulCount == 0) {
            summary << " (no MatMul entries)";
        } else if (!examples.str().empty()) {
            summary << " [" << examples.str() << "]";
        }
        summary << " | task report unavailable; exec_type may name only the engine";
        result.precisionEvidence = summary.str();
        result.int8ExecutionVerified = matmulCount > 0 && int8Count == matmulCount;
    } catch (const std::exception& error) {
        result.precisionEvidence = std::string("profiling unavailable: ") + error.what();
    }
}

void collectCpuExecutionEvidence(ov::InferRequest& request, SyntheticPeakResult& result) {
    result.cpuInt8ExecutionVerified = false;
    result.cpuAmxExecutionVerified = false;
    try {
        const auto profiling = request.get_profiling_info();
        std::size_t matmulCount = 0;
        std::size_t amxInt8Count = 0;
        std::size_t vnniInt8Count = 0;
        std::size_t otherInt8Count = 0;
        std::size_t mixedCount = 0;
        std::size_t floatingCount = 0;
        std::size_t otherCount = 0;
        std::ostringstream examples;
        for (const auto& info : profiling) {
            const std::string nodeType = asciiLower(info.node_type);
            const std::string nodeName = asciiLower(info.node_name);
            if (nodeType.find("matmul") == std::string::npos &&
                nodeName.find("matmul") == std::string::npos) {
                continue;
            }
            ++matmulCount;
            const std::string execType = asciiLower(info.exec_type);
            const bool hasInt8Marker = execType.find("int8") != std::string::npos ||
                                       execType.find("i8") != std::string::npos ||
                                       execType.find("u8") != std::string::npos ||
                                       execType.find("s8") != std::string::npos;
            const bool hasFloatingMarker = execType.find("fp16") != std::string::npos ||
                                           execType.find("f16") != std::string::npos ||
                                           execType.find("fp32") != std::string::npos ||
                                           execType.find("f32") != std::string::npos ||
                                           execType.find("bf16") != std::string::npos;
            const bool isAmx = execType.find("amx") != std::string::npos;
            const bool isVnni = execType.find("vnni") != std::string::npos;
            if (hasInt8Marker && hasFloatingMarker) {
                // For example u8:s8:f32 can describe inputs/accumulation rather
                // than a pure compute type. Keep it out of the verified-INT8 gate.
                ++mixedCount;
            } else if (hasInt8Marker && isAmx) {
                ++amxInt8Count;
            } else if (hasInt8Marker && isVnni) {
                ++vnniInt8Count;
            } else if (hasInt8Marker) {
                ++otherInt8Count;
            } else if (hasFloatingMarker) {
                ++floatingCount;
            } else {
                ++otherCount;
            }
            if (matmulCount <= 3) {
                if (matmulCount > 1) {
                    examples << ", ";
                }
                examples << info.node_name << "=" << info.exec_type;
            }
        }
        std::ostringstream summary;
        summary << "CPU MatMul exec_type: AMX INT8 " << amxInt8Count
                << ", VNNI INT8 " << vnniInt8Count
                << ", INT8 ohne ISA-Hinweis " << otherInt8Count
                << ", mixed/ambiguous " << mixedCount
                << ", floating " << floatingCount
                << ", other " << otherCount;
        if (matmulCount == 0) {
            summary << " (no MatMul entries)";
        } else if (!examples.str().empty()) {
            summary << " [" << examples.str() << "]";
        }
        // exec_type is a node label, not a reliable kernel name: oneDNN has
        // been observed picking brgemm:avx2_vnni_2 while exec_type reported
        // "brgemm_avx2_i8". The authoritative kernel evidence is
        // ONEDNN_VERBOSE=1 (menu P [V]).
        summary << " | exec_type ist ein Node-Label, kein zuverlaessiger Kernel-Nachweis"
                   " (oneDNN waehlte z. B. brgemm:avx2_vnni_2, waehrend exec_type"
                   " 'brgemm_avx2_i8' meldete); verlaesslich: Menu P [V] (ONEDNN_VERBOSE=1)";
        result.cpuExecutionEvidence = summary.str();
        const std::size_t int8Count = amxInt8Count + vnniInt8Count + otherInt8Count;
        result.cpuInt8ExecutionVerified = matmulCount > 0 && int8Count == matmulCount;
        result.cpuAmxExecutionVerified = matmulCount > 0 && amxInt8Count == matmulCount;
    } catch (const std::exception& error) {
        result.cpuExecutionEvidence = std::string("CPU profiling unavailable: ") + error.what();
    }
}

SyntheticPeakResult runSyntheticOnDevice(ov::Core& core, const std::shared_ptr<ov::Model>& model,
                                         const std::string& device, const std::string& graphNote,
                                         std::uint64_t size, bool plainInt8Graph,
                                         const SyntheticPeakOptions& options) {
    SyntheticPeakResult result;
    result.device = device;
    result.deviceName = coreProperty(core, device, "FULL_DEVICE_NAME");
    result.size = size;
    result.shape = effectiveShape(options);
    result.layers = options.layers;
    result.npuStrategyC = device == "NPU" ? options.npuStrategyC : -1;
    result.plainInt8Graph = plainInt8Graph;
    result.optimalRequests = parseRequestCount(coreProperty(core, device, "OPTIMAL_NUMBER_OF_INFER_REQUESTS"));
    result.executionNote = graphNote;
    const bool collectNpuEvidence = device == "NPU" &&
        ((options.checkPrecision && (!options.irPath.empty() || options.npuStrategyC > 0)) ||
         options.checkPrecisionGenerated);
    try {
        ov::AnyMap configuration;
        // String Anys avoid inline enum/property conversion paths that can
        // import ov::Exception::default_msg and break /DELAYLOAD linking.
        configuration.emplace("PERFORMANCE_HINT",
                              options.performanceHint == "latency" ? "LATENCY" : "THROUGHPUT");
        std::size_t requestCount = options.requests;
        if (requestCount == 0) {
            requestCount = result.optimalRequests == 0 ? 1 : result.optimalRequests;
        }
        if (requestCount == 0 || requestCount > 64) {
            throw std::invalid_argument("Synthetic request count must be between 1 and 64");
        }
        // Keep the historical default compile configuration for one request;
        // explicit multi-request and auto modes provide the hint to the plugin.
        if (options.requests == 0 || requestCount > 1) {
            configuration.emplace("PERFORMANCE_HINT_NUM_REQUESTS",
                                  ov::Any{static_cast<std::uint32_t>(requestCount)});
        }
        if (device == "CPU" && options.checkCpuExecution) {
            configuration.emplace("PERF_COUNT", ov::Any{true});
        }
        if (device == "NPU") {
            // NPU-only properties: other plugins reject unknown config keys at
            // compile time, so CPU/GPU never see them.
            if (collectNpuEvidence) {
                configuration.emplace("PERF_COUNT", ov::Any{true});
            }
            configuration.emplace(ov::intel_npu::turbo.name(), options.npuTurbo);
            if (options.npuTiles >= 0) {
                configuration.emplace("NPU_TILES", ov::Any{options.npuTiles});
            }
            if (options.graphMode == "qdq") {
                // QDQ-format optimizations for the FQ-annotated graph (the
                // public 2026.3 API has no QuantizeLinear/DequantizeLinear ops;
                // the NPU compiler fuses the FQ pattern into INT8 DPU tasks).
                configuration.emplace("NPU_QDQ_OPTIMIZATION", ov::Any{true});
                configuration.emplace("NPU_COMPILER_DYNAMIC_QUANTIZATION", ov::Any{true});
            }
            if (!options.npuCompilationParams.empty()) {
                configuration.emplace("NPU_COMPILATION_MODE_PARAMS",
                                      ov::Any{options.npuCompilationParams});
            }
        }
        std::optional<StrategyCompilation> strategyCompilation;
        const auto compileStart = std::chrono::steady_clock::now();
        auto compiled = [&]() -> ov::CompiledModel {
            if (device == "NPU" && options.npuStrategyC > 0) {
                strategyCompilation.emplace(
                    compileStrategyC(core, model, device, configuration,
                                     options.npuStrategyC, options.npuCompilationParams,
                                     result.executionNote));
                return std::move(strategyCompilation->compiled);
            }
            return compileWithTurboRetry(core, model, device, configuration, result.executionNote);
        }();
        result.compileMs = strategyCompilation
            ? strategyCompilation->compileMs
            : elapsedMs(compileStart, std::chrono::steady_clock::now());
        const std::size_t compiledOptimal =
            parseRequestCount(compiledProperty(compiled, "OPTIMAL_NUMBER_OF_INFER_REQUESTS"));
        if (compiledOptimal > 0) {
            result.optimalRequests = compiledOptimal;
            if (options.requests == 0) {
                requestCount = compiledOptimal;
            }
        }
        result.requests = requestCount;
        // Utilization telemetry: what the plugin actually configured for this
        // compiled model (streams/threads on CPU, EU count on GPU, tiles on NPU).
        if (device == "CPU") {
            const std::string streams = compiledProperty(compiled, "NUM_STREAMS");
            const std::string threads = compiledProperty(compiled, "INFERENCE_NUM_THREADS");
            if (!streams.empty()) {
                result.engineUtilization = "streams: " + streams;
            }
            if (!threads.empty()) {
                if (!result.engineUtilization.empty()) {
                    result.engineUtilization += " | ";
                }
                result.engineUtilization += "threads: " + threads;
            }
        } else if (device == "GPU") {
            const std::string eus = coreProperty(core, device, "GPU_EXECUTION_UNITS_COUNT");
            const std::string uarch = coreProperty(core, device, "GPU_UARCH_VERSION");
            if (!eus.empty()) {
                result.engineUtilization = "EUs: " + eus;
            }
            if (!uarch.empty()) {
                if (!result.engineUtilization.empty()) {
                    result.engineUtilization += " | ";
                }
                result.engineUtilization += "uarch: " + uarch;
            }
        } else if (device == "NPU") {
            const std::string maxTiles = coreProperty(core, device, "NPU_MAX_TILES");
            result.engineUtilization = std::string("tiles: ") +
                (options.npuTiles >= 0 ? std::to_string(options.npuTiles) : "auto");
            if (!maxTiles.empty()) {
                result.engineUtilization += " (max " + maxTiles + ")";
            }
        }
        std::vector<ov::InferRequest> requests;
        requests.reserve(requestCount);
        for (std::size_t i = 0; i < requestCount; ++i) {
            requests.push_back(compiled.create_infer_request());
            fillSyntheticInput(requests.back());
        }
        if (strategyCompilation) {
            // The reference was captured after a baseline inference. Run the
            // custom request once with the same deterministic input before
            // comparing bytes; comparing an unused output tensor is invalid.
            requests.front().infer();
            validateStrategyOutput(requests.front(), strategyCompilation->reference);
            result.strategyOutputVerified = true;
        }
        for (std::size_t i = 0; i < options.warmupIterations; ++i) {
            runAsyncRound(requests);
        }
        std::vector<double> roundSamples;
        roundSamples.reserve(options.iterations);
        const auto wallStart = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < options.iterations; ++i) {
            const auto roundStart = std::chrono::steady_clock::now();
            runAsyncRound(requests);
            const auto roundEnd = std::chrono::steady_clock::now();
            roundSamples.push_back(elapsedMs(roundStart, roundEnd) / static_cast<double>(requestCount));
        }
        result.wallMs = elapsedMs(wallStart, std::chrono::steady_clock::now());
        const double completed = static_cast<double>(options.iterations) * static_cast<double>(requestCount);
        result.meanMs = result.wallMs / completed;
        const auto stats = calculateLatencyStats(roundSamples);
        result.medianMs = stats.medianMs;
        result.p95Ms = stats.p95Ms;
        result.throughputFps = result.wallMs > 0.0 ? completed * 1000.0 / result.wallMs : 0.0;
        if (collectNpuEvidence) {
            collectPrecisionEvidence(requests.front(), result);
        }
        if (device == "CPU" && options.checkCpuExecution) {
            collectCpuExecutionEvidence(requests.front(), result);
        }
        // Effective dimensions: imported IR and generated rectangular towers
        // carry m/k/n; generated square towers use the size for all three.
        const std::uint64_t effectiveM = options.m > 0 ? options.m : size;
        const std::uint64_t effectiveK = options.m > 0 ? options.k : size;
        const std::uint64_t effectiveN = options.m > 0 ? options.n : size;
        const double flopsPerInference =
            computeSyntheticFlops(effectiveM, effectiveN, effectiveK, options.layers);
        result.achievedTops = computeAchievedTops(flopsPerInference, result.throughputFps);
        result.peakInt8Tops = devicePeakInt8Tops(core, device);
        if (device == "GPU") {
            std::string statistics = compiledProperty(compiled, "GPU_MEMORY_STATISTICS");
            if (statistics.empty()) {
                statistics = coreProperty(core, device, "GPU_MEMORY_STATISTICS");
            }
            result.telemetry = statistics.empty()
                ? "GPU telemetry: memory statistics unavailable; live EU/clock/power/temperature not exposed by OpenVINO"
                : "GPU memory statistics: " + statistics +
                  " | live EU/clock/power/temperature not exposed by OpenVINO";
        }
        const auto outputTensor = requests.front().get_output_tensor();
        if (outputTensor.get_element_type() == ov::element::i8) {
            const auto* outputData = outputTensor.data<std::int8_t>();
            double sum = 0.0;
            for (std::size_t i = 0; i < outputTensor.get_size(); ++i) {
                sum += static_cast<std::int32_t>(outputData[i]);
            }
            result.checksum = sum;
        } else if (outputTensor.get_element_type() == ov::element::u8) {
            const auto* outputData = outputTensor.data<std::uint8_t>();
            double sum = 0.0;
            for (std::size_t i = 0; i < outputTensor.get_size(); ++i) {
                sum += static_cast<std::uint32_t>(outputData[i]);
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
                                                          const SyntheticPeakOptions& options) {
    if (sizes.empty()) {
        throw std::invalid_argument("Synthetic benchmark requires at least one matrix size");
    }
    for (const auto size : sizes) {
        if (size < 1 || size > 8192) {
            throw std::invalid_argument("Synthetic matrix size must be between 1 and 8192");
        }
    }
    if (options.iterations == 0) {
        throw std::invalid_argument("Synthetic benchmark iterations must be greater than zero");
    }
    if (options.layers == 0 || options.layers > 64) {
        throw std::invalid_argument("Synthetic MatMul layer count must be between 1 and 64");
    }
    if (options.requests > 64) {
        throw std::invalid_argument("Synthetic request count must be between 1 and 64, or auto");
    }
    if (options.performanceHint != "throughput" && options.performanceHint != "latency") {
        throw std::invalid_argument("Synthetic performance hint must be throughput or latency");
    }
    if (options.npuTiles == 0 || options.npuTiles < -1) {
        throw std::invalid_argument("NPU tile count must be positive, or -1 for automatic");
    }
    if (devices.empty()) {
        throw std::invalid_argument("Synthetic benchmark requires at least one device");
    }
    if (!isValidNpuStrategyC(options.npuStrategyC)) {
        throw std::invalid_argument("NPU strategy C must be -1 or a positive power of two up to 1024");
    }
    if (options.npuStrategyC > 0) {
        for (const auto& device : devices) {
            if (device != "NPU") {
                throw std::invalid_argument("NPU strategy C requires --device NPU");
            }
        }
    }
    const bool importIr = !options.irPath.empty();
    if (importIr) {
        if (sizes.size() != 1 || sizes.front() != options.m) {
            throw std::invalid_argument("Imported IR measurement requires exactly one size matching --ir-shape M");
        }
        if (options.m == 0 || options.n == 0 || options.k == 0) {
            throw std::invalid_argument("Imported IR requires nonzero M, N and K dimensions");
        }
    }
    if (options.graphMode != "auto" && options.graphMode != "plain" &&
        options.graphMode != "fq" && options.graphMode != "qdq") {
        throw std::invalid_argument("Synthetic graph mode must be auto, plain, fq or qdq");
    }
    const bool rectangular = !importIr && options.m > 0;
    if (rectangular) {
        if (sizes.size() != 1 || sizes.front() != options.m) {
            throw std::invalid_argument("Rectangular generated tower requires exactly one size matching --shape M");
        }
        if (options.n == 0 || options.k == 0) {
            throw std::invalid_argument("Rectangular generated tower requires nonzero M, N and K dimensions");
        }
        if (options.n > 8192 || options.k > 8192) {
            throw std::invalid_argument("Synthetic matrix dimensions must be between 1 and 8192");
        }
        if (options.layers > 1 && options.k != options.n) {
            throw std::invalid_argument(
                "Chained MatMul towers require K==N (a layer output [M,N] feeds the next [M,K] input)");
        }
    }
    ov::Core core;
    std::vector<SyntheticPeakResult> results;
    results.reserve(devices.size() * sizes.size());
    const auto failure = [&](const std::string& device, std::uint64_t size, const std::string& message) {
        SyntheticPeakResult result;
        result.device = device;
        result.deviceName = coreProperty(core, device, "FULL_DEVICE_NAME");
        result.optimalRequests = parseRequestCount(coreProperty(core, device, "OPTIMAL_NUMBER_OF_INFER_REQUESTS"));
        result.size = size;
        result.shape = effectiveShape(options);
        result.layers = options.layers;
        result.npuStrategyC = device == "NPU" ? options.npuStrategyC : -1;
        result.error = message;
        return result;
    };
    std::shared_ptr<ov::Model> importedModel;
    std::string importError;
    if (importIr) {
        try {
            importedModel = core.read_model(options.irPath.string());
            validateImportedModel(importedModel, options);
        } catch (const std::exception& error) {
            importError = error.what();
        }
    }
    for (const auto& device : devices) {
        for (const auto size : sizes) {
            SyntheticPeakResult result;
            if (importIr) {
                if (!importError.empty()) {
                    result = failure(device, size, importError);
                } else {
                    result = runSyntheticOnDevice(core, importedModel, device, "graph: imported IR",
                                                  size, false, options);
                }
                results.push_back(std::move(result));
                continue;
            }
            try {
                const std::uint64_t dimM = options.m > 0 ? options.m : size;
                const std::uint64_t dimK = options.m > 0 ? options.k : size;
                const std::uint64_t dimN = options.m > 0 ? options.n : size;
                const bool tower = options.layers > 1;
                // Constant storage must outlive compilation and inference; the
                // lambdas keep it alive exactly until runSyntheticOnDevice returns.
                const auto runPlain = [&]() {
                    SyntheticModelStorage plainStorage;
                    const auto plainModel =
                        buildPlainInt8MatmulModel(dimM, dimK, dimN, options.layers, plainStorage);
                    return runSyntheticOnDevice(core, plainModel, device,
                                                tower ? "graph: dense i8 matmul tower"
                                                      : "graph: dense i8 matmul",
                                                size, true, options);
                };
                const auto runQuantized = [&](const std::string& note) {
                    SyntheticModelStorage quantizedStorage;
                    const auto quantizedModel =
                        buildQuantizedMatmulModel(dimM, dimK, dimN, options.layers, quantizedStorage);
                    return runSyntheticOnDevice(core, quantizedModel, device, note, size, false, options);
                };
                const std::string fqNote = tower ? "graph: FQ-annotated matmul tower"
                                                 : "graph: FQ-annotated matmul";
                if (options.graphMode == "plain") {
                    result = runPlain();
                } else if (options.graphMode == "fq" || options.graphMode == "qdq") {
                    result = runQuantized(options.graphMode == "qdq" ? fqNote + " (qdq optimizations)"
                                                                     : fqNote);
                } else if (device == "NPU") {
                    // auto: plain i8 MatMul operands are rejected by the NPU
                    // compiler, so start with the FQ-annotated graph instead of
                    // emitting a known compiler error for every ladder step.
                    result = runQuantized(fqNote + " (NPU direct)");
                } else {
                    // auto: plain i8 first, FQ fallback for plugins that reject
                    // plain i8 MatMul operands (historical behavior).
                    result = runPlain();
                    if (!result.success) {
                        SyntheticPeakResult fallback;
                        try {
                            fallback = runQuantized(tower ? "graph: FQ-annotated matmul tower fallback (i8 operands rejected)"
                                                          : "graph: FQ-annotated fallback (i8 operands rejected)");
                        } catch (const std::exception& error) {
                            fallback = failure(device, size, error.what());
                        }
                        if (fallback.success) {
                            result = std::move(fallback);
                        } else {
                            std::string message = result.error;
                            if (!fallback.error.empty()) {
                                if (!message.empty()) {
                                    message += " | ";
                                }
                                message += "fallback also failed: " + fallback.error;
                            }
                            if (message.empty()) {
                                message = "Synthetic benchmark failed without error details";
                            }
                            fallback.error = message;
                            result = std::move(fallback);
                        }
                    }
                }
            } catch (const std::exception& error) {
                result = failure(device, size, error.what());
            }
            results.push_back(std::move(result));
        }
    }
    return results;
}

std::tuple<unsigned, unsigned, unsigned> queryAsyncRequestRange(const std::string& device) {
    try {
        ov::Core core;
        std::ostringstream out;
        core.get_property(device, "RANGE_FOR_ASYNC_INFER_REQUESTS").print(out);
        // The printed form contains the tuple values (min, max, step); extract
        // up to three unsigned integers in order. String-based access keeps
        // this free of inline Any::as<T> throw paths (DELAYLOAD linking).
        std::tuple<unsigned, unsigned, unsigned> range{0u, 0u, 0u};
        unsigned* slots[3] = {&std::get<0>(range), &std::get<1>(range), &std::get<2>(range)};
        const std::string text = out.str();
        std::size_t found = 0;
        for (std::size_t i = 0; i < text.size() && found < 3;) {
            if (!std::isdigit(static_cast<unsigned char>(text[i]))) {
                ++i;
                continue;
            }
            std::size_t end = i;
            while (end < text.size() && std::isdigit(static_cast<unsigned char>(text[end]))) {
                ++end;
            }
            *slots[found++] = static_cast<unsigned>(std::stoul(text.substr(i, end - i)));
            i = end;
        }
        return range;
    } catch (const std::exception&) {
        return {0u, 0u, 0u};
    }
}

}
