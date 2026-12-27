#include "platform.hpp"

#include <openvino/openvino.hpp>
#include <openvino/runtime/intel_npu/properties.hpp>

#include <cstring>
#include <iomanip>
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
std::string formatPeakTops(const std::string& printed) {
    if (printed.size() < 2 || printed.front() != '{' || printed.back() != '}') {
        return {};
    }
    const std::string body = printed.substr(1, printed.size() - 2);
    std::ostringstream out;
    bool first = true;
    for (std::size_t start = 0; start <= body.size();) {
        const auto comma = body.find(',', start);
        const auto entry = body.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        const auto colon = entry.find(':');
        if (colon != std::string::npos) {
            double gops = 0.0;
            try {
                gops = std::stod(entry.substr(colon + 1));
            } catch (const std::exception&) {
                gops = 0.0;
            }
            if (gops > 0.0) {
                if (!first) {
                    out << ", ";
                }
                first = false;
                out << precisionLabel(entry.substr(0, colon)) << " " << std::fixed << std::setprecision(1)
                    << gops / 1000.0 << " TOPS";
            }
        }
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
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

}
