#include "platform.hpp"

#include <openvino/openvino.hpp>
#include <openvino/runtime/intel_npu/properties.hpp>

#include <cstring>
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

}

std::unique_ptr<IInferenceEngine> createOpenVinoEngine() {
    return std::make_unique<OpenVinoEngine>();
}

std::string openVinoRuntimeVersion() {
    std::ostringstream output;
    output << ov::get_openvino_version();
    return output.str();
}

}
