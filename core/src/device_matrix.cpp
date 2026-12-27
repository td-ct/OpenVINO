#include <ovwb/device_matrix.hpp>

#include <algorithm>
#include <functional>
#include <stdexcept>

namespace ovwb {
namespace {

std::vector<std::string> normalizedDevices(const std::vector<std::string>& devices) {
    std::vector<std::string> result;
    for (const auto& device : devices) {
        if (device != "CPU" && device != "GPU" && device != "NPU") {
            continue;
        }
        if (std::find(result.begin(), result.end(), device) == result.end()) {
            result.push_back(device);
        }
    }
    return result;
}

bool contains(const std::vector<std::string>& devices, const std::string& device) {
    return std::find(devices.begin(), devices.end(), device) != devices.end();
}

std::string join(const std::vector<std::string>& devices, const std::string& separator) {
    std::string result;
    for (const auto& device : devices) {
        if (!result.empty()) {
            result += separator;
        }
        result += device;
    }
    return result;
}

}

std::string DeviceCombination::openVinoDevice() const {
    if (devices.empty()) {
        throw std::logic_error("Device combination must not be empty");
    }
    if (mode == ExecutionMode::Parallel) {
        throw std::logic_error("Parallel combinations do not have one OpenVINO device string");
    }
    if (mode == ExecutionMode::Single) {
        if (devices.size() != 1) {
            throw std::logic_error("Single mode requires exactly one device");
        }
        return devices.front();
    }
    if (devices.size() < 2) {
        throw std::logic_error("HETERO mode requires at least two devices");
    }
    return "HETERO:" + join(devices, ",");
}

std::string DeviceCombination::displayName() const {
    return join(devices, " + ");
}

std::vector<DeviceCombination> singleDeviceCombinations(const std::vector<std::string>& availableDevices) {
    std::vector<DeviceCombination> result;
    for (const auto& device : normalizedDevices(availableDevices)) {
        result.push_back({{device}, ExecutionMode::Single});
    }
    return result;
}

std::vector<DeviceCombination> heteroPermutations(const std::vector<std::string>& availableDevices) {
    const auto devices = normalizedDevices(availableDevices);
    std::vector<DeviceCombination> result;
    std::vector<bool> used(devices.size(), false);
    std::vector<std::string> current;
    std::function<void()> visit = [&]() {
        if (current.size() >= 2) {
            result.push_back({current, ExecutionMode::Hetero});
        }
        if (current.size() == devices.size()) {
            return;
        }
        for (std::size_t i = 0; i < devices.size(); ++i) {
            if (used[i]) {
                continue;
            }
            used[i] = true;
            current.push_back(devices[i]);
            visit();
            current.pop_back();
            used[i] = false;
        }
    };
    visit();
    return result;
}

std::vector<DeviceCombination> parallelCombinations(const std::vector<std::string>& availableDevices) {
    const auto devices = normalizedDevices(availableDevices);
    std::vector<DeviceCombination> result;
    if (devices.size() > 20) {
        throw std::invalid_argument("Too many devices for parallel combination generation");
    }
    const std::size_t combinationCount = std::size_t{1} << devices.size();
    for (std::size_t mask = 1; mask < combinationCount; ++mask) {
        DeviceCombination combination{{}, ExecutionMode::Parallel};
        for (std::size_t i = 0; i < devices.size(); ++i) {
            if ((mask & (std::size_t{1} << i)) != 0) {
                combination.devices.push_back(devices[i]);
            }
        }
        if (combination.devices.size() >= 2) {
            result.push_back(std::move(combination));
        }
    }
    return result;
}

std::vector<DeviceCombination> recommendedCombinations(const std::vector<std::string>& availableDevices) {
    const auto devices = normalizedDevices(availableDevices);
    std::vector<DeviceCombination> result;
    if (contains(devices, "NPU")) {
        result.push_back({{"NPU"}, ExecutionMode::Single});
    }
    if (contains(devices, "NPU") && contains(devices, "GPU")) {
        result.push_back({{"NPU", "GPU"}, ExecutionMode::Hetero});
        result.push_back({{"NPU", "GPU"}, ExecutionMode::Parallel});
    }
    if (contains(devices, "NPU") && contains(devices, "GPU") && contains(devices, "CPU")) {
        result.push_back({{"NPU", "GPU", "CPU"}, ExecutionMode::Hetero});
        result.push_back({{"NPU", "GPU", "CPU"}, ExecutionMode::Parallel});
    }
    return result;
}

std::string toString(ExecutionMode mode) {
    switch (mode) {
    case ExecutionMode::Single: return "single";
    case ExecutionMode::Hetero: return "hetero";
    case ExecutionMode::Parallel: return "parallel";
    }
    throw std::logic_error("Unknown execution mode");
}

}
