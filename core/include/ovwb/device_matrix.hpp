#pragma once

#include <string>
#include <vector>

namespace ovwb {

enum class ExecutionMode {
    Single,
    Hetero,
    Parallel
};

struct DeviceCombination {
    std::vector<std::string> devices;
    ExecutionMode mode = ExecutionMode::Single;

    std::string openVinoDevice() const;
    std::string displayName() const;
    bool operator==(const DeviceCombination& other) const = default;
};

std::vector<DeviceCombination> singleDeviceCombinations(const std::vector<std::string>& availableDevices);
std::vector<DeviceCombination> heteroPermutations(const std::vector<std::string>& availableDevices);
std::vector<DeviceCombination> parallelCombinations(const std::vector<std::string>& availableDevices);
std::vector<DeviceCombination> recommendedCombinations(const std::vector<std::string>& availableDevices);
std::string toString(ExecutionMode mode);

}
