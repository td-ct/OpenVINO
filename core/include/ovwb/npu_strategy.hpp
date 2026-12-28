#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace ovwb {

struct NpuStrategyCUpdate {
    std::string json;
    std::int64_t baselineC = 0;
    std::size_t modifiedOperations = 0;
};

// -1 disables strategy overrides. Positive values must be powers of two.
bool isValidNpuStrategyC(std::int64_t value);

// Sets the temporal C tiling of the lowest numeric matmul_<index> operation
// to targetC and scales the other MatMul C values by the same exact ratio.
// Names without a numeric index use a deterministic lexical fallback.
// Multi-cluster strategies are preserved.
NpuStrategyCUpdate updateNpuStrategyC(const std::string& strategyJson, std::int64_t targetC);

}  // namespace ovwb
