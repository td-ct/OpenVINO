#include <ovwb/npu_strategy.hpp>

#include <ovwb/json.hpp>

#include <cmath>
#include <stdexcept>
#include <utility>

namespace ovwb {
namespace {

std::string asciiLower(std::string value) {
    for (auto& c : value) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return value;
}

std::int64_t jsonInteger(const Json& value, const std::string& description) {
    if (!value.isNumber()) {
        throw std::runtime_error("NPU strategy " + description + " must be a number");
    }
    const double number = value.numberValue();
    // 2^63 is exactly representable as double; INT64_MAX is not. Using the
    // exclusive upper bound avoids an out-of-range cast at exactly 2^63.
    constexpr double int64UpperBound = 9223372036854775808.0;
    if (!std::isfinite(number) || number < -int64UpperBound || number >= int64UpperBound) {
        throw std::runtime_error("NPU strategy " + description + " is outside the integer range");
    }
    const auto integer = static_cast<std::int64_t>(number);
    if (static_cast<double>(integer) != number) {
        throw std::runtime_error("NPU strategy " + description + " must be an integer");
    }
    return integer;
}

bool isMatMulNce(const std::string& name, const Json& value) {
    if (asciiLower(name).find("matmul") == std::string::npos || !value.isObject()) {
        return false;
    }
    const auto& operation = value.objectItems();
    if (!operation.contains("layerType") || !operation.at("layerType").isString() ||
        operation.at("layerType").stringValue() != "VPU.NCE.Convolution") {
        return false;
    }
    if (!operation.contains("tilingStrategy") || !operation.at("tilingStrategy").isObject()) {
        throw std::runtime_error("MatMul strategy has no tilingStrategy object: " + name);
    }
    return true;
}

std::int64_t readMatMulC(const Json& value, const std::string& name) {
    const auto& operation = value.objectItems();
    const auto& tiling = operation.at("tilingStrategy").objectItems();
    if (!tiling.contains("C")) {
        throw std::runtime_error("MatMul tilingStrategy has no C value: " + name);
    }
    const std::int64_t oldC = jsonInteger(tiling.at("C"), "C value for " + name);
    if (oldC <= 0 || !isValidNpuStrategyC(oldC)) {
        throw std::runtime_error("MatMul baseline C must be a positive power of two: " + name);
    }
    return oldC;
}

struct MatMulOrder {
    std::string name;
    bool hasIndex = false;
    std::uint64_t index = 0;
};

MatMulOrder matMulOrder(const std::string& name) {
    MatMulOrder order{name};
    const std::string lower = asciiLower(name);
    const auto marker = lower.find("matmul_");
    if (marker == std::string::npos) {
        return order;
    }
    const std::size_t begin = marker + 7;
    std::size_t end = begin;
    while (end < lower.size() && lower[end] >= '0' && lower[end] <= '9') {
        ++end;
    }
    if (end == begin) {
        return order;
    }
    try {
        std::size_t consumed = 0;
        const auto index = std::stoull(lower.substr(begin, end - begin), &consumed);
        if (consumed == end - begin) {
            order.hasIndex = true;
            order.index = index;
        }
    } catch (const std::exception&) {
        // An overflowing or otherwise invalid index uses the name fallback.
    }
    return order;
}

bool matMulOrderLess(const MatMulOrder& left, const MatMulOrder& right) {
    if (left.hasIndex != right.hasIndex) {
        return left.hasIndex;
    }
    if (left.hasIndex && left.index != right.index) {
        return left.index < right.index;
    }
    return left.name < right.name;
}

}  // namespace

bool isValidNpuStrategyC(std::int64_t value) {
    return value == -1 ||
           (value > 0 && value <= 1024 && (value & (value - 1)) == 0);
}

NpuStrategyCUpdate updateNpuStrategyC(const std::string& strategyJson, std::int64_t targetC) {
    if (targetC == -1 || !isValidNpuStrategyC(targetC)) {
        throw std::invalid_argument("NPU strategy C must be a positive power of two up to 1024");
    }
    const auto parsed = Json::parse(strategyJson);
    if (!parsed.isObject()) {
        throw std::invalid_argument("NPU strategy JSON must contain an object");
    }

    auto root = parsed.objectItems();
    NpuStrategyCUpdate update;
    MatMulOrder baselineOrder;
    bool haveBaseline = false;
    for (const auto& [name, value] : root) {
        if (!isMatMulNce(name, value)) {
            continue;
        }
        const std::int64_t oldC = readMatMulC(value, name);
        const auto order = matMulOrder(name);
        if (!haveBaseline || matMulOrderLess(order, baselineOrder)) {
            baselineOrder = order;
            update.baselineC = oldC;
            haveBaseline = true;
        }
        ++update.modifiedOperations;
    }
    if (!haveBaseline) {
        throw std::runtime_error("NPU strategy JSON contains no MatMul NCE.Convolution C tiling");
    }

    for (auto& [name, value] : root) {
        if (!isMatMulNce(name, value)) {
            continue;
        }
        const std::int64_t oldC = readMatMulC(value, name);
        // Both factors are positive powers of two no greater than 1024, so
        // their product fits int64. Reject fractions instead of rounding them.
        const std::int64_t numerator = oldC * targetC;
        if (numerator % update.baselineC != 0) {
            throw std::runtime_error("Scaled MatMul C is not an exact integer: " + name);
        }
        const std::int64_t newC = numerator / update.baselineC;
        if (newC <= 0 || !isValidNpuStrategyC(newC)) {
            throw std::runtime_error("Scaled MatMul C is not a supported power of two: " + name);
        }
        auto operation = value.objectItems();
        auto tiling = operation.at("tilingStrategy").objectItems();
        tiling["C"] = Json(static_cast<double>(newC));
        operation["tilingStrategy"] = Json(std::move(tiling));
        value = Json(std::move(operation));
    }
    update.json = Json(std::move(root)).dump();
    return update;
}

}  // namespace ovwb
