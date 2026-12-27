#include <ovwb/results.hpp>

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>

namespace ovwb {
namespace {

std::string jsonEscape(const std::string& value) {
    std::string output;
    for (const unsigned char c : value) {
        switch (c) {
        case '"': output += "\\\""; break;
        case '\\': output += "\\\\"; break;
        case '\b': output += "\\b"; break;
        case '\f': output += "\\f"; break;
        case '\n': output += "\\n"; break;
        case '\r': output += "\\r"; break;
        case '\t': output += "\\t"; break;
        default:
            if (c < 0x20) {
                constexpr char hex[] = "0123456789abcdef";
                output += "\\u00";
                output.push_back(hex[c >> 4]);
                output.push_back(hex[c & 0x0F]);
            } else {
                output.push_back(static_cast<char>(c));
            }
        }
    }
    return output;
}

std::string csvEscape(const std::string& value) {
    std::string output = "\"";
    for (const char c : value) {
        if (c == '"') {
            output += "\"\"";
        } else {
            output.push_back(c);
        }
    }
    output += '"';
    return output;
}

std::string deviceList(const DeviceCombination& combination) {
    std::string output;
    for (const auto& device : combination.devices) {
        if (!output.empty()) {
            output += '+';
        }
        output += device;
    }
    return output;
}

std::ofstream openOutput(const std::filesystem::path& path) {
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("Cannot write results: " + path.string());
    }
    return output;
}

}

void writeResultsJson(const std::filesystem::path& path, const std::vector<BenchmarkResult>& results,
                      const std::string& openVinoVersion, const std::string& imagePath) {
    auto output = openOutput(path);
    output << std::setprecision(17);
    output << "{\n";
    output << "  \"schemaVersion\": 1,\n";
    output << "  \"openVinoVersion\": \"" << jsonEscape(openVinoVersion) << "\",\n";
    output << "  \"imagePath\": \"" << jsonEscape(imagePath) << "\",\n";
    output << "  \"results\": [\n";
    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto& result = results[i];
        output << "    {\n";
        output << "      \"modelId\": \"" << jsonEscape(result.modelId) << "\",\n";
        output << "      \"mode\": \"" << toString(result.combination.mode) << "\",\n";
        output << "      \"devices\": \"" << jsonEscape(deviceList(result.combination)) << "\",\n";
        output << "      \"openVinoDevice\": \"";
        if (result.combination.mode != ExecutionMode::Parallel) {
            output << jsonEscape(result.combination.openVinoDevice());
        }
        output << "\",\n";
        output << "      \"success\": " << (result.success ? "true" : "false") << ",\n";
        output << "      \"error\": \"" << jsonEscape(result.error) << "\",\n";
        output << "      \"compileMs\": " << result.compileMs << ",\n";
        output << "      \"wallMs\": " << result.wallMs << ",\n";
        output << "      \"throughputFps\": " << result.throughputFps << ",\n";
        output << "      \"achievedTops\": " << result.achievedTops << ",\n";
        output << "      \"completedIterations\": " << result.completedIterations << ",\n";
        output << "      \"latency\": {\"meanMs\": " << result.latency.meanMs
               << ", \"medianMs\": " << result.latency.medianMs
               << ", \"p95Ms\": " << result.latency.p95Ms
               << ", \"p99Ms\": " << result.latency.p99Ms
               << ", \"minMs\": " << result.latency.minMs
               << ", \"maxMs\": " << result.latency.maxMs << "},\n";
        output << "      \"predictions\": [";
        for (std::size_t p = 0; p < result.predictions.size(); ++p) {
            if (p != 0) output << ", ";
            const auto& prediction = result.predictions[p];
            output << "{\"classIndex\": " << prediction.classIndex
                   << ", \"label\": \"" << jsonEscape(prediction.label)
                   << "\", \"probability\": " << prediction.probability << "}";
        }
        output << "]\n";
        output << "    }" << (i + 1 == results.size() ? "\n" : ",\n");
    }
    output << "  ]\n";
    output << "}\n";
}

void writeResultsCsv(const std::filesystem::path& path, const std::vector<BenchmarkResult>& results) {
    auto output = openOutput(path);
    output << std::setprecision(10);
    output << "modelId,mode,devices,openVinoDevice,success,error,compileMs,wallMs,throughputFps,"
              "achievedTops,completedIterations,meanMs,medianMs,p95Ms,p99Ms,minMs,maxMs,top1Label,top1Probability\n";
    for (const auto& result : results) {
        const std::string openVinoDevice = result.combination.mode == ExecutionMode::Parallel
            ? "" : result.combination.openVinoDevice();
        const std::string top1Label = result.predictions.empty() ? "" : result.predictions.front().label;
        const double top1Probability = result.predictions.empty() ? 0.0 : result.predictions.front().probability;
        output << csvEscape(result.modelId) << ','
               << csvEscape(toString(result.combination.mode)) << ','
               << csvEscape(deviceList(result.combination)) << ','
               << csvEscape(openVinoDevice) << ','
               << (result.success ? "true" : "false") << ','
               << csvEscape(result.error) << ','
               << result.compileMs << ','
               << result.wallMs << ','
               << result.throughputFps << ','
               << result.achievedTops << ','
               << result.completedIterations << ','
               << result.latency.meanMs << ','
               << result.latency.medianMs << ','
               << result.latency.p95Ms << ','
               << result.latency.p99Ms << ','
               << result.latency.minMs << ','
               << result.latency.maxMs << ','
               << csvEscape(top1Label) << ','
               << top1Probability << '\n';
    }
}

}
