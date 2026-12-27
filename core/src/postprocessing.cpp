#include <ovwb/postprocessing.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>
#include <stdexcept>

namespace ovwb {
namespace {

std::string trim(std::string value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return {};
    }
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

}

std::vector<std::string> loadLabels(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Cannot open labels: " + path.string());
    }
    std::vector<std::string> labels;
    std::string line;
    while (std::getline(input, line)) {
        line = trim(line);
        if (line.empty()) {
            throw std::runtime_error("Empty label line in " + path.string());
        }
        const auto space = line.find(' ');
        std::string label = space == std::string::npos ? line : trim(line.substr(space + 1));
        const auto comma = label.find(',');
        if (comma != std::string::npos) {
            label = trim(label.substr(0, comma));
        }
        labels.push_back(label);
    }
    if (labels.empty()) {
        throw std::runtime_error("Label file is empty: " + path.string());
    }
    return labels;
}

std::vector<double> softmax(const std::vector<float>& logits) {
    if (logits.empty()) {
        return {};
    }
    const auto maximum = *std::max_element(logits.begin(), logits.end());
    if (!std::isfinite(maximum)) {
        throw std::runtime_error("Cannot apply softmax to non-finite logits");
    }
    std::vector<double> probabilities(logits.size());
    double sum = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (!std::isfinite(logits[i])) {
            throw std::runtime_error("Cannot apply softmax to non-finite logits");
        }
        probabilities[i] = std::exp(static_cast<double>(logits[i]) - maximum);
        sum += probabilities[i];
    }
    for (auto& probability : probabilities) {
        probability /= sum;
    }
    return probabilities;
}

std::vector<Prediction> topK(const std::vector<float>& logits, const std::vector<std::string>& labels,
                             std::size_t count) {
    if (!labels.empty() && labels.size() != logits.size()) {
        throw std::invalid_argument("Label count does not match model output");
    }
    const auto probabilities = softmax(logits);
    std::vector<std::size_t> indices(logits.size());
    std::iota(indices.begin(), indices.end(), 0);
    std::sort(indices.begin(), indices.end(), [&](std::size_t left, std::size_t right) {
        if (probabilities[left] != probabilities[right]) {
            return probabilities[left] > probabilities[right];
        }
        return left < right;
    });
    std::vector<Prediction> result;
    const std::size_t outputCount = std::min(count, indices.size());
    for (std::size_t i = 0; i < outputCount; ++i) {
        const auto index = indices[i];
        result.push_back({index,
                          labels.empty() ? "class_" + std::to_string(index) : labels[index],
                          probabilities[index]});
    }
    return result;
}

}
