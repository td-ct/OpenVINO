#pragma once

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

namespace ovwb {

struct Prediction {
    std::size_t classIndex = 0;
    std::string label;
    double probability = 0.0;
};

std::vector<std::string> loadLabels(const std::filesystem::path& path);
std::vector<double> softmax(const std::vector<float>& logits);
std::vector<Prediction> topK(const std::vector<float>& logits, const std::vector<std::string>& labels,
                             std::size_t count = 5);

}
