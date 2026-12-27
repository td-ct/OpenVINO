#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace ovwb {

enum class ModelTier {
    Simple,
    Medium,
    Heavy
};

struct Artifact {
    std::string url;
    std::string sha256;
    std::uint64_t sizeBytes = 0;
};

struct Preprocessing {
    std::uint32_t resizeShortestSide = 256;
    std::uint32_t cropWidth = 224;
    std::uint32_t cropHeight = 224;
    std::array<double, 3> mean{0.485, 0.456, 0.406};
    std::array<double, 3> stddev{0.229, 0.224, 0.225};
};

struct ModelDescriptor {
    std::string id;
    std::string displayName;
    ModelTier tier = ModelTier::Simple;
    std::string task;
    // Approximate compute cost per inference in GFLOPs (2 FLOPs per MAC, 224x224 input).
    // 0 means unknown; used to report achieved TOPS next to the measured throughput.
    double gflops = 0.0;
    Artifact artifact;
    Preprocessing preprocessing;
    std::filesystem::path localPath;
    std::filesystem::path labelsPath;
};

std::vector<ModelDescriptor> loadModelCatalog(const std::filesystem::path& manifestPath);
const ModelDescriptor& findModel(const std::vector<ModelDescriptor>& models, const std::string& id);
std::string toString(ModelTier tier);

}
