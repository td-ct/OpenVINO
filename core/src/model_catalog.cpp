#include <ovwb/model_catalog.hpp>

#include <fstream>
#include <sstream>
#include <stdexcept>

#include <ovwb/dependency_catalog.hpp>
#include <ovwb/json.hpp>
#include <ovwb/sha256.hpp>

namespace ovwb {
namespace {

std::string readText(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Cannot open manifest: " + path.string());
    }
    std::ostringstream content;
    content << input.rdbuf();
    return content.str();
}

std::uint64_t readSize(const Json& value) {
    const double number = value.numberValue();
    if (number < 0) {
        throw std::runtime_error("Artifact size must not be negative");
    }
    return static_cast<std::uint64_t>(number);
}

std::array<double, 3> readVector3(const Json& value, const std::string& name) {
    const auto& items = value.arrayItems();
    if (items.size() != 3) {
        throw std::runtime_error(name + " must contain three numbers");
    }
    return {items[0].numberValue(), items[1].numberValue(), items[2].numberValue()};
}

ModelTier parseTier(const std::string& value) {
    if (value == "simple") return ModelTier::Simple;
    if (value == "medium") return ModelTier::Medium;
    if (value == "heavy") return ModelTier::Heavy;
    throw std::runtime_error("Unknown model tier: " + value);
}

Artifact parseArtifact(const Json& value) {
    Artifact artifact;
    artifact.url = value.at("url").stringValue();
    artifact.sha256 = value.at("sha256").stringValue();
    artifact.sizeBytes = readSize(value.at("sizeBytes"));
    if (!isAllowedOfficialUrl(artifact.url)) {
        throw std::runtime_error("Model URL is not in the official source allowlist: " + artifact.url);
    }
    if (!isSha256(artifact.sha256)) {
        throw std::runtime_error("Invalid model SHA-256 for " + artifact.url);
    }
    return artifact;
}

Preprocessing parsePreprocessing(const Json& value) {
    Preprocessing preprocessing;
    preprocessing.resizeShortestSide = static_cast<std::uint32_t>(value.at("resizeShortestSide").numberValue());
    preprocessing.cropWidth = static_cast<std::uint32_t>(value.at("cropWidth").numberValue());
    preprocessing.cropHeight = static_cast<std::uint32_t>(value.at("cropHeight").numberValue());
    preprocessing.mean = readVector3(value.at("mean"), "mean");
    preprocessing.stddev = readVector3(value.at("stddev"), "stddev");
    if (preprocessing.resizeShortestSide == 0 || preprocessing.cropWidth == 0 || preprocessing.cropHeight == 0) {
        throw std::runtime_error("Preprocessing dimensions must be positive");
    }
    for (const double stddev : preprocessing.stddev) {
        if (stddev <= 0) {
            throw std::runtime_error("Preprocessing standard deviations must be positive");
        }
    }
    return preprocessing;
}

}

std::vector<ModelDescriptor> loadModelCatalog(const std::filesystem::path& manifestPath) {
    const Json root = Json::parse(readText(manifestPath));
    if (root.at("schemaVersion").numberValue() != 1) {
        throw std::runtime_error("Unsupported model catalog schema");
    }
    std::vector<ModelDescriptor> models;
    for (const auto& item : root.at("models").arrayItems()) {
        ModelDescriptor model;
        model.id = item.at("id").stringValue();
        model.displayName = item.at("displayName").stringValue();
        model.tier = parseTier(item.at("tier").stringValue());
        model.task = item.at("task").stringValue();
        if (model.task != "classification") {
            throw std::runtime_error("Unsupported model task: " + model.task);
        }
        if (item.contains("gflops")) {
            model.gflops = item.at("gflops").numberValue();
            if (model.gflops < 0) {
                throw std::runtime_error("Model GFLOPs must not be negative: " + model.id);
            }
        }
        model.artifact = parseArtifact(item.at("artifact"));
        model.preprocessing = parsePreprocessing(item.at("preprocessing"));
        model.localPath = (manifestPath.parent_path() / item.at("localPath").stringValue()).lexically_normal();
        model.labelsPath = (manifestPath.parent_path() / item.at("labelsPath").stringValue()).lexically_normal();
        if (model.id.empty() || model.localPath.empty() || model.labelsPath.empty()) {
            throw std::runtime_error("Model id and paths must not be empty");
        }
        models.push_back(std::move(model));
    }
    return models;
}

const ModelDescriptor& findModel(const std::vector<ModelDescriptor>& models, const std::string& id) {
    for (const auto& model : models) {
        if (model.id == id) {
            return model;
        }
    }
    throw std::out_of_range("Unknown model: " + id);
}

std::string toString(ModelTier tier) {
    switch (tier) {
    case ModelTier::Simple: return "simple";
    case ModelTier::Medium: return "medium";
    case ModelTier::Heavy: return "heavy";
    }
    throw std::logic_error("Unknown model tier");
}

}
