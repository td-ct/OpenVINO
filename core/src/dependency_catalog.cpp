#include <ovwb/dependency_catalog.hpp>

#include <array>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string_view>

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

DependencyScope parseScope(const std::string& value) {
    if (value == "portable") return DependencyScope::Portable;
    if (value == "system") return DependencyScope::System;
    if (value == "manual") return DependencyScope::Manual;
    throw std::runtime_error("Unknown dependency scope: " + value);
}

InstallAction parseAction(const std::string& value) {
    if (value == "none") return InstallAction::None;
    if (value == "extract") return InstallAction::Extract;
    if (value == "installer") return InstallAction::Installer;
    if (value == "openPage") return InstallAction::OpenPage;
    if (value == "winget") return InstallAction::Winget;
    throw std::runtime_error("Unknown install action: " + value);
}

}

bool isAllowedOfficialUrl(const std::string& url) {
    constexpr std::array<std::string_view, 13> prefixes{
        "https://storage.openvinotoolkit.org/",
        "https://docs.openvino.ai/",
        "https://media.githubusercontent.com/media/onnx/models/",
        "https://raw.githubusercontent.com/onnx/models/",
        "https://raw.githubusercontent.com/openvinotoolkit/",
        "https://github.com/openvinotoolkit/",
        "https://github.com/onnx/models/",
        "https://aka.ms/",
        "https://download.visualstudio.microsoft.com/",
        "https://www.intel.com/",
        "https://intel.com/",
        "https://learn.microsoft.com/",
        "https://www.microsoft.com/"
    };
    if (url.find("..") != std::string::npos || url.find('@') != std::string::npos) {
        return false;
    }
    for (const auto prefix : prefixes) {
        if (url.starts_with(prefix)) {
            return true;
        }
    }
    return false;
}

std::vector<Dependency> loadDependencyCatalog(const std::filesystem::path& manifestPath) {
    const Json root = Json::parse(readText(manifestPath));
    if (root.at("schemaVersion").numberValue() != 1) {
        throw std::runtime_error("Unsupported dependency catalog schema");
    }
    std::vector<Dependency> dependencies;
    for (const auto& item : root.at("dependencies").arrayItems()) {
        Dependency dependency;
        dependency.id = item.at("id").stringValue();
        dependency.displayName = item.at("displayName").stringValue();
        dependency.version = item.at("version").stringValue();
        dependency.scope = parseScope(item.at("scope").stringValue());
        dependency.action = parseAction(item.at("action").stringValue());
        dependency.landingPage = item.at("landingPage").stringValue();
        dependency.expectedPublisher = item.at("expectedPublisher").stringValue();
        dependency.wingetId = item.at("wingetId").stringValue();
        dependency.detectionType = item.at("detectionType").stringValue();
        if (dependency.detectionType != "file" && dependency.detectionType != "registry" &&
            dependency.detectionType != "package" && dependency.detectionType != "device" &&
            dependency.detectionType != "none") {
            throw std::runtime_error("Unknown detection type for " + dependency.id);
        }
        const std::string detection = item.at("detectionPath").stringValue();
        dependency.detectionPath = dependency.detectionType == "file"
            ? (manifestPath.parent_path() / detection).lexically_normal()
            : std::filesystem::path(detection);
        dependency.targetPath = (manifestPath.parent_path() / item.at("targetPath").stringValue()).lexically_normal();
        if (item.at("artifact").isObject()) {
            const auto& artifact = item.at("artifact");
            dependency.artifact.url = artifact.at("url").stringValue();
            dependency.artifact.sha256 = artifact.at("sha256").stringValue();
            dependency.artifact.sizeBytes = static_cast<std::uint64_t>(artifact.at("sizeBytes").numberValue());
        }
        if (!dependency.artifact.url.empty() && !isAllowedOfficialUrl(dependency.artifact.url)) {
            throw std::runtime_error("Dependency URL is not in the official source allowlist: " + dependency.artifact.url);
        }
        if (!dependency.landingPage.empty() && !isAllowedOfficialUrl(dependency.landingPage)) {
            throw std::runtime_error("Landing page is not in the official source allowlist: " + dependency.landingPage);
        }
        if (!dependency.artifact.sha256.empty() && !isSha256(dependency.artifact.sha256)) {
            throw std::runtime_error("Invalid dependency SHA-256 for " + dependency.id);
        }
        if (dependency.scope == DependencyScope::Portable && dependency.artifact.sha256.empty()) {
            throw std::runtime_error("Portable dependencies require a SHA-256: " + dependency.id);
        }
        if (dependency.action == InstallAction::Winget && dependency.wingetId.empty()) {
            throw std::runtime_error("WinGet dependencies require a package id: " + dependency.id);
        }
        if (dependency.action == InstallAction::Installer && dependency.expectedPublisher.empty()) {
            throw std::runtime_error("Installers require an expected publisher: " + dependency.id);
        }
        dependencies.push_back(std::move(dependency));
    }
    return dependencies;
}

std::string toString(DependencyScope scope) {
    switch (scope) {
    case DependencyScope::Portable: return "portable";
    case DependencyScope::System: return "system";
    case DependencyScope::Manual: return "manual";
    }
    throw std::logic_error("Unknown dependency scope");
}

std::string toString(InstallAction action) {
    switch (action) {
    case InstallAction::None: return "none";
    case InstallAction::Extract: return "extract";
    case InstallAction::Installer: return "installer";
    case InstallAction::OpenPage: return "openPage";
    case InstallAction::Winget: return "winget";
    }
    throw std::logic_error("Unknown install action");
}

}
