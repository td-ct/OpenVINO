#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include <ovwb/model_catalog.hpp>

namespace ovwb {

enum class DependencyScope {
    Portable,
    System,
    Manual
};

enum class InstallAction {
    None,
    Extract,
    Installer,
    OpenPage,
    Winget
};

struct Dependency {
    std::string id;
    std::string displayName;
    std::string version;
    Artifact artifact;
    DependencyScope scope = DependencyScope::Manual;
    InstallAction action = InstallAction::OpenPage;
    std::string landingPage;
    std::string expectedPublisher;
    std::string wingetId;
    std::string detectionType;
    std::filesystem::path detectionPath;
    std::filesystem::path targetPath;
};

std::vector<Dependency> loadDependencyCatalog(const std::filesystem::path& manifestPath);
bool isAllowedOfficialUrl(const std::string& url);
std::string toString(DependencyScope scope);
std::string toString(InstallAction action);

}
