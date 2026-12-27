#include "platform.hpp"

#include <windows.h>
#include <powrprof.h>

namespace ovwb::win {
namespace {

// Well-known power scheme GUIDs (visible in `powercfg /list`).
const GUID kHighPerformanceGuid{0x8c5e7fda, 0xe8bf, 0x4a96, {0x9a, 0x85, 0xa6, 0xe2, 0x3a, 0x8c, 0x63, 0x5c}};
const GUID kBalancedGuid{0x381b4222, 0xf694, 0x41f0, {0x96, 0x85, 0xff, 0x5b, 0xb2, 0x60, 0xdf, 0x2e}};
const GUID kPowerSaverGuid{0xa1841308, 0x3541, 0x4fab, {0xbc, 0x81, 0xf7, 0x15, 0x56, 0xf2, 0x0b, 0x4a}};

std::string schemeName(const GUID& guid) {
    if (IsEqualGUID(guid, kHighPerformanceGuid)) return "High performance";
    if (IsEqualGUID(guid, kBalancedGuid)) return "Balanced";
    if (IsEqualGUID(guid, kPowerSaverGuid)) return "Power saver";
    return "Custom";
}

}  // namespace

std::string activePowerScheme() {
    GUID* guid = nullptr;
    if (PowerGetActiveScheme(nullptr, &guid) != ERROR_SUCCESS || guid == nullptr) {
        return "unknown";
    }
    const std::string name = schemeName(*guid);
    LocalFree(guid);
    return name;
}

bool setActivePowerScheme(const std::string& scheme) {
    const GUID* guid = nullptr;
    if (scheme == "high-performance" || scheme == "hoechstleistung") {
        guid = &kHighPerformanceGuid;
    } else if (scheme == "balanced" || scheme == "ausbalanciert") {
        guid = &kBalancedGuid;
    } else if (scheme == "power-saver" || scheme == "energiesparmodus") {
        guid = &kPowerSaverGuid;
    } else {
        return false;
    }
    return PowerSetActiveScheme(nullptr, guid) == ERROR_SUCCESS;
}

}  // namespace ovwb::win
