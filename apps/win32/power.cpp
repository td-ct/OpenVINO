#include "platform.hpp"
#include "text.hpp"

#include <windows.h>
#include <objbase.h>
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

// Active temporary power boost, shared with the console control handler so
// that Ctrl+C / console close also restores the previous scheme.
std::string g_boostGuid;
bool g_boostActive = false;

BOOL WINAPI powerBoostCtrlHandler(DWORD ctrlType) {
    if (ctrlType == CTRL_C_EVENT || ctrlType == CTRL_BREAK_EVENT || ctrlType == CTRL_CLOSE_EVENT) {
        if (g_boostActive && !g_boostGuid.empty()) {
            setActivePowerSchemeGuid(g_boostGuid);
            g_boostActive = false;
        }
    }
    return FALSE;  // continue with default handling (process termination)
}

}  // namespace

std::string activePowerSchemeGuid() {
    GUID* guid = nullptr;
    if (PowerGetActiveScheme(nullptr, &guid) != ERROR_SUCCESS || guid == nullptr) {
        return "";
    }
    wchar_t buffer[40];
    const int length = StringFromGUID2(*guid, buffer, 40);
    std::string result;
    if (length > 1) {
        result = wideToUtf8(std::wstring(buffer, static_cast<std::size_t>(length - 1)));
    }
    LocalFree(guid);
    return result;
}

bool setActivePowerSchemeGuid(const std::string& guidText) {
    GUID guid{};
    const std::wstring wide = utf8ToWide(guidText);
    if (FAILED(CLSIDFromString(wide.c_str(), &guid))) {
        return false;
    }
    return PowerSetActiveScheme(nullptr, &guid) == ERROR_SUCCESS;
}

std::string activePowerScheme() {
    GUID* guid = nullptr;
    if (PowerGetActiveScheme(nullptr, &guid) != ERROR_SUCCESS || guid == nullptr) {
        return "unknown";
    }
    const std::string name = schemeName(*guid);
    LocalFree(guid);
    return name;
}

std::string powerSource() {
    SYSTEM_POWER_STATUS status{};
    if (!GetSystemPowerStatus(&status)) {
        return "unknown";
    }
    if (status.ACLineStatus == 1) {
        return "AC";
    }
    if (status.ACLineStatus == 0) {
        return "battery";
    }
    return "unknown";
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

bool beginPowerBoost(PowerBoostState& state) {
    state.previousGuid = activePowerSchemeGuid();
    if (state.previousGuid.empty()) {
        return false;
    }
    state.previousName = activePowerScheme();
    if (!setActivePowerScheme("high-performance")) {
        return false;
    }
    g_boostGuid = state.previousGuid;
    g_boostActive = true;
    SetConsoleCtrlHandler(powerBoostCtrlHandler, TRUE);
    return true;
}

void endPowerBoost(const PowerBoostState& state) {
    // Idempotent: restoring the same GUID twice is harmless, and the Ctrl+C
    // handler may already have restored it.
    if (!state.previousGuid.empty()) {
        setActivePowerSchemeGuid(state.previousGuid);
    }
    g_boostActive = false;
    g_boostGuid.clear();
    SetConsoleCtrlHandler(powerBoostCtrlHandler, FALSE);
}

}  // namespace ovwb::win
