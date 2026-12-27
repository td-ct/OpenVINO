#include "platform.hpp"
#include "text.hpp"

#define NOMINMAX
#include <windows.h>
#include <dxgi.h>
#include <setupapi.h>
#include <wrl/client.h>

#include <algorithm>
#include <cctype>
#include <map>
#include <tuple>

namespace ovwb::win {
namespace {

using Microsoft::WRL::ComPtr;

std::string trim(const std::string& value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return {};
    }
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

std::string readRegistryString(const wchar_t* subKey, const wchar_t* valueName) {
    wchar_t buffer[256] = {};
    DWORD size = static_cast<DWORD>(sizeof(buffer) - sizeof(wchar_t));
    const LONG status = RegGetValueW(HKEY_LOCAL_MACHINE, subKey, valueName, RRF_RT_REG_SZ, nullptr, buffer, &size);
    if (status != ERROR_SUCCESS) {
        return {};
    }
    return trim(wideToUtf8(buffer));
}

unsigned readRegistryDword(const wchar_t* subKey, const wchar_t* valueName) {
    DWORD value = 0;
    DWORD size = sizeof(value);
    const LONG status = RegGetValueW(HKEY_LOCAL_MACHINE, subKey, valueName, RRF_RT_REG_DWORD, nullptr, &value, &size);
    return status == ERROR_SUCCESS ? value : 0;
}

constexpr const wchar_t* cpuKey = L"HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0";

std::string findCpuName() {
    return readRegistryString(cpuKey, L"ProcessorNameString");
}

void queryCpuTopology(HardwareInfo& info) {
    SYSTEM_INFO systemInfo{};
    GetNativeSystemInfo(&systemInfo);
    info.logicalProcessors = systemInfo.dwNumberOfProcessors;

    DWORD length = 0;
    if (GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &length) ||
        GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
        return;
    }
    std::vector<std::uint8_t> buffer(length);
    auto* entries = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data());
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, entries, &length)) {
        return;
    }
    for (DWORD offset = 0; offset < length;) {
        const auto* entry = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data() + offset);
        if (entry->Relationship == RelationProcessorCore) {
            ++info.physicalCores;
            ++info.efficiencyClasses[entry->Processor.EfficiencyClass];
        }
        offset += entry->Size;
    }
}

const char* cacheTypeName(PROCESSOR_CACHE_TYPE type) {
    switch (type) {
    case CacheUnified:
        return "unified";
    case CacheInstruction:
        return "instruction";
    case CacheData:
        return "data";
    case CacheTrace:
        return "trace";
    default:
        return "unknown";
    }
}

void queryCaches(HardwareInfo& info) {
    DWORD length = 0;
    if (GetLogicalProcessorInformationEx(RelationCache, nullptr, &length) ||
        GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
        return;
    }
    std::vector<std::uint8_t> buffer(length);
    auto* entries = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data());
    if (!GetLogicalProcessorInformationEx(RelationCache, entries, &length)) {
        return;
    }
    std::map<std::tuple<unsigned, std::string, std::uint64_t>, unsigned> counts;
    for (DWORD offset = 0; offset < length;) {
        const auto* entry = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data() + offset);
        if (entry->Relationship == RelationCache) {
            const auto key = std::make_tuple(static_cast<unsigned>(entry->Cache.Level),
                                            std::string(cacheTypeName(entry->Cache.Type)),
                                            static_cast<std::uint64_t>(entry->Cache.CacheSize));
            ++counts[key];
        }
        offset += entry->Size;
    }
    for (const auto& [key, count] : counts) {
        info.caches.push_back(CacheInfo{std::get<0>(key), std::get<1>(key), std::get<2>(key), count});
    }
}

std::vector<GpuInfo> findGpus() {
    std::vector<GpuInfo> gpus;
    ComPtr<IDXGIFactory1> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(factory.GetAddressOf())))) {
        return gpus;
    }
    for (UINT index = 0; ; ++index) {
        ComPtr<IDXGIAdapter1> adapter;
        if (FAILED(factory->EnumAdapters1(index, adapter.GetAddressOf()))) {
            break;
        }
        DXGI_ADAPTER_DESC1 description{};
        if (FAILED(adapter->GetDesc1(&description))) {
            continue;
        }
        const std::string name = wideToUtf8(description.Description);
        if (lowercase(name).find("microsoft basic") != std::string::npos) {
            continue;
        }
        GpuInfo gpu;
        gpu.name = name;
        gpu.vendorId = description.VendorId;
        gpu.deviceId = description.DeviceId;
        gpu.dedicatedVideoMemory = description.DedicatedVideoMemory;
        gpu.sharedSystemMemory = description.SharedSystemMemory;
        gpus.push_back(gpu);
    }
    return gpus;
}

bool isNpuName(const std::string& name) {
    const std::string lower = lowercase(name);
    if (lower.find("ai boost") != std::string::npos) {
        return true;
    }
    // Match "npu" as a whole token only; a substring match would also hit
    // unrelated names like "Microsoft Input Configuration Device".
    std::string token;
    for (const char c : lower) {
        if (std::isalnum(static_cast<unsigned char>(c))) {
            token += c;
        } else {
            if (token == "npu") {
                return true;
            }
            token.clear();
        }
    }
    return token == "npu";
}

std::string firstHardwareId(HDEVINFO devices, SP_DEVINFO_DATA& info) {
    wchar_t buffer[512] = {};
    DWORD size = 0;
    if (!SetupDiGetDeviceRegistryPropertyW(devices, &info, SPDRP_HARDWAREID, nullptr,
                                           reinterpret_cast<PBYTE>(buffer),
                                           static_cast<DWORD>(sizeof(buffer) - 2 * sizeof(wchar_t)), &size) ||
        size == 0) {
        return {};
    }
    // REG_MULTI_SZ: first string ends at the first L'\0'.
    return wideToUtf8(buffer);
}

void queryNpu(HardwareInfo& info) {
    HDEVINFO devices = SetupDiGetClassDevsW(nullptr, nullptr, nullptr, DIGCF_PRESENT | DIGCF_ALLCLASSES);
    if (devices == INVALID_HANDLE_VALUE) {
        return;
    }
    SP_DEVINFO_DATA deviceInfo{};
    deviceInfo.cbSize = sizeof(deviceInfo);
    for (DWORD index = 0; SetupDiEnumDeviceInfo(devices, index, &deviceInfo); ++index) {
        wchar_t buffer[256] = {};
        DWORD size = 0;
        BOOL ok = SetupDiGetDeviceRegistryPropertyW(devices, &deviceInfo, SPDRP_FRIENDLYNAME, nullptr,
                                                    reinterpret_cast<PBYTE>(buffer),
                                                    static_cast<DWORD>(sizeof(buffer) - sizeof(wchar_t)), &size);
        if (!ok || size == 0) {
            ok = SetupDiGetDeviceRegistryPropertyW(devices, &deviceInfo, SPDRP_DEVICEDESC, nullptr,
                                                   reinterpret_cast<PBYTE>(buffer),
                                                   static_cast<DWORD>(sizeof(buffer) - sizeof(wchar_t)), &size);
        }
        if (!ok || size == 0) {
            continue;
        }
        const std::string name = trim(wideToUtf8(buffer));
        if (!isNpuName(name)) {
            continue;
        }
        info.npuNames.push_back(name);
        const std::string hardwareId = firstHardwareId(devices, deviceInfo);
        if (!hardwareId.empty()) {
            info.npuHardwareIds.push_back(hardwareId);
        }
    }
    SetupDiDestroyDeviceInfoList(devices);
}

}

HardwareInfo queryHardwareInfo() {
    HardwareInfo info;
    info.cpuName = findCpuName();
    info.cpuVendor = readRegistryString(cpuKey, L"VendorIdentifier");
    info.approxMHz = readRegistryDword(cpuKey, L"~MHz");
    queryCpuTopology(info);
    queryCaches(info);
    info.gpus = findGpus();
    queryNpu(info);
    return info;
}

}
