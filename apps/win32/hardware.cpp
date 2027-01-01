#include "platform.hpp"
#include "text.hpp"

#define NOMINMAX
#include <windows.h>
#include <dxgi.h>
#include <setupapi.h>
#include <wrl/client.h>

#include <algorithm>
#include <cctype>
#include <intrin.h>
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
            const unsigned role = entry->Processor.EfficiencyClass;
            ++info.efficiencyClasses[role];
            if (role == 0) {
                ++info.performanceCores;
                // Consumer parts are single-group; only group 0 masks are
                // usable with SetProcessAffinityMask here.
                for (WORD index = 0; index < entry->Processor.GroupCount; ++index) {
                    if (entry->Processor.GroupMask[index].Group == 0) {
                        info.performanceCoreMask |= static_cast<std::uint64_t>(entry->Processor.GroupMask[index].Mask);
                    }
                }
            } else {
                ++info.efficiencyCores;
            }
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

void queryCpuIsaFeatures(HardwareInfo& info) {
    // CPUID leaf 7 ISA features. Leaf 7.0 EAX holds the maximum subleaf;
    // subleaf 1 is only queried when the CPU reports it.
    int registers[4] = {0, 0, 0, 0};
    __cpuidex(registers, 7, 0);
    const int maxSubleaf = registers[0];
    info.cpuHybrid = (registers[3] & (1 << 15)) != 0;
    info.avx2 = (registers[1] & (1 << 5)) != 0;
    info.avx512f = (registers[1] & (1 << 16)) != 0;
    info.avx512Vnni = (registers[2] & (1 << 11)) != 0;
    info.amxBf16 = (registers[3] & (1 << 22)) != 0;
    info.amxTile = (registers[3] & (1 << 24)) != 0;
    info.amxInt8 = (registers[3] & (1 << 25)) != 0;
    if (maxSubleaf >= 1) {
        __cpuidex(registers, 7, 1);
        info.avxVnni = (registers[0] & (1 << 4)) != 0;
        info.avx512Bf16 = (registers[0] & (1 << 5)) != 0;
        info.avxVnniInt8 = (registers[3] & (1 << 4)) != 0;
    }
    // XCR0 OS enablement via XGETBV. Executing XGETBV without OSXSAVE raises
    // #UD, so CPUID.1:ECX bit 27 must be checked first. oneDNN performs the
    // same check at runtime before using AVX/AVX-512/AMX kernels.
    __cpuidex(registers, 1, 0);
    if ((registers[2] & (1 << 27)) != 0) {
        const std::uint64_t xcr0 = _xgetbv(0);
        info.osAvx = (xcr0 & 0x6) == 0x6;          // XCR0[2:1]
        info.osAvx512 = (xcr0 & 0xE0) == 0xE0;     // XCR0[7:5]
        info.osAmx = (xcr0 & 0x60000) == 0x60000;  // XCR0[18:17]
    }
}

HardwareInfo queryHardwareInfo() {
    HardwareInfo info;
    info.cpuName = findCpuName();
    info.cpuVendor = readRegistryString(cpuKey, L"VendorIdentifier");
    info.approxMHz = readRegistryDword(cpuKey, L"~MHz");
    queryCpuTopology(info);
    queryCpuIsaFeatures(info);
    queryCaches(info);
    info.gpus = findGpus();
    queryNpu(info);
    return info;
}

std::uint64_t limitProcessAffinityToPerformanceCores() {
    HardwareInfo info;
    queryCpuTopology(info);
    if (info.performanceCoreMask == 0 || info.efficiencyCores == 0) {
        return 0;  // no hybrid topology or no class-0 cores: nothing to restrict
    }
    DWORD_PTR previous = 0;
    DWORD_PTR system = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &previous, &system)) {
        return 0;
    }
    const DWORD_PTR target = previous & static_cast<DWORD_PTR>(info.performanceCoreMask);
    if (target == 0 || target == previous) {
        return 0;
    }
    if (!SetProcessAffinityMask(GetCurrentProcess(), target)) {
        return 0;
    }
    return static_cast<std::uint64_t>(previous);
}

bool restoreProcessAffinity(std::uint64_t previousMask) {
    if (previousMask == 0) {
        return false;
    }
    return SetProcessAffinityMask(GetCurrentProcess(), static_cast<DWORD_PTR>(previousMask)) != 0;
}

void setProcessEnvironment(const std::string& name, const std::string& value) {
    // nullptr value deletes the variable.
    SetEnvironmentVariableA(name.c_str(), value.empty() ? nullptr : value.c_str());
}

}
