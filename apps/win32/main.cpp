#include "app.hpp"
#include "text.hpp"

#include <windows.h>

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int wmain(int argc, wchar_t** argv) {
    SetConsoleCP(CP_UTF8);
    SetConsoleOutputCP(CP_UTF8);
    const HRESULT comResult = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    if (FAILED(comResult) && comResult != RPC_E_CHANGED_MODE) {
        std::cerr << "COM initialization failed\n";
        return 1;
    }
    int result = 1;
    try {
        std::vector<std::string> arguments;
        for (int i = 1; i < argc; ++i) {
            arguments.push_back(ovwb::win::wideToUtf8(argv[i]));
        }
        result = ovwb::runApplication(arguments);
    } catch (const std::exception& error) {
        std::cerr << "Fatal error: " << error.what() << '\n';
    }
    if (SUCCEEDED(comResult)) {
        CoUninitialize();
    }
    return result;
}
