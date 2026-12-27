#include "platform.hpp"

#include <windows.h>
#include <commdlg.h>

#include <array>

namespace ovwb::win {

std::optional<std::filesystem::path> chooseImageFile() {
    std::array<wchar_t, 32768> file{};
    OPENFILENAMEW dialog{};
    dialog.lStructSize = sizeof(dialog);
    dialog.lpstrFilter = L"Bilder\0*.jpg;*.jpeg;*.png;*.bmp\0Alle Dateien\0*.*\0\0";
    dialog.lpstrFile = file.data();
    dialog.nMaxFile = static_cast<DWORD>(file.size());
    dialog.lpstrTitle = L"Bild für den Benchmark auswählen";
    dialog.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (!GetOpenFileNameW(&dialog)) {
        return std::nullopt;
    }
    return std::filesystem::path(file.data());
}

}
