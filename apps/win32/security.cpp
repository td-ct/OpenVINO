#include "platform.hpp"

#include <windows.h>
#include <wintrust.h>
#include <wincrypt.h>

#include <algorithm>
#include <cctype>
#include <string>
#include <vector>

namespace ovwb::win {
namespace {

struct StoreHandle {
    HCERTSTORE value = nullptr;
    ~StoreHandle() { if (value) CertCloseStore(value, 0); }
};

struct MessageHandle {
    HCRYPTMSG value = nullptr;
    ~MessageHandle() { if (value) CryptMsgClose(value); }
};

struct CertificateHandle {
    PCCERT_CONTEXT value = nullptr;
    ~CertificateHandle() { if (value) CertFreeCertificateContext(value); }
};

std::string wideToUtf8(const std::wstring& value) {
    if (value.empty()) {
        return {};
    }
    const int size = WideCharToMultiByte(CP_UTF8, 0, value.data(), static_cast<int>(value.size()),
                                         nullptr, 0, nullptr, nullptr);
    std::string output(static_cast<std::size_t>(size), '\0');
    WideCharToMultiByte(CP_UTF8, 0, value.data(), static_cast<int>(value.size()),
                        output.data(), size, nullptr, nullptr);
    return output;
}

std::string lowercase(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

}

bool verifyAuthenticode(const std::filesystem::path& path, const std::string& expectedPublisher,
                        std::string& actualSubject) {
    actualSubject.clear();
    const std::wstring widePath = path.wstring();
    WINTRUST_FILE_INFO fileInfo{};
    fileInfo.cbStruct = sizeof(fileInfo);
    fileInfo.pcwszFilePath = widePath.c_str();
    WINTRUST_DATA trustData{};
    trustData.cbStruct = sizeof(trustData);
    trustData.dwUIChoice = WTD_UI_NONE;
    trustData.fdwRevocationChecks = WTD_REVOKE_NONE;
    trustData.dwUnionChoice = WTD_CHOICE_FILE;
    trustData.pFile = &fileInfo;
    trustData.dwStateAction = WTD_STATEACTION_VERIFY;
    GUID action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    const LONG status = WinVerifyTrust(reinterpret_cast<HWND>(INVALID_HANDLE_VALUE), &action, &trustData);
    trustData.dwStateAction = WTD_STATEACTION_CLOSE;
    WinVerifyTrust(reinterpret_cast<HWND>(INVALID_HANDLE_VALUE), &action, &trustData);
    if (status != ERROR_SUCCESS) {
        return false;
    }
    StoreHandle store;
    MessageHandle message;
    if (!CryptQueryObject(CERT_QUERY_OBJECT_FILE, widePath.c_str(),
                          CERT_QUERY_CONTENT_FLAG_PKCS7_SIGNED_EMBED, CERT_QUERY_FORMAT_FLAG_BINARY,
                          0, nullptr, nullptr, nullptr, &store.value, &message.value, nullptr)) {
        return false;
    }
    DWORD certificateInfoSize = 0;
    if (!CryptMsgGetParam(message.value, CMSG_SIGNER_CERT_INFO_PARAM, 0, nullptr, &certificateInfoSize) ||
        certificateInfoSize == 0) {
        return false;
    }
    std::vector<std::uint8_t> certificateInfoBuffer(certificateInfoSize);
    if (!CryptMsgGetParam(message.value, CMSG_SIGNER_CERT_INFO_PARAM, 0,
                          certificateInfoBuffer.data(), &certificateInfoSize)) {
        return false;
    }
    const auto* certificateInfo = reinterpret_cast<const CERT_INFO*>(certificateInfoBuffer.data());
    CertificateHandle certificate;
    certificate.value = CertFindCertificateInStore(store.value, X509_ASN_ENCODING | PKCS_7_ASN_ENCODING,
                                                   0, CERT_FIND_SUBJECT_CERT,
                                                   const_cast<CERT_INFO*>(certificateInfo), nullptr);
    if (!certificate.value) {
        return false;
    }
    const DWORD subjectLength = CertGetNameString(certificate.value, CERT_NAME_SIMPLE_DISPLAY_TYPE,
                                                  0, nullptr, nullptr, 0);
    if (subjectLength <= 1) {
        return false;
    }
    std::wstring subject(subjectLength, L'\0');
    CertGetNameString(certificate.value, CERT_NAME_SIMPLE_DISPLAY_TYPE, 0, nullptr, subject.data(), subjectLength);
    if (!subject.empty() && subject.back() == L'\0') {
        subject.pop_back();
    }
    actualSubject = wideToUtf8(subject);
    return lowercase(actualSubject).find(lowercase(expectedPublisher)) != std::string::npos;
}

}
