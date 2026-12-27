#include "platform.hpp"

#define NOMINMAX
#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>

#include <limits>
#include <stdexcept>

namespace ovwb::win {
namespace {

using Microsoft::WRL::ComPtr;

void check(HRESULT result, const char* operation) {
    if (FAILED(result)) {
        throw std::runtime_error(std::string(operation) + " failed with HRESULT " + std::to_string(result));
    }
}

}

Image decodeImageFile(const std::filesystem::path& path) {
    ComPtr<IWICImagingFactory> factory;
    check(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                           IID_PPV_ARGS(factory.GetAddressOf())), "CoCreateInstance(WIC)");
    ComPtr<IWICBitmapDecoder> decoder;
    check(factory->CreateDecoderFromFilename(path.wstring().c_str(), nullptr, GENERIC_READ,
                                             WICDecodeMetadataCacheOnDemand, decoder.GetAddressOf()),
          "WIC CreateDecoderFromFilename");
    ComPtr<IWICBitmapFrameDecode> frame;
    check(decoder->GetFrame(0, frame.GetAddressOf()), "WIC GetFrame");
    ComPtr<IWICFormatConverter> converter;
    check(factory->CreateFormatConverter(converter.GetAddressOf()), "WIC CreateFormatConverter");
    check(converter->Initialize(frame.Get(), GUID_WICPixelFormat24bppRGB, WICBitmapDitherTypeNone,
                                nullptr, 0.0, WICBitmapPaletteTypeCustom), "WIC format conversion");
    UINT width = 0;
    UINT height = 0;
    check(converter->GetSize(&width, &height), "WIC GetSize");
    if (width == 0 || height == 0 || width > std::numeric_limits<UINT>::max() / 3) {
        throw std::runtime_error("Unsupported WIC image dimensions");
    }
    const std::size_t stride = static_cast<std::size_t>(width) * 3;
    const std::size_t size = stride * height;
    if (stride > std::numeric_limits<UINT>::max() || size > std::numeric_limits<UINT>::max()) {
        throw std::runtime_error("WIC image is too large");
    }
    Image image;
    image.width = width;
    image.height = height;
    image.rgb.resize(size);
    check(converter->CopyPixels(nullptr, static_cast<UINT>(stride), static_cast<UINT>(size), image.rgb.data()),
          "WIC CopyPixels");
    return image;
}

}
