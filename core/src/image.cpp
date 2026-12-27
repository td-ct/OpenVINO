#include <ovwb/image.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ovwb {
namespace {

std::size_t checkedPixelCount(std::uint32_t width, std::uint32_t height) {
    const std::size_t w = width;
    const std::size_t h = height;
    if (w == 0 || h == 0 || w > std::numeric_limits<std::size_t>::max() / h / 3) {
        throw std::invalid_argument("Invalid image dimensions");
    }
    return w * h * 3;
}

std::uint8_t toByte(double value) {
    return static_cast<std::uint8_t>(std::clamp<long>(std::lround(value), 0, 255));
}

}

void Image::validate() const {
    if (rgb.size() != checkedPixelCount(width, height)) {
        throw std::invalid_argument("RGB buffer size does not match image dimensions");
    }
}

Image bilinearResize(const Image& source, std::uint32_t width, std::uint32_t height) {
    source.validate();
    Image destination;
    destination.width = width;
    destination.height = height;
    destination.rgb.resize(checkedPixelCount(width, height));
    const double scaleX = static_cast<double>(source.width) / width;
    const double scaleY = static_cast<double>(source.height) / height;
    for (std::uint32_t y = 0; y < height; ++y) {
        const double sourceY = std::clamp((static_cast<double>(y) + 0.5) * scaleY - 0.5,
                                          0.0, static_cast<double>(source.height - 1));
        const auto y0 = static_cast<std::uint32_t>(sourceY);
        const auto y1 = std::min(y0 + 1, source.height - 1);
        const double fy = sourceY - y0;
        for (std::uint32_t x = 0; x < width; ++x) {
            const double sourceX = std::clamp((static_cast<double>(x) + 0.5) * scaleX - 0.5,
                                              0.0, static_cast<double>(source.width - 1));
            const auto x0 = static_cast<std::uint32_t>(sourceX);
            const auto x1 = std::min(x0 + 1, source.width - 1);
            const double fx = sourceX - x0;
            for (std::size_t channel = 0; channel < 3; ++channel) {
                const auto at = [&](std::uint32_t px, std::uint32_t py) {
                    return source.rgb[(static_cast<std::size_t>(py) * source.width + px) * 3 + channel];
                };
                const double top = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * fx;
                const double bottom = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * fx;
                const double value = top + (bottom - top) * fy;
                destination.rgb[(static_cast<std::size_t>(y) * width + x) * 3 + channel] = toByte(value);
            }
        }
    }
    return destination;
}

Image resizeShortestSideAndCenterCrop(const Image& source, std::uint32_t shortestSide,
                                      std::uint32_t cropWidth, std::uint32_t cropHeight) {
    source.validate();
    if (shortestSide == 0 || cropWidth == 0 || cropHeight == 0) {
        throw std::invalid_argument("Resize and crop dimensions must be positive");
    }
    std::uint32_t resizedWidth = 0;
    std::uint32_t resizedHeight = 0;
    if (source.width <= source.height) {
        resizedWidth = shortestSide;
        resizedHeight = static_cast<std::uint32_t>(std::ceil(
            static_cast<double>(source.height) * shortestSide / source.width));
    } else {
        resizedHeight = shortestSide;
        resizedWidth = static_cast<std::uint32_t>(std::ceil(
            static_cast<double>(source.width) * shortestSide / source.height));
    }
    if (resizedWidth < cropWidth || resizedHeight < cropHeight) {
        throw std::invalid_argument("Resize dimensions are smaller than the requested crop");
    }
    const Image resized = bilinearResize(source, resizedWidth, resizedHeight);
    Image cropped;
    cropped.width = cropWidth;
    cropped.height = cropHeight;
    cropped.rgb.resize(checkedPixelCount(cropWidth, cropHeight));
    const std::uint32_t offsetX = (resizedWidth - cropWidth) / 2;
    const std::uint32_t offsetY = (resizedHeight - cropHeight) / 2;
    for (std::uint32_t y = 0; y < cropHeight; ++y) {
        const auto sourceBegin = resized.rgb.begin() +
            (static_cast<std::size_t>(y + offsetY) * resizedWidth + offsetX) * 3;
        const auto destinationBegin = cropped.rgb.begin() + static_cast<std::size_t>(y) * cropWidth * 3;
        std::copy_n(sourceBegin, static_cast<std::size_t>(cropWidth) * 3, destinationBegin);
    }
    return cropped;
}

}
