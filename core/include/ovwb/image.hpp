#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ovwb {

struct Image {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<std::uint8_t> rgb;

    void validate() const;
};

Image resizeShortestSideAndCenterCrop(const Image& source, std::uint32_t shortestSide,
                                      std::uint32_t cropWidth, std::uint32_t cropHeight);
Image bilinearResize(const Image& source, std::uint32_t width, std::uint32_t height);

}
