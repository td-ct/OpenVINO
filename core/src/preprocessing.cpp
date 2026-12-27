#include <ovwb/preprocessing.hpp>

#include <stdexcept>

namespace ovwb {

std::vector<float> makeNormalizedNchw(const Image& image, const Preprocessing& preprocessing) {
    const Image cropped = resizeShortestSideAndCenterCrop(
        image, preprocessing.resizeShortestSide, preprocessing.cropWidth, preprocessing.cropHeight);
    const std::size_t plane = static_cast<std::size_t>(cropped.width) * cropped.height;
    std::vector<float> output(plane * 3);
    for (std::size_t channel = 0; channel < 3; ++channel) {
        if (preprocessing.stddev[channel] <= 0) {
            throw std::invalid_argument("Preprocessing standard deviation must be positive");
        }
        for (std::size_t i = 0; i < plane; ++i) {
            const double value = static_cast<double>(cropped.rgb[i * 3 + channel]) / 255.0;
            output[channel * plane + i] = static_cast<float>(
                (value - preprocessing.mean[channel]) / preprocessing.stddev[channel]);
        }
    }
    return output;
}

}
