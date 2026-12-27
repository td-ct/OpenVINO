#pragma once

#include <vector>

#include <ovwb/image.hpp>
#include <ovwb/model_catalog.hpp>

namespace ovwb {

std::vector<float> makeNormalizedNchw(const Image& image, const Preprocessing& preprocessing);

}
