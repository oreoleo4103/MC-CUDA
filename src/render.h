#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "mesh.h"
#include "world.h"

namespace vox {

struct Camera {
    float x, y, z;
    float yaw, pitch; // radians
    float fovDeg = 70.0f;
};

// Software rasterizer with z-buffer; writes a binary PPM (P6).
void renderFrame(const std::vector<Mesh>& meshes, const Camera& cam,
                 int width, int height, const std::string& outPath);

} // namespace vox
