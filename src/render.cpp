#include "render.h"
#include "pool.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <cstring>

namespace vox {

static void blockColor(uint8_t b, float ndotl, float out[3]) {
    float r, g, bl;
    switch (b) {
        case GRASS:  r = 0.35f; g = 0.65f; bl = 0.25f; break;
        case DIRT:   r = 0.45f; g = 0.32f; bl = 0.20f; break;
        case STONE:  r = 0.50f; g = 0.50f; bl = 0.52f; break;
        case SAND:   r = 0.85f; g = 0.78f; bl = 0.50f; break;
        case WATER:  r = 0.20f; g = 0.40f; bl = 0.80f; break;
        case SNOW:   r = 0.92f; g = 0.94f; bl = 0.98f; break;
        case WOOD:   r = 0.42f; g = 0.30f; bl = 0.16f; break;
        case LEAVES: r = 0.20f; g = 0.48f; bl = 0.18f; break;
        case BEDROCK:r = 0.15f; g = 0.15f; bl = 0.16f; break;
        default:     r = 0.8f;  g = 0.2f;  bl = 0.8f;  break;
    }
    float shade = 0.35f + 0.65f * std::max(0.0f, ndotl);
    out[0] = std::min(1.0f, r * shade);
    out[1] = std::min(1.0f, g * shade);
    out[2] = std::min(1.0f, bl * shade);
}

void renderFrame(const std::vector<Mesh>& meshes, const Camera& cam,
                 int width, int height, const std::string& outPath) {
    std::vector<float> zbuf(static_cast<size_t>(width) * height, 1e30f);
    std::vector<uint8_t> img(static_cast<size_t>(width) * height * 3, 135); // sky-ish

    const float sy = std::sin(cam.yaw), cy = std::cos(cam.yaw);
    const float sp = std::sin(cam.pitch), cp = std::cos(cam.pitch);
    // Camera basis: forward, right, up.
    float fwd[3] = {-sy * cp, sp, -cy * cp};
    float right[3] = {cy, 0, -sy};
    float up[3] = {sy * sp, cp, cy * sp}; // right x fwd, orthonormal with fwd
    const float tanHalf = std::tan(cam.fovDeg * 0.5f * 3.14159265f / 180.0f);
    const float aspect = static_cast<float>(width) / height;
    const float lx[3] = {0.5f, 0.8f, 0.3f}; // light dir (normalized below)
    float ll = std::sqrt(lx[0]*lx[0] + lx[1]*lx[1] + lx[2]*lx[2]);
    float L[3] = {lx[0]/ll, lx[1]/ll, lx[2]/ll};

    for (const Mesh& m : meshes) {
        const size_t ni = m.indices.size();
        for (size_t t = 0; t < ni; t += 3) {
            float sx[3], sy2[3], sz[3]; // screen coords
            float depth[3];
            float nd[3];
            bool behind = false;
            for (int k = 0; k < 3; ++k) {
                uint32_t vi = m.indices[t + k];
                const float* v = &m.verts[vi * 7];
                float rx = v[0] - cam.x, ry = v[1] - cam.y, rz = v[2] - cam.z;
                float cx = rx * right[0] + ry * right[1] + rz * right[2];
                float cyv = rx * up[0] + ry * up[1] + rz * up[2];
                float cz = rx * fwd[0] + ry * fwd[1] + rz * fwd[2];
                if (k == 0) { nd[0] = v[3]; nd[1] = v[4]; nd[2] = v[5]; }
                if (cz <= 0.05f) { behind = true; break; }
                float inv = 1.0f / cz;
                sx[k] = 0.5f * width + (cx * inv) / (tanHalf * aspect) * (0.5f * width);
                sy2[k] = 0.5f * height - (cyv * inv) / tanHalf * (0.5f * height);
                depth[k] = cz;
            }
            if (behind) continue;
            float ndotl = nd[0]*L[0] + nd[1]*L[1] + nd[2]*L[2];
            uint8_t block = static_cast<uint8_t>(m.verts[m.indices[t] * 7 + 6]);
            float col[3];
            blockColor(block, ndotl, col);
            uint8_t cr = static_cast<uint8_t>(col[0] * 255);
            uint8_t cg = static_cast<uint8_t>(col[1] * 255);
            uint8_t cb = static_cast<uint8_t>(col[2] * 255);

            float minX = std::min({sx[0], sx[1], sx[2]});
            float maxX = std::max({sx[0], sx[1], sx[2]});
            float minY = std::min({sy2[0], sy2[1], sy2[2]});
            float maxY = std::max({sy2[0], sy2[1], sy2[2]});
            int x0 = std::max(0, static_cast<int>(std::floor(minX)));
            int x1 = std::min(width - 1, static_cast<int>(std::ceil(maxX)));
            int y0 = std::max(0, static_cast<int>(std::floor(minY)));
            int y1 = std::min(height - 1, static_cast<int>(std::ceil(maxY)));
            float area = (sx[1]-sx[0])*(sy2[2]-sy2[0]) - (sx[2]-sx[0])*(sy2[1]-sy2[0]);
            if (std::fabs(area) < 1e-6f) continue;
            for (int py = y0; py <= y1; ++py) {
                for (int px = x0; px <= x1; ++px) {
                    float w0 = ((sx[1]-px)*(sy2[2]-py) - (sx[2]-px)*(sy2[1]-py)) / area;
                    float w1 = ((sx[2]-px)*(sy2[0]-py) - (sx[0]-px)*(sy2[2]-py)) / area;
                    float w2 = 1.0f - w0 - w1;
                    if (w0 < 0 || w1 < 0 || w2 < 0) continue;
                    float z = w0 * depth[0] + w1 * depth[1] + w2 * depth[2];
                    size_t idx = static_cast<size_t>(py) * width + px;
                    if (z < zbuf[idx]) {
                        zbuf[idx] = z;
                        img[idx*3] = cr; img[idx*3+1] = cg; img[idx*3+2] = cb;
                    }
                }
            }
        }
    }

    std::ofstream f(outPath, std::ios::binary);
    f << "P6\n" << width << " " << height << "\n255\n";
    f.write(reinterpret_cast<const char*>(img.data()), static_cast<std::streamsize>(img.size()));
}

} // namespace vox
