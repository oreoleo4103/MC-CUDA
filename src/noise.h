#pragma once
#include <cstdint>
#include <cmath>

#if defined(__CUDACC__)
#define VOX_DUAL __device__ __host__
#else
#define VOX_DUAL
#endif

namespace vox {

VOX_DUAL inline uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU;
    x ^= x >> 16; return x;
}

// Deterministic 3D integer-lattice hash -> [0,1)
VOX_DUAL inline float hash01(int x, int y, int z, uint32_t seed) {
    uint32_t h = seed;
    h ^= hash_u32(static_cast<uint32_t>(x) * 0x8da6b343U);
    h ^= hash_u32(static_cast<uint32_t>(y) * 0xd8163841U + 0x9e3779b9U);
    h ^= hash_u32(static_cast<uint32_t>(z) * 0xcb1ab8fdU + 0x85ebca6bU);
    return static_cast<float>(hash_u32(h) & 0x00FFFFFFU) * (1.0f / 16777216.0f);
}

VOX_DUAL inline float smooth(float t) { return t * t * (3.0f - 2.0f * t); }

// 2D value noise in [0,1]
VOX_DUAL inline float vnoise2(float x, float y, uint32_t seed) {
    int xi = static_cast<int>(std::floor(x));
    int yi = static_cast<int>(std::floor(y));
    float xf = x - xi, yf = y - yi;
    float a = hash01(xi,     yi,     0, seed);
    float b = hash01(xi + 1, yi,     0, seed);
    float c = hash01(xi,     yi + 1, 0, seed);
    float d = hash01(xi + 1, yi + 1, 0, seed);
    float u = smooth(xf), v = smooth(yf);
    return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}

// Fractal Brownian motion, normalized to [0,1]
VOX_DUAL inline float fbm2(float x, float y, int octaves, uint32_t seed) {
    float sum = 0.0f, amp = 0.5f, freq = 1.0f, norm = 0.0f;
    for (int i = 0; i < octaves; ++i) {
        sum += amp * vnoise2(x * freq, y * freq, seed + static_cast<uint32_t>(i) * 1013U);
        norm += amp;
        amp *= 0.5f;
        freq *= 2.0f;
    }
    return sum / norm;
}

} // namespace vox
