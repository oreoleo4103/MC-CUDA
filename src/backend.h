#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "world.h"
#include "mesh.h"
#include "pool.h"

namespace vox {

// Compute backend: terrain generation, meshing, and agent raycasts.
// CPU implementation is always available; CUDA implementation is compiled in
// when a CUDA toolkit is present (VOXEL_WITH_CUDA).
class IBackend {
public:
    virtual ~IBackend() = default;
    virtual std::string name() const = 0;
    virtual void generateTerrain(World& w, uint32_t seed) = 0;
    virtual void meshAll(const World& w, const std::vector<ChunkPos>& positions,
                         std::vector<Mesh>& out) = 0;
    // One DDA raycast per ray. dirs must be normalized; returns hit block per ray
    // and optionally the distance (may be null).
    virtual void raycastBatch(const World& w,
                              const float* origins, const float* dirs,
                              size_t rayCount, float maxDist,
                              uint8_t* hitBlock, float* hitDist) = 0;
};

IBackend* makeCpuBackend(ThreadPool& pool);
#ifdef VOXEL_WITH_CUDA
IBackend* makeCudaBackend();
bool cudaDeviceAvailable();
#else
inline bool cudaDeviceAvailable() { return false; }
#endif

} // namespace vox
