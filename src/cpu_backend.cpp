#include "cpu_backend.h"
#include "agents.h"

namespace vox {

IBackend* makeCpuBackend(ThreadPool& pool) { return new CpuBackend(pool); }

void CpuBackend::generateTerrain(World& w, uint32_t seed) {
    vox::generateTerrain(w, seed);
}

void CpuBackend::meshAll(const World& w, const std::vector<ChunkPos>& positions,
                         std::vector<Mesh>& out) {
    meshAllChunks(w, positions, out, pool_);
}

void CpuBackend::raycastBatch(const World& w, const float* origins, const float* dirs,
                              size_t rayCount, float maxDist,
                              uint8_t* hitBlock, float* hitDist) {
    pool_.parallel_for(rayCount, [&](size_t i) {
        hitBlock[i] = raycast(w, origins[i * 3], origins[i * 3 + 1], origins[i * 3 + 2],
                              dirs[i * 3], dirs[i * 3 + 1], dirs[i * 3 + 2],
                              maxDist, hitDist ? &hitDist[i] : nullptr);
    });
}

} // namespace vox
