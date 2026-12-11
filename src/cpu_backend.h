#pragma once
#include "backend.h"

namespace vox {

class CpuBackend : public IBackend {
public:
    explicit CpuBackend(ThreadPool& pool) : pool_(pool) {}
    std::string name() const override { return "cpu-mt"; }
    void generateTerrain(World& w, uint32_t seed) override;
    void meshAll(const World& w, const std::vector<ChunkPos>& positions,
                 std::vector<Mesh>& out) override;
    void raycastBatch(const World& w, const float* origins, const float* dirs,
                      size_t rayCount, float maxDist,
                      uint8_t* hitBlock, float* hitDist) override;
private:
    ThreadPool& pool_;
};

} // namespace vox
