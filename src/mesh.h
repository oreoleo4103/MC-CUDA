#pragma once
#include <cstdint>
#include <vector>
#include "world.h"

namespace vox {

// Interleaved vertex: px,py,pz, nx,ny,nz, blockId  (7 floats)
struct Mesh {
    std::vector<float> verts;
    std::vector<uint32_t> indices;
    size_t faceCount() const { return indices.size() / 6; }
    size_t vertexCount() const { return verts.size() / 7; }
};

struct FaceDef {
    int normal[3];
    int corners[4][3]; // CCW when viewed from outside the face
};

extern const FaceDef FACES[6];

// True if a face of `block` must be emitted against neighbor `neighbor`.
inline bool faceVisible(uint8_t block, uint8_t neighbor) {
    if (is_opaque(block)) return !is_opaque(neighbor);
    if (block == WATER) return neighbor == AIR; // only render water surface against air
    return false; // leaves: render faces against air/water via neighbor check below
}

// Single-chunk meshing with cross-chunk neighbor lookups. No allocations after reserve.
Mesh meshChunk(const World& w, int cx, int cz);

// Meshes every chunk in `positions` into `out` (same order). Multithreaded.
void meshAllChunks(const World& w, const std::vector<ChunkPos>& positions,
                   std::vector<Mesh>& out, class ThreadPool& pool);

} // namespace vox
