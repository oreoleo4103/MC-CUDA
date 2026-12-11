#include "world.h"
#include "noise.h"
#include "pool.h"

namespace vox {

void World::init(int mincx, int mincz, int sx, int sz) {
    minCX = mincx; minCZ = mincz; sizeX = sx; sizeZ = sz;
    chunks.clear();
    chunks.reserve(static_cast<size_t>(sx) * sz);
    for (int z = 0; z < sz; ++z)
        for (int x = 0; x < sx; ++x)
            chunks.emplace(ChunkPos{mincx + x, mincz + z}, Chunk{});
}

Chunk* World::getChunk(int cx, int cz) {
    auto it = chunks.find(ChunkPos{cx, cz});
    return it == chunks.end() ? nullptr : &it->second;
}
const Chunk* World::getChunk(int cx, int cz) const {
    auto it = chunks.find(ChunkPos{cx, cz});
    return it == chunks.end() ? nullptr : &it->second;
}

uint8_t World::getBlock(int x, int y, int z) const {
    if (y < 0) return BEDROCK;
    if (y >= WH) return AIR;
    const Chunk* c = getChunk(x >> 4, z >> 4);
    if (!c) return AIR;
    return c->blocks[idx(localX(x), y, localZ(z))];
}

void World::setBlock(int x, int y, int z, uint8_t b) {
    if (y < 0 || y >= WH) return;
    Chunk* c = getChunk(x >> 4, z >> 4);
    if (!c) return;
    c->blocks[idx(localX(x), y, localZ(z))] = b;
}

static int columnHeight(int wx, int wz, uint32_t seed) {
    float n = fbm2(wx * 0.012f, wz * 0.012f, 4, seed);
    float m = fbm2(wx * 0.05f + 100.0f, wz * 0.05f + 100.0f, 3, seed ^ 0x5bd1e995U);
    float h = 6.0f + n * 70.0f + (m - 0.5f) * 24.0f;
    int ih = static_cast<int>(h);
    if (ih < 2) ih = 2;
    if (ih > WH - 8) ih = WH - 8;
    return ih;
}

void generateTerrain(World& w, uint32_t seed) {
    ThreadPool pool;
    const int total = w.sizeX * w.sizeZ;
    std::vector<ChunkPos> positions;
    positions.reserve(total);
    for (int z = 0; z < w.sizeZ; ++z)
        for (int x = 0; x < w.sizeX; ++x)
            positions.push_back(ChunkPos{w.minCX + x, w.minCZ + z});

    // Pass 1: base terrain, one task per chunk (no cross-chunk writes).
    pool.parallel_for(positions.size(), [&](size_t i) {
        ChunkPos cp = positions[i];
        Chunk& c = w.chunks[cp];
        const int baseX = cp.x * CX, baseZ = cp.z * CZ;
        for (int lz = 0; lz < CZ; ++lz) {
            for (int lx = 0; lx < CX; ++lx) {
                const int wx = baseX + lx, wz = baseZ + lz;
                const int h = columnHeight(wx, wz, seed);
                for (int y = 0; y <= h; ++y) {
                    uint8_t b;
                    if (y == 0) b = BEDROCK;
                    else if (y == h) {
                        if (h <= SEA_LEVEL + 1) b = SAND;
                        else if (h >= 92) b = SNOW;
                        else b = GRASS;
                    } else if (y >= h - 3) b = (h <= SEA_LEVEL + 1) ? SAND : DIRT;
                    else b = STONE;
                    c.blocks[World::idx(lx, y, lz)] = b;
                }
                for (int y = h + 1; y <= SEA_LEVEL; ++y)
                    c.blocks[World::idx(lx, y, lz)] = WATER;
            }
        }
    });

    // Pass 2: trees (may write into neighboring chunks via setBlock).
    pool.parallel_for(positions.size(), [&](size_t i) {
        ChunkPos cp = positions[i];
        const int baseX = cp.x * CX, baseZ = cp.z * CZ;
        for (int lz = 0; lz < CZ; ++lz) {
            for (int lx = 0; lx < CX; ++lx) {
                const int wx = baseX + lx, wz = baseZ + lz;
                const int h = columnHeight(wx, wz, seed);
                if (h <= SEA_LEVEL + 1 || h >= WH - 10) continue;
                if (w.getBlock(wx, h, wz) != GRASS) continue;
                if (hash01(wx, 0, wz, seed ^ 0x27d4eb2fU) > 0.012f) continue;
                const int trunk = 4 + static_cast<int>(hash01(wx, 1, wz, seed) * 3.0f);
                for (int y = h + 1; y <= h + trunk; ++y) w.setBlock(wx, y, wz, WOOD);
                for (int dy = trunk - 2; dy <= trunk + 1; ++dy) {
                    int r = (dy >= trunk) ? 1 : 2;
                    for (int dx = -r; dx <= r; ++dx)
                        for (int dz = -r; dz <= r; ++dz) {
                            if (dx == 0 && dz == 0 && dy <= trunk) continue;
                            if (std::abs(dx) == r && std::abs(dz) == r && hash01(wx + dx, dy, wz + dz, seed ^ 7U) > 0.5f) continue;
                            int x = wx + dx, y = h + dy, z = wz + dz;
                            if (w.getBlock(x, y, z) == AIR) w.setBlock(x, y, z, LEAVES);
                        }
                }
            }
        }
    });
}

} // namespace vox
