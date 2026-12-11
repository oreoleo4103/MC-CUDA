#pragma once
#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace vox {

enum Block : uint8_t {
    AIR = 0, GRASS = 1, DIRT = 2, STONE = 3, SAND = 4,
    WATER = 5, SNOW = 6, WOOD = 7, LEAVES = 8, BEDROCK = 9
};

inline bool is_opaque(uint8_t b) {
    return b != AIR && b != WATER && b != LEAVES;
}

inline bool is_solid(uint8_t b) { return b != AIR && b != WATER; }

constexpr int CX = 16;          // chunk size in x
constexpr int CZ = 16;          // chunk size in z
constexpr int WH = 128;         // world height
constexpr int CHUNK_VOLUME = CX * CZ * WH;
constexpr int SEA_LEVEL = 30;

struct ChunkPos {
    int x, z;
    bool operator==(const ChunkPos& o) const { return x == o.x && z == o.z; }
};
struct ChunkPosHash {
    size_t operator()(const ChunkPos& p) const {
        return static_cast<size_t>(static_cast<uint32_t>(p.x)) * 0x9E3779B1u ^
               static_cast<size_t>(static_cast<uint32_t>(p.z)) * 0x85EBCA6Bu;
    }
};

struct Chunk {
    std::array<uint8_t, CHUNK_VOLUME> blocks{};
};

// Flat uint8 block storage keeps chunks cache-friendly and meshing branch-predictable.
class World {
public:
    std::unordered_map<ChunkPos, Chunk, ChunkPosHash> chunks;
    int minCX = 0, minCZ = 0, sizeX = 0, sizeZ = 0; // chunks span [min, min+size)

    void init(int mincx, int mincz, int sx, int sz);
    Chunk* getChunk(int cx, int cz);
    const Chunk* getChunk(int cx, int cz) const;

    // World-space accessors. y<0 is solid bedrock, y>=WH is air, missing chunks are air.
    uint8_t getBlock(int x, int y, int z) const;
    void setBlock(int x, int y, int z, uint8_t b);

    static constexpr int idx(int x, int y, int z) { return x + CX * (z + CZ * y); }
    static constexpr int localX(int worldX) { return worldX & (CX - 1); }
    static constexpr int localZ(int worldZ) { return worldZ & (CZ - 1); }
};

// Deterministic procedural terrain (heightmap fBm + water + trees). Thread-safe per chunk.
void generateTerrain(World& w, uint32_t seed);

} // namespace vox
