#include "mesh.h"
#include "pool.h"

namespace vox {

const FaceDef FACES[6] = {
    // +X
    {{ 1, 0, 0}, {{1,0,0},{1,1,0},{1,1,1},{1,0,1}}},
    // -X
    {{-1, 0, 0}, {{0,0,1},{0,1,1},{0,1,0},{0,0,0}}},
    // +Y
    {{ 0, 1, 0}, {{0,1,1},{1,1,1},{1,1,0},{0,1,0}}},
    // -Y
    {{ 0,-1, 0}, {{0,0,0},{1,0,0},{1,0,1},{0,0,1}}},
    // +Z
    {{ 0, 0, 1}, {{1,0,1},{1,1,1},{0,1,1},{0,0,1}}},
    // -Z
    {{ 0, 0,-1}, {{0,0,0},{0,1,0},{1,1,0},{1,0,0}}},
};

Mesh meshChunk(const World& w, int cx, int cz) {
    Mesh m;
    m.verts.reserve(4096 * 7);
    m.indices.reserve(4096 * 6);
    const int baseX = cx * CX, baseZ = cz * CZ;
    const Chunk* c = w.getChunk(cx, cz);
    if (!c) return m;
    const uint8_t* blocks = c->blocks.data();

    for (int y = 0; y < WH; ++y) {
        for (int z = 0; z < CZ; ++z) {
            for (int x = 0; x < CX; ++x) {
                const uint8_t b = blocks[World::idx(x, y, z)];
                if (b == AIR) continue;
                const int wx = baseX + x, wz = baseZ + z;
                for (int f = 0; f < 6; ++f) {
                    const FaceDef& fd = FACES[f];
                    const int nx = x + fd.normal[0], ny = y + fd.normal[1], nz = z + fd.normal[2];
                    // Fast path: neighbor inside this chunk (no hash-map lookup).
                    const uint8_t nb = (nx >= 0 && nx < CX && ny >= 0 && ny < WH && nz >= 0 && nz < CZ)
                        ? blocks[World::idx(nx, ny, nz)]
                        : w.getBlock(wx + fd.normal[0], ny, wz + fd.normal[2]);
                    if (!faceVisible(b, nb)) continue;
                    const uint32_t base = static_cast<uint32_t>(m.vertexCount());
                    for (int k = 0; k < 4; ++k) {
                        m.verts.push_back(static_cast<float>(wx + fd.corners[k][0]));
                        m.verts.push_back(static_cast<float>(y + fd.corners[k][1]));
                        m.verts.push_back(static_cast<float>(wz + fd.corners[k][2]));
                        m.verts.push_back(static_cast<float>(fd.normal[0]));
                        m.verts.push_back(static_cast<float>(fd.normal[1]));
                        m.verts.push_back(static_cast<float>(fd.normal[2]));
                        m.verts.push_back(static_cast<float>(b));
                    }
                    m.indices.push_back(base + 0);
                    m.indices.push_back(base + 1);
                    m.indices.push_back(base + 2);
                    m.indices.push_back(base + 0);
                    m.indices.push_back(base + 2);
                    m.indices.push_back(base + 3);
                }
            }
        }
    }
    m.verts.shrink_to_fit();
    m.indices.shrink_to_fit();
    return m;
}

void meshAllChunks(const World& w, const std::vector<ChunkPos>& positions,
                   std::vector<Mesh>& out, ThreadPool& pool) {
    out.resize(positions.size());
    pool.parallel_for(positions.size(), [&](size_t i) {
        out[i] = meshChunk(w, positions[i].x, positions[i].z);
    });
}

} // namespace vox
