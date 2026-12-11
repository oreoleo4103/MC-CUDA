// CUDA backend: GPU kernels for terrain generation, chunk meshing, and
// batched agent raycasts. Compiled only when CMake finds a CUDA toolkit
// (VOXEL_WITH_CUDA). Launch syntax is macro-guarded so the host compiler can
// still syntax-check this file without nvcc.
#include "backend.h"
#include "agents.h"
#include "noise.h"

#ifdef __CUDACC__
#define CUDA_LAUNCH(kernel, grid, block, ...) kernel<<<grid, block>>>(__VA_ARGS__)
#else
#define CUDA_LAUNCH(kernel, grid, block, ...) do {} while (0)
// Stub declarations so the host compiler can syntax-check this file without nvcc.
#include <cstring>
#define cudaSuccess 0
enum cudaMemcpyKindD { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
template <class T> static inline int cudaMalloc(T**, size_t) { return 1; }
static inline int cudaMemcpy(void*, const void*, size_t, cudaMemcpyKindD) { return 1; }
static inline int cudaFree(void*) { return 1; }
static inline int cudaMemset(void*, int, size_t) { return 1; }
static inline int cudaGetDeviceCount(int*) { return 1; }
static inline unsigned int atomicAdd(unsigned int*, unsigned int) { return 0; }
struct Dim3Stub { unsigned int x, y, z; };
static const Dim3Stub blockIdx{0, 0, 0}, blockDim{0, 0, 0}, threadIdx{0, 0, 0}, gridDim{0, 0, 0};
#endif

namespace vox {

// ------------------------- device helpers -------------------------

__device__ __host__ inline uint8_t d_getBlock(const uint8_t* world, int sizeX, int sizeZ,
                                              int minCX, int minCZ,
                                              int x, int y, int z) {
    if (y < 0) return BEDROCK;
    if (y >= WH) return AIR;
    int cx = x >> 4, cz = z >> 4;
    int lcx = cx - minCX, lcz = cz - minCZ;
    if (lcx < 0 || lcx >= sizeX || lcz < 0 || lcz >= sizeZ) return AIR;
    return world[((size_t)lcx * sizeZ + lcz) * CHUNK_VOLUME + (x & 15) + 16 * ((z & 15) + 16 * y)];
}

__device__ __host__ inline int d_columnHeight(int wx, int wz, uint32_t seed) {
    float n = fbm2(wx * 0.012f, wz * 0.012f, 4, seed);
    float m = fbm2(wx * 0.05f + 100.0f, wz * 0.05f + 100.0f, 3, seed ^ 0x5bd1e995U);
    float h = 6.0f + n * 70.0f + (m - 0.5f) * 24.0f;
    int ih = (int)h;
    if (ih < 2) ih = 2;
    if (ih > WH - 8) ih = WH - 8;
    return ih;
}

// ------------------------- kernels -------------------------

__global__ void terrainKernel(uint8_t* world, int sizeX, int sizeZ, int minCX, int minCZ, uint32_t seed) {
    size_t total = (size_t)sizeX * sizeZ * CHUNK_VOLUME;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        int y = i % WH;
        size_t rest = i / WH;
        int lz = rest % 16; rest /= 16;
        int lx = rest % 16; rest /= 16;
        int lcz = rest % sizeZ;
        int lcx = rest / sizeZ;
        int wx = (minCX + lcx) * 16 + lx;
        int wz = (minCZ + lcz) * 16 + lz;
        int h = d_columnHeight(wx, wz, seed);
        uint8_t b;
        if (y == 0) b = BEDROCK;
        else if (y > h) b = (y <= SEA_LEVEL) ? WATER : AIR;
        else if (y == h) b = (h <= SEA_LEVEL + 1) ? SAND : (h >= 92 ? SNOW : GRASS);
        else if (y >= h - 3) b = (h <= SEA_LEVEL + 1) ? SAND : DIRT;
        else b = STONE;
        world[i] = b;
    }
}

struct FaceDefD { int n[3]; int c[4][3]; };
__device__ __constant__ FaceDefD FACES_D[6] = {
    {{ 1, 0, 0}, {{1,0,0},{1,1,0},{1,1,1},{1,0,1}}},
    {{-1, 0, 0}, {{0,0,1},{0,1,1},{0,1,0},{0,0,0}}},
    {{ 0, 1, 0}, {{0,1,1},{1,1,1},{1,1,0},{0,1,0}}},
    {{ 0,-1, 0}, {{0,0,0},{1,0,0},{1,0,1},{0,0,1}}},
    {{ 0, 0, 1}, {{1,0,1},{1,1,1},{0,1,1},{0,0,1}}},
    {{ 0, 0,-1}, {{0,0,0},{0,1,0},{1,1,0},{1,0,0}}},
};

__device__ inline bool d_faceVisible(uint8_t block, uint8_t neighbor) {
    bool opaqueB = block != AIR && block != WATER && block != LEAVES;
    bool opaqueN = neighbor != AIR && neighbor != WATER && neighbor != LEAVES;
    if (opaqueB) return !opaqueN;
    if (block == WATER) return neighbor == AIR;
    return false;
}

// One thread per block; visible faces are appended with an atomic counter.
__global__ void meshKernel(const uint8_t* world, int sizeX, int sizeZ, int minCX, int minCZ,
                           int chunkX, int chunkZ,
                           float* verts, uint32_t* indices, unsigned int* faceCounter,
                           size_t maxFaces) {
    int baseX = chunkX * 16, baseZ = chunkZ * 16;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < CHUNK_VOLUME;
         i += gridDim.x * blockDim.x) {
        int y = i % WH; int rest = i / WH;
        int z = rest % 16; int x = rest / 16;
        uint8_t b = d_getBlock(world, sizeX, sizeZ, minCX, minCZ, baseX + x, y, baseZ + z);
        if (b == AIR) continue;
        for (int f = 0; f < 6; ++f) {
            const FaceDefD& fd = FACES_D[f];
            uint8_t nb = d_getBlock(world, sizeX, sizeZ, minCX, minCZ,
                                    baseX + x + fd.n[0], y + fd.n[1], baseZ + z + fd.n[2]);
            if (!d_faceVisible(b, nb)) continue;
            unsigned int slot = atomicAdd(faceCounter, 1u);
            if ((size_t)slot >= maxFaces) continue;
            float* v = verts + (size_t)slot * 4 * 7;
            for (int k = 0; k < 4; ++k) {
                v[k*7+0] = (float)(baseX + x + fd.c[k][0]);
                v[k*7+1] = (float)(y + fd.c[k][1]);
                v[k*7+2] = (float)(baseZ + z + fd.c[k][2]);
                v[k*7+3] = (float)fd.n[0];
                v[k*7+4] = (float)fd.n[1];
                v[k*7+5] = (float)fd.n[2];
                v[k*7+6] = (float)b;
            }
            uint32_t* ix = indices + (size_t)slot * 6;
            uint32_t base = slot * 4;
            ix[0] = base + 0; ix[1] = base + 1; ix[2] = base + 2;
            ix[3] = base + 0; ix[4] = base + 2; ix[5] = base + 3;
        }
    }
}

__global__ void raycastKernel(const uint8_t* world, int sizeX, int sizeZ, int minCX, int minCZ,
                              const float* origins, const float* dirs,
                              size_t rayCount, float maxDist,
                              uint8_t* hitBlock, float* hitDist) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < rayCount;
         i += (size_t)gridDim.x * blockDim.x) {
        float ox = origins[i*3], oy = origins[i*3+1], oz = origins[i*3+2];
        float dx = dirs[i*3], dy = dirs[i*3+1], dz = dirs[i*3+2];
        int x = (int)floorf(ox), y = (int)floorf(oy), z = (int)floorf(oz);
        int stepX = dx > 0 ? 1 : -1, stepY = dy > 0 ? 1 : -1, stepZ = dz > 0 ? 1 : -1;
        float tdx = dx != 0 ? fabsf(1.0f / dx) : 1e30f;
        float tdy = dy != 0 ? fabsf(1.0f / dy) : 1e30f;
        float tdz = dz != 0 ? fabsf(1.0f / dz) : 1e30f;
        float tmx = dx != 0 ? (dx > 0 ? (x + 1 - ox) : (ox - x)) * tdx : 1e30f;
        float tmy = dy != 0 ? (dy > 0 ? (y + 1 - oy) : (oy - y)) * tdy : 1e30f;
        float tmz = dz != 0 ? (dz > 0 ? (z + 1 - oz) : (oz - z)) * tdz : 1e30f;
        float t = 0.0f;
        uint8_t hit = AIR;
        for (int it = 0; it < 256; ++it) {
            if (tmx < tmy && tmx < tmz) { x += stepX; t = tmx; tmx += tdx; }
            else if (tmy < tmz)          { y += stepY; t = tmy; tmy += tdy; }
            else                         { z += stepZ; t = tmz; tmz += tdz; }
            if (t > maxDist) break;
            uint8_t b = d_getBlock(world, sizeX, sizeZ, minCX, minCZ, x, y, z);
            bool solid = b != AIR && b != WATER;
            if (solid) { hit = b; break; }
        }
        hitBlock[i] = hit;
        if (hitDist) hitDist[i] = t;
    }
}

// ------------------------- host wrapper -------------------------

class CudaBackend : public IBackend {
public:
    std::string name() const override { return "cuda"; }

    void generateTerrain(World& w, uint32_t seed) override {
        size_t bytes = (size_t)w.sizeX * w.sizeZ * CHUNK_VOLUME;
        uint8_t* d_world = nullptr;
        if (cudaMalloc(&d_world, bytes) != cudaSuccess) { fallbackGen(w, seed); return; }
        int blocks = 256;
        int grid = (int)std::min<size_t>(65535, (bytes + blocks - 1) / blocks);
        CUDA_LAUNCH(terrainKernel, grid, blocks, d_world, w.sizeX, w.sizeZ, w.minCX, w.minCZ, seed);
        std::vector<uint8_t> host(bytes);
        cudaMemcpy(host.data(), d_world, bytes, cudaMemcpyDeviceToHost);
        cudaFree(d_world);
        size_t i = 0;
        for (int z = 0; z < w.sizeZ; ++z)
            for (int x = 0; x < w.sizeX; ++x, ++i)
                w.chunks[ChunkPos{w.minCX + x, w.minCZ + z}].blocks =
                    *reinterpret_cast<std::array<uint8_t, CHUNK_VOLUME>*>(&host[i * CHUNK_VOLUME]);
    }

    void meshAll(const World& w, const std::vector<ChunkPos>& positions,
                 std::vector<Mesh>& out) override {
        // Upload world once, mesh all chunks on device.
        size_t bytes = (size_t)w.sizeX * w.sizeZ * CHUNK_VOLUME;
        uint8_t* d_world = nullptr;
        if (cudaMalloc(&d_world, bytes) != cudaSuccess) { cpuMeshFallback(w, positions, out); return; }
        std::vector<uint8_t> host(bytes);
        size_t i = 0;
        for (int z = 0; z < w.sizeZ; ++z)
            for (int x = 0; x < w.sizeX; ++x, ++i)
                std::memcpy(&host[i * CHUNK_VOLUME],
                            w.chunks.at(ChunkPos{w.minCX + x, w.minCZ + z}).blocks.data(),
                            CHUNK_VOLUME);
        cudaMemcpy(d_world, host.data(), bytes, cudaMemcpyHostToDevice);
        out.resize(positions.size());
        const size_t maxFaces = (size_t)CHUNK_VOLUME * 6;
        for (size_t ci = 0; ci < positions.size(); ++ci) {
            float* d_v = nullptr; uint32_t* d_i = nullptr; unsigned int* d_c = nullptr;
            cudaMalloc(&d_v, maxFaces * 4 * 7 * sizeof(float));
            cudaMalloc(&d_i, maxFaces * 6 * sizeof(uint32_t));
            cudaMalloc(&d_c, sizeof(unsigned int));
            cudaMemset(d_c, 0, sizeof(unsigned int));
            CUDA_LAUNCH(meshKernel, 32, 256, d_world, w.sizeX, w.sizeZ, w.minCX, w.minCZ,
                        positions[ci].x, positions[ci].z, d_v, d_i, d_c, maxFaces);
            unsigned int count = 0;
            cudaMemcpy(&count, d_c, sizeof(unsigned int), cudaMemcpyDeviceToHost);
            if (count > maxFaces) count = (unsigned int)maxFaces;
            Mesh& m = out[ci];
            m.verts.resize((size_t)count * 4 * 7);
            m.indices.resize((size_t)count * 6);
            if (count) {
                cudaMemcpy(m.verts.data(), d_v, m.verts.size() * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(m.indices.data(), d_i, m.indices.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost);
            }
            cudaFree(d_v); cudaFree(d_i); cudaFree(d_c);
        }
        cudaFree(d_world);
    }

    void raycastBatch(const World& w, const float* origins, const float* dirs,
                      size_t rayCount, float maxDist,
                      uint8_t* hitBlock, float* hitDist) override {
        size_t bytes = (size_t)w.sizeX * w.sizeZ * CHUNK_VOLUME;
        uint8_t* d_world = nullptr;
        if (cudaMalloc(&d_world, bytes) != cudaSuccess) { cpuRayFallback(w, origins, dirs, rayCount, maxDist, hitBlock, hitDist); return; }
        std::vector<uint8_t> host(bytes);
        size_t i = 0;
        for (int z = 0; z < w.sizeZ; ++z)
            for (int x = 0; x < w.sizeX; ++x, ++i)
                std::memcpy(&host[i * CHUNK_VOLUME],
                            w.chunks.at(ChunkPos{w.minCX + x, w.minCZ + z}).blocks.data(),
                            CHUNK_VOLUME);
        cudaMemcpy(d_world, host.data(), bytes, cudaMemcpyHostToDevice);
        float *d_o = nullptr, *d_d = nullptr, *d_hd = nullptr;
        uint8_t* d_hb = nullptr;
        cudaMalloc(&d_o, rayCount * 3 * sizeof(float));
        cudaMalloc(&d_d, rayCount * 3 * sizeof(float));
        cudaMalloc(&d_hb, rayCount);
        if (hitDist) cudaMalloc(&d_hd, rayCount * sizeof(float));
        cudaMemcpy(d_o, origins, rayCount * 3 * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_d, dirs, rayCount * 3 * sizeof(float), cudaMemcpyHostToDevice);
        int grid = (int)std::min<size_t>(65535, (rayCount + 255) / 256);
        CUDA_LAUNCH(raycastKernel, grid, 256, d_world, w.sizeX, w.sizeZ, w.minCX, w.minCZ,
                    d_o, d_d, rayCount, maxDist, d_hb, hitDist ? d_hd : nullptr);
        cudaMemcpy(hitBlock, d_hb, rayCount, cudaMemcpyDeviceToHost);
        if (hitDist) cudaMemcpy(hitDist, d_hd, rayCount * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_world); cudaFree(d_o); cudaFree(d_d); cudaFree(d_hb);
        if (d_hd) cudaFree(d_hd);
    }

private:
    void fallbackGen(World& w, uint32_t seed) { vox::generateTerrain(w, seed); }
    void cpuMeshFallback(const World& w, const std::vector<ChunkPos>& p, std::vector<Mesh>& out) {
        ThreadPool pool;
        meshAllChunks(w, p, out, pool);
    }
    void cpuRayFallback(const World& w, const float* o, const float* d, size_t n, float md,
                        uint8_t* hb, float* hd) {
        for (size_t i = 0; i < n; ++i)
            hb[i] = raycast(w, o[i*3], o[i*3+1], o[i*3+2], d[i*3], d[i*3+1], d[i*3+2], md, hd ? &hd[i] : nullptr);
    }
};

IBackend* makeCudaBackend() { return new CudaBackend(); }

#ifdef __CUDACC__
bool cudaDeviceAvailable() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}
#endif

} // namespace vox
