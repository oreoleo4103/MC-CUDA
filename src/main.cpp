#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "agents.h"
#include "backend.h"
#include "cpu_backend.h"
#include "mesh.h"
#include "noise.h"
#include "pool.h"
#include "render.h"
#include "world.h"

using namespace vox;

static double nowSec() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static void printUsage() {
    std::cout <<
        "voxelsim - CUDA-accelerated voxel engine + agent simulation\n"
        "usage:\n"
        "  voxelsim test\n"
        "  voxelsim bench [--chunks N] [--agents N] [--steps N] [--seed S] [--backend auto|cpu|cuda]\n"
        "  voxelsim sim --chunks N --agents N --steps N --seed S --log FILE [--backend ...]\n"
        "  voxelsim render --chunks N --seed S --out FILE.ppm --width W --height H\n";
}

static std::vector<ChunkPos> chunkPositions(const World& w) {
    std::vector<ChunkPos> v;
    v.reserve(static_cast<size_t>(w.sizeX) * w.sizeZ);
    for (int z = 0; z < w.sizeZ; ++z)
        for (int x = 0; x < w.sizeX; ++x)
            v.push_back(ChunkPos{w.minCX + x, w.minCZ + z});
    return v;
}

static IBackend* makeBackend(const std::string& which, ThreadPool& pool) {
#ifdef VOXEL_WITH_CUDA
    if (which == "cuda" || (which == "auto" && cudaDeviceAvailable()))
        return makeCudaBackend();
#else
    if (which == "cuda") {
        std::cerr << "error: built without CUDA (no nvcc at configure time); use --backend cpu\n";
        return nullptr;
    }
#endif
    return makeCpuBackend(pool);
}

// ------------------------- tests -------------------------

static int g_failures = 0;
#define CHECK(cond) do { if (!(cond)) { \
    std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << "  " #cond "\n"; ++g_failures; } } while (0)

static int runTests() {
    // noise determinism and range
    for (int i = 0; i < 1000; ++i) {
        float a = hash01(i, -i, i * 3, 42), b = hash01(i, -i, i * 3, 42);
        CHECK(a == b);
        CHECK(a >= 0.0f && a < 1.0f);
    }
    // terrain determinism
    {
        World w1, w2;
        w1.init(0, 0, 4, 4); w2.init(0, 0, 4, 4);
        generateTerrain(w1, 1234);
        generateTerrain(w2, 1234);
        for (int z = 0; z < 4 * CZ; z += 7)
            for (int x = 0; x < 4 * CX; x += 5)
                for (int y = 0; y < WH; y += 11)
                    CHECK(w1.getBlock(x, y, z) == w2.getBlock(x, y, z));
        // bedrock floor exists
        CHECK(w1.getBlock(3, 0, 3) == BEDROCK);
    }
    // meshing: single full-stone chunk in empty world => only boundary faces
    {
        World w; w.init(0, 0, 1, 1);
        Chunk& c = w.chunks[ChunkPos{0, 0}];
        c.blocks.fill(STONE);
        Mesh m = meshChunk(w, 0, 0);
        // Bottom layer (y=0) is culled: getBlock returns opaque bedrock below y=0.
        size_t expected = (CX * CZ) + 4 * (CX * WH);
        CHECK(m.faceCount() == expected);
    }
    // meshing: single block => 6 faces
    {
        World w; w.init(0, 0, 1, 1);
        w.setBlock(5, 10, 5, STONE);
        Mesh m = meshChunk(w, 0, 0);
        CHECK(m.faceCount() == 6);
        CHECK(m.vertexCount() == 24);
    }
    // face culling: two adjacent stone blocks share no internal face
    {
        World w; w.init(0, 0, 1, 1);
        w.setBlock(5, 10, 5, STONE);
        w.setBlock(6, 10, 5, STONE);
        Mesh m = meshChunk(w, 0, 0);
        CHECK(m.faceCount() == 10);
    }
    // water surface: stone under water renders top face against water? (opaque vs water => yes)
    {
        World w; w.init(0, 0, 1, 1);
        w.setBlock(5, 10, 5, STONE);
        w.setBlock(5, 11, 5, WATER);
        Mesh m = meshChunk(w, 0, 0);
        // stone: 5 faces vs air + 1 face vs water = 6; water: 5 faces vs air, 0 vs stone
        CHECK(m.faceCount() == 6 + 5);
    }
    // raycast straight down hits ground
    {
        World w; w.init(0, 0, 2, 2);
        generateTerrain(w, 7);
        float t = 0;
        uint8_t hit = raycast(w, 8.5f, WH - 1.0f, 8.5f, 0, -1, 0, 200.0f, &t);
        CHECK(hit != AIR);
        CHECK(t > 0 && t < 200.0f);
        // miss into the sky
        hit = raycast(w, 8.5f, WH - 1.0f, 8.5f, 0, 1, 0, 10.0f, &t);
        CHECK(hit == AIR);
    }
    // physics: agent falls and rests on terrain
    {
        World w; w.init(0, 0, 2, 2);
        generateTerrain(w, 7);
        AgentSim sim;
        sim.init(4, 7, w);
        for (int i = 0; i < 600; ++i) sim.step(w, 1.0f / 60.0f);
        for (const auto& a : sim.agents) {
            CHECK(a.y >= -1e-4f && a.y < WH); // y=0 is resting on bedrock at the world floor
            // standing: block below feet must be solid
            CHECK(is_solid(w.getBlock(static_cast<int>(a.x), static_cast<int>(std::floor(a.y)) - 1, static_cast<int>(a.z))));
        }
    }
    // sim determinism: two runs produce identical state hash
    {
        World w; w.init(0, 0, 4, 4);
        generateTerrain(w, 99);
        AgentSim s1, s2;
        s1.init(16, 99, w); s2.init(16, 99, w);
        ThreadPool pool;
        CpuBackend be(pool);
        for (int i = 0; i < 120; ++i) { s1.step(w, 1.0f/60.0f); s2.step(w, 1.0f/60.0f); }
        s1.updateVision(w, be); s2.updateVision(w, be);
        CHECK(s1.stateHash() == s2.stateHash());
    }

    if (g_failures == 0) std::cout << "ALL TESTS PASSED\n";
    else std::cout << g_failures << " FAILURES\n";
    return g_failures == 0 ? 0 : 1;
}

// ------------------------- bench -------------------------

static int runBench(int chunks, int agents, int steps, uint32_t seed, const std::string& backendName) {
    ThreadPool pool;
    std::unique_ptr<IBackend> backend(makeBackend(backendName, pool));
    if (!backend) return 2;
    std::cout << "backend: " << backend->name() << "  threads: " << pool.size() << "\n";

    World w;
    w.init(-chunks / 2, -chunks / 2, chunks, chunks);
    double t0 = nowSec();
    backend->generateTerrain(w, seed);
    double t1 = nowSec();
    double blocks = static_cast<double>(chunks) * chunks * CHUNK_VOLUME;
    std::cout << "terrain gen: " << (t1 - t0) * 1e3 << " ms  (" << blocks / (t1 - t0) / 1e6 << " Mblocks/s)\n";

    auto positions = chunkPositions(w);
    std::vector<Mesh> meshes;
    t0 = nowSec();
    backend->meshAll(w, positions, meshes);
    t1 = nowSec();
    size_t faces = 0, verts = 0;
    for (auto& m : meshes) { faces += m.faceCount(); verts += m.vertexCount(); }
    std::cout << "meshing: " << (t1 - t0) * 1e3 << " ms  (" << faces / (t1 - t0) / 1e6
              << " Mfaces/s)  faces=" << faces << " verts=" << verts << "\n";

    AgentSim sim;
    sim.init(agents, seed, w);
    const float dt = 1.0f / 60.0f;
    t0 = nowSec();
    for (int i = 0; i < steps; ++i) {
        sim.step(w, dt);
        if (i % 10 == 0) sim.updateVision(w, *backend);
    }
    t1 = nowSec();
    std::cout << "sim: " << steps << " steps x " << agents << " agents in "
              << (t1 - t0) * 1e3 << " ms  (" << steps * agents / (t1 - t0) / 1e3
              << " k agent-steps/s)\n";
    std::cout << "world mem: " << w.chunks.size() * sizeof(Chunk) / 1048576.0 << " MiB, mesh mem: "
              << (verts * 7 * 4 + faces * 6 * 4) / 1048576.0 << " MiB\n";
    return 0;
}

// ------------------------- sim -------------------------

static int runSim(int chunks, int agents, int steps, uint32_t seed,
                  const std::string& logPath, const std::string& backendName) {
    ThreadPool pool;
    std::unique_ptr<IBackend> backend(makeBackend(backendName, pool));
    if (!backend) return 2;
    World w;
    w.init(-chunks / 2, -chunks / 2, chunks, chunks);
    backend->generateTerrain(w, seed);
    auto positions = chunkPositions(w);
    std::vector<Mesh> meshes;
    backend->meshAll(w, positions, meshes);

    AgentSim sim;
    sim.init(agents, seed, w);
    std::ofstream log(logPath);
    const float dt = 1.0f / 60.0f;
    for (int i = 0; i <= steps; ++i) {
        if (i > 0) { sim.step(w, dt); sim.updateVision(w, *backend); }
        log << "{\"step\":" << i << ",\"agents\":[";
        for (size_t k = 0; k < sim.agents.size(); ++k) {
            const auto& a = sim.agents[k];
            log << (k ? "," : "") << "[" << a.x << "," << a.y << "," << a.z << "]";
        }
        log << "]}\n";
    }
    std::cout << "wrote " << steps + 1 << " steps to " << logPath
              << "  stateHash=0x" << std::hex << sim.stateHash() << std::dec << "\n";
    return 0;
}

// ------------------------- render -------------------------

static int runRender(int chunks, uint32_t seed, const std::string& out, int width, int height) {
    ThreadPool pool;
    CpuBackend backend(pool);
    World w;
    w.init(-chunks / 2, -chunks / 2, chunks, chunks);
    backend.generateTerrain(w, seed);
    auto positions = chunkPositions(w);
    std::vector<Mesh> meshes;
    backend.meshAll(w, positions, meshes);
    Camera cam;
    cam.x = 0.5f; cam.y = WH * 0.9f; cam.z = 0.5f;
    cam.yaw = 0.6f; cam.pitch = -0.9f; cam.fovDeg = 70.0f;
    renderFrame(meshes, cam, width, height, out);
    std::cout << "wrote " << out << " (" << width << "x" << height << ")\n";
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) { printUsage(); return 2; }
    std::string cmd = argv[1];
    auto getOpt = [&](const char* key, const std::string& def) -> std::string {
        for (int i = 2; i + 1 < argc; ++i)
            if (std::strcmp(argv[i], key) == 0) return argv[i + 1];
        return def;
    };
    if (cmd == "test") return runTests();
    if (cmd == "bench")
        return runBench(std::stoi(getOpt("--chunks", "16")), std::stoi(getOpt("--agents", "128")),
                        std::stoi(getOpt("--steps", "300")), std::stoul(getOpt("--seed", "42")),
                        getOpt("--backend", "auto"));
    if (cmd == "sim")
        return runSim(std::stoi(getOpt("--chunks", "16")), std::stoi(getOpt("--agents", "64")),
                      std::stoi(getOpt("--steps", "600")), std::stoul(getOpt("--seed", "42")),
                      getOpt("--log", "sim.jsonl"), getOpt("--backend", "auto"));
    if (cmd == "render")
        return runRender(std::stoi(getOpt("--chunks", "8")), std::stoul(getOpt("--seed", "42")),
                         getOpt("--out", "frame.ppm"), std::stoi(getOpt("--width", "640")),
                         std::stoi(getOpt("--height", "360")));
    printUsage();
    return 2;
}
