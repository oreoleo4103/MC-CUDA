#pragma once
#include <cstdint>
#include <vector>
#include "world.h"

namespace vox {

constexpr float AGENT_HALF_WIDTH = 0.3f;
constexpr float AGENT_HEIGHT = 1.8f;
constexpr float AGENT_EYE = 1.62f;

struct Agent {
    float x, y, z;       // feet position
    float vx, vy, vz;
    float yaw, pitch;    // radians
};

// Amanatides & Woo voxel DDA. Returns hit block (AIR if none), t via tOut.
uint8_t raycast(const World& w, float ox, float oy, float oz,
                float dx, float dy, float dz, float maxDist, float* tOut);

class AgentSim {
public:
    std::vector<Agent> agents;
    int visionRays = 8;
    float visionRange = 32.0f;
    std::vector<uint8_t> vision;      // agents.size() * visionRays hit blocks
    std::vector<float> visionDist;    // agents.size() * visionRays distances

    void init(size_t n, uint32_t seed, const World& w);
    void step(const World& w, float dt);   // one fixed step, deterministic order
    uint64_t stateHash() const;

    // Batch vision using a backend (parallel on CPU, single kernel launch on CUDA).
    void updateVision(const World& w, class IBackend& backend);
};

} // namespace vox
