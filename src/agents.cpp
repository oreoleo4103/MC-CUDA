#include "agents.h"
#include "noise.h"
#include "backend.h"
#include <cmath>
#include <cstring>

namespace vox {

uint8_t raycast(const World& w, float ox, float oy, float oz,
                float dx, float dy, float dz, float maxDist, float* tOut) {
    int x = static_cast<int>(std::floor(ox));
    int y = static_cast<int>(std::floor(oy));
    int z = static_cast<int>(std::floor(oz));
    const int stepX = dx > 0 ? 1 : -1;
    const int stepY = dy > 0 ? 1 : -1;
    const int stepZ = dz > 0 ? 1 : -1;
    const float tDeltaX = dx != 0 ? std::fabs(1.0f / dx) : 1e30f;
    const float tDeltaY = dy != 0 ? std::fabs(1.0f / dy) : 1e30f;
    const float tDeltaZ = dz != 0 ? std::fabs(1.0f / dz) : 1e30f;
    float tMaxX = dx != 0 ? (dx > 0 ? (x + 1 - ox) : (ox - x)) * tDeltaX : 1e30f;
    float tMaxY = dy != 0 ? (dy > 0 ? (y + 1 - oy) : (oy - y)) * tDeltaY : 1e30f;
    float tMaxZ = dz != 0 ? (dz > 0 ? (z + 1 - oz) : (oz - z)) * tDeltaZ : 1e30f;
    float t = 0.0f;
    uint8_t hit = AIR;
    for (int i = 0; i < 256; ++i) {
        if (tMaxX < tMaxY && tMaxX < tMaxZ) {
            x += stepX; t = tMaxX; tMaxX += tDeltaX;
        } else if (tMaxY < tMaxZ) {
            y += stepY; t = tMaxY; tMaxY += tDeltaY;
        } else {
            z += stepZ; t = tMaxZ; tMaxZ += tDeltaZ;
        }
        if (t > maxDist) break;
        uint8_t b = w.getBlock(x, y, z);
        if (is_solid(b)) { hit = b; break; }
    }
    if (tOut) *tOut = t;
    return hit;
}

// Move one agent along a single axis, resolving collision against solid blocks.
static void moveAxis(World& w, Agent& a, float dx, float dy, float dz) {
    a.x += dx; a.y += dy; a.z += dz;
    const float minX = a.x - AGENT_HALF_WIDTH, maxX = a.x + AGENT_HALF_WIDTH;
    const float minY = a.y, maxY = a.y + AGENT_HEIGHT;
    const float minZ = a.z - AGENT_HALF_WIDTH, maxZ = a.z + AGENT_HALF_WIDTH;
    const int x0 = static_cast<int>(std::floor(minX)), x1 = static_cast<int>(std::floor(maxX));
    const int y0 = static_cast<int>(std::floor(minY)), y1 = static_cast<int>(std::floor(maxY));
    const int z0 = static_cast<int>(std::floor(minZ)), z1 = static_cast<int>(std::floor(maxZ));
    for (int y = y0; y <= y1; ++y)
        for (int z = z0; z <= z1; ++z)
            for (int x = x0; x <= x1; ++x) {
                if (!is_solid(w.getBlock(x, y, z))) continue;
                // Resolve per axis by clamping to the block boundary.
                if (dy != 0) {
                    if (dy < 0) a.y = y + 1.0f; else a.y = y - AGENT_HEIGHT;
                    a.vy = 0;
                } else if (dx != 0) {
                    if (dx < 0) a.x = x + 1.0f + AGENT_HALF_WIDTH;
                    else a.x = x - AGENT_HALF_WIDTH;
                    a.vx = 0;
                } else {
                    if (dz < 0) a.z = z + 1.0f + AGENT_HALF_WIDTH;
                    else a.z = z - AGENT_HALF_WIDTH;
                    a.vz = 0;
                }
                return;
            }
}

void AgentSim::init(size_t n, uint32_t seed, const World& w) {
    agents.clear();
    agents.reserve(n);
    vision.assign(n * visionRays, AIR);
    visionDist.assign(n * visionRays, visionRange);
    for (size_t i = 0; i < n; ++i) {
        // Spawn on the surface at deterministic pseudo-random positions.
        float fx = hash01(static_cast<int>(i), 0, 0, seed) * (w.sizeX * CX - 4.0f) + w.minCX * CX + 2.0f;
        float fz = hash01(0, static_cast<int>(i), 1, seed) * (w.sizeZ * CZ - 4.0f) + w.minCZ * CZ + 2.0f;
        int x = static_cast<int>(fx), z = static_cast<int>(fz);
        int y = WH - 1;
        while (y > 0 && !is_solid(w.getBlock(x, y, z))) --y;
        Agent a{};
        a.x = fx; a.y = y + 1.0f; a.z = fz;
        a.yaw = hash01(static_cast<int>(i), 7, 3, seed ^ 99U) * 6.2831853f;
        a.pitch = -0.2f;
        agents.push_back(a);
    }
}

void AgentSim::step(const World& w, float dt) {
    constexpr float GRAVITY = 28.0f;
    constexpr float SPEED = 6.0f;
    for (auto& a : agents) {
        a.vy -= GRAVITY * dt;
        if (a.vy < -50.0f) a.vy = -50.0f;
        // Simple deterministic wander: steer yaw slowly by per-agent hash phase.
        a.yaw += 0.35f * dt * (hash01(static_cast<int>(&a - agents.data()), 5, 5, 1234U) - 0.5f) * 2.0f;
        float sy = std::sin(a.yaw), cy = std::cos(a.yaw);
        float fx = -sy, fz = -cy; // forward on the XZ plane
        a.vx = fx * SPEED * 0.4f;
        a.vz = fz * SPEED * 0.4f;
        moveAxis(const_cast<World&>(w), a, a.vx * dt, 0, 0);
        moveAxis(const_cast<World&>(w), a, 0, a.vy * dt, 0);
        moveAxis(const_cast<World&>(w), a, 0, 0, a.vz * dt);
    }
}

void AgentSim::updateVision(const World& w, IBackend& backend) {
    const size_t n = agents.size();
    if (n == 0) return;
    std::vector<float> origins(n * 3), dirs(n * static_cast<size_t>(visionRays) * 3);
    for (size_t i = 0; i < n; ++i) {
        const Agent& a = agents[i];
        origins[i * 3] = a.x;
        origins[i * 3 + 1] = a.y + AGENT_EYE;
        origins[i * 3 + 2] = a.z;
        for (int r = 0; r < visionRays; ++r) {
            // Fan of rays around the view direction.
            float ang = a.yaw + (static_cast<float>(r) / visionRays - 0.5f) * 1.2f;
            float dp = a.pitch + (hash01(static_cast<int>(r), 2, 9, 77U) - 0.5f) * 0.5f;
            float cp = std::cos(dp);
            float dx = -std::sin(ang) * cp, dy = std::sin(dp), dz = -std::cos(ang) * cp;
            float len = std::sqrt(dx * dx + dy * dy + dz * dz);
            dirs[(i * visionRays + r) * 3] = dx / len;
            dirs[(i * visionRays + r) * 3 + 1] = dy / len;
            dirs[(i * visionRays + r) * 3 + 2] = dz / len;
        }
    }
    backend.raycastBatch(w, origins.data(), dirs.data(), n * visionRays, visionRange,
                         vision.data(), visionDist.data());
}

uint64_t AgentSim::stateHash() const {
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&h](uint64_t v) {
        h ^= v; h *= 1099511628211ULL;
    };
    for (const auto& a : agents) {
        uint32_t q[6];
        q[0] = static_cast<uint32_t>(a.x * 1024); q[1] = static_cast<uint32_t>(a.y * 1024);
        q[2] = static_cast<uint32_t>(a.z * 1024); q[3] = static_cast<uint32_t>(a.yaw * 1024);
        q[4] = static_cast<uint32_t>(a.pitch * 1024); q[5] = static_cast<uint32_t>(a.vy * 1024);
        for (uint32_t v : q) mix(v);
    }
    for (uint8_t v : vision) mix(v);
    return h;
}

} // namespace vox
