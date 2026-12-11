# MC-CUDA

CUDA-accelerated voxel engine (Minecraft-style) with a headless multi-agent
simulation mode, written from scratch in C++20. The implementation is original
code with an original block set — no Minecraft assets, code, or branding.

## Features

- Chunked voxel world (16x16x128 chunks, flat uint8 storage, 32 KiB/chunk)
- Deterministic procedural terrain (seeded value-noise fBm, water, trees)
- Meshing with cross-chunk face culling (opaque/transparent rules, water surfaces)
- Two compute backends behind one interface:
  - **CUDA** (`src/cuda_backend.cu`): GPU kernels for terrain generation,
    per-chunk meshing (atomic-append), and batched agent raycasts. Enabled
    automatically when CMake finds a CUDA toolkit (`nvcc`).
  - **CPU** (always available): multithreaded via a small thread pool with
    dynamic batching; parallel terrain gen, meshing, and raycasts.
- Agent simulation: fixed-timestep deterministic physics (axis-separated AABB
  collision), Amanatides-Woo DDA vision rays, JSONL trajectory logging
- Headless software renderer (z-buffered, PPM output) for smoke-testing frames
- Built-in test suite and benchmarks

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
# With a CUDA toolkit installed, the GPU backend is compiled in automatically.
# Host-compiler syntax check of the CUDA TU without nvcc:
cmake --build build --target cuda_syntax_check
```

## Run

```sh
./build/voxelsim test                                        # unit/integration tests
./build/voxelsim bench --chunks 32 --agents 256 --steps 600  # perf numbers
./build/voxelsim sim --chunks 16 --agents 64 --steps 600 --seed 42 --log sim.jsonl
./build/voxelsim render --chunks 8 --seed 42 --out frame.ppm --width 640 --height 360
```

`--backend auto|cpu|cuda` selects the compute backend (`auto` prefers CUDA when
a GPU is present). Simulation output is deterministic: same seed produces
identical state hash and identical JSONL across runs.

## Performance design

- Flat `uint8_t` block arrays: cache-friendly, branch-predictable meshing
- SoA agent state, allocation-free hot loops, per-chunk mesh buffers reserved once
- Dynamic-batch thread pool for load-balanced chunk meshing
- `-O3 -march=native -ffast-math` in Release; CUDA path moves terrain gen,
  meshing, and raycasts to the GPU with a single world upload per phase

Measured on a 5-core CPU sandbox (CPU backend): terrain gen ~9.3 Gblocks/s,
meshing ~9.4 Mfaces/s, agent sim ~6.6 M agent-steps/s.
