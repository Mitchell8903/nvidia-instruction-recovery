// task: Detect collisions between particles and a height field (float, check if particle below surface)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   particlesPos: pointer to positions of particles, float3*, [N]
//         particlesRadius: pointer to radii of particles, float*, [N]
//         heightField: pointer to height field data, float*, [M]
//         N: number of particles
//         M: number of cells in the height field
// launch: <N blocks, each with 1 thread>
extern "C" __global__ void kernel_entry(float3* particlesPos, float* particlesRadius, float* heightField, int N, int M) {
    int particleIdx = blockIdx.x;
    if (particleIdx >= N) return;

    float3 pos = particlesPos[particleIdx];
    float radius = particlesRadius[particleIdx];

    // Bounds-check for position
    if (pos.x < 0 || pos.x >= M || pos.y < 0 || pos.y >= M) return;

    long long cellIdx = static_cast<long long>(pos.x) * M + static_cast<long long>(pos.y);
    float height = heightField[cellIdx]; // Missing __syncthreads() here

    // Bounds-check for radius
    if (radius > 1.0f || radius <= 0.0f) return;

    // Check collision with the height field
    if (pos.z < height - radius) {
        // Collision detected
        particlesPos[particleIdx].z = height - radius;
    }
}
