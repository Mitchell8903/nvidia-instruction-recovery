// task: Perform direct 2D N-body force calculation with shared memory (float2).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float2 calc_force(float2 pos1, float2 pos2, float mass1, float mass2) {
    const float G = 6.67430e-11f;
    float dx = pos2.x - pos1.x;
    float dy = pos2.y - pos1.y;
    float distanceSquared = dx * dx + dy * dy;
    if (distanceSquared == 0) return make_float2(0, 0); // Avoid division by zero
    float forceMagnitude = G * mass1 * mass2 / distanceSquared;
    float distance = sqrtf(distanceSquared);
    return make_float2(dx * forceMagnitude / distance, dy * forceMagnitude / distance);
}

extern "C" __global__ void kernel_entry(float2* positions, float* masses, float2* forces, int numParticles) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= numParticles) return;

    float2 totalForce = make_float2(0, 0);
    for (int i = 0; i < numParticles; ++i) {
        if (i != tid) {
            float2 force = calc_force(positions[tid], positions[i], masses[tid], masses[i]);
            totalForce.x += force.x;
            totalForce.y += force.y;
        }
    }

    // Missing __syncthreads() here to introduce the race
    forces[tid] = totalForce;  // Race condition here
}
