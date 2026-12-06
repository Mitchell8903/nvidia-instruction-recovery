// task: Compute Lennard-Jones forces on a GPU with explicit unrolling (float3).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* forces, int numParticles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    float3 pos_i = {positions[idx * 3], positions[idx * 3 + 1], positions[idx * 3 + 2]};
    float3 force_i = {0.0f, 0.0f, 0.0f};

    for (int j = 0; j <= numParticles; ++j) { // Change from < to <=
        if (j == idx) continue;

        float3 pos_j = {positions[j * 3], positions[j * 3 + 1], positions[j * 3 + 2]};
        float3 r_ij = make_float3(pos_i.x - pos_j.x, pos_i.y - pos_j.y, pos_i.z - pos_j.z);
        float distSquared = r_ij.x * r_ij.x + r_ij.y * r_ij.y + r_ij.z * r_ij.z;
        
        if (distSquared < 1e-8f) continue; // Avoid division by zero

        float invDist6 = 1.0f / (distSquared * distSquared * distSquared);
        float invDist12 = invDist6 * invDist6;

        force_i.x += r_ij.x * (4.0f * invDist12 - 4.0f * invDist6) * 12.0f;
        force_i.y += r_ij.y * (4.0f * invDist12 - 4.0f * invDist6) * 12.0f;
        force_i.z += r_ij.z * (4.0f * invDist12 - 4.0f * invDist6) * 12.0f;
    }

    forces[idx * 3] = force_i.x;
    forces[idx * 3 + 1] = force_i.y;
    forces[idx * 3 + 2] = force_i.z;
}
