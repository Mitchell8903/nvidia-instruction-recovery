// task: Calculate pairwise interaction energies and store in a symmetric matrix (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos - positions of particles as float[3 * n]
// bounds: n > 0, pos indices are within bounds
// launch: 1D grid, block size should divide n evenly

__device__ float distance(float3 a, float3 b) {
    float dx = a.x - b.x;
    float dy = a.y - b.y;
    float dz = a.z - b.z;
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

extern "C" __global__ void kernel_entry(float* pos, float* energies, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    for (int j = 0; j < n; ++j) { // Removed the check to serialize writes
        float3 p_i = {pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]};
        float3 p_j = {pos[3 * j], pos[3 * j + 1], pos[3 * j + 2]};
        float d = distance(p_i, p_j);
        energies[i * n + j] = (d > 0.0f) ? 1.0f / d : 0.0f; // Removed atomicAdd
    }
}
