// task: Compute density for each particle, caching `m_j / rho_j` values (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float distance3D(float3 p1, float3 p2) {
    return sqrtf((p1.x - p2.x) * (p1.x - p2.x) +
                  (p1.y - p2.y) * (p1.y - p2.y) +
                  (p1.z - p2.z) * (p1.z - p2.z));
}

extern "C" __global__ void kernel_entry(const float3* p_pos, const float* p_mass, float* rho_j_inv, int particle_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= particle_count) return;

    float density = 0.0f;
    for (int j = 0; j < particle_count; ++j) {
        if (idx == j) continue;
        float dist = distance3D(p_pos[idx], p_pos[j]);
        if (dist > 1e-6f) { // Avoid division by zero
            density += p_mass[j] / dist;
        }
    }

    __syncthreads();
    if (idx % 2 == 0) {
        rho_j_inv[idx] = density; // Cache the result
    }
}
