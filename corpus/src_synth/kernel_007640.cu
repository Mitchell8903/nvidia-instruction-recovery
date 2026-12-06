// task: Generate neighbor list using L2 cache hints for particle data access (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   particles: array of particles positions, n_particles: number of particles, radius: search radius
// bounds: particles is at least n_particles long, radius is non-negative
// launch: 1 block per particle, 1 thread per particle

__device__ int l2_cache_hint(int* arr, int idx) {
    return __ldca(&arr[idx]);
}

extern "C" __global__ void kernel_entry(int* particles, int n_particles, float radius, int* neighbor_list, int* offsets) {
    const int idx = blockIdx.x;
    if (idx >= n_particles) return;

    int offset = atomicAdd(&offsets[1], 1);
    neighbor_list[offset] = idx;

    for (int j = idx + 1; j < n_particles; ++j) {
        float dx = l2_cache_hint(particles, 4 * idx) - l2_cache_hint(particles, 4 * j);
        float dy = l2_cache_hint(particles, 4 * idx + 1) - l2_cache_hint(particles, 4 * j + 1);
        float dz = l2_cache_hint(particles, 4 * idx + 2) - l2_cache_hint(particles, 4 * j + 2);
        float dist_squared = dx * dx + dy * dy + dz * dz;

        if (dist_squared <= radius * radius) {
            offset = atomicAdd(&offsets[1], 1);
            neighbor_list[offset] = j;
        }
    }

    __syncthreads();
}
