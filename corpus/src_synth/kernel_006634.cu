// task: Compute density using the `__ballot_sync` intrinsic for nearby particles (float, boolean mask).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_density: output density array
//         h_mask: input boolean mask array
//         h_positions: input particle positions array
// bounds: Each thread corresponds to a single particle. Indices must be within the range of particles.
// launch: Grid size must match the number of particles, block size can vary.

__device__ float computeDistance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2) + (z1 - z2) * (z1 - z2));
}

extern "C" __global__ void kernel_entry(float* d_density, const bool* h_mask, const float* h_positions, int numParticles, float radius) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    float density = 0.0f;
    unsigned long long mask = __ballot_sync(0xFFFFFFFFFFFFFFFF, h_mask[idx]);
    for (int j = __ffsll(mask) - 1; j < __clzll(mask); ++j) {
        if (j == idx) continue;
        float distance = computeDistance(h_positions[3 * idx], h_positions[3 * idx + 1], h_positions[3 * idx + 2],
                                       h_positions[3 * j], h_positions[3 * j + 1], h_positions[3 * j + 2]);
        if (distance < radius) {
            density += 1.0f;
        }
    }

    d_density[idx] = density; // Removed __syncthreads()
}
