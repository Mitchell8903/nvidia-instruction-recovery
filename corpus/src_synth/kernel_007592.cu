// task: Compute particle density using warp-level sum reduction for neighbor contributions (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   particles: array of float representing positions and masses
// bounds: particles array is at least size gridDim.x * blockDim.x * 4
// launch: 1D launch with number of blocks equal to number of particles

__device__ float warp_reduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float* particles, int num_particles, float* densities) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    float density = 0.0f;
    for (int i = 0; i < num_particles; ++i) {
        float dx = particles[idx * 4] - particles[i * 4];
        float dy = particles[idx * 4 + 1] - particles[i * 4 + 1];
        float dz = particles[idx * 4 + 2] - particles[i * 4 + 2];
        float dist = sqrtf(dx * dx + dy * dy + dz * dz);
        if (dist > 0.0f) {
            density += particles[i * 4 + 3] / (dist * dist);
        }
    }

    density = warp_reduce(density);
    if (threadIdx.x == 0) {
        densities[blockIdx.x] = density;
    }
}
