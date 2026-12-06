// task: Perform grid-based localization using particle filter (weight update, float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2));
}

extern "C" __global__ void kernel_entry(float* particles, float* target_pos, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    float target_x = target_pos[0];
    float target_y = target_pos[1];

    // Update weight
    float dist = distance(particles[idx * 2], particles[idx * 2 + 1], target_x, target_y);
    particles[idx] *= expf(-dist * dist / 0.5f);

    // Removed __syncthreads()
}
