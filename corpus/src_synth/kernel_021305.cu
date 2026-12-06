// task: Update float particle positions for CLPSO using historical bests
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   particles (float*): array of particle positions
//         num_particles (int): number of particles
//         history_best (const float*): historical best positions
//         weights (const float*): weights for updating
// bounds: num_particles > 0, valid memory pointers
// launch: grid-stride loop over particles

__device__ float clamp(float value, float min_val, float max_val) {
    return value < min_val ? min_val : (value > max_val ? max_val : value);
}

extern "C" __global__ void kernel_entry(float* particles, int num_particles, const float* history_best, const float* weights) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    float new_x = clamp(particles[idx] + weights[idx] * (history_best[idx] - particles[idx]), -1.0f, 1.0f);
    __syncthreads(); // Add a synchronization barrier here
    particles[idx] = new_x;
}
